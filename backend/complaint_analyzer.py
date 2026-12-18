from collections import Counter
import os
import re
import sys

from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

# Ensure the project root is on sys.path so database/database.py can be imported
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from database.database import get_all_feedback

# Lightweight keyword hints used strictly to name real clusters discovered by TF-IDF/KMeans
TOPIC_KEYWORDS = {
    "App Crashes": {
        "crash", "crashes", "crashed", "crashing", "freeze", "freezes", "freezing",
        "hang", "hangs", "bug", "bugs", "error", "errors", "exception", "force close",
        "stopped", "broken",
    },
    "Slow Performance": {
        "slow", "sluggish", "lag", "laggy", "loading", "load", "delay", "delayed",
        "timeout", "timeouts", "latency", "speed", "forever", "takes long", "hangs",
    },
    "Login Problems": {
        "login", "log", "signin", "sign", "password", "auth", "authentication",
        "account", "locked", "otp", "session", "logout", "register", "credentials",
    },
    "Payment Issues": {
        "payment", "payments", "pay", "checkout", "billing", "card", "charged",
        "charge", "refund", "invoice", "transaction", "subscription", "price", "failed",
    },
    "Customer Support": {
        "support", "help", "service", "agent", "reply", "response", "ticket",
        "customer care", "staff", "rude", "unhelpful", "contact", "wait",
    },
    "UI & Navigation": {
        "confusing", "ui", "ux", "interface", "menu", "navigation", "layout",
        "button", "settings", "hard to find", "design", "screen", "mobile",
    },
    "Upload & Data Issues": {
        "upload", "uploads", "csv", "import", "export", "file", "files",
        "sync", "missing", "data",
    },
}


def get_negative_reviews(records=None):
    """Retrieve stored negative customer reviews from SQLite."""
    rows = records if records is not None else get_all_feedback()
    negative_reviews = []

    for row in rows:
        item = dict(row)
        review_text = str(item.get("review", "")).strip()
        sentiment = str(item.get("sentiment", "")).strip().lower()
        if not review_text or sentiment != "negative":
            continue

        negative_reviews.append(
            {
                "id": int(item["id"]),
                "review": review_text,
                "polarity": float(item.get("polarity", 0.0)),
                "sentiment": "Negative",
                "created_at": str(item["created_at"]) if item.get("created_at") is not None else "",
            }
        )

    return negative_reviews


def _tokenize(text):
    """Extract lowercase alphanumeric word tokens for topic matching."""
    return set(re.findall(r"[a-z]+", text.lower()))


def _infer_topic_label(keywords, cluster_reviews):
    """Name a real complaint cluster using its TF-IDF keywords and topic hints."""
    combined_tokens = set(keywords)
    combined_text = " ".join(r["review"].lower() for r in cluster_reviews)
    combined_tokens.update(_tokenize(combined_text))

    best_topic = None
    best_score = 0

    for topic_name, hints in TOPIC_KEYWORDS.items():
        score = 0
        for hint in hints:
            if " " in hint:
                if hint in combined_text:
                    score += 2
            elif hint in combined_tokens:
                # Give slightly higher weight when the keyword is also a top TF-IDF term
                score += 2 if hint in keywords else 1

        if score > best_score:
            best_score = score
            best_topic = topic_name

    if best_topic and best_score >= 2:
        return best_topic

    if keywords:
        readable = " & ".join(word.title() for word in keywords[:2])
        return f"{readable} Complaints"

    return "General Complaints"


def _extract_top_keywords(feature_names, weights, top_n=4):
    """Return top TF-IDF terms sorted by weight."""
    if len(feature_names) == 0:
        return []

    ranked_indices = weights.argsort()[::-1]
    keywords = []
    seen_words = set()

    for idx in ranked_indices:
        if weights[idx] <= 0:
            break
        term = str(feature_names[idx]).strip()
        if not term:
            continue
        # Avoid repeating single words already included in a bigram (and vice versa)
        term_parts = set(term.split())
        if term_parts & seen_words and len(keywords) >= 2:
            continue
        keywords.append(term)
        seen_words.update(term_parts)
        if len(keywords) >= top_n:
            break

    return keywords


def _build_group_dict(topic, keywords, cluster_reviews):
    """Build a JSON-serializable summary dictionary for a complaint cluster."""
    avg_polarity = (
        sum(r["polarity"] for r in cluster_reviews) / len(cluster_reviews)
        if cluster_reviews
        else 0.0
    )
    return {
        "topic": topic,
        "keywords": keywords,
        "count": len(cluster_reviews),
        "avg_polarity": round(avg_polarity, 2),
        "reviews": cluster_reviews,
    }


def group_negative_complaints(records=None, max_groups=5):
    """Group negative customer reviews into complaint themes using TF-IDF + KMeans.

    Args:
        records (list[dict] | None): Optional pre-fetched feedback rows.
        max_groups (int): Upper bound on the number of complaint clusters.

    Returns:
        dict: Complaint grouping summary with counts and supporting reviews.
    """
    negative_reviews = get_negative_reviews(records=records)
    total_negative = len(negative_reviews)

    if total_negative == 0:
        return {
            "total_negative": 0,
            "group_count": 0,
            "status": "empty",
            "message": "No negative customer reviews found in the database yet.",
            "groups": [],
        }

    texts = [item["review"] for item in negative_reviews]

    # Single negative review: return directly without clustering
    if total_negative == 1:
        tokens = [
            tok for tok in re.findall(r"[a-z]{3,}", texts[0].lower())
            if tok not in {"the", "and", "for", "with", "this", "that", "very", "not"}
        ]
        keywords = list(dict.fromkeys(tokens))[:4]
        topic = _infer_topic_label(keywords, negative_reviews)
        groups = [_build_group_dict(topic, keywords, negative_reviews)]
        return {
            "total_negative": 1,
            "group_count": 1,
            "status": "ok",
            "message": "Grouped 1 negative review into 1 complaint topic.",
            "groups": groups,
        }

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=250,
    )

    try:
        tfidf_matrix = vectorizer.fit_transform(texts)
    except ValueError:
        # Handle edge case where reviews only contain stop words / punctuation
        topic = _infer_topic_label([], negative_reviews)
        groups = [_build_group_dict(topic, [], negative_reviews)]
        return {
            "total_negative": total_negative,
            "group_count": 1,
            "status": "ok",
            "message": f"Grouped {total_negative} negative reviews into 1 complaint topic.",
            "groups": groups,
        }

    feature_names = vectorizer.get_feature_names_out()
    unique_vectors = len({tuple(row.indices.tolist()) for row in tfidf_matrix})

    if unique_vectors <= 1 or len(feature_names) == 0:
        mean_weights = tfidf_matrix.mean(axis=0).A1
        keywords = _extract_top_keywords(feature_names, mean_weights)
        topic = _infer_topic_label(keywords, negative_reviews)
        groups = [_build_group_dict(topic, keywords, negative_reviews)]
        return {
            "total_negative": total_negative,
            "group_count": 1,
            "status": "ok",
            "message": f"Grouped {total_negative} negative reviews into 1 complaint topic.",
            "groups": groups,
        }

    # Lightweight dynamic cluster count suitable for small and medium review sets
    if total_negative <= 3:
        desired_k = min(total_negative, 2)
    else:
        desired_k = min(max_groups, max(2, round(total_negative ** 0.5)))

    n_clusters = max(1, min(desired_k, unique_vectors, total_negative))

    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    labels = kmeans.fit_predict(tfidf_matrix)

    clustered_indices = {}
    for idx, label in enumerate(labels):
        clustered_indices.setdefault(int(label), []).append(idx)

    raw_groups = []
    for cluster_id, indices in clustered_indices.items():
        cluster_reviews = [negative_reviews[i] for i in indices]
        centroid_weights = kmeans.cluster_centers_[cluster_id]
        keywords = _extract_top_keywords(feature_names, centroid_weights)
        topic = _infer_topic_label(keywords, cluster_reviews)
        raw_groups.append(_build_group_dict(topic, keywords, cluster_reviews))

    # Disambiguate if two distinct clusters received the exact same broad topic name
    topic_counts = Counter(g["topic"] for g in raw_groups)
    for group in raw_groups:
        if topic_counts[group["topic"]] > 1 and group["keywords"]:
            distinguishing = group["keywords"][0].title()
            group["topic"] = f"{group['topic']} ({distinguishing})"

    raw_groups.sort(key=lambda g: g["count"], reverse=True)

    return {
        "total_negative": total_negative,
        "group_count": len(raw_groups),
        "status": "ok",
        "message": f"Grouped {total_negative} negative review(s) into {len(raw_groups)} complaint topic(s).",
        "groups": raw_groups,
    }
