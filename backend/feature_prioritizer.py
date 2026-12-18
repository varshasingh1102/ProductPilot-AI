import os
import re
import sys

from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

# Ensure the project root is importable when running from backend/ or root.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from database.database import get_all_feedback


# Signals indicating a customer review contains a feature request or improvement suggestion.
REQUEST_PATTERNS = [
    r"\badd\b",
    r"\bfeature\b",
    r"\bfeatures\b",
    r"\bneed\b",
    r"\bneeds\b",
    r"\bwant\b",
    r"\bwish\b",
    r"\bshould\b",
    r"\bwould love\b",
    r"\bwould like\b",
    r"\bwould be helpful\b",
    r"\bhelpful if\b",
    r"\bcould use\b",
    r"\bplease\b",
    r"\bsuggest\b",
    r"\bsuggestion\b",
    r"\bimprove\b",
    r"\bimprovement\b",
    r"\bbetter\b",
    r"\bmissing\b",
    r"\bsupport for\b",
    r"\ballow\b",
    r"\boption\b",
    r"\benable\b",
    r"\bfaster\b",
    r"\bspeed up\b",
    r"\bdark mode\b",
    r"\bexport\b",
    r"\bfilter\b",
    r"\bfilters\b",
    r"\bintegration\b",
    r"\bnotification\b",
    r"\bnotifications\b",
    r"\bcustomiz",
    r"\bcustomis",
    r"\boffline\b",
]

IMPACT_KEYWORDS = [
    "workflow",
    "productivity",
    "team",
    "daily",
    "essential",
    "major",
    "critical",
    "save time",
    "core",
    "accuracy",
    "security",
    "performance",
    "crash",
    "payment",
    "checkout",
    "export",
    "report",
    "analytics",
    "search",
    "mobile",
    "integration",
    "dashboard",
    "usable",
    "usability",
]

URGENCY_KEYWORDS = [
    "urgent",
    "urgently",
    "asap",
    "immediately",
    "broken",
    "crash",
    "crashing",
    "blocked",
    "blocker",
    "cannot",
    "can't",
    "unable",
    "impossible",
    "frustrating",
    "every day",
    "always",
    "constantly",
    "must",
    "critical",
    "slow",
    "timeout",
    "fail",
    "failing",
    "freeze",
]

HIGH_EFFORT_KEYWORDS = [
    "rewrite",
    "architecture",
    "migration",
    "sync",
    "offline",
    "api",
    "integration",
    "realtime",
    "real-time",
    "multi-tenant",
    "security",
]

LOW_EFFORT_KEYWORDS = [
    "button",
    "label",
    "text",
    "color",
    "colour",
    "tooltip",
    "shortcut",
    "dark mode",
    "toggle",
    "sort",
]

# Human-readable topic themes with keywords and baseline engineering effort (0-100).
FEATURE_TOPICS = [
    {
        "label": "Dark Mode & UI Customization",
        "keywords": ["dark mode", "theme", "ui", "interface", "layout", "customize", "customise", "design", "color", "font"],
        "base_effort": 25.0,
    },
    {
        "label": "Search, Filtering & Sorting",
        "keywords": ["filter", "filters", "search", "sort", "sorting", "tag", "category", "find"],
        "base_effort": 30.0,
    },
    {
        "label": "Export & Reporting Tools",
        "keywords": ["export", "pdf", "excel", "xlsx", "report", "reports", "download", "share", "summary", "chart", "charts"],
        "base_effort": 45.0,
    },
    {
        "label": "Bulk Import & CSV Automation",
        "keywords": ["csv", "import", "upload", "bulk", "batch", "template", "automation", "auto"],
        "base_effort": 50.0,
    },
    {
        "label": "Notifications & Alerts",
        "keywords": ["notification", "notifications", "alert", "alerts", "email", "reminder", "reminders", "notify"],
        "base_effort": 45.0,
    },
    {
        "label": "Performance & Speed Optimization",
        "keywords": ["slow", "speed", "faster", "lag", "laggy", "freeze", "loading", "load", "performance", "timeout", "optimize"],
        "base_effort": 75.0,
    },
    {
        "label": "Mobile App & Responsiveness",
        "keywords": ["mobile", "phone", "ios", "android", "tablet", "responsive", "touch"],
        "base_effort": 70.0,
    },
    {
        "label": "Authentication & Account Access",
        "keywords": ["login", "log in", "signin", "sign in", "password", "auth", "sso", "2fa", "session", "account"],
        "base_effort": 60.0,
    },
    {
        "label": "Third-Party Integrations & API",
        "keywords": ["integration", "integrations", "api", "webhook", "slack", "jira", "zapier", "sync", "connect", "plugin"],
        "base_effort": 85.0,
    },
    {
        "label": "Offline Support & Stability",
        "keywords": ["offline", "crash", "crashes", "crashing", "error", "bug", "reliable", "stability", "backup"],
        "base_effort": 75.0,
    },
]

FORMULA_DEFINITION = {
    "weights": {
        "customer_impact": 0.30,
        "urgency": 0.30,
        "request_frequency": 0.25,
        "implementation_effort_inverted": 0.15,
    },
    "scale": "0-100 per factor; higher impact, urgency, and frequency increase score while higher implementation effort reduces it via (100 - effort).",
    "equation": "Priority Score = 0.30 * Impact + 0.30 * Urgency + 0.25 * Frequency + 0.15 * (100 - Effort)",
    "thresholds": {
        "High": "70 - 100",
        "Medium": "45 - 69.9",
        "Low": "0 - 44.9",
    },
}


def _contains_keyword(text_lower, keyword):
    """Match whole words for short tokens or substring phrases for multi-word cues."""
    if " " in keyword or "-" in keyword or "'" in keyword:
        return keyword in text_lower
    return re.search(r"\b" + re.escape(keyword) + r"\b", text_lower) is not None


def is_feature_request(review_text):
    """Return True when a customer review contains a feature request or improvement cue."""
    if not isinstance(review_text, str):
        return False
    text_lower = review_text.strip().lower()
    if not text_lower:
        return False
    return any(re.search(pattern, text_lower) is not None for pattern in REQUEST_PATTERNS)


def extract_feature_requests(records=None):
    """
    Filter SQLite feedback records to reviews expressing feature requests
    or product improvement suggestions.
    """
    all_records = get_all_feedback() if records is None else records
    requests = []

    for row in all_records:
        review_text = str(row.get("review", "")).strip()
        if not is_feature_request(review_text):
            continue

        requests.append(
            {
                "id": row.get("id"),
                "review": review_text,
                "polarity": float(row.get("polarity") or 0.0),
                "sentiment": str(row.get("sentiment") or "Neutral"),
                "created_at": str(row.get("created_at") or ""),
            }
        )

    return requests


def _match_topic_theme(texts):
    """Match a cluster of reviews to a known product improvement theme, if applicable."""
    combined = " ".join(texts).lower()
    best_topic = None
    best_hits = 0

    for topic in FEATURE_TOPICS:
        hits = sum(1 for kw in topic["keywords"] if _contains_keyword(combined, kw))
        if hits > best_hits:
            best_hits = hits
            best_topic = topic

    if best_topic and best_hits > 0:
        return best_topic["label"], float(best_topic["base_effort"]), True

    return None, 50.0, False


def _extract_top_keywords(tfidf_matrix, indices, feature_names, limit=3):
    """Extract highest-weighted TF-IDF terms for an unlabeled cluster."""
    if tfidf_matrix is None or len(indices) == 0 or len(feature_names) == 0:
        return []
    mean_weights = tfidf_matrix[indices].mean(axis=0).A1
    ranked_indices = mean_weights.argsort()[::-1]
    keywords = []
    for idx in ranked_indices:
        if mean_weights[idx] <= 0:
            break
        term = str(feature_names[idx]).strip()
        if term and term not in keywords:
            keywords.append(term)
        if len(keywords) >= limit:
            break
    return keywords


def _classify_priority(score):
    """Map normalized 0-100 score into High, Medium, or Low priority."""
    if score >= 70.0:
        return "High"
    if score >= 45.0:
        return "Medium"
    return "Low"


def _score_feature_group(label, base_effort, group_reviews, total_requests_count, max_group_count, keywords):
    """
    Compute 0-100 normalized factor scores, weighted priority score, label,
    and human-readable explanation for one grouped feature request.
    """
    count = len(group_reviews)
    texts_lower = [r["review"].lower() for r in group_reviews]

    # 1. Customer Impact (0-100, weight 30%)
    impact_hits = sum(
        sum(1 for kw in IMPACT_KEYWORDS if _contains_keyword(t, kw))
        for t in texts_lower
    )
    impact_hit_ratio = min(1.0, (impact_hits / max(count, 1)) / 2.0)
    neg_count = sum(1 for r in group_reviews if r["sentiment"].lower() == "negative")
    neg_share = neg_count / max(count, 1)
    avg_intensity = min(
        1.0,
        sum(abs(float(r["polarity"])) for r in group_reviews) / max(count, 1),
    )
    impact_score = round(
        min(100.0, max(15.0, 35.0 + 35.0 * impact_hit_ratio + 20.0 * neg_share + 10.0 * avg_intensity)),
        1,
    )

    # 2. Urgency (0-100, weight 30%)
    reviews_with_urgency = sum(
        1 for t in texts_lower if any(_contains_keyword(t, kw) for kw in URGENCY_KEYWORDS)
    )
    urgency_ratio = reviews_with_urgency / max(count, 1)
    avg_negativity = min(
        1.0,
        max(0.0, -sum(float(r["polarity"]) for r in group_reviews) / max(count, 1)),
    )
    urgency_score = round(
        min(100.0, max(10.0, 20.0 + 40.0 * urgency_ratio + 25.0 * neg_share + 15.0 * avg_negativity)),
        1,
    )

    # 3. Request Frequency (0-100, weight 25%)
    relative_to_top = count / max(max_group_count, 1)
    share_of_requests = min(1.0, count / max(total_requests_count, 1))
    frequency_score = round(
        min(100.0, (0.75 * relative_to_top + 0.25 * share_of_requests) * 100.0),
        1,
    )

    # 4. Implementation Effort (0-100, weight 15% inverted as 100 - effort)
    combined_text = " ".join(texts_lower)
    effort = float(base_effort)
    if any(_contains_keyword(combined_text, kw) for kw in HIGH_EFFORT_KEYWORDS):
        effort += 10.0
    if any(_contains_keyword(combined_text, kw) for kw in LOW_EFFORT_KEYWORDS):
        effort -= 10.0
    effort_score = round(min(95.0, max(10.0, effort)), 1)
    effort_ease = round(100.0 - effort_score, 1)

    priority_score = round(
        0.30 * impact_score
        + 0.30 * urgency_score
        + 0.25 * frequency_score
        + 0.15 * effort_ease,
        1,
    )
    priority_label = _classify_priority(priority_score)

    review_word = "review" if count == 1 else "reviews"
    effort_descriptor = "low" if effort_score < 40 else ("moderate" if effort_score < 65 else "high")
    explanation = (
        f"Classified as {priority_label} priority ({priority_score}/100) from {count} supporting customer {review_word}: "
        f"Customer Impact scored {impact_score}/100, Urgency scored {urgency_score}/100, "
        f"Request Frequency scored {frequency_score}/100, and {effort_descriptor} Implementation Effort "
        f"({effort_score}/100) contributed {effort_ease}/100 inverse ease."
    )

    return {
        "feature": label,
        "priority_score": priority_score,
        "priority_label": priority_label,
        "supporting_count": count,
        "keywords": keywords,
        "factors": {
            "impact": impact_score,
            "urgency": urgency_score,
            "frequency": frequency_score,
            "effort": effort_score,
            "effort_ease": effort_ease,
        },
        "explanation": explanation,
        "evidence": group_reviews,
    }


def prioritize_features(records=None, max_groups=6):
    """
    Identify, cluster, score, and rank feature requests from SQLite feedback.
    Uses lightweight scikit-learn TF-IDF + KMeans grouping without synthetic data.
    """
    all_records = get_all_feedback() if records is None else records
    total_reviews = len(all_records)
    requests = extract_feature_requests(records=all_records)

    if not requests:
        return {
            "total_reviews": total_reviews,
            "total_feature_requests": 0,
            "group_count": 0,
            "formula": FORMULA_DEFINITION,
            "priorities": [],
            "message": (
                "No identifiable feature requests or improvement suggestions were found in stored reviews yet. "
                "Add customer feedback mentioning requested capabilities or improvements to generate rankings."
            ),
        }

    texts = [item["review"] for item in requests]

    # Cluster similar feature requests using lightweight TF-IDF + KMeans.
    tfidf_matrix = None
    feature_names = []
    cluster_assignments = [0] * len(requests)

    if len(requests) > 1:
        try:
            vectorizer = TfidfVectorizer(
                stop_words="english",
                max_features=300,
                ngram_range=(1, 2),
            )
            tfidf_matrix = vectorizer.fit_transform(texts)
            feature_names = list(vectorizer.get_feature_names_out())

            # Count distinct feature vectors so KMeans never exceeds unique samples.
            unique_rows = {tuple(tfidf_matrix[i].toarray()[0].round(6)) for i in range(len(requests))}
            target_clusters = min(max_groups, len(unique_rows), max(2, round(len(requests) ** 0.5)))

            if target_clusters > 1 and tfidf_matrix.shape[1] > 0:
                model = KMeans(n_clusters=target_clusters, random_state=42, n_init=10)
                cluster_assignments = list(model.fit_predict(tfidf_matrix))
        except ValueError:
            cluster_assignments = [0] * len(requests)

    raw_clusters = {}
    for idx, cluster_id in enumerate(cluster_assignments):
        raw_clusters.setdefault(int(cluster_id), []).append(idx)

    # Resolve labels and merge clusters that map to the same concrete theme.
    merged_groups = {}
    for indices in raw_clusters.values():
        cluster_reviews = [requests[i] for i in indices]
        cluster_texts = [r["review"] for r in cluster_reviews]
        matched_label, base_effort, matched_known = _match_topic_theme(cluster_texts)
        keywords = _extract_top_keywords(tfidf_matrix, indices, feature_names, limit=3)

        if matched_known:
            label = matched_label
        elif keywords:
            label = "Enhancement: " + " / ".join(kw.title() for kw in keywords[:2])
        else:
            snippet = cluster_texts[0][:48].rstrip()
            label = f"Improvement Request: {snippet}..." if len(cluster_texts[0]) > 48 else f"Improvement Request: {snippet}"

        if label not in merged_groups:
            merged_groups[label] = {
                "base_effort": base_effort,
                "reviews": [],
                "keywords": [],
            }
        merged_groups[label]["reviews"].extend(cluster_reviews)
        for kw in keywords:
            if kw not in merged_groups[label]["keywords"]:
                merged_groups[label]["keywords"].append(kw)

    max_group_count = max(len(group["reviews"]) for group in merged_groups.values())

    priorities = []
    for label, group_data in merged_groups.items():
        scored = _score_feature_group(
            label=label,
            base_effort=group_data["base_effort"],
            group_reviews=group_data["reviews"],
            total_requests_count=len(requests),
            max_group_count=max_group_count,
            keywords=group_data["keywords"][:4],
        )
        priorities.append(scored)

    priorities.sort(
        key=lambda item: (item["priority_score"], item["supporting_count"], item["factors"]["urgency"]),
        reverse=True,
    )

    return {
        "total_reviews": total_reviews,
        "total_feature_requests": len(requests),
        "group_count": len(priorities),
        "formula": FORMULA_DEFINITION,
        "priorities": priorities,
        "message": f"Identified {len(priorities)} feature priority group(s) from {len(requests)} customer feature request(s).",
    }
