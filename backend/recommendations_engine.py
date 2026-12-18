from collections import Counter
import os
import re
import sys

# Ensure the project root is importable whether called from backend/ or project root.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from complaint_analyzer import group_negative_complaints
from database.database import get_all_feedback
from feature_prioritizer import prioritize_features
from health_scorer import calculate_product_health


MINIMUM_REVIEWS_FOR_GENERIC_INSIGHTS = 3

STOPWORDS = {
    "the", "and", "for", "with", "this", "that", "very", "not", "was", "are",
    "have", "has", "had", "but", "you", "your", "our", "out", "all", "can",
    "could", "would", "should", "from", "into", "about", "there", "their",
    "they", "them", "been", "being", "will", "just", "more", "some", "also",
    "really", "product", "app", "use", "using", "used",
}

COMPLAINT_ACTIONS = {
    "App Crashes & Stability": "Audit crash logs and add defensive error handling and automated regression tests around the failing flows.",
    "Slow Performance": "Profile API latency, database queries, and frontend bundle rendering to eliminate bottlenecks causing delays.",
    "Login & Authentication": "Review authentication, session persistence, and password/token validation flows to prevent sign-in failures.",
    "Payment & Checkout": "Inspect payment gateway error handling, retry safety, and checkout step validation to prevent transaction drops.",
    "Customer Support": "Improve response SLAs, surface clearer in-app help guidance, and review recurring unresolved support tickets.",
    "UI & Usability": "Simplify navigation paths and clarify interface controls where users reported friction or confusion.",
}

FEATURE_ACTIONS = {
    "Dark Mode & UI Customization": "Design and ship a configurable theme toggle and lightweight UI customization options in user settings.",
    "Search, Filtering & Sorting": "Expand search indexing and add multi-criteria filtering and sorting controls to the main data views.",
    "Export & Reporting Tools": "Implement clean CSV/PDF report export options so teams can share summaries outside the dashboard.",
    "Bulk Import & CSV Automation": "Streamline bulk CSV validation, progress feedback, and template guidance for batch imports.",
    "Notifications & Alerts": "Add configurable threshold alerts and clearer notification preference controls.",
    "Performance & Speed Optimization": "Optimize heavy endpoints, caching, and UI responsiveness to cut wait times on core workflows.",
    "Mobile App & Responsiveness": "Audit small-screen breakpoints, touch targets, and mobile network loading behavior.",
    "Authentication & Account Access": "Upgrade account access ergonomics, session reliability, and self-service recovery options.",
    "Third-Party Integrations & API": "Scope webhook or API connector support for external tools mentioned by customers.",
    "Offline Support & Stability": "Harden state persistence, retry logic, and graceful recovery during unstable connections.",
}

PRIORITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def _extract_top_terms(reviews, limit=3):
    """Extract frequent meaningful terms from a list of review dicts."""
    counts = Counter()
    for item in reviews:
        text = str(item.get("review", "")).lower()
        tokens = re.findall(r"[a-z]{3,}", text)
        for token in tokens:
            if token not in STOPWORDS:
                counts[token] += 1
    return [term for term, _ in counts.most_common(limit)]


def _complaint_priority(group, health_score):
    """Derive High/Medium/Low priority strictly from complaint frequency, severity, and health."""
    count = int(group.get("count", 0))
    avg_polarity = float(group.get("avg_polarity", 0.0))

    if count >= 2 or avg_polarity <= -0.35 or (health_score is not None and health_score < 60 and avg_polarity <= -0.2):
        return "High"
    if avg_polarity <= -0.15 or count == 1:
        return "Medium"
    return "Low"


def _build_complaint_action(topic, keywords):
    """Generate an actionable engineering/product step anchored to a detected complaint topic."""
    base = COMPLAINT_ACTIONS.get(
        topic,
        f"Investigate root causes behind '{topic}' complaints and ship a targeted fix with regression checks.",
    )
    if keywords:
        return f"{base} Focus initially on areas linked to: {', '.join(keywords[:4])}."
    return base


def _build_feature_action(feature_label, keywords):
    """Generate an actionable roadmap step anchored to a ranked feature request."""
    base = FEATURE_ACTIONS.get(
        feature_label,
        f"Scope and prototype '{feature_label}' based on the requested customer workflow improvements.",
    )
    if keywords:
        return f"{base} Customer wording highlights: {', '.join(keywords[:4])}."
    return base


def _review_id_key(review_list):
    """Build a comparable tuple of review IDs (falling back to text) to detect overlapping groups."""
    return tuple(sorted(
        (str(item.get("id")) if item.get("id") is not None else str(item.get("review", "")))
        for item in review_list
    ))


def generate_recommendations(records=None, max_recommendations=6):
    """
    Generate explainable, evidence-backed product recommendations using SQLite
    feedback combined with Complaint Grouping, Product Health Score, and
    Feature Prioritisation results.
    """
    rows = get_all_feedback() if records is None else records
    total_reviews = len(rows)

    if total_reviews == 0:
        return {
            "status": "empty",
            "total_reviews": 0,
            "recommendation_count": 0,
            "health_score": None,
            "health_label": "No Data",
            "recommendations": [],
            "message": (
                "No customer feedback records exist in SQLite yet. Submit reviews or upload a CSV file "
                "to generate evidence-backed AI recommendations."
            ),
        }

    # Reuse existing analyzers over the single fetched snapshot for consistency.
    health = calculate_product_health(records=rows)
    complaints = group_negative_complaints(records=rows)
    priorities = prioritize_features(records=rows)

    health_score = health.get("score")
    health_label = health.get("label", "No Data")
    complaint_groups = complaints.get("groups", [])
    priority_items = priorities.get("priorities", [])

    # Require either concrete signals (complaints/feature requests) or at least 3 reviews.
    if total_reviews < MINIMUM_REVIEWS_FOR_GENERIC_INSIGHTS and not complaint_groups and not priority_items:
        return {
            "status": "insufficient",
            "total_reviews": total_reviews,
            "recommendation_count": 0,
            "health_score": health_score,
            "health_label": health_label,
            "recommendations": [],
            "message": (
                f"Insufficient feedback to derive actionable recommendations ({total_reviews} review(s) stored, "
                "with 0 complaint groups and 0 feature requests detected). Add at least 3 reviews or feedback "
                "describing specific issues or feature suggestions."
            ),
        }

    recommendations = []
    seen_evidence_sets = {}

    # 1. Recommendations driven by detected Negative Complaint Groups
    for group in complaint_groups[:3]:
        topic = group.get("topic", "General Complaints")
        count = int(group.get("count", 0))
        avg_polarity = float(group.get("avg_polarity", 0.0))
        keywords = list(group.get("keywords") or [])
        evidence = list(group.get("reviews") or [])
        if not evidence:
            continue

        priority_level = _complaint_priority(group, health_score)
        keyword_note = f" Frequent terms include {', '.join(keywords[:4])}." if keywords else ""
        health_note = (
            f" Current Product Health Score is {health_score}/100 ({health_label})."
            if health_score is not None
            else ""
        )

        rec = {
            "title": f"Resolve {topic} Friction",
            "action_description": _build_complaint_action(topic, keywords),
            "reason": (
                f"Detected {count} negative customer review(s) clustered under '{topic}' with an "
                f"average sentiment polarity of {avg_polarity:.2f}.{keyword_note}{health_note}"
            ),
            "evidence": evidence,
            "related_item": f"Complaint Group: {topic} ({count} review{'s' if count != 1 else ''})",
            "source_type": "Complaint Analysis",
            "priority": priority_level,
        }
        recommendations.append(rec)
        seen_evidence_sets[_review_id_key(evidence)] = len(recommendations) - 1

    # 2. Recommendations driven by Explainable Feature Prioritisation
    for feat in priority_items[:3]:
        feature_name = feat.get("feature", "Feature Improvement")
        priority_score = float(feat.get("priority_score", 0.0))
        priority_label = feat.get("priority_label", "Medium")
        supporting_count = int(feat.get("supporting_count", 0))
        factors = feat.get("factors") or {}
        keywords = list(feat.get("keywords") or [])
        evidence = list(feat.get("evidence") or [])
        if not evidence:
            continue

        ev_key = _review_id_key(evidence)
        if ev_key in seen_evidence_sets:
            # Enrich matching complaint recommendation instead of emitting a duplicate card.
            existing = recommendations[seen_evidence_sets[ev_key]]
            existing["related_item"] = (
                f"{existing['related_item']} & Feature Request: {feature_name} ({priority_score:.1f}/100)"
            )
            existing["source_type"] = "Complaint & Feature Priority"
            existing["reason"] = (
                f"{existing['reason']} Also ranked {priority_label} priority ({priority_score:.1f}/100) "
                f"in Feature Prioritisation (Impact {factors.get('impact', 0):.1f}, "
                f"Urgency {factors.get('urgency', 0):.1f})."
            )
            if PRIORITY_ORDER.get(priority_label, 2) < PRIORITY_ORDER.get(existing["priority"], 2):
                existing["priority"] = priority_label
            continue

        recommendations.append(
            {
                "title": f"Deliver {feature_name}",
                "action_description": _build_feature_action(feature_name, keywords),
                "reason": (
                    f"Feature Prioritisation ranked '{feature_name}' at {priority_score:.1f}/100 "
                    f"({priority_label} priority) from {supporting_count} customer request(s): "
                    f"Impact {factors.get('impact', 0):.1f}/100, Urgency {factors.get('urgency', 0):.1f}/100, "
                    f"Frequency {factors.get('frequency', 0):.1f}/100, Effort {factors.get('effort', 0):.1f}/100."
                ),
                "evidence": evidence,
                "related_item": f"Feature Request: {feature_name} (Score {priority_score:.1f}/100)",
                "source_type": "Feature Prioritisation",
                "priority": priority_label if priority_label in PRIORITY_ORDER else "Medium",
            }
        )

    # 3. Product Health & Positive Momentum insight when supported by positive/neutral reviews
    positive_rows = [
        {
            "id": r.get("id"),
            "review": str(r.get("review", "")).strip(),
            "polarity": float(r.get("polarity") or 0.0),
            "sentiment": str(r.get("sentiment") or "Positive"),
            "created_at": str(r.get("created_at") or ""),
        }
        for r in rows
        if str(r.get("sentiment", "")).strip().lower() == "positive" and str(r.get("review", "")).strip()
    ]

    neutral_rows = [
        {
            "id": r.get("id"),
            "review": str(r.get("review", "")).strip(),
            "polarity": float(r.get("polarity") or 0.0),
            "sentiment": str(r.get("sentiment") or "Neutral"),
            "created_at": str(r.get("created_at") or ""),
        }
        for r in rows
        if str(r.get("sentiment", "")).strip().lower() == "neutral" and str(r.get("review", "")).strip()
    ]

    pos_pct = float((health.get("factors") or {}).get("positive_feedback_pct", 0.0))
    neg_pct = float((health.get("factors") or {}).get("negative_feedback_pct", 0.0))

    if health_score is not None and health_score < 80 and not complaint_groups and neutral_rows:
        recommendations.append(
            {
                "title": "Clarify Neutral Customer Expectations",
                "action_description": (
                    "Follow up with neutral reviewers or add quick in-app feedback prompts to turn lukewarm "
                    "experiences into measurable improvements."
                ),
                "reason": (
                    f"Product Health Score is {health_score}/100 ({health_label}) across {total_reviews} reviews "
                    f"with {len(neutral_rows)} neutral review(s) and {pos_pct}% positive share."
                ),
                "evidence": neutral_rows[:3],
                "related_item": f"Product Health Score: {health_score}/100 ({health_label})",
                "source_type": "Product Health Score",
                "priority": "Medium",
            }
        )
    elif positive_rows and (len(recommendations) < max_recommendations):
        pos_terms = _extract_top_terms(positive_rows, limit=3)
        aspect_phrase = f" around {', '.join(pos_terms)}" if pos_terms else ""
        recommendations.append(
            {
                "title": "Protect & Highlight High-Satisfaction Strengths",
                "action_description": (
                    f"Preserve existing quality in workflows praised by customers{aspect_phrase} and use those "
                    "proven patterns when redesigning weaker areas."
                ),
                "reason": (
                    f"{len(positive_rows)} of {total_reviews} stored reviews ({pos_pct}%) are Positive "
                    f"while Negative feedback accounts for {neg_pct}% (Product Health Score: {health_score}/100 - {health_label})."
                ),
                "evidence": positive_rows[:3],
                "related_item": f"Product Health Score: {health_score}/100 ({health_label})",
                "source_type": "Product Health & Sentiment",
                "priority": "Low",
            }
        )

    if not recommendations:
        return {
            "status": "insufficient",
            "total_reviews": total_reviews,
            "recommendation_count": 0,
            "health_score": health_score,
            "health_label": health_label,
            "recommendations": [],
            "message": (
                "Stored reviews did not contain enough complaint, feature-request, or health evidence "
                "to form recommendations yet."
            ),
        }

    recommendations.sort(
        key=lambda rec: (PRIORITY_ORDER.get(rec["priority"], 2), -len(rec["evidence"]))
    )
    recommendations = recommendations[:max_recommendations]

    return {
        "status": "ok",
        "total_reviews": total_reviews,
        "recommendation_count": len(recommendations),
        "health_score": health_score,
        "health_label": health_label,
        "recommendations": recommendations,
        "message": (
            f"Generated {len(recommendations)} evidence-backed recommendation(s) from {total_reviews} "
            f"stored review(s) (Health Score: {health_score}/100 - {health_label})."
        ),
    }
