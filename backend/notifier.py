import os
import re
import sys
import time

# Ensure project root is importable whether run from backend/ or project root.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from complaint_analyzer import group_negative_complaints
from database.database import (
    get_all_feedback,
    get_all_notifications,
    get_all_products,
    get_unread_notification_count,
    upsert_notification,
)
from feature_prioritizer import prioritize_features
from health_scorer import calculate_product_health


# Configurable alert thresholds (override via environment variables if desired).
NEGATIVE_PCT_THRESHOLD = float(os.environ.get("NOTIFY_NEGATIVE_PCT_THRESHOLD", 25.0))
COMPLAINT_REPEAT_THRESHOLD = int(os.environ.get("NOTIFY_COMPLAINT_REPEAT_THRESHOLD", 2))
HEALTH_CRITICAL_THRESHOLD = int(os.environ.get("NOTIFY_HEALTH_CRITICAL_THRESHOLD", 60))
HIGH_PRIORITY_SCORE_THRESHOLD = float(os.environ.get("NOTIFY_HIGH_PRIORITY_THRESHOLD", 70.0))


def _slugify(value):
    """Create a normalized key token for notification deduplication."""
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_") or "item"


def _linked_product_note(review_ids, all_rows):
    """Return a concise comma-separated list of product names linked to matching review IDs."""
    id_set = {r_id for r_id in review_ids if r_id is not None}
    if not id_set:
        return ""
    names = []
    for row in all_rows:
        if row.get("id") in id_set and row.get("product_name"):
            p_name = str(row["product_name"]).strip()
            if p_name and p_name not in names:
                names.append(p_name)
    if not names:
        return ""
    return ", ".join(names[:3])


def evaluate_notifications(records=None, products=None, persist=True):
    """
    Evaluate real SQLite feedback and analytics against configured alert thresholds.
    Creates deduplicated notifications only when thresholds are actually breached.
    """
    rows = get_all_feedback() if records is None else records
    all_products = get_all_products() if products is None else products
    total_reviews = len(rows)

    if total_reviews == 0:
        return []

    candidates = []

    health = calculate_product_health(records=rows)
    complaints = group_negative_complaints(records=rows)
    priorities = prioritize_features(records=rows)

    negative_count = int(health.get("negative_count", 0))
    neg_pct = float((health.get("factors") or {}).get("negative_feedback_pct", 0.0))

    # 1. Negative feedback exceeds configurable percentage threshold (requires >= 2 negative reviews).
    if negative_count >= 2 and neg_pct >= NEGATIVE_PCT_THRESHOLD:
        severity = "Critical" if neg_pct >= 40.0 else "High"
        candidates.append(
            {
                "dedupe_key": "global::negative_feedback_spike",
                "condition_signature": f"neg={negative_count}|total={total_reviews}",
                "title": "Negative Feedback Threshold Exceeded",
                "description": (
                    f"{neg_pct:.1f}% of stored customer feedback ({negative_count} of {total_reviews} reviews) "
                    f"is Negative, exceeding the {NEGATIVE_PCT_THRESHOLD:.0f}% alert threshold."
                ),
                "severity": severity,
                "related_item": "Overall Customer Sentiment",
            }
        )

    # 2. Recurring complaint topics (>= COMPLAINT_REPEAT_THRESHOLD reviews).
    for grp in complaints.get("groups") or []:
        count = int(grp.get("count", 0))
        if count < COMPLAINT_REPEAT_THRESHOLD:
            continue
        topic = str(grp.get("topic", "General Complaints"))
        avg_polarity = float(grp.get("avg_polarity", 0.0))
        severity = "Critical" if (count >= 4 or avg_polarity <= -0.5) else "High"

        grp_review_ids = [r.get("id") for r in (grp.get("reviews") or [])]
        linked_products = _linked_product_note(grp_review_ids, rows)
        related = f"Complaint: {topic}" + (f" | Product(s): {linked_products}" if linked_products else "")

        candidates.append(
            {
                "dedupe_key": f"complaint::{_slugify(topic)}",
                "condition_signature": f"count={count}|avg={avg_polarity:.2f}",
                "title": f"Recurring Complaint Detected: {topic}",
                "description": (
                    f"'{topic}' appeared across {count} negative reviews with average polarity {avg_polarity:.2f}."
                ),
                "severity": severity,
                "related_item": related,
            }
        )

    # 3. Overall Product Health Score falls below critical threshold.
    overall_score = health.get("score")
    if overall_score is not None and int(overall_score) < HEALTH_CRITICAL_THRESHOLD:
        candidates.append(
            {
                "dedupe_key": "global::critical_health_score",
                "condition_signature": f"score={overall_score}|total={total_reviews}",
                "title": "Critical Product Health Score Alert",
                "description": (
                    f"Overall Product Health Score dropped to {overall_score}/100 ({health.get('label', 'Critical')}), "
                    f"below the critical threshold of {HEALTH_CRITICAL_THRESHOLD}/100."
                ),
                "severity": "Critical",
                "related_item": f"Product Health Score: {overall_score}/100",
            }
        )

    # Per-product critical health or negative spike alerts when 3+ product reviews exist.
    for prod in all_products:
        pid = int(prod["id"])
        prod_rows = [r for r in rows if r.get("product_id") == pid]
        if len(prod_rows) < 3:
            continue
        prod_health = calculate_product_health(records=prod_rows)
        prod_score = prod_health.get("score")
        if prod_score is not None and int(prod_score) < HEALTH_CRITICAL_THRESHOLD:
            candidates.append(
                {
                    "dedupe_key": f"product::{pid}::critical_health",
                    "condition_signature": f"score={prod_score}|total={len(prod_rows)}",
                    "title": f"Critical Health Score for {prod['name']}",
                    "description": (
                        f"'{prod['name']}' dropped to {prod_score}/100 ({prod_health.get('label', 'Critical')}) "
                        f"across {len(prod_rows)} associated reviews."
                    ),
                    "severity": "Critical",
                    "related_item": f"Product: {prod['name']}",
                }
            )

        prod_neg_count = int(prod_health.get("negative_count", 0))
        prod_neg_pct = float((prod_health.get("factors") or {}).get("negative_feedback_pct", 0.0))
        if prod_neg_count >= 2 and prod_neg_pct >= NEGATIVE_PCT_THRESHOLD:
            candidates.append(
                {
                    "dedupe_key": f"product::{pid}::negative_feedback_spike",
                    "condition_signature": f"neg={prod_neg_count}|total={len(prod_rows)}",
                    "title": f"Negative Feedback Spike for {prod['name']}",
                    "description": (
                        f"{prod_neg_pct:.1f}% of reviews for '{prod['name']}' ({prod_neg_count} of {len(prod_rows)}) "
                        f"are Negative, exceeding the {NEGATIVE_PCT_THRESHOLD:.0f}% threshold."
                    ),
                    "severity": "Critical" if prod_neg_pct >= 40.0 else "High",
                    "related_item": f"Product: {prod['name']}",
                }
            )

    # 4. High-priority feature requests detected (>= HIGH_PRIORITY_SCORE_THRESHOLD).
    for feat in priorities.get("priorities") or []:
        score = float(feat.get("priority_score", 0.0))
        if score < HIGH_PRIORITY_SCORE_THRESHOLD:
            continue
        feature_name = str(feat.get("feature", "Feature Request"))
        sup_count = int(feat.get("supporting_count", 0))
        severity = "High" if score >= 80.0 else "Medium"

        ev_ids = [e.get("id") for e in (feat.get("evidence") or [])]
        linked_products = _linked_product_note(ev_ids, rows)
        related = f"Feature Request: {feature_name}" + (f" | Product(s): {linked_products}" if linked_products else "")

        candidates.append(
            {
                "dedupe_key": f"feature_high::{_slugify(feature_name)}",
                "condition_signature": f"score={score:.1f}|count={sup_count}",
                "title": f"High-Priority Feature Request: {feature_name}",
                "description": (
                    f"'{feature_name}' reached priority score {score:.1f}/100 across {sup_count} supporting customer review(s)."
                ),
                "severity": severity,
                "related_item": related,
            }
        )

    if not persist:
        return candidates

    newly_created = []
    for cand in candidates:
        created = upsert_notification(
            dedupe_key=cand["dedupe_key"],
            condition_signature=cand["condition_signature"],
            title=cand["title"],
            description=cand["description"],
            severity=cand["severity"],
            related_item=cand["related_item"],
        )
        if created is not None:
            newly_created.append(created)

    return newly_created


def get_notifications_summary(evaluate=True):
    """Evaluate active alert conditions cleanly and return stored notifications + unread count."""
    newly_created = evaluate_notifications() if evaluate else []
    notifications = get_all_notifications()
    unread_count = get_unread_notification_count()

    return {
        "total": len(notifications),
        "unread_count": unread_count,
        "newly_created_count": len(newly_created),
        "thresholds": {
            "negative_feedback_pct": NEGATIVE_PCT_THRESHOLD,
            "complaint_repeat_count": COMPLAINT_REPEAT_THRESHOLD,
            "critical_health_score": HEALTH_CRITICAL_THRESHOLD,
            "high_priority_feature_score": HIGH_PRIORITY_SCORE_THRESHOLD,
        },
        "notifications": notifications,
    }


def create_dev_test_notification(severity="Critical"):
    """Insert a clearly labelled development test notification without altering production thresholds."""
    chosen_severity = severity if severity in ("Critical", "High", "Medium") else "Critical"
    unique_stamp = time.time_ns()
    return upsert_notification(
        dedupe_key=f"dev_test::{unique_stamp}",
        condition_signature=f"dev_test={unique_stamp}",
        title="[DEV TEST] Simulated Critical Issue Alert",
        description=(
            "Temporary development test notification generated to verify bell badge updates, "
            "SQLite storage, and Read/Unread actions. Production alert thresholds were not modified."
        ),
        severity=chosen_severity,
        related_item="Development Test Mode",
    )
