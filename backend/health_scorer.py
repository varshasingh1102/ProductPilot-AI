import os
import sys

# Ensure the project root is on sys.path so database/database.py can be imported
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from complaint_analyzer import group_negative_complaints
from database.database import get_all_feedback

# Transparent weights summing to 100 points
WEIGHT_POSITIVE = 40.0
WEIGHT_NEGATIVE = 30.0
WEIGHT_FREQUENCY = 20.0
WEIGHT_SEVERITY = 10.0
MAX_EXPECTED_COMPLAINT_TOPICS = 5.0


def get_health_label(score):
    """Map a 0-100 health score to a clear status label."""
    if score >= 80:
        return "Healthy"
    if score >= 60:
        return "Needs Attention"
    return "Critical"


def calculate_product_health(records=None):
    """Calculate the 0-100 Product Health Score from real SQLite feedback.

    Formula & Normalization (all components normalized to [0.0, 1.0]):
        1. Positive ratio (P, weight 40%):
           P = positive_count / total_reviews
           Contribution = 40 * P

        2. Negative ratio (N, weight 30%):
           N = negative_count / total_reviews
           Contribution = 30 * (1 - N)

        3. Complaint frequency (F, weight 20%):
           If negative_count == 0, F = 0.
           Otherwise, F combines the negative review share (N) and how many
           distinct complaint topics exist relative to a 5-topic cap:
           topic_spread = min(complaint_groups_count / 5.0, 1.0)
           F = 0.5 * N + 0.5 * topic_spread
           Contribution = 20 * (1 - F)

        4. Complaint severity (S, weight 10%):
           If negative_count == 0, S = 0.
           Otherwise, S is the normalized magnitude of the average polarity of
           negative reviews (TextBlob polarity is in [-1.0, 0.0)):
           S = min(max(abs(avg_negative_polarity), 0.0), 1.0)
           Contribution = 10 * (1 - S)

        Final Score = round(40*P + 30*(1 - N) + 20*(1 - F) + 10*(1 - S))

    Args:
        records (list[dict] | None): Optional pre-fetched feedback rows.

    Returns:
        dict: Health score, label, factor metrics, weighted breakdown, and explanation.
    """
    rows = records if records is not None else get_all_feedback()
    total_reviews = len(rows)

    if total_reviews == 0:
        return {
            "status": "empty",
            "score": None,
            "label": "No Data",
            "message": "No customer feedback records found in the database yet.",
            "explanation": "Submit customer reviews or upload a CSV file to calculate the Product Health Score.",
            "total_reviews": 0,
            "positive_count": 0,
            "negative_count": 0,
            "neutral_count": 0,
            "complaint_groups_count": 0,
            "factors": {
                "positive_feedback_pct": 0.0,
                "negative_feedback_pct": 0.0,
                "complaint_frequency_pct": 0.0,
                "complaint_severity_pct": 0.0,
            },
            "weighted_breakdown": {
                "positive_component": 0.0,
                "negative_health_component": 0.0,
                "frequency_health_component": 0.0,
                "severity_health_component": 0.0,
            },
        }

    positive_count = 0
    negative_count = 0
    neutral_count = 0
    negative_polarities = []

    for row in rows:
        item = dict(row)
        sentiment = str(item.get("sentiment", "")).strip().lower()
        polarity = float(item.get("polarity", 0.0))

        if sentiment == "positive":
            positive_count += 1
        elif sentiment == "negative":
            negative_count += 1
            negative_polarities.append(polarity)
        else:
            neutral_count += 1

    complaint_summary = group_negative_complaints(records=rows)
    complaint_groups_count = int(complaint_summary.get("group_count", 0))

    positive_ratio = positive_count / total_reviews
    negative_ratio = negative_count / total_reviews

    if negative_count == 0:
        complaint_frequency = 0.0
        complaint_severity = 0.0
        avg_negative_polarity = 0.0
    else:
        topic_spread = min(complaint_groups_count / MAX_EXPECTED_COMPLAINT_TOPICS, 1.0)
        complaint_frequency = (0.5 * negative_ratio) + (0.5 * topic_spread)
        avg_negative_polarity = sum(negative_polarities) / negative_count
        complaint_severity = min(max(abs(avg_negative_polarity), 0.0), 1.0)

    positive_component = WEIGHT_POSITIVE * positive_ratio
    negative_health_component = WEIGHT_NEGATIVE * (1.0 - negative_ratio)
    frequency_health_component = WEIGHT_FREQUENCY * (1.0 - complaint_frequency)
    severity_health_component = WEIGHT_SEVERITY * (1.0 - complaint_severity)

    raw_score = (
        positive_component
        + negative_health_component
        + frequency_health_component
        + severity_health_component
    )
    final_score = int(max(0, min(100, round(raw_score))))
    label = get_health_label(final_score)

    positive_pct = round(positive_ratio * 100.0, 1)
    negative_pct = round(negative_ratio * 100.0, 1)
    frequency_pct = round(complaint_frequency * 100.0, 1)
    severity_pct = round(complaint_severity * 100.0, 1)

    if negative_count == 0:
        explanation = (
            f"Based on {total_reviews} review(s): {positive_pct}% positive with 0% negative feedback "
            "and no active complaint groups."
        )
    else:
        top_topic = (
            complaint_summary["groups"][0]["topic"]
            if complaint_summary.get("groups")
            else "general complaints"
        )
        explanation = (
            f"Based on {total_reviews} review(s): {positive_pct}% positive vs. {negative_pct}% negative, "
            f"with {complaint_groups_count} complaint group(s) (top issue: {top_topic}, "
            f"avg negative polarity {avg_negative_polarity:.2f})."
        )

    return {
        "status": "ok",
        "score": final_score,
        "label": label,
        "message": f"Product Health Score is {final_score}/100 ({label}).",
        "explanation": explanation,
        "total_reviews": total_reviews,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "neutral_count": neutral_count,
        "complaint_groups_count": complaint_groups_count,
        "factors": {
            "positive_feedback_pct": positive_pct,
            "negative_feedback_pct": negative_pct,
            "complaint_frequency_pct": frequency_pct,
            "complaint_severity_pct": severity_pct,
        },
        "weighted_breakdown": {
            "positive_component": round(positive_component, 2),
            "negative_health_component": round(negative_health_component, 2),
            "frequency_health_component": round(frequency_health_component, 2),
            "severity_health_component": round(severity_health_component, 2),
        },
    }
