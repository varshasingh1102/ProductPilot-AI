import os
import sys

# Ensure project root is importable when run from backend/ or project root.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from complaint_analyzer import group_negative_complaints
from database.database import get_all_feedback, get_all_products
from health_scorer import calculate_product_health


MIN_RELIABLE_REVIEWS = 3


def parse_product_id_list(raw_values):
    """Parse and deduplicate requested product IDs from query args."""
    tokens = []
    for raw in raw_values:
        if raw is None:
            continue
        for part in str(raw).split(","):
            stripped = part.strip()
            if stripped:
                tokens.append(stripped)

    parsed_ids = []
    seen = set()
    for token in tokens:
        try:
            pid = int(token)
        except ValueError as exc:
            raise ValueError(f"Invalid product ID '{token}'.") from exc
        if pid <= 0:
            raise ValueError(f"Invalid product ID '{token}'.")
        if pid not in seen:
            seen.add(pid)
            parsed_ids.append(pid)

    if len(parsed_ids) < 2:
        raise ValueError("Select at least two products to compare.")

    return parsed_ids


def compare_products(product_ids, records=None, products=None):
    """
    Compare two or more products strictly using actual SQLite feedback rows
    associated with each product_id. Never invents data or assigns historical
    unassigned records.
    """
    if not isinstance(product_ids, (list, tuple)) or len(product_ids) < 2:
        raise ValueError("Select at least two products to compare.")

    all_products = get_all_products() if products is None else products
    product_map = {int(p["id"]): dict(p) for p in all_products}

    selected_products = []
    for pid in product_ids:
        numeric_id = int(pid)
        if numeric_id not in product_map:
            raise ValueError(f"Product ID {numeric_id} was not found.")
        selected_products.append(product_map[numeric_id])

    all_rows = get_all_feedback() if records is None else records

    comparisons = []
    for prod in selected_products:
        pid = int(prod["id"])
        prod_rows = [row for row in all_rows if row.get("product_id") == pid]
        total_feedback = len(prod_rows)

        positive_count = 0
        negative_count = 0
        neutral_count = 0
        for row in prod_rows:
            sentiment = str(row.get("sentiment", "")).strip().lower()
            if sentiment == "positive":
                positive_count += 1
            elif sentiment == "negative":
                negative_count += 1
            else:
                neutral_count += 1

        if total_feedback == 0:
            comparisons.append(
                {
                    "product_id": pid,
                    "product_name": prod["name"],
                    "is_default": bool(prod.get("is_default")),
                    "total_feedback": 0,
                    "positive_count": 0,
                    "negative_count": 0,
                    "neutral_count": 0,
                    "positive_pct": None,
                    "health_score": None,
                    "health_label": "No Data",
                    "recurring_complaints": [],
                    "insufficient_feedback": True,
                    "status_note": "No customer feedback is associated with this product yet.",
                }
            )
            continue

        positive_pct = round((positive_count / total_feedback) * 100.0, 1)
        health = calculate_product_health(records=prod_rows)
        complaints = group_negative_complaints(records=prod_rows)

        recurring = [
            {
                "topic": grp.get("topic", "General Complaints"),
                "count": int(grp.get("count", 0)),
                "avg_polarity": float(grp.get("avg_polarity", 0.0)),
                "keywords": list(grp.get("keywords") or []),
            }
            for grp in (complaints.get("groups") or [])
        ]

        insufficient = total_feedback < MIN_RELIABLE_REVIEWS
        status_note = (
            f"Only {total_feedback} review(s) recorded — add at least {MIN_RELIABLE_REVIEWS} reviews for reliable comparison."
            if insufficient
            else f"Based on {total_feedback} stored review(s)."
        )

        comparisons.append(
            {
                "product_id": pid,
                "product_name": prod["name"],
                "is_default": bool(prod.get("is_default")),
                "total_feedback": total_feedback,
                "positive_count": positive_count,
                "negative_count": negative_count,
                "neutral_count": neutral_count,
                "positive_pct": positive_pct,
                "health_score": health.get("score"),
                "health_label": health.get("label", "No Data"),
                "recurring_complaints": recurring,
                "insufficient_feedback": insufficient,
                "status_note": status_note,
            }
        )

    populated = [c for c in comparisons if c["total_feedback"] > 0]
    insufficient_names = [c["product_name"] for c in comparisons if c["insufficient_feedback"]]
    reliable = [c for c in comparisons if not c["insufficient_feedback"]]

    if len(populated) < 2:
        status = "insufficient_data"
        summary_text = (
            "At least two selected products need stored customer feedback before meaningful metrics can be compared. "
            f"Products needing more data: {', '.join(insufficient_names)}."
        )
        leaders = {}
    else:
        status = "partial_data" if insufficient_names else "ok"
        candidates = reliable if len(reliable) >= 2 else populated
        best_health = max(candidates, key=lambda c: (c["health_score"] if c["health_score"] is not None else -1, c["total_feedback"]))
        best_pos = max(candidates, key=lambda c: (c["positive_pct"] if c["positive_pct"] is not None else -1, c["total_feedback"]))
        highest_vol = max(populated, key=lambda c: c["total_feedback"])

        leaders = {
            "highest_health": {"product_name": best_health["product_name"], "health_score": best_health["health_score"]},
            "highest_positive_pct": {"product_name": best_pos["product_name"], "positive_pct": best_pos["positive_pct"]},
            "highest_volume": {"product_name": highest_vol["product_name"], "total_feedback": highest_vol["total_feedback"]},
        }

        summary_parts = [
            f"Compared {len(comparisons)} products using real SQLite feedback.",
            f"Highest Product Health Score: {best_health['product_name']} ({best_health['health_score']}/100 - {best_health['health_label']}).",
            f"Highest Positive Sentiment: {best_pos['product_name']} ({best_pos['positive_pct']}%).",
            f"Highest Feedback Volume: {highest_vol['product_name']} ({highest_vol['total_feedback']} review(s)).",
        ]
        if insufficient_names:
            summary_parts.append(
                f"Note: {', '.join(insufficient_names)} currently have fewer than {MIN_RELIABLE_REVIEWS} reviews (flagged as limited data)."
            )
        summary_text = " ".join(summary_parts)

    return {
        "status": status,
        "compared_count": len(comparisons),
        "products": comparisons,
        "leaders": leaders,
        "summary": summary_text,
        "insufficient_products": insufficient_names,
        "unassigned_note": (
            "Historical feedback recorded before product tracking keeps product_id = NULL and is excluded from per-product comparisons so old reviews are never misattributed."
        ),
    }
