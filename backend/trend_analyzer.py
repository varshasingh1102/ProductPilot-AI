from datetime import date, datetime, timedelta
import os
import sys

# Ensure project root is importable when running from backend/ or project root.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from database.database import get_all_feedback


STABILITY_THRESHOLD_PP = 2.0

METHODOLOGY_DESCRIPTION = (
    "Reviews are grouped chronologically using each SQLite record's created_at timestamp "
    "by calendar date (Daily) or ISO week Monday-Sunday (Weekly). For each period, "
    "Positive % = (Positive Reviews / Total Reviews) * 100. Trend direction compares the two "
    "most recent periods with feedback: +2.0 percentage points or higher is Improving, "
    "-2.0 percentage points or lower is Declining, and changes within +-2.0 percentage points "
    "are Stable. Empty dates without feedback are never fabricated."
)


def parse_created_at(value):
    """Parse a SQLite timestamp string into a datetime object, or return None."""
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        return None

    text = value.strip()
    if not text:
        return None

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text[:19] if "T" in text or " " in text else text, fmt)
        except ValueError:
            continue

    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _parse_filter_date(value, param_name):
    """Validate an optional YYYY-MM-DD date string."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"Invalid {param_name} '{text}'. Expected YYYY-MM-DD format.") from exc


def _classify_change(delta_pp):
    """Classify percentage-point change between consecutive periods."""
    if delta_pp >= STABILITY_THRESHOLD_PP:
        return "Improving"
    if delta_pp <= -STABILITY_THRESHOLD_PP:
        return "Declining"
    return "Stable"


def analyze_satisfaction_trends(granularity="daily", start_date=None, end_date=None, records=None):
    """
    Aggregate SQLite feedback by day or ISO week using created_at timestamps,
    compute sentiment counts, volume, and positive percentage per period,
    and determine satisfaction trend direction across consecutive periods.
    """
    mode = str(granularity or "daily").strip().lower()
    if mode not in ("daily", "weekly"):
        raise ValueError("Invalid granularity. Choose 'daily' or 'weekly'.")

    parsed_start = _parse_filter_date(start_date, "start_date")
    parsed_end = _parse_filter_date(end_date, "end_date")
    if parsed_start and parsed_end and parsed_start > parsed_end:
        raise ValueError("start_date cannot be after end_date.")

    rows = get_all_feedback() if records is None else records
    total_database_reviews = len(rows)

    if total_database_reviews == 0:
        return {
            "status": "empty",
            "granularity": mode,
            "start_date": parsed_start.isoformat() if parsed_start else None,
            "end_date": parsed_end.isoformat() if parsed_end else None,
            "available_date_range": {"min_date": None, "max_date": None},
            "total_reviews": 0,
            "filtered_reviews": 0,
            "period_count": 0,
            "trend_direction": "No Data",
            "delta_positive_pct": None,
            "latest_positive_pct": None,
            "previous_positive_pct": None,
            "explanation": "No customer feedback records exist in the database yet.",
            "methodology": METHODOLOGY_DESCRIPTION,
            "periods": [],
        }

    parsed_items = []
    all_dates = []

    for row in rows:
        dt = parse_created_at(row.get("created_at"))
        if dt is None:
            continue
        row_date = dt.date()
        all_dates.append(row_date)

        if parsed_start and row_date < parsed_start:
            continue
        if parsed_end and row_date > parsed_end:
            continue

        parsed_items.append(
            {
                "dt": dt,
                "date": row_date,
                "sentiment": str(row.get("sentiment", "Neutral")).strip().capitalize(),
            }
        )

    available_min = min(all_dates).isoformat() if all_dates else None
    available_max = max(all_dates).isoformat() if all_dates else None

    if not parsed_items:
        return {
            "status": "empty_filtered",
            "granularity": mode,
            "start_date": parsed_start.isoformat() if parsed_start else None,
            "end_date": parsed_end.isoformat() if parsed_end else None,
            "available_date_range": {"min_date": available_min, "max_date": available_max},
            "total_reviews": total_database_reviews,
            "filtered_reviews": 0,
            "period_count": 0,
            "trend_direction": "No Data",
            "delta_positive_pct": None,
            "latest_positive_pct": None,
            "previous_positive_pct": None,
            "explanation": "No customer reviews fall within the selected date range.",
            "methodology": METHODOLOGY_DESCRIPTION,
            "periods": [],
        }

    buckets = {}
    for item in parsed_items:
        row_date = item["date"]
        if mode == "weekly":
            iso_year, iso_week, _ = row_date.isocalendar()
            week_start = row_date - timedelta(days=row_date.weekday())
            week_end = week_start + timedelta(days=6)
            period_key = f"{iso_year}-W{iso_week:02d}"
            label = f"{period_key} ({week_start.strftime('%b %d')} - {week_end.strftime('%b %d')})"
        else:
            period_key = row_date.isoformat()
            label = row_date.strftime("%b %d, %Y")

        if period_key not in buckets:
            buckets[period_key] = {
                "period": period_key,
                "label": label,
                "positive": 0,
                "neutral": 0,
                "negative": 0,
                "total": 0,
            }

        bucket = buckets[period_key]
        bucket["total"] += 1
        if item["sentiment"] == "Positive":
            bucket["positive"] += 1
        elif item["sentiment"] == "Negative":
            bucket["negative"] += 1
        else:
            bucket["neutral"] += 1

    periods = [buckets[key] for key in sorted(buckets.keys())]

    for idx, period in enumerate(periods):
        total = period["total"]
        pos_pct = round((period["positive"] / total) * 100.0, 1) if total > 0 else 0.0
        period["positive_pct"] = pos_pct
        if idx == 0:
            period["delta_positive_pct"] = None
            period["change_label"] = "Baseline"
        else:
            prev_pct = periods[idx - 1]["positive_pct"]
            delta = round(pos_pct - prev_pct, 1)
            period["delta_positive_pct"] = delta
            period["change_label"] = _classify_change(delta)

    filtered_reviews = len(parsed_items)

    if len(periods) < 2:
        only_period = periods[0]
        return {
            "status": "insufficient_history",
            "granularity": mode,
            "start_date": parsed_start.isoformat() if parsed_start else None,
            "end_date": parsed_end.isoformat() if parsed_end else None,
            "available_date_range": {"min_date": available_min, "max_date": available_max},
            "total_reviews": total_database_reviews,
            "filtered_reviews": filtered_reviews,
            "period_count": len(periods),
            "trend_direction": "Insufficient History",
            "delta_positive_pct": None,
            "latest_positive_pct": only_period["positive_pct"],
            "previous_positive_pct": None,
            "explanation": (
                f"Only 1 { 'day' if mode == 'daily' else 'week' } ({only_period['label']}) has recorded "
                f"feedback ({only_period['total']} review(s), {only_period['positive_pct']}% positive). "
                "At least 2 distinct time periods with feedback are needed to measure trend direction."
            ),
            "methodology": METHODOLOGY_DESCRIPTION,
            "periods": periods,
        }

    previous_period = periods[-2]
    latest_period = periods[-1]
    overall_delta = round(latest_period["positive_pct"] - previous_period["positive_pct"], 1)
    direction = _classify_change(overall_delta)
    sign_prefix = "+" if overall_delta > 0 else ""

    explanation = (
        f"Satisfaction is {direction.lower()}: Positive sentiment moved from "
        f"{previous_period['positive_pct']}% in {previous_period['label']} "
        f"({previous_period['positive']}/{previous_period['total']} positive) to "
        f"{latest_period['positive_pct']}% in {latest_period['label']} "
        f"({latest_period['positive']}/{latest_period['total']} positive), a change of "
        f"{sign_prefix}{overall_delta} percentage points."
    )

    return {
        "status": "ok",
        "granularity": mode,
        "start_date": parsed_start.isoformat() if parsed_start else None,
        "end_date": parsed_end.isoformat() if parsed_end else None,
        "available_date_range": {"min_date": available_min, "max_date": available_max},
        "total_reviews": total_database_reviews,
        "filtered_reviews": filtered_reviews,
        "period_count": len(periods),
        "trend_direction": direction,
        "delta_positive_pct": overall_delta,
        "latest_positive_pct": latest_period["positive_pct"],
        "previous_positive_pct": previous_period["positive_pct"],
        "explanation": explanation,
        "methodology": METHODOLOGY_DESCRIPTION,
        "periods": periods,
    }
