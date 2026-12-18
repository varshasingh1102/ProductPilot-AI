from datetime import date
import os
import sys

# Ensure project root is importable whether run from backend/ or project root.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from complaint_analyzer import group_negative_complaints
from database.database import (
    count_insight_history,
    get_all_feedback,
    get_insight_history_by_id,
    query_insight_history,
    record_insight_snapshot,
)
from feature_prioritizer import prioritize_features
from health_scorer import calculate_product_health
from recommendations_engine import generate_recommendations
from roadmap_generator import generate_roadmap


INSIGHT_TYPE_LABELS = {
    "health_score": "Product Health Score",
    "sentiment_summary": "Sentiment Analysis",
    "complaint_detection": "Complaint Detection",
    "feature_prioritisation": "Feature Prioritisation",
    "ai_recommendations": "AI Recommendations",
    "product_comparison": "Product Comparison",
    "roadmap_change": "Product Roadmap",
}


def _validate_date_str(value, field_name):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError as exc:
        raise ValueError(f"Invalid {field_name} '{text}'. Expected YYYY-MM-DD.") from exc


def record_health_history_snapshot(health):
    """Record a Product Health Score snapshot if valid and changed since latest."""
    if not isinstance(health, dict) or health.get("score") is None:
        return None
    total = int(health.get("total_reviews") or 0)
    neg = int(health.get("negative_count") or 0)
    h_sig = f"score={health['score']}|label={health.get('label')}|total={total}|neg={neg}"
    return record_insight_snapshot(
        insight_type="health_score",
        product_name="All Products",
        title=f"Product Health Score: {health['score']}/100 ({health.get('label', '')})",
        summary=health.get("explanation", ""),
        details={
            "score": health.get("score"),
            "label": health.get("label"),
            "total_reviews": total,
            "factors": health.get("factors") or {},
            "weighted_breakdown": health.get("weighted_breakdown") or {},
        },
        snapshot_signature=h_sig,
    )


def record_complaint_history_snapshot(complaints, allow_empty_reviews=False):
    """Record a Complaint Detection snapshot when feedback exists and results change."""
    if not isinstance(complaints, dict):
        return None
    total_neg = int(complaints.get("total_negative") or 0)
    c_groups = complaints.get("groups") or []
    if total_neg == 0 and not allow_empty_reviews and not get_all_feedback():
        return None
    c_sig = f"neg={total_neg}|" + ",".join(
        f"{g.get('topic')}:{g.get('count')}:{g.get('avg_polarity')}" for g in c_groups
    )
    c_summary = (
        f"Detected {len(c_groups)} complaint group(s) from {total_neg} negative review(s): "
        + (", ".join(f"{g['topic']} ({g['count']})" for g in c_groups[:4]))
        if c_groups
        else "No recurring negative complaint groups detected."
    )
    return record_insight_snapshot(
        insight_type="complaint_detection",
        product_name="All Products",
        title=f"Complaint Grouping ({len(c_groups)} group(s), {total_neg} negative)",
        summary=c_summary,
        details={
            "total_negative": total_neg,
            "group_count": len(c_groups),
            "groups": [
                {
                    "topic": g.get("topic"),
                    "count": g.get("count"),
                    "avg_polarity": g.get("avg_polarity"),
                    "keywords": g.get("keywords", []),
                }
                for g in c_groups
            ],
        },
        snapshot_signature=c_sig,
    )


def record_priority_history_snapshot(priorities, allow_empty_requests=False):
    """Record a Feature Prioritisation snapshot when feedback exists and rankings change."""
    if not isinstance(priorities, dict):
        return None
    total_req = int(priorities.get("total_feature_requests") or 0)
    p_items = priorities.get("priorities") or []
    if total_req == 0 and not p_items and not allow_empty_requests and not get_all_feedback():
        return None
    p_sig = f"req={total_req}|" + ",".join(
        f"{p.get('feature')}:{p.get('priority_score')}:{p.get('supporting_count')}" for p in p_items
    )
    p_summary = (
        f"Ranked {len(p_items)} feature improvement(s): "
        + (", ".join(f"{p['feature']} ({p['priority_score']}/100 {p['priority_label']})" for p in p_items[:3]))
        if p_items
        else "No identifiable feature requests detected."
    )
    return record_insight_snapshot(
        insight_type="feature_prioritisation",
        product_name="All Products",
        title=f"Feature Prioritisation ({len(p_items)} ranked group(s))",
        summary=p_summary,
        details={
            "total_feature_requests": total_req,
            "priorities": [
                {
                    "feature": p.get("feature"),
                    "priority_score": p.get("priority_score"),
                    "priority_label": p.get("priority_label"),
                    "supporting_count": p.get("supporting_count"),
                    "factors": p.get("factors", {}),
                }
                for p in p_items
            ],
        },
        snapshot_signature=p_sig,
    )


def record_recommendations_history_snapshot(recs, allow_empty=False):
    """Record an Explainable AI Recommendations snapshot when feedback exists and output changes."""
    if not isinstance(recs, dict):
        return None
    r_items = recs.get("recommendations") or []
    if not r_items and recs.get("status") == "empty" and not allow_empty and not get_all_feedback():
        return None
    r_sig = f"status={recs.get('status')}|" + ",".join(
        f"{r.get('title')}:{r.get('priority')}:{len(r.get('evidence') or [])}" for r in r_items
    )
    r_summary = (
        f"Generated {len(r_items)} recommendation(s): "
        + (", ".join(f"{r['title']} [{r['priority']}]" for r in r_items[:3]))
        if r_items
        else recs.get("message", "No recommendations generated yet.")
    )
    return record_insight_snapshot(
        insight_type="ai_recommendations",
        product_name="All Products",
        title=f"AI Recommendations ({len(r_items)} active)",
        summary=r_summary,
        details={
            "status": recs.get("status"),
            "recommendation_count": len(r_items),
            "recommendations": [
                {
                    "title": r.get("title"),
                    "priority": r.get("priority"),
                    "related_item": r.get("related_item"),
                    "action_description": r.get("action_description"),
                    "reason": r.get("reason"),
                }
                for r in r_items
            ],
        },
        snapshot_signature=r_sig,
    )


def capture_analytics_history(records=None, include_roadmap=True):
    """
    Evaluate current SQLite analytics and save historical snapshots for any
    insight category whose values changed since the last saved snapshot.
    Never generates fake records on an empty database or duplicates unchanged refreshes.
    """
    rows = get_all_feedback() if records is None else records
    total = len(rows)
    if total == 0:
        return []

    saved = []

    # 1. Sentiment summary snapshot
    pos = sum(1 for r in rows if str(r.get("sentiment", "")).strip().lower() == "positive")
    neg = sum(1 for r in rows if str(r.get("sentiment", "")).strip().lower() == "negative")
    neu = total - pos - neg
    avg_pol = round(sum(float(r.get("polarity") or 0.0) for r in rows) / total, 2)
    pos_pct = round((pos / total) * 100.0, 1)
    sent_sig = f"t={total}|p={pos}|n={neg}|u={neu}|pol={avg_pol:.2f}"
    sent_rec = record_insight_snapshot(
        insight_type="sentiment_summary",
        product_name="All Products",
        title=f"Sentiment Snapshot ({pos_pct}% Positive across {total} reviews)",
        summary=f"Total: {total} | Positive: {pos} ({pos_pct}%) | Neutral: {neu} | Negative: {neg} | Avg Polarity: {avg_pol:.2f}",
        details={
            "total_reviews": total,
            "positive": pos,
            "neutral": neu,
            "negative": neg,
            "positive_pct": pos_pct,
            "avg_polarity": avg_pol,
        },
        snapshot_signature=sent_sig,
    )
    if sent_rec:
        saved.append(sent_rec)

    # 2. Product Health Score snapshot
    health = calculate_product_health(records=rows)
    h_rec = record_health_history_snapshot(health)
    if h_rec:
        saved.append(h_rec)

    # 3. Complaint detection snapshot
    complaints = group_negative_complaints(records=rows)
    c_rec = record_complaint_history_snapshot(complaints, allow_empty_reviews=True)
    if c_rec:
        saved.append(c_rec)

    # 4. Feature prioritisation snapshot
    priorities = prioritize_features(records=rows)
    p_rec = record_priority_history_snapshot(priorities, allow_empty_requests=True)
    if p_rec:
        saved.append(p_rec)

    # 5. Explainable AI recommendations snapshot
    recs = generate_recommendations(records=rows)
    r_rec = record_recommendations_history_snapshot(recs, allow_empty=True)
    if r_rec:
        saved.append(r_rec)

    # 6. Product roadmap snapshot
    if include_roadmap:
        roadmap = generate_roadmap(records=rows, persist=True)
        saved.extend(record_roadmap_history_snapshot(roadmap))

    return saved


def record_comparison_history_snapshot(comparison_payload):
    """Record a Product Comparison snapshot whenever compared metrics change."""
    if not isinstance(comparison_payload, dict):
        return None
    products = comparison_payload.get("products") or []
    if len(products) < 2:
        return None

    names = " vs ".join(str(p.get("product_name", "")) for p in products)
    sig = f"status={comparison_payload.get('status')}|" + ",".join(
        f"{p.get('product_id')}:{p.get('total_feedback')}:{p.get('health_score')}:{p.get('positive_pct')}"
        for p in products
    )
    return record_insight_snapshot(
        insight_type="product_comparison",
        product_name=names,
        title=f"Product Comparison: {names}",
        summary=comparison_payload.get("summary", ""),
        details={
            "status": comparison_payload.get("status"),
            "leaders": comparison_payload.get("leaders") or {},
            "products": [
                {
                    "product_name": p.get("product_name"),
                    "total_feedback": p.get("total_feedback"),
                    "positive_count": p.get("positive_count"),
                    "neutral_count": p.get("neutral_count"),
                    "negative_count": p.get("negative_count"),
                    "positive_pct": p.get("positive_pct"),
                    "health_score": p.get("health_score"),
                    "health_label": p.get("health_label"),
                    "recurring_complaints": p.get("recurring_complaints", []),
                }
                for p in products
            ],
        },
        snapshot_signature=sig,
    )


def record_roadmap_history_snapshot(roadmap_payload, action_note=""):
    """Record a Product Roadmap snapshot when phases, items, or manual overrides change."""
    if not isinstance(roadmap_payload, dict):
        return []
    items = roadmap_payload.get("items") or []
    if not items:
        return []

    sig = "|".join(
        f"{it.get('item_key')}:{it.get('current_phase')}:{int(bool(it.get('is_manual_phase')))}:{it.get('priority_score')}"
        for it in items
    )
    counts = roadmap_payload.get("counts") or {}
    summary = (
        f"{action_note} " if action_note else ""
    ) + f"Now ({counts.get('Now', 0)}), Next ({counts.get('Next', 0)}), Later ({counts.get('Later', 0)})."

    rec = record_insight_snapshot(
        insight_type="roadmap_change",
        product_name="All Products",
        title=f"Product Roadmap ({len(items)} item(s))",
        summary=summary.strip(),
        details={
            "counts": counts,
            "manual_override_count": roadmap_payload.get("manual_override_count", 0),
            "items": [
                {
                    "title": it.get("title"),
                    "current_phase": it.get("current_phase"),
                    "suggested_phase": it.get("suggested_phase"),
                    "is_manual_phase": bool(it.get("is_manual_phase")),
                    "priority_score": it.get("priority_score"),
                    "priority_label": it.get("priority_label"),
                    "supporting_count": it.get("supporting_count"),
                }
                for it in items
            ],
        },
        snapshot_signature=sig,
    )
    return [rec] if rec else []


def get_insight_history_list(
    insight_type=None,
    product=None,
    search=None,
    start_date=None,
    end_date=None,
    limit=100,
):
    """Sync analytics history safely (deduped) and return filtered history records."""
    parsed_start = _validate_date_str(start_date, "start_date")
    parsed_end = _validate_date_str(end_date, "end_date")
    if parsed_start and parsed_end and parsed_start > parsed_end:
        raise ValueError("start_date cannot be after end_date.")

    if insight_type and insight_type.strip().lower() != "all" and insight_type.strip() not in INSIGHT_TYPE_LABELS:
        raise ValueError(f"Unsupported insight_type '{insight_type}'.")

    # Capture current snapshot only if changed (0 duplicates on refreshes).
    capture_analytics_history()

    matching_types = []
    if isinstance(search, str) and search.strip():
        needle = search.strip().lower()
        matching_types = [
            key
            for key, label in INSIGHT_TYPE_LABELS.items()
            if needle in label.lower()
        ]

    items = query_insight_history(
        insight_type=insight_type,
        product=product,
        search=search,
        start_date=parsed_start,
        end_date=parsed_end,
        limit=limit,
        matching_types=matching_types,
    )
    for item in items:
        item["insight_label"] = INSIGHT_TYPE_LABELS.get(item["insight_type"], item["insight_type"])

    return {
        "total": len(items),
        "total_unfiltered": count_insight_history(),
        "insight_types": [
            {"value": k, "label": v} for k, v in INSIGHT_TYPE_LABELS.items()
        ],
        "items": items,
    }


def get_insight_history_detail(history_id):
    """Fetch one full historical insight snapshot including its structured details."""
    item = get_insight_history_by_id(history_id)
    if item is None:
        return None
    item["insight_label"] = INSIGHT_TYPE_LABELS.get(item["insight_type"], item["insight_type"])
    return item
