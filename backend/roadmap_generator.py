import os
import re
import sys

# Ensure project root is importable whether run from backend/ or project root.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from complaint_analyzer import group_negative_complaints
from database.database import get_all_feedback, sync_roadmap_items, update_roadmap_phase
from feature_prioritizer import prioritize_features
from recommendations_engine import _build_complaint_action, _build_feature_action


PHASE_BY_PRIORITY = {
    "High": "Now",
    "Medium": "Next",
    "Low": "Later",
}


def _slugify(prefix, text):
    """Create a deterministic item_key so manual phase overrides survive refreshes."""
    normalized = re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower()).strip("_")
    return f"{prefix}::{normalized or 'item'}"


def _build_roadmap_candidates(rows):
    """Build candidate roadmap items strictly from real SQLite feature requests and complaints."""
    priorities_summary = prioritize_features(records=rows)
    complaints_summary = group_negative_complaints(records=rows)

    candidates = []
    covered_review_ids = set()

    # 1. Include all ranked feature requests / improvement groups from Feature Prioritisation Engine
    for feat in priorities_summary.get("priorities") or []:
        title = str(feat.get("feature", "Feature Improvement"))
        score = float(feat.get("priority_score", 0.0))
        label = str(feat.get("priority_label", "Medium"))
        suggested_phase = PHASE_BY_PRIORITY.get(label, "Next")
        factors = feat.get("factors") or {}
        keywords = list(feat.get("keywords") or [])
        evidence = list(feat.get("evidence") or [])
        count = int(feat.get("supporting_count", len(evidence)))

        if not evidence:
            continue

        for ev in evidence:
            if ev.get("id") is not None:
                covered_review_ids.add(ev["id"])

        description = _build_feature_action(title, keywords)
        reason = (
            f"Placed in '{suggested_phase}' because '{title}' scored {score:.1f}/100 ({label} priority) "
            f"across {count} customer review(s) — Impact {factors.get('impact', 0):.1f}, "
            f"Urgency {factors.get('urgency', 0):.1f}, Frequency {factors.get('frequency', 0):.1f}, "
            f"Effort {factors.get('effort', 0):.1f}."
        )

        candidates.append(
            {
                "item_key": _slugify("feature", title),
                "title": title,
                "description": description,
                "priority_score": round(score, 1),
                "priority_label": label,
                "suggested_phase": suggested_phase,
                "reason": reason,
                "evidence": evidence,
                "supporting_count": count,
            }
        )

    # 2. Include distinct recurring complaint groups whose reviews aren't already covered
    for group in complaints_summary.get("groups") or []:
        evidence = list(group.get("reviews") or [])
        if not evidence:
            continue
        group_ids = {ev.get("id") for ev in evidence if ev.get("id") is not None}
        if group_ids and group_ids.issubset(covered_review_ids):
            continue

        topic = str(group.get("topic", "General Complaints"))
        count = int(group.get("count", len(evidence)))
        avg_polarity = float(group.get("avg_polarity", 0.0))
        keywords = list(group.get("keywords") or [])

        # Transparent urgency/severity scoring for non-feature complaint fixes
        score = round(
            min(100.0, 45.0 + min(30.0, count * 12.0) + min(25.0, abs(avg_polarity) * 30.0)),
            1,
        )
        if score >= 70.0:
            label = "High"
        elif score >= 45.0:
            label = "Medium"
        else:
            label = "Low"
        suggested_phase = PHASE_BY_PRIORITY[label]

        title = f"Fix {topic} Issues"
        description = _build_complaint_action(topic, keywords)
        reason = (
            f"Placed in '{suggested_phase}' with complaint priority {score:.1f}/100 ({label}) due to "
            f"{count} recurring negative review(s) averaging {avg_polarity:.2f} polarity."
        )

        candidates.append(
            {
                "item_key": _slugify("complaint", topic),
                "title": title,
                "description": description,
                "priority_score": score,
                "priority_label": label,
                "suggested_phase": suggested_phase,
                "reason": reason,
                "evidence": evidence,
                "supporting_count": count,
            }
        )

    candidates.sort(key=lambda item: (item["priority_score"], item["supporting_count"]), reverse=True)
    return candidates


def _group_by_phase(items):
    """Organize flat roadmap items into Now, Next, Later phase lists."""
    phases = {"Now": [], "Next": [], "Later": []}
    for item in items:
        phase = item.get("current_phase") or item.get("suggested_phase") or "Next"
        if phase not in phases:
            phase = "Next"
        phases[phase].append(item)
    return phases


def generate_roadmap(records=None, persist=True):
    """
    Generate the Intelligent Product Roadmap from real SQLite feedback and
    existing analytics, syncing with SQLite so manual phase adjustments persist
    across refreshes.
    """
    rows = get_all_feedback() if records is None else records
    total_reviews = len(rows)

    if total_reviews == 0:
        if persist:
            sync_roadmap_items([])
        return {
            "status": "empty",
            "total_reviews": 0,
            "total_items": 0,
            "manual_override_count": 0,
            "phases": {"Now": [], "Next": [], "Later": []},
            "counts": {"Now": 0, "Next": 0, "Later": 0},
            "items": [],
            "message": (
                "No customer feedback records exist in SQLite yet. Submit customer reviews or upload a CSV file "
                "to generate a data-backed product roadmap."
            ),
        }

    candidates = _build_roadmap_candidates(rows)
    if not candidates:
        if persist:
            sync_roadmap_items([])
        return {
            "status": "insufficient",
            "total_reviews": total_reviews,
            "total_items": 0,
            "manual_override_count": 0,
            "phases": {"Now": [], "Next": [], "Later": []},
            "counts": {"Now": 0, "Next": 0, "Later": 0},
            "items": [],
            "message": (
                f"Analyzed {total_reviews} stored review(s), but found 0 identifiable feature requests or "
                "recurring complaint themes to place on the roadmap yet."
            ),
        }

    if persist:
        hydrated_items = sync_roadmap_items(candidates)
    else:
        hydrated_items = [
            {
                **c,
                "id": idx + 1,
                "current_phase": c["suggested_phase"],
                "is_manual_phase": False,
            }
            for idx, c in enumerate(candidates)
        ]

    phases = _group_by_phase(hydrated_items)
    manual_count = sum(1 for item in hydrated_items if item.get("is_manual_phase"))

    return {
        "status": "ok",
        "total_reviews": total_reviews,
        "total_items": len(hydrated_items),
        "manual_override_count": manual_count,
        "phases": phases,
        "counts": {
            "Now": len(phases["Now"]),
            "Next": len(phases["Next"]),
            "Later": len(phases["Later"]),
        },
        "items": hydrated_items,
        "message": (
            f"Generated {len(hydrated_items)} roadmap item(s) across Now ({len(phases['Now'])}), "
            f"Next ({len(phases['Next'])}), and Later ({len(phases['Later'])}) from {total_reviews} review(s)."
        ),
    }


def update_roadmap_item(item_id, phase=None, reset_to_suggested=False):
    """Persist a manual phase adjustment in SQLite and return updated item + roadmap."""
    updated = update_roadmap_phase(item_id, phase=phase, reset_to_suggested=reset_to_suggested)
    if updated is None:
        return None, None
    roadmap = generate_roadmap(persist=True)
    return updated, roadmap
