import csv
from datetime import datetime
import importlib.util
import io
import os
import sys
import tempfile
import textwrap

# Ensure matplotlib uses a writable temp cache directory before importing it.
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "productpilot_mpl"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

# Ensure project root is importable whether run from backend/ or project root.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from complaint_analyzer import group_negative_complaints
from database.database import get_all_feedback, get_all_products
from feature_prioritizer import prioritize_features
from health_scorer import calculate_product_health
from product_comparator import compare_products
from recommendations_engine import generate_recommendations
from trend_analyzer import analyze_satisfaction_trends


REPORTLAB_AVAILABLE = importlib.util.find_spec("reportlab") is not None
VALID_CSV_TYPES = ("feedback", "sentiment", "complaints", "priorities")


class EmptyReportDataError(ValueError):
    """Raised when no real database rows exist for the requested export."""


def _collect_analytics_snapshot(records=None, products=None):
    """Collect a consistent, live SQLite snapshot across all existing analyzers."""
    rows = get_all_feedback() if records is None else records
    all_products = get_all_products() if products is None else products
    total_reviews = len(rows)

    if total_reviews == 0:
        raise EmptyReportDataError(
            "No customer feedback exists in SQLite yet. Submit reviews or upload a CSV file before exporting a report."
        )

    positive = 0
    negative = 0
    neutral = 0
    polarity_sum = 0.0
    for row in rows:
        sent = str(row.get("sentiment", "")).strip().lower()
        polarity_sum += float(row.get("polarity") or 0.0)
        if sent == "positive":
            positive += 1
        elif sent == "negative":
            negative += 1
        else:
            neutral += 1

    sentiment_summary = {
        "total": total_reviews,
        "positive": positive,
        "neutral": neutral,
        "negative": negative,
        "positive_pct": round((positive / total_reviews) * 100.0, 1),
        "neutral_pct": round((neutral / total_reviews) * 100.0, 1),
        "negative_pct": round((negative / total_reviews) * 100.0, 1),
        "avg_polarity": round(polarity_sum / total_reviews, 2),
    }

    health = calculate_product_health(records=rows)
    complaints = group_negative_complaints(records=rows)
    priorities = prioritize_features(records=rows)
    recommendations = generate_recommendations(records=rows)
    trends = analyze_satisfaction_trends(granularity="daily", records=rows)

    comparison = None
    if len(all_products) >= 2:
        comparison = compare_products(
            [int(p["id"]) for p in all_products],
            records=rows,
            products=all_products,
        )

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "rows": rows,
        "products": all_products,
        "sentiment": sentiment_summary,
        "health": health,
        "complaints": complaints,
        "priorities": priorities,
        "recommendations": recommendations,
        "trends": trends,
        "comparison": comparison,
    }


class _PdfReportBuilder:
    """Lightweight A4 paginated PDF builder using matplotlib PdfPages."""

    def __init__(self, generated_at, total_reviews):
        self.generated_at = generated_at
        self.total_reviews = total_reviews
        self.pages = []
        self.fig = None
        self.ax = None
        self.y = 0.94
        self.margin_l = 0.06
        self.margin_r = 0.94
        self.content_w = self.margin_r - self.margin_l
        self._new_page(is_first=True)

    def _new_page(self, is_first=False):
        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        self.fig = fig
        self.ax = ax
        self.pages.append((fig, ax))

        if is_first:
            ax.add_patch(Rectangle((0, 0.905), 1.0, 0.095, facecolor="#0b1437", edgecolor="none"))
            ax.text(
                self.margin_l,
                0.962,
                "ProductPilot AI — Executive Analytics Report",
                fontsize=15.5,
                fontweight="bold",
                color="#ffffff",
                va="center",
            )
            ax.text(
                self.margin_l,
                0.928,
                f"Report Generated: {self.generated_at}   |   Source: Live SQLite Database ({self.total_reviews} Reviews)",
                fontsize=8.8,
                color="#cbd5e1",
                va="center",
            )
            self.y = 0.878
        else:
            ax.add_patch(Rectangle((0, 0.952), 1.0, 0.048, facecolor="#0b1437", edgecolor="none"))
            ax.text(
                self.margin_l,
                0.974,
                "ProductPilot AI — Analytics Report (Continued)",
                fontsize=10.5,
                fontweight="bold",
                color="#ffffff",
                va="center",
            )
            ax.text(
                self.margin_r,
                0.974,
                self.generated_at,
                fontsize=8.5,
                color="#cbd5e1",
                va="center",
                ha="right",
            )
            self.y = 0.928

    def _ensure_space(self, needed_height):
        if self.y - needed_height < 0.065:
            self._new_page(is_first=False)

    def add_section_heading(self, title):
        self._ensure_space(0.055)
        self.y -= 0.008
        self.ax.text(
            self.margin_l,
            self.y,
            title,
            fontsize=11.5,
            fontweight="bold",
            color="#0b1437",
            va="top",
        )
        self.y -= 0.022
        self.ax.plot([self.margin_l, self.margin_r], [self.y, self.y], color="#4f46e5", linewidth=1.2)
        self.y -= 0.015

    def add_paragraph(self, text, fontsize=8.8, color="#334155", bold_prefix=None, wrap_chars=96):
        full_text = f"{bold_prefix}: {text}" if bold_prefix else str(text)
        lines = []
        for raw_line in full_text.splitlines():
            wrapped = textwrap.wrap(raw_line, width=wrap_chars) or [""]
            lines.extend(wrapped)

        line_h = 0.0145 if fontsize <= 8.8 else 0.0165
        needed = len(lines) * line_h + 0.008
        self._ensure_space(needed)

        for idx, line in enumerate(lines):
            self.ax.text(
                self.margin_l,
                self.y,
                line,
                fontsize=fontsize,
                fontweight="bold" if (bold_prefix and idx == 0 and len(line) <= len(bold_prefix) + 2) else "normal",
                color=color,
                va="top",
            )
            self.y -= line_h
        self.y -= 0.006

    def add_table(self, headers, rows, col_widths, max_chars_per_col=None):
        if not rows:
            return

        if max_chars_per_col is None:
            max_chars_per_col = [max(8, int(w * 112)) for w in col_widths]

        def wrap_row(cells):
            wrapped_cells = []
            max_lines = 1
            for cell, max_c in zip(cells, max_chars_per_col):
                wrapped = textwrap.wrap(str(cell), width=max_c) or [""]
                wrapped_cells.append(wrapped)
                max_lines = max(max_lines, len(wrapped))
            return wrapped_cells, max_lines

        header_h = 0.026
        line_h = 0.0135

        def draw_header():
            self._ensure_space(header_h + 0.025)
            x = self.margin_l
            for text, w in zip(headers, col_widths):
                self.ax.add_patch(
                    Rectangle(
                        (x, self.y - header_h),
                        w,
                        header_h,
                        facecolor="#0b1437",
                        edgecolor="#cbd5e1",
                        linewidth=0.6,
                    )
                )
                self.ax.text(
                    x + 0.006,
                    self.y - header_h / 2,
                    str(text),
                    fontsize=8.0,
                    fontweight="bold",
                    color="#ffffff",
                    va="center",
                    ha="left",
                )
                x += w
            self.y -= header_h

        draw_header()

        for row_idx, row in enumerate(rows):
            wrapped_cells, max_lines = wrap_row(row)
            row_h = max(0.022, max_lines * line_h + 0.009)
            if self.y - row_h < 0.065:
                self._new_page(is_first=False)
                draw_header()

            bg_color = "#f8fafc" if row_idx % 2 == 0 else "#ffffff"
            x = self.margin_l
            for lines, w in zip(wrapped_cells, col_widths):
                self.ax.add_patch(
                    Rectangle(
                        (x, self.y - row_h),
                        w,
                        row_h,
                        facecolor=bg_color,
                        edgecolor="#e2e8f0",
                        linewidth=0.6,
                    )
                )
                cell_text = "\n".join(lines)
                self.ax.text(
                    x + 0.006,
                    self.y - 0.005,
                    cell_text,
                    fontsize=7.7,
                    color="#1e293b",
                    va="top",
                    ha="left",
                )
                x += w
            self.y -= row_h

        self.y -= 0.014

    def close(self):
        for fig, _ in self.pages:
            plt.close(fig)
        self.pages.clear()

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb):
        self.close()
        return False

    def to_bytes(self):
        total_pages = len(self.pages)
        buffer = io.BytesIO()
        try:
            with PdfPages(buffer) as pdf:
                for page_num, (fig, ax) in enumerate(self.pages, start=1):
                    ax.plot([self.margin_l, self.margin_r], [0.045, 0.045], color="#e2e8f0", linewidth=0.8)
                    ax.text(
                        self.margin_l,
                        0.028,
                        f"ProductPilot AI • Generated {self.generated_at} • Live SQLite Data",
                        fontsize=7.6,
                        color="#64748b",
                        va="center",
                    )
                    ax.text(
                        self.margin_r,
                        0.028,
                        f"Page {page_num} of {total_pages}",
                        fontsize=7.8,
                        fontweight="bold",
                        color="#475569",
                        va="center",
                        ha="right",
                    )
                    pdf.savefig(fig)
        finally:
            self.close()

        buffer.seek(0)
        return buffer.getvalue()


def generate_pdf_report(records=None, products=None):
    """Build a multi-page PDF executive report strictly from live SQLite analytics."""
    snapshot = _collect_analytics_snapshot(records=records, products=products)
    builder = _PdfReportBuilder(
        generated_at=snapshot["generated_at"],
        total_reviews=snapshot["sentiment"]["total"],
    )

    # 1. Product Health Score
    health = snapshot["health"]
    builder.add_section_heading("1. Product Health Score")
    score_display = f"{health['score']}/100" if health.get("score") is not None else "No Data"
    builder.add_paragraph(
        f"Score: {score_display} ({health.get('label', 'No Data')}) — {health.get('explanation', '')}"
    )
    factors = health.get("factors") or {}
    builder.add_table(
        headers=["Health Factor", "Weight", "Measured Value", "Impact on Health Score"],
        rows=[
            ["Positive Feedback Share", "40% (+)", f"{factors.get('positive_feedback_pct', 0.0)}%", "Higher positive share raises score"],
            ["Negative Feedback Share", "30% (-)", f"{factors.get('negative_feedback_pct', 0.0)}%", "Higher negative share lowers score"],
            ["Complaint Topic Frequency", "20% (-)", f"{factors.get('complaint_frequency_pct', 0.0)}%", "Broader complaint spread lowers score"],
            ["Complaint Polarity Severity", "10% (-)", f"{factors.get('complaint_severity_pct', 0.0)}%", "Stronger negative polarity lowers score"],
        ],
        col_widths=[0.24, 0.12, 0.16, 0.36],
    )

    # 2. Sentiment Distribution & Total Feedback
    sent = snapshot["sentiment"]
    builder.add_section_heading("2. Customer Feedback & Sentiment Distribution")
    builder.add_paragraph(
        f"Total Stored Feedback: {sent['total']} review(s) | Average Polarity: {sent['avg_polarity']:.2f}"
    )
    builder.add_table(
        headers=["Sentiment Category", "Review Count", "Share of Total"],
        rows=[
            ["Positive (Polarity > 0)", sent["positive"], f"{sent['positive_pct']}%"],
            ["Neutral (Polarity = 0)", sent["neutral"], f"{sent['neutral_pct']}%"],
            ["Negative (Polarity < 0)", sent["negative"], f"{sent['negative_pct']}%"],
            ["Total Reviews", sent["total"], "100.0%"],
        ],
        col_widths=[0.42, 0.23, 0.23],
    )

    # 3. Complaint Detection & Grouping
    complaints = snapshot["complaints"]
    builder.add_section_heading("3. Smart Complaint Detection & Grouping")
    groups = complaints.get("groups") or []
    if not groups:
        builder.add_paragraph("No negative customer reviews or complaint groups were detected in the database.")
    else:
        builder.add_paragraph(
            f"Grouped {complaints.get('total_negative', 0)} negative review(s) into {len(groups)} complaint theme(s)."
        )
        comp_rows = []
        for grp in groups:
            sample_rev = (grp.get("reviews") or [{}])[0].get("review", "")
            comp_rows.append(
                [
                    grp.get("topic", "General"),
                    grp.get("count", 0),
                    f"{float(grp.get('avg_polarity', 0.0)):.2f}",
                    ", ".join((grp.get("keywords") or [])[:4]) or "-",
                    sample_rev[:110] + ("..." if len(sample_rev) > 110 else ""),
                ]
            )
        builder.add_table(
            headers=["Topic", "Count", "Avg Pol.", "Keywords", "Example Customer Review"],
            rows=comp_rows,
            col_widths=[0.19, 0.08, 0.09, 0.18, 0.34],
        )

    # 4. Feature Prioritisation Rankings
    priorities = snapshot["priorities"]
    builder.add_section_heading("4. Explainable Feature Prioritisation Rankings")
    p_items = priorities.get("priorities") or []
    if not p_items:
        builder.add_paragraph("No identifiable feature requests were found in stored customer feedback.")
    else:
        builder.add_paragraph(
            "Priority Score = 0.30*Impact + 0.30*Urgency + 0.25*Frequency + 0.15*(100 - Effort)."
        )
        prio_rows = []
        for idx, item in enumerate(p_items, start=1):
            f = item.get("factors") or {}
            prio_rows.append(
                [
                    f"#{idx}",
                    item.get("feature", ""),
                    f"{item.get('priority_score', 0.0)}/100 ({item.get('priority_label', '')})",
                    item.get("supporting_count", 0),
                    f"I:{f.get('impact', 0)} U:{f.get('urgency', 0)} F:{f.get('frequency', 0)} E:{f.get('effort', 0)}",
                ]
            )
        builder.add_table(
            headers=["Rank", "Feature / Improvement", "Priority Score", "Reviews", "Factors (0-100)"],
            rows=prio_rows,
            col_widths=[0.07, 0.30, 0.18, 0.09, 0.24],
        )

    # 5. Explainable AI Recommendations
    recs = snapshot["recommendations"]
    builder.add_section_heading("5. Explainable AI Product Recommendations")
    rec_items = recs.get("recommendations") or []
    if not rec_items:
        builder.add_paragraph(recs.get("message", "Insufficient feedback for evidence-backed recommendations."))
    else:
        rec_rows = []
        for r in rec_items:
            rec_rows.append(
                [
                    r.get("priority", ""),
                    r.get("title", ""),
                    r.get("related_item", ""),
                    r.get("action_description", ""),
                    r.get("reason", ""),
                ]
            )
        builder.add_table(
            headers=["Priority", "Recommendation", "Source Signal", "Suggested Action", "Data Reason"],
            rows=rec_rows,
            col_widths=[0.09, 0.18, 0.17, 0.22, 0.22],
        )

    # 6. Customer Satisfaction Trends
    trends = snapshot["trends"]
    builder.add_section_heading("6. Customer Satisfaction Trends (Daily)")
    builder.add_paragraph(
        f"Trend Direction: {trends.get('trend_direction', 'No Data')} — {trends.get('explanation', '')}"
    )
    periods = trends.get("periods") or []
    if periods:
        trend_rows = []
        for p in periods:
            delta = p.get("delta_positive_pct")
            delta_str = "Baseline" if delta is None else f"{'+' if delta > 0 else ''}{delta} pp ({p.get('change_label', '')})"
            trend_rows.append(
                [
                    p.get("label", p.get("period", "")),
                    p.get("total", 0),
                    p.get("positive", 0),
                    p.get("neutral", 0),
                    p.get("negative", 0),
                    f"{p.get('positive_pct', 0.0)}%",
                    delta_str,
                ]
            )
        builder.add_table(
            headers=["Period", "Total", "Pos", "Neu", "Neg", "Positive %", "Change"],
            rows=trend_rows,
            col_widths=[0.20, 0.08, 0.08, 0.08, 0.08, 0.13, 0.23],
        )

    # 7. Product Comparison Results (when available)
    builder.add_section_heading("7. Product Comparison Analytics")
    comp = snapshot["comparison"]
    if comp is None:
        builder.add_paragraph("Fewer than two tracked products exist in the database; add 2+ products to include product comparison.")
    else:
        builder.add_paragraph(comp.get("summary", ""))
        comp_items = comp.get("products") or []
        if comp_items:
            p_rows = []
            for p in comp_items:
                pos_pct = "No Data" if p.get("positive_pct") is None else f"{p['positive_pct']}%"
                h_str = "No Data" if p.get("health_score") is None else f"{p['health_score']}/100 ({p.get('health_label', '')})"
                complaints_txt = (
                    ", ".join(f"{c['topic']} ({c['count']})" for c in p.get("recurring_complaints") or [])
                    or ("No Data" if p.get("total_feedback", 0) == 0 else "None")
                )
                p_rows.append(
                    [
                        p.get("product_name", ""),
                        p.get("total_feedback", 0),
                        f"{p.get('positive_count', 0)}/{p.get('neutral_count', 0)}/{p.get('negative_count', 0)}",
                        pos_pct,
                        h_str,
                        complaints_txt,
                    ]
                )
            builder.add_table(
                headers=["Product", "Reviews", "P/N/Neg", "Pos %", "Health Score", "Recurring Complaints"],
                rows=p_rows,
                col_widths=[0.18, 0.09, 0.11, 0.09, 0.16, 0.25],
            )

    pdf_bytes = builder.to_bytes()
    filename = f"ProductPilot_Report_{datetime.now().strftime('%Y-%m-%d')}.pdf"
    return pdf_bytes, filename


def _sanitize_csv_cell(value):
    """Prevent spreadsheet formula injection when exporting user-supplied text to CSV."""
    if not isinstance(value, str):
        return value
    stripped = value.lstrip()
    if stripped and stripped[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def generate_csv_report(export_type, records=None):
    """Build a UTF-8 CSV export strictly from real SQLite data for one of 4 datasets."""
    kind = str(export_type or "").strip().lower()
    if kind not in VALID_CSV_TYPES:
        raise ValueError(
            f"Unsupported CSV export type '{export_type}'. Choose one of: {', '.join(VALID_CSV_TYPES)}."
        )

    rows = get_all_feedback() if records is None else records
    if not rows:
        raise EmptyReportDataError(
            "No customer feedback exists in SQLite yet. Submit reviews or upload a CSV file before exporting."
        )

    out = io.StringIO()
    writer = csv.writer(out)
    date_stamp = datetime.now().strftime("%Y-%m-%d")

    if kind == "feedback":
        writer.writerow(["id", "product_name", "review", "polarity", "sentiment", "created_at"])
        for row in rows:
            writer.writerow(
                [
                    row.get("id"),
                    _sanitize_csv_cell(row.get("product_name") or "Unassigned (Historical)"),
                    _sanitize_csv_cell(row.get("review", "")),
                    round(float(row.get("polarity") or 0.0), 4),
                    row.get("sentiment", ""),
                    row.get("created_at", ""),
                ]
            )
        filename = f"ProductPilot_Feedback_{date_stamp}.csv"

    elif kind == "sentiment":
        writer.writerow(["id", "product_name", "sentiment", "polarity", "classification_rule", "review", "created_at"])
        for row in rows:
            polarity = round(float(row.get("polarity") or 0.0), 4)
            sent = str(row.get("sentiment") or "Neutral")
            rule = "polarity > 0" if polarity > 0 else ("polarity < 0" if polarity < 0 else "polarity == 0")
            writer.writerow(
                [
                    row.get("id"),
                    _sanitize_csv_cell(row.get("product_name") or "Unassigned (Historical)"),
                    sent,
                    polarity,
                    rule,
                    _sanitize_csv_cell(row.get("review", "")),
                    row.get("created_at", ""),
                ]
            )
        filename = f"ProductPilot_Sentiment_Results_{date_stamp}.csv"

    elif kind == "complaints":
        complaints = group_negative_complaints(records=rows)
        groups = complaints.get("groups") or []
        if not groups:
            raise EmptyReportDataError(
                "No negative customer reviews or complaint groups exist in SQLite to export."
            )
        writer.writerow(
            ["topic", "group_review_count", "avg_polarity", "keywords", "review_id", "review", "polarity", "created_at"]
        )
        for grp in groups:
            kws = ", ".join(grp.get("keywords") or [])
            for item in grp.get("reviews") or []:
                writer.writerow(
                    [
                        _sanitize_csv_cell(grp.get("topic", "")),
                        grp.get("count", 0),
                        grp.get("avg_polarity", 0.0),
                        _sanitize_csv_cell(kws),
                        item.get("id"),
                        _sanitize_csv_cell(item.get("review", "")),
                        item.get("polarity", 0.0),
                        item.get("created_at", ""),
                    ]
                )
        filename = f"ProductPilot_Complaints_{date_stamp}.csv"

    else:  # priorities
        priorities = prioritize_features(records=rows)
        items = priorities.get("priorities") or []
        if not items:
            raise EmptyReportDataError(
                "No identifiable feature requests exist in SQLite to export."
            )
        writer.writerow(
            [
                "rank",
                "feature",
                "priority_score",
                "priority_label",
                "supporting_count",
                "impact_score",
                "urgency_score",
                "frequency_score",
                "effort_score",
                "explanation",
                "supporting_reviews",
            ]
        )
        for idx, item in enumerate(items, start=1):
            factors = item.get("factors") or {}
            ev_texts = " | ".join(str(e.get("review", "")) for e in (item.get("evidence") or []))
            writer.writerow(
                [
                    idx,
                    _sanitize_csv_cell(item.get("feature", "")),
                    item.get("priority_score", 0.0),
                    item.get("priority_label", ""),
                    item.get("supporting_count", 0),
                    factors.get("impact", 0.0),
                    factors.get("urgency", 0.0),
                    factors.get("frequency", 0.0),
                    factors.get("effort", 0.0),
                    _sanitize_csv_cell(item.get("explanation", "")),
                    _sanitize_csv_cell(ev_texts),
                ]
            )
        filename = f"ProductPilot_Feature_Priorities_{date_stamp}.csv"

    csv_bytes = out.getvalue().encode("utf-8-sig")
    return csv_bytes, filename
