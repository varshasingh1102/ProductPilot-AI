import csv
from datetime import timedelta
import io
import os
import re
import sys
from flask import Flask, has_request_context, jsonify, request, send_file, send_from_directory, session
from werkzeug.security import check_password_hash, generate_password_hash

# Ensure the project root is on sys.path so database/database.py can be imported
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from complaint_analyzer import group_negative_complaints
from demo_sandbox import ensure_demo_sandbox_ready
from feature_prioritizer import prioritize_features
from feedback_analyzer import analyze_sentiment
from health_scorer import calculate_product_health
from insight_history import (
    capture_analytics_history,
    get_insight_history_detail,
    get_insight_history_list,
    record_comparison_history_snapshot,
    record_complaint_history_snapshot,
    record_health_history_snapshot,
    record_priority_history_snapshot,
    record_recommendations_history_snapshot,
    record_roadmap_history_snapshot,
)
from notifier import create_dev_test_notification, evaluate_notifications, get_notifications_summary
from product_comparator import compare_products, parse_product_id_list
from recommendations_engine import generate_recommendations
from report_generator import EmptyReportDataError, generate_csv_report, generate_pdf_report
from roadmap_generator import generate_roadmap, update_roadmap_item
from trend_analyzer import analyze_satisfaction_trends
from database.database import (
    create_demo_user,
    create_product,
    create_user,
    delete_product,
    get_all_feedback,
    get_all_products,
    get_or_create_default_product,
    get_product_by_id,
    get_product_by_name,
    get_user_by_email,
    get_user_by_id,
    init_db,
    mark_all_notifications_read,
    mark_notification_read,
    save_feedback,
    update_product,
    update_user_password,
    update_user_profile,
)

app = Flask(__name__)

# Use FLASK_SECRET_KEY from environment; fallback is strictly for local development only.
app.secret_key = (
    os.environ.get("FLASK_SECRET_KEY")
    or "dev-only-secret-key-set-FLASK_SECRET_KEY-in-production"
)
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("FLASK_COOKIE_SECURE") == "1"
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(hours=8)
app.config["MAX_CONTENT_LENGTH"] = 6 * 1024 * 1024  # 6 MB cap across all requests

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MAX_CSV_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_CSV_REVIEWS = 1000
MAX_REVIEW_LENGTH = 5000
MAX_PRODUCT_NAME_LENGTH = 100

init_db()


def _require_authenticated_user():
    """Validate active Flask session against real SQLite users and enforce demo isolation."""
    user_id = session.get("user_id")
    if user_id is None:
        return None, (jsonify({"error": "Authentication required."}), 401)

    user = get_user_by_id(user_id)
    if user is None:
        session.clear()
        return None, (jsonify({"error": "Authentication required."}), 401)

    if not user.get("is_demo"):
        session["is_demo"] = False
        session["demo_sandbox_active"] = False

    return user, None


@app.errorhandler(413)
def request_entity_too_large(_error):
    return jsonify({"error": "Request payload exceeds the maximum allowed upload size."}), 413


def _serialize_user(user):
    """Return safe user details without exposing password_hash."""
    is_demo = bool(user["is_demo"])
    sandbox_active = bool(
        has_request_context()
        and is_demo
        and session.get("is_demo")
        and session.get("demo_sandbox_active")
    )
    return {
        "id": user["id"],
        "username": user["username"],
        "email": user["email"],
        "role": user["role"],
        "is_demo": is_demo,
        "demo_sandbox_active": sandbox_active,
        "created_at": user["created_at"],
    }


@app.route("/")
def home():
    response = send_from_directory(
        FRONTEND_DIR, "index.html", max_age=0, conditional=False
    )
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


@app.route("/health")
def health():
    return jsonify({"status": "healthy"})


@app.route("/analyze-feedback", methods=["POST"])
def analyze_feedback():
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be a valid JSON object."}), 400

    if "review" not in data:
        return jsonify({"error": "Missing required field: 'review'."}), 400

    review = data["review"]
    if not isinstance(review, str) or not review.strip():
        return jsonify({"error": "Field 'review' must be a non-empty string."}), 400
    if len(review.strip()) > MAX_REVIEW_LENGTH:
        return jsonify({"error": f"Review must not exceed {MAX_REVIEW_LENGTH} characters."}), 400

    product_id = None
    raw_product_id = data.get("product_id")
    if raw_product_id is not None and raw_product_id != "":
        if isinstance(raw_product_id, bool):
            return jsonify({"error": "Field 'product_id' must be a valid integer ID."}), 400
        try:
            product_id = int(raw_product_id)
        except (TypeError, ValueError):
            return jsonify({"error": "Field 'product_id' must be a valid integer ID."}), 400
        product_row = get_product_by_id(product_id)
        if product_row is None:
            return jsonify({"error": f"Selected product (ID {product_id}) was not found."}), 404
    elif isinstance(data.get("product_name"), str) and data["product_name"].strip():
        product_row = get_product_by_name(data["product_name"])
        if product_row is None:
            return jsonify({"error": f"Selected product '{data['product_name'].strip()}' was not found."}), 404
        product_id = int(product_row["id"])

    result = analyze_sentiment(review)
    record_id = save_feedback(
        result["review"],
        result["polarity"],
        result["sentiment"],
        product_id=product_id,
    )
    result["id"] = record_id
    result["product_id"] = product_id
    if product_id is not None:
        matched_product = get_product_by_id(product_id)
        result["product_name"] = matched_product["name"] if matched_product else ""
    else:
        result["product_name"] = ""

    new_alerts = evaluate_notifications()
    capture_analytics_history()
    result["new_notifications"] = len(new_alerts)
    return jsonify(result), 200


@app.route("/api/feedback", methods=["GET"])
def list_feedback():
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    try:
        raw_rows = get_all_feedback()
        feedback_list = []
        for row in raw_rows:
            item = dict(row)
            feedback_list.append(
                {
                    "id": int(item["id"]),
                    "review": str(item["review"]),
                    "polarity": float(item["polarity"]),
                    "sentiment": str(item["sentiment"]),
                    "product_id": int(item["product_id"]) if item.get("product_id") is not None else None,
                    "product_name": str(item["product_name"]) if item.get("product_name") else "Unassigned (Historical)",
                    "created_at": str(item["created_at"]) if item["created_at"] is not None else "",
                }
            )
    except Exception:
        return jsonify({"error": "Failed to retrieve customer feedback from the database."}), 500

    return jsonify(
        {
            "total": len(feedback_list),
            "feedback": feedback_list,
        }
    ), 200


@app.route("/api/complaints", methods=["GET"])
def get_complaints():
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    try:
        complaint_summary = group_negative_complaints()
        record_complaint_history_snapshot(complaint_summary)
        return jsonify(complaint_summary), 200
    except Exception:
        return jsonify({"error": "Failed to analyze and group customer complaints."}), 500


@app.route("/api/product-health", methods=["GET"])
def get_product_health():
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    try:
        health_summary = calculate_product_health()
        record_health_history_snapshot(health_summary)
        return jsonify(health_summary), 200
    except Exception:
        return jsonify({"error": "Failed to calculate Product Health Score."}), 500


@app.route("/api/feature-priorities", methods=["GET"])
def get_feature_priorities():
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    try:
        priority_summary = prioritize_features()
        record_priority_history_snapshot(priority_summary)
        return jsonify(priority_summary), 200
    except Exception:
        return jsonify({"error": "Failed to calculate feature priorities."}), 500


@app.route("/api/recommendations", methods=["GET"])
def get_recommendations():
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    try:
        rec_summary = generate_recommendations()
        record_recommendations_history_snapshot(rec_summary)
        return jsonify(rec_summary), 200
    except Exception:
        return jsonify({"error": "Failed to generate product recommendations."}), 500


@app.route("/api/satisfaction-trends", methods=["GET"])
def get_satisfaction_trends():
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    granularity = request.args.get("granularity", "daily")
    start_date = request.args.get("start_date") or None
    end_date = request.args.get("end_date") or None

    try:
        trend_summary = analyze_satisfaction_trends(
            granularity=granularity,
            start_date=start_date,
            end_date=end_date,
        )
        return jsonify(trend_summary), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return jsonify({"error": "Failed to analyze satisfaction trends."}), 500


@app.route("/api/products", methods=["GET"])
def list_products():
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    try:
        get_or_create_default_product()
        products = get_all_products()
        return jsonify({"products": products}), 200
    except Exception:
        return jsonify({"error": "Failed to retrieve products."}), 500


@app.route("/api/products", methods=["POST"])
def add_product():
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be a valid JSON object."}), 400

    name = data.get("name")
    description = data.get("description", "")
    if not isinstance(name, str) or not name.strip():
        return jsonify({"error": "Product name is required."}), 400
    if len(name.strip()) > MAX_PRODUCT_NAME_LENGTH:
        return jsonify({"error": f"Product name must not exceed {MAX_PRODUCT_NAME_LENGTH} characters."}), 400

    try:
        created = create_product(name=name, description=description)
        return jsonify({"message": f"Product '{created['name']}' created.", "product": created}), 201
    except ValueError as exc:
        status_code = 409 if "already exists" in str(exc).lower() else 400
        return jsonify({"error": str(exc)}), status_code
    except Exception:
        return jsonify({"error": "Failed to create product."}), 500


@app.route("/api/products/<int:product_id>", methods=["PUT"])
def edit_product_route(product_id):
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be a valid JSON object."}), 400

    name = data.get("name")
    description = data.get("description")
    try:
        updated = update_product(product_id, name=name, description=description)
        if updated is None:
            return jsonify({"error": "Product not found."}), 404
        return jsonify({"message": f"Product updated to '{updated['name']}'.", "product": updated}), 200
    except ValueError as exc:
        status_code = 409 if "already exists" in str(exc).lower() else 400
        return jsonify({"error": str(exc)}), status_code
    except Exception:
        return jsonify({"error": "Failed to update product."}), 500


@app.route("/api/products/<int:product_id>", methods=["DELETE"])
def remove_product_route(product_id):
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    try:
        deleted, msg = delete_product(product_id)
        if not deleted:
            status_code = 404 if "not found" in msg.lower() else 400
            return jsonify({"error": msg}), status_code
        return jsonify({"message": msg}), 200
    except Exception:
        return jsonify({"error": "Failed to delete product."}), 500


@app.route("/api/product-comparison", methods=["GET"])
def get_product_comparison():
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    raw_ids = request.args.getlist("product_ids")
    try:
        parsed_ids = parse_product_id_list(raw_ids)
        comparison = compare_products(parsed_ids)
        record_comparison_history_snapshot(comparison)
        return jsonify(comparison), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return jsonify({"error": "Failed to compare selected products."}), 500


@app.route("/api/roadmap", methods=["GET"])
def get_roadmap_route():
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    try:
        roadmap_summary = generate_roadmap()
        record_roadmap_history_snapshot(roadmap_summary)
        return jsonify(roadmap_summary), 200
    except Exception:
        return jsonify({"error": "Failed to generate product roadmap."}), 500


@app.route("/api/roadmap/<int:item_id>", methods=["PUT", "PATCH"])
def update_roadmap_item_route(item_id):
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be a valid JSON object."}), 400

    reset_flag = bool(data.get("reset_to_suggested", False))
    phase = data.get("phase")

    try:
        updated_item, roadmap_summary = update_roadmap_item(
            item_id,
            phase=phase,
            reset_to_suggested=reset_flag,
        )
        if updated_item is None:
            return jsonify({"error": f"Roadmap item (ID {item_id}) was not found."}), 404
        action_note = (
            f"Reset '{updated_item['title']}' to AI suggested phase '{updated_item['current_phase']}'."
            if reset_flag
            else f"Moved '{updated_item['title']}' to '{updated_item['current_phase']}'."
        )
        record_roadmap_history_snapshot(roadmap_summary, action_note=action_note)
        return jsonify(
            {
                "message": action_note,
                "item": updated_item,
                "roadmap": roadmap_summary,
            }
        ), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return jsonify({"error": "Failed to update roadmap phase."}), 500


@app.route("/api/reports/export/pdf", methods=["GET"])
def export_pdf_report_route():
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    try:
        pdf_bytes, filename = generate_pdf_report()
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype="application/pdf",
            as_attachment=True,
            download_name=filename,
        )
    except EmptyReportDataError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return jsonify({"error": "Failed to generate PDF report."}), 500


@app.route("/api/reports/export/csv", methods=["GET"])
def export_csv_report_route():
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    export_type = request.args.get("type", "feedback")
    try:
        csv_bytes, filename = generate_csv_report(export_type)
        return send_file(
            io.BytesIO(csv_bytes),
            mimetype="text/csv; charset=utf-8",
            as_attachment=True,
            download_name=filename,
        )
    except EmptyReportDataError as exc:
        return jsonify({"error": str(exc)}), 400
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return jsonify({"error": "Failed to generate CSV report."}), 500


def _is_dev_test_mode_enabled():
    """Return True when running in local Flask debug / development mode."""
    return bool(
        app.debug
        or os.environ.get("FLASK_ENV", "").lower() == "development"
        or os.environ.get("PRODUCTPILOT_DEV_MODE") == "1"
    )


@app.route("/api/notifications", methods=["GET"])
def list_notifications_route():
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    try:
        summary = get_notifications_summary(evaluate=True)
        summary["dev_test_mode_enabled"] = _is_dev_test_mode_enabled()
        return jsonify(summary), 200
    except Exception:
        return jsonify({"error": "Failed to retrieve notifications."}), 500


@app.route("/api/notifications/test", methods=["POST"])
def trigger_dev_test_notification_route():
    if not _is_dev_test_mode_enabled():
        return jsonify({"error": "Development test notifications are disabled outside development mode."}), 403

    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    data = request.get_json(silent=True) or {}
    severity = data.get("severity", "Critical") if isinstance(data, dict) else "Critical"

    try:
        created = create_dev_test_notification(severity=severity)
        summary = get_notifications_summary(evaluate=False)
        summary["dev_test_mode_enabled"] = True
        return jsonify(
            {
                "message": "[DEV TEST] Test notification created in SQLite.",
                "created_notification": created,
                **summary,
            }
        ), 201
    except Exception:
        return jsonify({"error": "Failed to create development test notification."}), 500


@app.route("/api/notifications/<int:notification_id>/read", methods=["POST", "PUT", "PATCH"])
def mark_notification_read_route(notification_id):
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    try:
        updated = mark_notification_read(notification_id)
        if updated is None:
            return jsonify({"error": f"Notification (ID {notification_id}) was not found."}), 404
        summary = get_notifications_summary(evaluate=False)
        return jsonify(
            {
                "message": "Notification marked as read.",
                "notification": updated,
                "unread_count": summary["unread_count"],
                "notifications": summary["notifications"],
                "dev_test_mode_enabled": _is_dev_test_mode_enabled(),
            }
        ), 200
    except Exception:
        return jsonify({"error": "Failed to mark notification as read."}), 500


@app.route("/api/notifications/read-all", methods=["POST"])
def mark_all_notifications_read_route():
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    try:
        marked = mark_all_notifications_read()
        summary = get_notifications_summary(evaluate=False)
        return jsonify(
            {
                "message": f"Marked {marked} notification(s) as read.",
                "marked_count": marked,
                "unread_count": summary["unread_count"],
                "notifications": summary["notifications"],
                "dev_test_mode_enabled": _is_dev_test_mode_enabled(),
            }
        ), 200
    except Exception:
        return jsonify({"error": "Failed to mark all notifications as read."}), 500


@app.route("/api/insight-history", methods=["GET"])
def list_insight_history_route():
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    insight_type = request.args.get("insight_type") or None
    product = request.args.get("product") or None
    search = request.args.get("search") or None
    start_date = request.args.get("start_date") or None
    end_date = request.args.get("end_date") or None
    raw_limit = request.args.get("limit", "100")

    try:
        limit = int(raw_limit)
    except ValueError:
        return jsonify({"error": "Parameter 'limit' must be an integer."}), 400

    try:
        history_payload = get_insight_history_list(
            insight_type=insight_type,
            product=product,
            search=search,
            start_date=start_date,
            end_date=end_date,
            limit=limit,
        )
        return jsonify(history_payload), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return jsonify({"error": "Failed to retrieve insight history."}), 500


@app.route("/api/insight-history/<int:history_id>", methods=["GET"])
def get_insight_history_detail_route(history_id):
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    try:
        item = get_insight_history_detail(history_id)
        if item is None:
            return jsonify({"error": f"Insight history record (ID {history_id}) was not found."}), 404
        return jsonify({"item": item}), 200
    except Exception:
        return jsonify({"error": "Failed to retrieve insight history details."}), 500


@app.route("/api/upload-csv", methods=["POST"])
def upload_csv():
    _, auth_err = _require_authenticated_user()
    if auth_err is not None:
        return auth_err

    if "file" not in request.files:
        return jsonify({"error": "No file part provided. Use form field 'file'."}), 400

    uploaded_file = request.files["file"]
    filename = (uploaded_file.filename or "").strip()
    if not filename:
        return jsonify({"error": "No file selected."}), 400

    if os.path.splitext(filename)[1].lower() != ".csv":
        return jsonify({"error": "Invalid file type. Only .csv files are accepted."}), 400

    try:
        raw_bytes = uploaded_file.stream.read(MAX_CSV_SIZE_BYTES + 1)
        if not raw_bytes:
            return jsonify({"error": "Uploaded CSV file is empty."}), 400

        if len(raw_bytes) > MAX_CSV_SIZE_BYTES:
            return jsonify({"error": "File exceeds the maximum allowed size of 5 MB."}), 413

        try:
            text_content = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            return jsonify({"error": "Unable to decode CSV file. Please upload a UTF-8 encoded CSV."}), 400

        if not text_content.strip():
            return jsonify({"error": "Uploaded CSV file is empty."}), 400

        reader = csv.DictReader(io.StringIO(text_content, newline=""))
        fieldnames = reader.fieldnames or []
        col_map = {col.strip().lower(): col for col in fieldnames if isinstance(col, str)}
        if "review" not in col_map:
            return jsonify({"error": "CSV must contain a header column named 'review'."}), 400

        review_col = col_map["review"]
        product_col = (
            col_map.get("product")
            or col_map.get("product_name")
            or col_map.get("product name")
        )
        default_product = get_or_create_default_product()

        # Allow UI CSV uploader to specify a target fallback product_id when CSV omits a product column.
        fallback_product = default_product
        raw_fallback_id = request.form.get("product_id")
        if raw_fallback_id is not None and str(raw_fallback_id).strip():
            try:
                fallback_id_int = int(str(raw_fallback_id).strip())
            except ValueError:
                return jsonify({"error": "Invalid selected product ID for CSV upload."}), 400
            matched_fallback = get_product_by_id(fallback_id_int)
            if matched_fallback is None:
                return jsonify({"error": f"Selected CSV target product (ID {fallback_id_int}) was not found."}), 404
            fallback_product = matched_fallback

        product_cache = {
            p["name"].strip().lower(): int(p["id"])
            for p in get_all_products()
        }
        products_linked = set()

        processed = 0
        skipped_empty = 0
        limit_reached = False
        sentiment_counts = {
            "Positive": 0,
            "Negative": 0,
            "Neutral": 0,
        }

        for row in reader:
            raw_review = row.get(review_col)
            if not isinstance(raw_review, str) or not raw_review.strip():
                skipped_empty += 1
                continue

            if processed >= MAX_CSV_REVIEWS:
                limit_reached = True
                break

            cleaned_review = raw_review.strip()[:MAX_REVIEW_LENGTH]
            row_product_id = int(fallback_product["id"])
            row_product_name = fallback_product["name"]

            if product_col is not None:
                raw_prod = row.get(product_col)
                if isinstance(raw_prod, str) and raw_prod.strip():
                    cleaned_prod = raw_prod.strip()[:MAX_PRODUCT_NAME_LENGTH]
                    lower_prod = cleaned_prod.lower()
                    if lower_prod in product_cache:
                        row_product_id = product_cache[lower_prod]
                        existing_prod = get_product_by_id(row_product_id)
                        row_product_name = existing_prod["name"] if existing_prod else cleaned_prod
                    else:
                        created_prod = create_product(cleaned_prod)
                        row_product_id = int(created_prod["id"])
                        row_product_name = created_prod["name"]
                        product_cache[lower_prod] = row_product_id

            analysis = analyze_sentiment(cleaned_review)
            save_feedback(
                analysis["review"],
                analysis["polarity"],
                analysis["sentiment"],
                product_id=row_product_id,
            )
            products_linked.add(row_product_name)
            sentiment_counts[analysis["sentiment"]] += 1
            processed += 1

        if processed == 0:
            return jsonify({"error": "CSV file does not contain any non-empty reviews."}), 400

        new_alerts = evaluate_notifications()
        capture_analytics_history()
        response_body = {
            "message": (
                f"Processed maximum limit of {MAX_CSV_REVIEWS} reviews."
                if limit_reached
                else "CSV feedback uploaded and analyzed successfully."
            ),
            "processed": processed,
            "positive": sentiment_counts["Positive"],
            "negative": sentiment_counts["Negative"],
            "neutral": sentiment_counts["Neutral"],
            "skipped_empty": skipped_empty,
            "limit_reached": limit_reached,
            "default_product": default_product["name"],
            "products_linked": sorted(products_linked),
            "new_notifications": len(new_alerts),
        }
        return jsonify(response_body), 200
    except csv.Error:
        return jsonify({"error": "Malformed CSV file. Please check the file formatting."}), 400
    except Exception:
        return jsonify({"error": "An unexpected error occurred while processing the CSV file."}), 500


@app.route("/api/register", methods=["POST"])
def register():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be a valid JSON object."}), 400

    username = data.get("username")
    email = data.get("email")
    password = data.get("password")

    if not isinstance(username, str) or not username.strip():
        return jsonify({"error": "Field 'username' must be a non-empty string."}), 400
    cleaned_username = username.strip()
    if len(cleaned_username) < 2 or len(cleaned_username) > 80:
        return jsonify({"error": "Username must be between 2 and 80 characters long."}), 400

    if not isinstance(email, str) or not email.strip():
        return jsonify({"error": "Field 'email' must be a non-empty string."}), 400

    normalized_email = email.strip().lower()
    if len(normalized_email) > 254 or not EMAIL_PATTERN.match(normalized_email):
        return jsonify({"error": "Please provide a valid email address."}), 400

    if not isinstance(password, str) or len(password) < 8:
        return jsonify({"error": "Password must be at least 8 characters long."}), 400
    if len(password) > 128:
        return jsonify({"error": "Password must not exceed 128 characters."}), 400

    if get_user_by_email(normalized_email) is not None:
        return jsonify({"error": "An account with this email already exists."}), 409

    password_hash = generate_password_hash(password)
    try:
        user_id = create_user(
            username=username.strip(),
            email=normalized_email,
            password_hash=password_hash,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 409

    user = get_user_by_id(user_id)
    if user is None:
        return jsonify({"error": "Failed to retrieve newly created user."}), 500

    return jsonify(
        {
            "message": "Registration successful.",
            "user": _serialize_user(user),
        }
    ), 201


@app.route("/api/login", methods=["POST"])
def login():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be a valid JSON object."}), 400

    email = data.get("email")
    password = data.get("password")

    if not isinstance(email, str) or not email.strip():
        return jsonify({"error": "Field 'email' must be a non-empty string."}), 400

    if not isinstance(password, str) or not password:
        return jsonify({"error": "Field 'password' must be a non-empty string."}), 400

    normalized_email = email.strip().lower()
    user = get_user_by_email(normalized_email)
    if user is None:
        return jsonify({"error": "Invalid email or password."}), 401

    # Block password-based login for locked mentor demo accounts
    if user.get("is_demo") or str(user.get("password_hash", "")).startswith("!demo_locked$"):
        return jsonify(
            {"error": "Demo accounts cannot sign in with a password. Use demo login instead."}
        ), 403

    if not check_password_hash(user["password_hash"], password):
        return jsonify({"error": "Invalid email or password."}), 401

    session.clear()
    session["user_id"] = user["id"]
    session["is_demo"] = False
    session["demo_sandbox_active"] = False
    return jsonify(
        {
            "message": "Login successful.",
            "user": _serialize_user(user),
        }
    ), 200


@app.route("/api/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"message": "Logged out successfully."}), 200


@app.route("/api/me", methods=["GET"])
def get_current_user():
    user_id = session.get("user_id")
    if user_id is None:
        return jsonify({"error": "Authentication required."}), 401

    user = get_user_by_id(user_id)
    if user is None:
        session.clear()
        return jsonify({"error": "Authentication required."}), 401

    return jsonify({"user": _serialize_user(user)}), 200


@app.route("/api/profile", methods=["GET", "PUT", "PATCH"])
def profile_route():
    user_id = session.get("user_id")
    if user_id is None:
        return jsonify({"error": "Authentication required."}), 401

    user = get_user_by_id(user_id)
    if user is None:
        session.clear()
        return jsonify({"error": "Authentication required."}), 401

    if request.method == "GET":
        return jsonify({"user": _serialize_user(user)}), 200

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be a valid JSON object."}), 400

    username = data.get("username")
    if not isinstance(username, str) or not username.strip():
        return jsonify({"error": "Username must be a non-empty string."}), 400

    cleaned_username = username.strip()
    if len(cleaned_username) < 2 or len(cleaned_username) > 80:
        return jsonify({"error": "Username must be between 2 and 80 characters long."}), 400

    try:
        updated_user = update_user_profile(user["id"], cleaned_username)
        if updated_user is None:
            return jsonify({"error": "User account not found."}), 404
        return jsonify(
            {
                "message": "Profile updated successfully.",
                "user": _serialize_user(updated_user),
            }
        ), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return jsonify({"error": "Failed to update profile."}), 500


@app.route("/api/profile/password", methods=["PUT", "POST"])
def change_password_route():
    user_id = session.get("user_id")
    if user_id is None:
        return jsonify({"error": "Authentication required."}), 401

    user = get_user_by_id(user_id)
    if user is None:
        session.clear()
        return jsonify({"error": "Authentication required."}), 401

    if user.get("is_demo") or str(user.get("password_hash", "")).startswith("!demo_locked$"):
        return jsonify(
            {
                "error": "Password changes are disabled for the Mentor Demo account. Register a personal account to set or change a password."
            }
        ), 403

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be a valid JSON object."}), 400

    current_password = data.get("current_password")
    new_password = data.get("new_password")
    confirm_password = data.get("confirm_password")

    if not isinstance(current_password, str) or not current_password:
        return jsonify({"error": "Please enter your current password."}), 400

    if not isinstance(new_password, str) or len(new_password) < 8:
        return jsonify({"error": "New password must be at least 8 characters long."}), 400

    if len(new_password) > 128:
        return jsonify({"error": "New password must not exceed 128 characters."}), 400

    if confirm_password is not None and new_password != confirm_password:
        return jsonify({"error": "New password and confirmation password do not match."}), 400

    if not check_password_hash(user["password_hash"], current_password):
        return jsonify({"error": "Current password is incorrect."}), 400

    if current_password == new_password:
        return jsonify({"error": "New password must be different from your current password."}), 400

    new_hash = generate_password_hash(new_password)
    try:
        updated = update_user_password(user["id"], new_hash)
        if not updated:
            return jsonify({"error": "User account not found."}), 404
        refreshed = get_user_by_id(user["id"])
        return jsonify(
            {
                "message": "Password changed successfully. Use your new password on your next login.",
                "user": _serialize_user(refreshed) if refreshed else _serialize_user(user),
            }
        ), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return jsonify({"error": "Failed to update password."}), 500


@app.route("/api/demo-login", methods=["POST"])
def demo_login():
    demo_user = create_demo_user()
    if demo_user is None:
        return jsonify({"error": "Unable to initialize demo account."}), 500

    session.clear()
    session["user_id"] = demo_user["id"]
    session["is_demo"] = True
    session["demo_sandbox_active"] = False
    return jsonify(
        {
            "message": "Mentor demo login successful.",
            "user": _serialize_user(demo_user),
        }
    ), 200


@app.route("/api/demo/try", methods=["POST"])
def demo_try_sandbox():
    user_id = session.get("user_id")
    if user_id is None:
        return jsonify({"error": "Authentication required."}), 401

    user = get_user_by_id(user_id)
    if user is None:
        session.clear()
        return jsonify({"error": "Authentication required."}), 401

    if not user.get("is_demo"):
        return jsonify({"error": "Try Demo mode is restricted to Mentor Demo accounts so real user data remains separate."}), 403

    try:
        demo_stats = ensure_demo_sandbox_ready(force_reset=False)
        session["is_demo"] = True
        session["demo_sandbox_active"] = True
        return jsonify(
            {
                "message": "Preloaded demonstration dataset loaded in isolated Demo Sandbox.",
                "user": _serialize_user(user),
                "demo_stats": demo_stats,
            }
        ), 200
    except Exception:
        return jsonify({"error": "Failed to load isolated demo dataset."}), 500


@app.route("/api/demo/reset", methods=["POST"])
def demo_reset_sandbox():
    user_id = session.get("user_id")
    if user_id is None:
        return jsonify({"error": "Authentication required."}), 401

    user = get_user_by_id(user_id)
    if user is None:
        session.clear()
        return jsonify({"error": "Authentication required."}), 401

    if not user.get("is_demo"):
        return jsonify({"error": "Reset Demo Data is restricted to Mentor Demo accounts."}), 403

    try:
        demo_stats = ensure_demo_sandbox_ready(force_reset=True)
        session["is_demo"] = True
        session["demo_sandbox_active"] = True
        return jsonify(
            {
                "message": "Original demonstration dataset restored safely without affecting real user records.",
                "user": _serialize_user(user),
                "demo_stats": demo_stats,
            }
        ), 200
    except Exception:
        return jsonify({"error": "Failed to reset isolated demo dataset."}), 500


@app.route("/api/demo/exit", methods=["POST"])
def demo_exit_sandbox():
    user_id = session.get("user_id")
    if user_id is None:
        return jsonify({"error": "Authentication required."}), 401

    user = get_user_by_id(user_id)
    if user is None:
        session.clear()
        return jsonify({"error": "Authentication required."}), 401

    if not user.get("is_demo"):
        return jsonify({"error": "Demo controls apply only to Mentor Demo accounts."}), 403

    session["is_demo"] = True
    session["demo_sandbox_active"] = False
    return jsonify(
        {
            "message": "Switched back to live workspace database.",
            "user": _serialize_user(user),
        }
    ), 200


if __name__ == "__main__":
    debug_enabled = os.environ.get("FLASK_DEBUG", "1") == "1"
    app.run(debug=debug_enabled)
