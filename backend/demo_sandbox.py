from datetime import datetime, timedelta, timezone
import os
import sys

# Ensure project root is importable whether run from backend/ or project root.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from database.database import (
    clear_demo_sandbox_tables,
    create_product,
    get_all_feedback,
    get_all_products,
    init_db,
    save_feedback,
    use_demo_sandbox,
)
from feedback_analyzer import analyze_sentiment
from insight_history import capture_analytics_history, record_comparison_history_snapshot
from notifier import evaluate_notifications
from product_comparator import compare_products

DEMO_PRODUCTS = [
    {
        "name": "[DEMO] NovaPay Mobile App",
        "description": "Preloaded demonstration dataset for the NovaPay iOS & Android application.",
    },
    {
        "name": "[DEMO] NovaPay Web Portal",
        "description": "Preloaded demonstration dataset for the NovaPay merchant web dashboard.",
    },
]

# Preloaded demonstration customer reviews (days_ago spreads entries across dates for trend monitoring)
DEMO_REVIEWS_TEMPLATE = [
    {
        "product": "[DEMO] NovaPay Mobile App",
        "days_ago": 4,
        "review": "The mobile app crashes immediately whenever I try to download my monthly payment receipt. Urgent fix needed!",
    },
    {
        "product": "[DEMO] NovaPay Mobile App",
        "days_ago": 4,
        "review": "Login keeps failing after the latest update and two-factor authentication freezes on startup.",
    },
    {
        "product": "[DEMO] NovaPay Mobile App",
        "days_ago": 3,
        "review": "Please add dark mode and biometric fingerprint login so checking balances at night is easier.",
    },
    {
        "product": "[DEMO] NovaPay Mobile App",
        "days_ago": 3,
        "review": "The app is super slow to load transaction history and checkout timeouts happen during payment.",
    },
    {
        "product": "[DEMO] NovaPay Mobile App",
        "days_ago": 2,
        "review": "Customer support resolved my duplicate card payment charge quickly and the refund arrived smoothly.",
    },
    {
        "product": "[DEMO] NovaPay Mobile App",
        "days_ago": 1,
        "review": "Really love the clean instant transfer workflow, very intuitive and helpful daily!",
    },
    {
        "product": "[DEMO] NovaPay Mobile App",
        "days_ago": 1,
        "review": "Please add scheduled recurring bill payments and PDF receipt export in the mobile app.",
    },
    {
        "product": "[DEMO] NovaPay Mobile App",
        "days_ago": 0,
        "review": "Updated the mobile app to version 4.2 this morning as listed in the release notes.",
    },
    {
        "product": "[DEMO] NovaPay Web Portal",
        "days_ago": 4,
        "review": "Merchant analytics charts load fast and make weekly settlement reconciliation effortless!",
    },
    {
        "product": "[DEMO] NovaPay Web Portal",
        "days_ago": 3,
        "review": "Exporting large CSV and PDF payout reports works reliably and saves our finance team hours.",
    },
    {
        "product": "[DEMO] NovaPay Web Portal",
        "days_ago": 2,
        "review": "We need bulk invoice search and custom role permissions for our accounting staff.",
    },
    {
        "product": "[DEMO] NovaPay Web Portal",
        "days_ago": 2,
        "review": "Payment gateway webhooks delayed notifications twice and customer support took too long to reply.",
    },
    {
        "product": "[DEMO] NovaPay Web Portal",
        "days_ago": 1,
        "review": "Clean layout and accurate dashboard metrics, great experience overall!",
    },
    {
        "product": "[DEMO] NovaPay Web Portal",
        "days_ago": 1,
        "review": "Would appreciate dark mode and automated Slack webhook alerts for failed settlements.",
    },
    {
        "product": "[DEMO] NovaPay Web Portal",
        "days_ago": 0,
        "review": "Awesome onboarding checklist and responsive support team, smooth setup for our store.",
    },
    {
        "product": "[DEMO] NovaPay Web Portal",
        "days_ago": 0,
        "review": "Checked merchant payout schedule settings in the web portal today.",
    },
]


def ensure_demo_sandbox_ready(force_reset=False):
    """Initialize or reset ONLY the isolated demo_sandbox.db dataset using real analyzers.

    Never touches real user accounts or real feedback in product_manager.db.
    """
    with use_demo_sandbox(True):
        init_db()
        existing = get_all_feedback()

        if force_reset or len(existing) == 0:
            clear_demo_sandbox_tables()

            product_ids = {}
            for prod_spec in DEMO_PRODUCTS:
                created = create_product(
                    name=prod_spec["name"],
                    description=prod_spec["description"],
                )
                product_ids[prod_spec["name"]] = int(created["id"])

            now_utc = datetime.now(timezone.utc)
            for idx, entry in enumerate(DEMO_REVIEWS_TEMPLATE):
                ts = (now_utc - timedelta(days=entry["days_ago"], minutes=idx * 7)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                analysis = analyze_sentiment(entry["review"])
                save_feedback(
                    analysis["review"],
                    analysis["polarity"],
                    analysis["sentiment"],
                    product_id=product_ids[entry["product"]],
                    created_at=ts,
                )

            # Generate real initial snapshots, multi-product comparison, and alerts inside demo_sandbox.db
            capture_analytics_history()
            demo_pid_list = [product_ids[p["name"]] for p in DEMO_PRODUCTS]
            comparison = compare_products(demo_pid_list)
            record_comparison_history_snapshot(comparison)
            evaluate_notifications()

        feedback_rows = get_all_feedback()
        products = get_all_products()
        return {
            "feedback_count": len(feedback_rows),
            "product_count": len(products),
            "products": [p["name"] for p in products if not p.get("is_default")],
        }
