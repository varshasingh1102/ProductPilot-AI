# ProductPilot AI — AI-Powered Product Manager & Decision-Making System

**ProductPilot AI** is a full-stack web application built with **Flask**, **SQLite**, **TextBlob**, **scikit-learn**, and **Vanilla JavaScript** that transforms raw customer feedback into structured product analytics, explainable feature priorities, roadmaps, alerts, and executive reports.

Designed as an end-to-end product management intelligence platform, it helps product teams and reviewers analyze customer sentiment, group recurring complaints, monitor satisfaction trends, compare products, and track historical insight snapshots—without relying on paid external LLM APIs or fabricated sample outputs.

---

## 1. Project Overview & Problem Statement

Product managers frequently receive unstructured customer reviews across support channels, app stores, and spreadsheets. Manually reading hundreds of reviews makes it difficult to:
- Quantify overall product health objectively.
- Identify recurring complaint topics before churn spikes.
- Justify *why* one feature request should be built ahead of another using real customer evidence.
- Compare sentiment and complaints consistently across multiple products.

**ProductPilot AI** solves this by combining lightweight local NLP (`TextBlob` polarity scoring and `scikit-learn` TF-IDF + KMeans clustering) with transparent, deterministic scoring models and persistent SQLite storage behind a responsive single-origin web interface.

---

## 2. Implemented Features

### Authentication, Security & Profile Management
- **User Registration & Login (`/api/register`, `/api/login`, `/api/logout`, `/api/me`):** Email normalization, input bounds validation, `werkzeug.security` password hashing, and `HttpOnly` / `SameSite=Lax` Flask session cookies.
- **Settings & Profile (`/api/profile`, `/api/profile/password`):** Authenticated users can view session details (username, email, role), update their username, and change passwords after verifying their current password.
- **Mentor Demo Mode, Guided Tour & Isolated Sandbox (`/api/demo-login`, `/api/demo/try`, `/api/demo/reset`, `/api/demo/exit`):**
  - Passwordless one-click Mentor Demo login (locked against password sign-in).
  - Interactive 9-step **Guided Project Tour** highlighting **Dashboard**, **Product Analytics**, **Customer Feedback**, **AI Insights**, **Product Health Score**, **Feature Prioritisation**, **Product Roadmap**, **Insight History**, and **Export Reports**.
  - **Try Demo** & **Reset Demo Data** backed by an isolated `demo_sandbox.db` database so demonstration data never mixes with or deletes real user accounts or feedback.

### Customer Feedback & Multi-Product Tracking
- **Single-Review Sentiment Analysis (`POST /analyze-feedback`):** Scores review polarity (`-1.0` to `+1.0`) via `TextBlob`, classifies sentiment (`Positive`, `Negative`, or `Neutral`), links optional products, and persists to SQLite.
- **Bulk CSV Feedback Upload (`POST /api/upload-csv`):** Validates `.csv` format, UTF-8 encoding, `review` column presence, `5 MB` file size limit, and `1,000` reviews per upload, with optional `product` column mapping.
- **Product Management & Comparison Analytics (`/api/products`, `/api/product-comparison`):** Create, rename, and delete products without misattributing historical unassigned feedback; compare 2+ products by review volume, sentiment shares, Product Health Score, and recurring complaints.

### Explainable Analytics & Decision Intelligence
- **Product Health Score (`GET /api/product-health`):** Calculates a `0–100` score from stored SQLite feedback using four documented weights:
  - Positive feedback percentage (`40%`, positive contribution)
  - Negative feedback percentage (`30%`, inverse penalty)
  - Complaint topic frequency (`20%`, inverse penalty)
  - Complaint polarity severity (`10%`, inverse penalty)
  - Classifies products as **Healthy** (`80–100`), **Needs Attention** (`60–79`), or **Critical** (`0–59`).
- **Smart Complaint Detection & Grouping (`GET /api/complaints`):** Uses `TfidfVectorizer` and `KMeans` over stored negative reviews to surface recurring themes (such as crashes, slow performance, login issues, payment issues, and support) with supporting review quotes.
- **Explainable Feature Prioritisation (`GET /api/feature-priorities`):** Extracts improvement requests and ranks them on a `0–100` scale using **Customer Impact (`30%`)**, **Urgency (`30%`)**, **Request Frequency (`25%`)**, and **inverse Implementation Effort (`15%`)**, categorized as `High`, `Medium`, or `Low` with verbatim evidence.
- **Explainable AI Recommendations (`GET /api/recommendations`):** Generates concrete, evidence-linked actions synthesized directly from complaints, health metrics, and prioritized feature requests.
- **Intelligent Product Roadmap (`GET /api/roadmap`, `/api/roadmap/<id>`):** Organizes prioritized improvements into **Now**, **Next**, and **Later** phases while preserving manual phase overrides in SQLite across feedback updates.
- **Customer Satisfaction Trend Monitoring (`GET /api/satisfaction-trends`):** Groups reviews by `created_at` timestamps into Daily or ISO Weekly periods with date-range filters and consecutive-period comparison (`Improving`, `Declining`, or `Stable`).

### Monitoring, History & Exports
- **Critical Issue Notification System (`/api/notifications`):** Persists deduplicated alerts in SQLite when negative feedback share, recurring complaints, health scores, or high-priority requests cross configurable thresholds.
- **Insight History & Snapshot Archive (`/api/insight-history`):** Automatically saves deduplicated snapshots across Health Score, Sentiment Summary, Complaint Detection, Feature Prioritisation, AI Recommendations, Product Comparisons, and Roadmap updates, with search, type, and date filters plus a detail viewer.
- **PDF & CSV Report Generation (`/api/reports/export/pdf`, `/api/reports/export/csv`):** Generates multi-page A4 PDF executive reports via Matplotlib `PdfPages` and sanitized CSV downloads (`feedback`, `sentiment`, `complaints`, and `priorities`).
- **Enterprise Sage UI with Light & Dark Mode:** Warm cream / deep forest green / champagne gold design system with `localStorage`-persisted Light and Dark themes, collapsible sidebar, interactive SVG charts, and subtle CSS sparkle/shimmer effects on the login screen.

---

## 3. Technologies & Tools Used

- **Backend:** Python (`3.14` tested locally), Flask, Werkzeug Security (`generate_password_hash`, `check_password_hash`), Python `csv`
- **Database:** SQLite (`sqlite3` built-in library)
- **NLP & Analytics:** TextBlob, scikit-learn (`TfidfVectorizer`, `KMeans`), NumPy, pandas *(listed in `requirements.txt`)*
- **Reporting & Visualization:** Matplotlib (`PdfPages` for A4 PDF export), custom inline SVG charts & responsive CSS grids
- **Frontend:** HTML5, CSS3 (CSS custom properties, Light/Dark themes), Vanilla JavaScript (`Fetch API` with `credentials: "same-origin"`)

---

## 4. System Architecture & Workflow

```text
+-----------------------------------------------------------------------+
|                         Frontend (frontend/index.html)                |
|  Auth & Mentor Demo | Dashboard | Analytics | Feedback | AI Insights  |
|  Guided Tour | Notifications | Insight History | Reports | Settings   |
+-----------------------------------+-----------------------------------+
                                    |  Same-origin JSON / FormData
                                    v
+-----------------------------------------------------------------------+
|                        Flask API Layer (backend/app.py)               |
|  Session Verification (_require_authenticated_user) & Validation      |
+-----+-----------------------+------------------------+----------------+
      |                       |                        |
      v                       v                        v
+-----------+       +-------------------+     +-------------------------+
| NLP & ML  |       | Analytics Engines |     | Exports & Monitoring    |
| TextBlob  |       | Health Scorer     |     | Notifier (Deduplicated) |
| TF-IDF +  |       | Feature Ranker    |     | Insight History Archive |
| KMeans    |       | Recommendations   |     | Matplotlib PDF / CSV    |
+-----+-----+       | Roadmap / Trends  |     +------------+------------+
      |             | Product Compare   |                  |
      |             +---------+---------+                  |
      +-----------------------+----------------------------+
                              |
                              v
+-----------------------------------------------------------------------+
|                   SQLite Layer (database/database.py)                 |
|  - product_manager.db: users, products, feedback, roadmap_items,      |
|    notifications, insight_history                                     |
|  - demo_sandbox.db: isolated Mentor Demo sandbox tables               |
+-----------------------------------------------------------------------+
```

### Workflow Summary
1. **Sign In / Demo Access:** Users register/login (`product_manager.db`) or launch **Continue as Mentor (Demo)**.
2. **Ingest Feedback:** Reviews submitted individually or via CSV upload are scored by `feedback_analyzer.py` and stored in SQLite.
3. **Compute & Persist Insights:** Analytics modules evaluate stored SQLite rows, trigger deduplicated alerts (`notifier.py`), and record deduplicated snapshots (`insight_history.py`).
4. **Explore & Export:** Results render immediately across Dashboard KPIs, SVG trend/comparison charts, the Roadmap board, Insight History, and downloadable PDF/CSV reports.

---

## 5. Project Folder Structure

```text
product pilot ai/
├── .gitignore
├── README.md
├── requirements.txt
├── backend/
│   ├── app.py                     # Flask app, session auth, and REST API routes
│   ├── complaint_analyzer.py      # TF-IDF + KMeans negative complaint grouping
│   ├── demo_sandbox.py            # Isolated preloaded demo dataset builder
│   ├── feature_prioritizer.py     # Weighted feature request extraction & scoring
│   ├── feedback_analyzer.py       # TextBlob sentiment polarity & labeling
│   ├── health_scorer.py           # 0–100 weighted Product Health Score calculation
│   ├── insight_history.py         # Snapshot orchestration & filtering
│   ├── notifier.py                # Threshold alert evaluation & deduplication
│   ├── product_comparator.py      # Multi-product comparison metrics
│   ├── recommendations_engine.py  # Evidence-backed action recommendations
│   ├── report_generator.py        # Multi-page PDF & sanitized CSV exports
│   ├── roadmap_generator.py       # Now/Next/Later roadmap & manual overrides
│   └── trend_analyzer.py          # Daily/weekly satisfaction trend monitoring
├── database/
│   └── database.py                # SQLite schema initialization, queries & isolation
├── frontend/
│   └── index.html                 # Single-page Enterprise Sage UI (HTML/CSS/JS)
├── datasets/                      # Optional folder for local input CSV datasets
├── documentation/                 # Project documentation files
├── models/                        # Reserved folder for model artifacts
└── reports/                       # Local folder for saved/downloaded reports
```

*(Local `.venv/`, `__pycache__/`, `.env`, logs, exported report files, and local `.db` files such as `product_manager.db` and `demo_sandbox.db` are excluded via `.gitignore`.)*

---

## 6. Installation Requirements

- **Operating System:** Windows 10 / 11 (or compatible Python environment)
- **Python:** Python 3.10 or higher *(verified locally on Python 3.14.2)*
- **Packages listed in `requirements.txt`:**
  - `Flask`
  - `Flask-CORS`
  - `pandas`
  - `numpy`
  - `scikit-learn`
  - `matplotlib`
  - `textblob`

---

## 7. Running the Project on Windows (Step-by-Step)

Open **PowerShell** and run the following steps:

1. **Clone the repository and enter the project folder:**
   ```powershell
   git clone https://github.com/varshasingh1102/ProductPilot-AI.git
   cd ProductPilot-AI
   ```
   *(Replace the repository URL with your actual GitHub repository slug if different.)*

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

4. *(Optional)* **Configure environment variables for stronger session security:**
   ```powershell
   $env:FLASK_SECRET_KEY = "replace-with-a-long-random-secret-key"
   ```
   *(If omitted, `backend/app.py` uses a local development-only fallback key.)*

5. **Start the Flask server:**
   ```powershell
   python backend\app.py
   ```
   SQLite tables (`products`, `feedback`, `users`, `roadmap_items`, `notifications`, `insight_history`) are initialized automatically on startup inside `database/product_manager.db`.

---

## 8. Accessing the Application Locally

Once the Flask server is running, open your browser and visit:

- `http://127.0.0.1:5000`
- `http://localhost:5000`

From the login page, you can either:
- Click **Create a new account** to register a standard user account and sign in, or
- Click **Continue as Mentor (Demo)** to explore the system immediately, launch **Take a Guided Tour**, or click **Try Demo** to load the isolated preloaded demonstration dataset.

---

## 9. Future Enhancements

- **Per-User Multi-Tenant Workspace Isolation:** Currently all registered accounts share the workspace tables in `product_manager.db` (while Mentor Demo sandbox mode is already isolated in `demo_sandbox.db`); scoping `feedback`, `products`, `roadmap_items`, `notifications`, and `insight_history` by `user_id` would give each registered user an isolated workspace.
- **Production WSGI & Cloud Deployment Setup:** Add `Waitress` / `Gunicorn` configuration and HTTPS environment templates (`FLASK_DEBUG=0`, `FLASK_COOKIE_SECURE=1`).
- **Optional ReportLab PDF Layouts:** Add `reportlab` template rendering alongside the built-in Matplotlib `PdfPages` exporter.
- **Automated End-to-End Browser UI Tests:** Add Playwright or Selenium tests covering Light/Dark mode transitions, form interactions, and the 9-step Guided Tour in Chrome.

---

## 10. Author

**Varsha Singh**  
GitHub: [https://github.com/varshasingh1102](https://github.com/varshasingh1102)
