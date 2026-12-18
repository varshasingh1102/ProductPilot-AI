from contextlib import contextmanager
import hashlib
import json
import os
import secrets
import sqlite3
import threading

# Always place product_manager.db and isolated demo_sandbox.db inside the database folder
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "product_manager.db")
DEMO_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_sandbox.db")

_db_context = threading.local()


@contextmanager
def use_demo_sandbox(enabled=True):
    """Temporarily force workspace queries on the current thread to target demo_sandbox.db or main DB."""
    previous = getattr(_db_context, "sandbox", None)
    _db_context.sandbox = bool(enabled)
    try:
        yield
    finally:
        _db_context.sandbox = previous


def _is_demo_sandbox_active():
    """Return True only when explicit sandbox context or an active Mentor Demo sandbox session applies."""
    override = getattr(_db_context, "sandbox", None)
    if override is not None:
        return bool(override)
    try:
        from flask import has_request_context, session

        if has_request_context():
            return bool(session.get("is_demo")) and bool(session.get("demo_sandbox_active"))
    except Exception:
        pass
    return False


def _get_users_connection():
    """Always connect to the primary DB_PATH for user accounts and authentication."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def get_connection():
    """Open and return a connection to the active workspace SQLite database."""
    target_path = DEMO_DB_PATH if _is_demo_sandbox_active() else DB_PATH
    conn = sqlite3.connect(target_path)
    conn.row_factory = sqlite3.Row
    return conn


DEFAULT_PRODUCT_NAME = "Default Product"
DEFAULT_PRODUCT_DESCRIPTION = "Default product target used when CSV uploads omit a product column."


def init_db():
    """Create tables if needed and safely migrate feedback to support products.

    Existing feedback rows are preserved untouched with product_id = NULL
    so historical records are never deleted or misattributed.
    """
    conn = get_connection()
    try:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS products (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    description TEXT NOT NULL DEFAULT '',
                    is_default INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    review TEXT NOT NULL,
                    polarity REAL NOT NULL,
                    sentiment TEXT NOT NULL,
                    product_id INTEGER NULL REFERENCES products(id),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            # Non-destructive migration for pre-existing feedback tables.
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(feedback)").fetchall()
            }
            if "product_id" not in existing_cols:
                conn.execute(
                    "ALTER TABLE feedback ADD COLUMN product_id INTEGER NULL REFERENCES products(id)"
                )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user',
                    is_demo INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS roadmap_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    item_key TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    priority_score REAL NOT NULL DEFAULT 0.0,
                    priority_label TEXT NOT NULL DEFAULT 'Medium',
                    suggested_phase TEXT NOT NULL DEFAULT 'Next',
                    current_phase TEXT NOT NULL DEFAULT 'Next',
                    is_manual_phase INTEGER NOT NULL DEFAULT 0,
                    reason TEXT NOT NULL DEFAULT '',
                    evidence_json TEXT NOT NULL DEFAULT '[]',
                    supporting_count INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS notifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dedupe_key TEXT NOT NULL,
                    condition_signature TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    related_item TEXT NOT NULL DEFAULT '',
                    is_read INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    read_at TIMESTAMP NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS insight_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    insight_type TEXT NOT NULL,
                    product_name TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    snapshot_signature TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            # Ensure one clearly identified default product exists without modifying feedback rows.
            default_row = conn.execute(
                "SELECT id FROM products WHERE is_default = 1 LIMIT 1"
            ).fetchone()
            if default_row is None:
                existing_named = conn.execute(
                    "SELECT id FROM products WHERE LOWER(name) = LOWER(?) LIMIT 1",
                    (DEFAULT_PRODUCT_NAME,),
                ).fetchone()
                if existing_named is not None:
                    conn.execute(
                        "UPDATE products SET is_default = 1 WHERE id = ?",
                        (existing_named["id"],),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO products (name, description, is_default)
                        VALUES (?, ?, 1)
                        """,
                        (DEFAULT_PRODUCT_NAME, DEFAULT_PRODUCT_DESCRIPTION),
                    )
    finally:
        conn.close()


def save_feedback(review, polarity, sentiment, product_id=None, created_at=None):
    """Save a customer review and its sentiment analysis result.

    Args:
        review (str): The customer review text.
        polarity (float): Sentiment polarity score.
        sentiment (str): Sentiment category ("Positive", "Negative", or "Neutral").
        product_id (int | None): Optional associated product ID.
        created_at (str | None): Optional ISO timestamp override (used for demo sandbox timeline).

    Returns:
        int: The ID of the newly inserted feedback row.
    """
    resolved_product_id = None
    if product_id is not None and not isinstance(product_id, bool):
        resolved_product_id = int(product_id)

    conn = get_connection()
    try:
        with conn:
            if isinstance(created_at, str) and created_at.strip():
                cursor = conn.execute(
                    """
                    INSERT INTO feedback (review, polarity, sentiment, product_id, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (review, float(polarity), sentiment, resolved_product_id, created_at.strip()),
                )
            else:
                cursor = conn.execute(
                    """
                    INSERT INTO feedback (review, polarity, sentiment, product_id)
                    VALUES (?, ?, ?, ?)
                    """,
                    (review, float(polarity), sentiment, resolved_product_id),
                )
            return cursor.lastrowid
    finally:
        conn.close()


def get_all_feedback():
    """Retrieve all saved customer reviews with optional linked product names, newest first.

    Returns:
        list[dict]: A list of feedback records as dictionaries.
    """
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT
                f.id,
                f.review,
                f.polarity,
                f.sentiment,
                f.product_id,
                p.name AS product_name,
                f.created_at
            FROM feedback f
            LEFT JOIN products p ON f.product_id = p.id
            ORDER BY f.id DESC
            """
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_or_create_default_product():
    """Return the default product record, creating it safely if missing."""
    conn = get_connection()
    try:
        row = conn.execute(
            """
            SELECT id, name, description, is_default, created_at
            FROM products
            WHERE is_default = 1
            LIMIT 1
            """
        ).fetchone()
        if row is not None:
            return dict(row)
    finally:
        conn.close()

    init_db()
    conn = get_connection()
    try:
        row = conn.execute(
            """
            SELECT id, name, description, is_default, created_at
            FROM products
            WHERE is_default = 1
            LIMIT 1
            """
        ).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def get_all_products():
    """Retrieve all products ordered by default first then name, with feedback counts."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT
                p.id,
                p.name,
                p.description,
                p.is_default,
                p.created_at,
                COUNT(f.id) AS feedback_count
            FROM products p
            LEFT JOIN feedback f ON f.product_id = p.id
            GROUP BY p.id
            ORDER BY p.is_default DESC, LOWER(p.name) ASC
            """
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_product_by_id(product_id):
    """Retrieve a single product record by primary key ID."""
    if isinstance(product_id, bool):
        return None
    try:
        numeric_id = int(product_id)
    except (TypeError, ValueError):
        return None
    if numeric_id <= 0:
        return None

    conn = get_connection()
    try:
        row = conn.execute(
            """
            SELECT id, name, description, is_default, created_at
            FROM products
            WHERE id = ?
            """,
            (numeric_id,),
        ).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def get_product_by_name(name):
    """Retrieve a product record by case-insensitive name match."""
    if not isinstance(name, str) or not name.strip():
        return None
    cleaned = name.strip().lower()
    conn = get_connection()
    try:
        row = conn.execute(
            """
            SELECT id, name, description, is_default, created_at
            FROM products
            WHERE LOWER(TRIM(name)) = ?
            """,
            (cleaned,),
        ).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def create_product(name, description=""):
    """Create a new product after validating non-empty unique name."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Product name must be a non-empty string.")

    cleaned_name = name.strip()
    cleaned_desc = description.strip() if isinstance(description, str) else ""

    if get_product_by_name(cleaned_name) is not None:
        raise ValueError(f"Product '{cleaned_name}' already exists.")

    conn = get_connection()
    try:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO products (name, description, is_default)
                VALUES (?, ?, 0)
                """,
                (cleaned_name, cleaned_desc),
            )
            new_id = cursor.lastrowid
        return get_product_by_id(new_id)
    except sqlite3.IntegrityError as exc:
        raise ValueError(f"Product '{cleaned_name}' already exists.") from exc
    finally:
        conn.close()


def update_product(product_id, name, description=None):
    """Rename a product or update its description safely."""
    existing = get_product_by_id(product_id)
    if existing is None:
        return None

    if not isinstance(name, str) or not name.strip():
        raise ValueError("Product name must be a non-empty string.")

    cleaned_name = name.strip()
    duplicate = get_product_by_name(cleaned_name)
    if duplicate is not None and int(duplicate["id"]) != int(existing["id"]):
        raise ValueError(f"Another product named '{cleaned_name}' already exists.")

    cleaned_desc = (
        description.strip()
        if isinstance(description, str)
        else existing.get("description", "")
    )

    conn = get_connection()
    try:
        with conn:
            conn.execute(
                """
                UPDATE products
                SET name = ?, description = ?
                WHERE id = ?
                """,
                (cleaned_name, cleaned_desc, int(existing["id"])),
            )
        return get_product_by_id(existing["id"])
    except sqlite3.IntegrityError as exc:
        raise ValueError(f"Another product named '{cleaned_name}' already exists.") from exc
    finally:
        conn.close()


def delete_product(product_id):
    """Delete a non-default product while preserving all associated feedback rows (sets product_id = NULL)."""
    existing = get_product_by_id(product_id)
    if existing is None:
        return False, "Product not found."
    if int(existing.get("is_default", 0)) == 1:
        return False, "The default product cannot be deleted, though it can be renamed."

    conn = get_connection()
    try:
        with conn:
            conn.execute(
                "UPDATE feedback SET product_id = NULL WHERE product_id = ?",
                (int(existing["id"]),),
            )
            conn.execute(
                "DELETE FROM products WHERE id = ?",
                (int(existing["id"]),),
            )
        return True, f"Deleted '{existing['name']}'. Historical feedback records were preserved."
    finally:
        conn.close()


def create_user(username, email, password_hash, role="user", is_demo=0):
    """Create a new user account in the users table.

    Args:
        username (str): Display name or username.
        email (str): Unique email address.
        password_hash (str): Pre-hashed password string.
        role (str): Account role (default "user").
        is_demo (int): 1 if demo account, 0 otherwise.

    Returns:
        int: The ID of the newly created user.

    Raises:
        ValueError: If required fields are invalid or the email already exists.
    """
    if not isinstance(username, str) or not username.strip():
        raise ValueError("Username must be a non-empty string.")
    if not isinstance(email, str) or not email.strip():
        raise ValueError("Email must be a non-empty string.")
    if not isinstance(password_hash, str) or not password_hash.strip():
        raise ValueError("Password hash must be a non-empty string.")

    cleaned_username = username.strip()
    normalized_email = email.strip().lower()
    cleaned_role = role.strip() if isinstance(role, str) and role.strip() else "user"
    demo_flag = 1 if int(is_demo) else 0

    conn = _get_users_connection()
    try:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO users (username, email, password_hash, role, is_demo)
                VALUES (?, ?, ?, ?, ?)
                """,
                (cleaned_username, normalized_email, password_hash, cleaned_role, demo_flag),
            )
            return cursor.lastrowid
    except sqlite3.IntegrityError as exc:
        raise ValueError("A user with this email already exists.") from exc
    finally:
        conn.close()


def get_user_by_email(email):
    """Retrieve a user record by email address.

    Args:
        email (str): Email address to look up.

    Returns:
        dict | None: User record dictionary if found, otherwise None.
    """
    if not isinstance(email, str) or not email.strip():
        return None

    normalized_email = email.strip().lower()
    conn = _get_users_connection()
    try:
        row = conn.execute(
            """
            SELECT id, username, email, password_hash, role, is_demo, created_at
            FROM users
            WHERE LOWER(email) = ?
            """,
            (normalized_email,),
        ).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def get_user_by_id(user_id):
    """Retrieve a user record by primary key ID.

    Args:
        user_id (int): The user's ID.

    Returns:
        dict | None: User record dictionary if found, otherwise None.
    """
    if isinstance(user_id, bool):
        return None
    try:
        numeric_id = int(user_id)
    except (TypeError, ValueError):
        return None

    if numeric_id <= 0:
        return None

    conn = _get_users_connection()
    try:
        row = conn.execute(
            """
            SELECT id, username, email, password_hash, role, is_demo, created_at
            FROM users
            WHERE id = ?
            """,
            (numeric_id,),
        ).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def create_demo_user():
    """Safely create the mentor demo account if it does not already exist.

    No plain-text password is ever hardcoded or stored; a non-loginable
    cryptographic placeholder hash is generated so demo access can be handled
    securely via a dedicated Flask endpoint later.

    Returns:
        dict | None: The existing or newly created mentor demo user record.
    """
    demo_username = "Mentor Demo"
    demo_email = "mentor.demo@productpilot.ai"

    existing_user = get_user_by_email(demo_email)
    if existing_user is not None:
        return existing_user

    # Generate an unguessable, non-loginable placeholder hash (no plain-text password)
    random_secret = secrets.token_bytes(32)
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", random_secret, salt.encode("utf-8"), 100000).hex()
    locked_hash = f"!demo_locked${salt}${digest}"

    try:
        new_id = create_user(
            username=demo_username,
            email=demo_email,
            password_hash=locked_hash,
            role="mentor",
            is_demo=1,
        )
        return get_user_by_id(new_id)
    except ValueError:
        # Handle race condition if created concurrently between check and insert
        return get_user_by_email(demo_email)


def update_user_profile(user_id, username):
    """Update a user's username in the users table and return the updated user record."""
    if isinstance(user_id, bool):
        return None
    try:
        numeric_id = int(user_id)
    except (TypeError, ValueError):
        return None
    if numeric_id <= 0:
        return None

    if not isinstance(username, str) or not username.strip():
        raise ValueError("Username must be a non-empty string.")
    cleaned_username = username.strip()
    if len(cleaned_username) < 2 or len(cleaned_username) > 80:
        raise ValueError("Username must be between 2 and 80 characters long.")

    conn = _get_users_connection()
    try:
        with conn:
            cursor = conn.execute(
                """
                UPDATE users
                SET username = ?
                WHERE id = ?
                """,
                (cleaned_username, numeric_id),
            )
            if cursor.rowcount == 0:
                return None
    finally:
        conn.close()

    return get_user_by_id(numeric_id)


def update_user_password(user_id, new_password_hash):
    """Update a user's password_hash in the users table."""
    if isinstance(user_id, bool):
        return False
    try:
        numeric_id = int(user_id)
    except (TypeError, ValueError):
        return False
    if numeric_id <= 0:
        return False

    if not isinstance(new_password_hash, str) or not new_password_hash.strip():
        raise ValueError("Password hash must be a non-empty string.")

    conn = _get_users_connection()
    try:
        with conn:
            cursor = conn.execute(
                """
                UPDATE users
                SET password_hash = ?
                WHERE id = ?
                """,
                (new_password_hash, numeric_id),
            )
            return cursor.rowcount > 0
    finally:
        conn.close()


VALID_ROADMAP_PHASES = ("Now", "Next", "Later")


def _hydrate_roadmap_row(row):
    """Convert a roadmap_items SQLite row to a clean dictionary with parsed evidence."""
    data = dict(row)
    try:
        evidence = json.loads(data.pop("evidence_json", "[]") or "[]")
        if not isinstance(evidence, list):
            evidence = []
    except (TypeError, ValueError):
        evidence = []

    data["id"] = int(data["id"])
    data["priority_score"] = float(data["priority_score"])
    data["is_manual_phase"] = bool(data["is_manual_phase"])
    data["supporting_count"] = int(data["supporting_count"])
    data["evidence"] = evidence
    return data


def get_roadmap_item_by_id(item_id):
    """Retrieve one roadmap item by primary key ID."""
    if isinstance(item_id, bool):
        return None
    try:
        numeric_id = int(item_id)
    except (TypeError, ValueError):
        return None
    if numeric_id <= 0:
        return None

    conn = get_connection()
    try:
        row = conn.execute(
            """
            SELECT
                id, item_key, title, description, priority_score, priority_label,
                suggested_phase, current_phase, is_manual_phase, reason,
                evidence_json, supporting_count, created_at, updated_at
            FROM roadmap_items
            WHERE id = ?
            """,
            (numeric_id,),
        ).fetchone()
        return _hydrate_roadmap_row(row) if row is not None else None
    finally:
        conn.close()


def _extract_evidence_ids(evidence_list):
    """Return a set of review IDs (or text fallback) from roadmap evidence."""
    ids = set()
    for ev in evidence_list or []:
        if isinstance(ev, dict):
            if ev.get("id") is not None:
                ids.add(f"id:{ev['id']}")
            elif ev.get("review"):
                ids.add(f"txt:{str(ev['review']).strip()}")
    return ids


def sync_roadmap_items(generated_items):
    """Upsert generated roadmap items while preserving any user-selected manual phase.

    When is_manual_phase == 1 on an existing item, current_phase is preserved untouched
    (even if TF-IDF/KMeans refines the cluster label when new reviews arrive)
    while priority scores, reasons, evidence, and suggested_phase refresh from live SQLite feedback.
    """
    init_db()
    conn = get_connection()
    active_keys = []
    try:
        with conn:
            existing_rows = conn.execute(
                """
                SELECT
                    id, item_key, current_phase, is_manual_phase, evidence_json
                FROM roadmap_items
                """
            ).fetchall()

            by_key = {row["item_key"]: dict(row) for row in existing_rows}
            manual_rows = [
                {
                    **dict(row),
                    "_ev_ids": _extract_evidence_ids(json.loads(row["evidence_json"] or "[]")),
                }
                for row in existing_rows
                if int(row["is_manual_phase"]) == 1
            ]
            matched_ids = set()

            for item in generated_items:
                item_key = str(item["item_key"]).strip()
                active_keys.append(item_key)
                evidence_list = item.get("evidence") or []
                evidence_json = json.dumps(evidence_list)
                item_ev_ids = _extract_evidence_ids(evidence_list)
                suggested_phase = (
                    item["suggested_phase"]
                    if item.get("suggested_phase") in VALID_ROADMAP_PHASES
                    else "Next"
                )

                existing = by_key.get(item_key)
                if existing is not None and int(existing["id"]) not in matched_ids:
                    matched_ids.add(int(existing["id"]))
                else:
                    existing = None
                    # If TF-IDF/KMeans renamed a cluster topic, match by overlapping manual-override evidence.
                    if item_ev_ids:
                        best_manual = None
                        best_overlap = 0
                        for m_row in manual_rows:
                            m_id = int(m_row["id"])
                            if m_id in matched_ids:
                                continue
                            overlap = len(item_ev_ids & m_row["_ev_ids"])
                            if overlap > best_overlap:
                                best_overlap = overlap
                                best_manual = m_row
                        if best_manual is not None and best_overlap > 0:
                            existing = best_manual
                            matched_ids.add(int(best_manual["id"]))

                if existing is None:
                    conn.execute(
                        """
                        INSERT INTO roadmap_items (
                            item_key, title, description, priority_score, priority_label,
                            suggested_phase, current_phase, is_manual_phase, reason,
                            evidence_json, supporting_count
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                        """,
                        (
                            item_key,
                            str(item["title"]),
                            str(item["description"]),
                            float(item["priority_score"]),
                            str(item["priority_label"]),
                            suggested_phase,
                            suggested_phase,
                            str(item["reason"]),
                            evidence_json,
                            int(item["supporting_count"]),
                        ),
                    )
                else:
                    preserved_phase = (
                        existing["current_phase"]
                        if int(existing["is_manual_phase"]) == 1
                        and existing["current_phase"] in VALID_ROADMAP_PHASES
                        else suggested_phase
                    )
                    # Only update item_key if not already owned by a different row.
                    can_update_key = (
                        item_key not in by_key
                        or int(by_key[item_key]["id"]) == int(existing["id"])
                    )
                    target_key = item_key if can_update_key else existing["item_key"]
                    if can_update_key and existing["item_key"] != target_key:
                        by_key.pop(existing["item_key"], None)
                        by_key[target_key] = existing
                    elif not can_update_key:
                        # Ensure active_keys tracks the preserved row key cleanly.
                        active_keys[-1] = existing["item_key"]

                    conn.execute(
                        """
                        UPDATE roadmap_items
                        SET
                            item_key = ?,
                            title = ?,
                            description = ?,
                            priority_score = ?,
                            priority_label = ?,
                            suggested_phase = ?,
                            current_phase = ?,
                            reason = ?,
                            evidence_json = ?,
                            supporting_count = ?,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE id = ?
                        """,
                        (
                            target_key,
                            str(item["title"]),
                            str(item["description"]),
                            float(item["priority_score"]),
                            str(item["priority_label"]),
                            suggested_phase,
                            preserved_phase,
                            str(item["reason"]),
                            evidence_json,
                            int(item["supporting_count"]),
                            int(existing["id"]),
                        ),
                    )

            # Remove obsolete non-manual rows; keep manual phase choices intact if temporarily absent.
            if active_keys:
                placeholders = ",".join("?" for _ in active_keys)
                conn.execute(
                    f"DELETE FROM roadmap_items WHERE is_manual_phase = 0 AND item_key NOT IN ({placeholders})",
                    tuple(active_keys),
                )
            else:
                conn.execute("DELETE FROM roadmap_items WHERE is_manual_phase = 0")

        if not active_keys:
            return []

        placeholders = ",".join("?" for _ in active_keys)
        rows = conn.execute(
            f"""
            SELECT
                id, item_key, title, description, priority_score, priority_label,
                suggested_phase, current_phase, is_manual_phase, reason,
                evidence_json, supporting_count, created_at, updated_at
            FROM roadmap_items
            WHERE item_key IN ({placeholders})
            ORDER BY priority_score DESC, supporting_count DESC, id ASC
            """,
            tuple(active_keys),
        ).fetchall()
        return [_hydrate_roadmap_row(row) for row in rows]
    finally:
        conn.close()


def update_roadmap_phase(item_id, phase=None, reset_to_suggested=False):
    """Persist a user's manual phase change (or reset back to AI suggested phase)."""
    existing = get_roadmap_item_by_id(item_id)
    if existing is None:
        return None

    if reset_to_suggested:
        target_phase = existing["suggested_phase"]
        manual_flag = 0
    else:
        if not isinstance(phase, str) or phase.strip() not in VALID_ROADMAP_PHASES:
            raise ValueError("Phase must be one of 'Now', 'Next', or 'Later'.")
        target_phase = phase.strip()
        manual_flag = 1

    conn = get_connection()
    try:
        with conn:
            conn.execute(
                """
                UPDATE roadmap_items
                SET current_phase = ?, is_manual_phase = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (target_phase, manual_flag, int(existing["id"])),
            )
        return get_roadmap_item_by_id(existing["id"])
    finally:
        conn.close()


def _hydrate_notification_row(row):
    """Convert a notifications SQLite row to a clean JSON-ready dictionary."""
    data = dict(row)
    data["id"] = int(data["id"])
    data["is_read"] = bool(data["is_read"])
    return data


def upsert_notification(dedupe_key, condition_signature, title, description, severity, related_item=""):
    """Insert a notification unless an equivalent active/already-logged alert exists.

    Deduplication rules:
    - If an unread notification with the same dedupe_key exists: never insert a duplicate;
      update its description/signature in place if the condition intensified while unread.
    - If only read notifications exist for dedupe_key: only insert a new alert when
      condition_signature differs from the most recent logged alert for that dedupe_key.
    """
    init_db()
    conn = get_connection()
    try:
        with conn:
            unread_row = conn.execute(
                """
                SELECT id, condition_signature
                FROM notifications
                WHERE dedupe_key = ? AND is_read = 0
                ORDER BY id DESC
                LIMIT 1
                """,
                (dedupe_key,),
            ).fetchone()

            if unread_row is not None:
                if unread_row["condition_signature"] != condition_signature:
                    conn.execute(
                        """
                        UPDATE notifications
                        SET condition_signature = ?, title = ?, description = ?,
                            severity = ?, related_item = ?
                        WHERE id = ?
                        """,
                        (
                            condition_signature,
                            title,
                            description,
                            severity,
                            related_item,
                            int(unread_row["id"]),
                        ),
                    )
                return None

            latest_row = conn.execute(
                """
                SELECT id, condition_signature
                FROM notifications
                WHERE dedupe_key = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (dedupe_key,),
            ).fetchone()

            if latest_row is not None and latest_row["condition_signature"] == condition_signature:
                return None

            cursor = conn.execute(
                """
                INSERT INTO notifications (
                    dedupe_key, condition_signature, title, description,
                    severity, related_item, is_read
                )
                VALUES (?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    dedupe_key,
                    condition_signature,
                    title,
                    description,
                    severity,
                    related_item,
                ),
            )
            new_row = conn.execute(
                """
                SELECT id, dedupe_key, condition_signature, title, description,
                       severity, related_item, is_read, created_at, read_at
                FROM notifications
                WHERE id = ?
                """,
                (cursor.lastrowid,),
            ).fetchone()
            return _hydrate_notification_row(new_row) if new_row is not None else None
    finally:
        conn.close()


def get_all_notifications(limit=50):
    """Retrieve stored notifications ordered newest first."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT id, dedupe_key, condition_signature, title, description,
                   severity, related_item, is_read, created_at, read_at
            FROM notifications
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        return [_hydrate_notification_row(row) for row in rows]
    finally:
        conn.close()


def get_unread_notification_count():
    """Return total unread notification count."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM notifications WHERE is_read = 0"
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0
    finally:
        conn.close()


def mark_notification_read(notification_id):
    """Mark one notification as read in SQLite."""
    if isinstance(notification_id, bool):
        return None
    try:
        numeric_id = int(notification_id)
    except (TypeError, ValueError):
        return None
    if numeric_id <= 0:
        return None

    conn = get_connection()
    try:
        with conn:
            existing = conn.execute(
                "SELECT id FROM notifications WHERE id = ?",
                (numeric_id,),
            ).fetchone()
            if existing is None:
                return None
            conn.execute(
                """
                UPDATE notifications
                SET is_read = 1, read_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (numeric_id,),
            )
        row = conn.execute(
            """
            SELECT id, dedupe_key, condition_signature, title, description,
                   severity, related_item, is_read, created_at, read_at
            FROM notifications
            WHERE id = ?
            """,
            (numeric_id,),
        ).fetchone()
        return _hydrate_notification_row(row) if row is not None else None
    finally:
        conn.close()


def mark_all_notifications_read():
    """Mark all unread notifications as read in SQLite and return count updated."""
    conn = get_connection()
    try:
        with conn:
            cursor = conn.execute(
                """
                UPDATE notifications
                SET is_read = 1, read_at = CURRENT_TIMESTAMP
                WHERE is_read = 0
                """
            )
            return int(cursor.rowcount)
    finally:
        conn.close()


def _hydrate_insight_history_row(row, include_details=True):
    """Convert an insight_history SQLite row into a clean dictionary."""
    data = dict(row)
    data["id"] = int(data["id"])
    raw_json = data.pop("details_json", "{}")
    if include_details:
        try:
            parsed = json.loads(raw_json or "{}")
            data["details"] = parsed if isinstance(parsed, dict) else {}
        except (TypeError, ValueError):
            data["details"] = {}
    return data


def record_insight_snapshot(
    insight_type,
    title,
    summary,
    details,
    snapshot_signature,
    product_name="",
):
    """Insert an analytical snapshot if it differs from the latest snapshot for that (type, product).

    Preserves all previous history records and avoids duplicate entries on ordinary refreshes.
    """
    cleaned_type = str(insight_type or "").strip()
    cleaned_product = str(product_name or "").strip()
    cleaned_sig = str(snapshot_signature or "").strip()
    details_json = json.dumps(details if isinstance(details, dict) else {})

    init_db()
    conn = get_connection()
    try:
        with conn:
            latest = conn.execute(
                """
                SELECT id, snapshot_signature
                FROM insight_history
                WHERE insight_type = ? AND product_name = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (cleaned_type, cleaned_product),
            ).fetchone()

            if latest is not None and latest["snapshot_signature"] == cleaned_sig:
                return None

            cursor = conn.execute(
                """
                INSERT INTO insight_history (
                    insight_type, product_name, title, summary,
                    details_json, snapshot_signature
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    cleaned_type,
                    cleaned_product,
                    str(title),
                    str(summary),
                    details_json,
                    cleaned_sig,
                ),
            )
            row = conn.execute(
                """
                SELECT id, insight_type, product_name, title, summary,
                       details_json, snapshot_signature, created_at
                FROM insight_history
                WHERE id = ?
                """,
                (cursor.lastrowid,),
            ).fetchone()
            return _hydrate_insight_history_row(row, include_details=True) if row is not None else None
    finally:
        conn.close()


def count_insight_history():
    """Return total stored insight history snapshot count regardless of active filters."""
    init_db()
    conn = get_connection()
    try:
        row = conn.execute("SELECT COUNT(*) FROM insight_history").fetchone()
        return int(row[0]) if row is not None else 0
    finally:
        conn.close()


def query_insight_history(
    insight_type=None,
    product=None,
    search=None,
    start_date=None,
    end_date=None,
    limit=100,
    matching_types=None,
):
    """Retrieve and filter insight history records newest first."""
    clauses = []
    params = []

    if isinstance(insight_type, str) and insight_type.strip() and insight_type.strip().lower() != "all":
        clauses.append("insight_type = ?")
        params.append(insight_type.strip())

    if isinstance(product, str) and product.strip():
        clauses.append("LOWER(product_name) LIKE ?")
        params.append(f"%{product.strip().lower()}%")

    if isinstance(search, str) and search.strip():
        like = f"%{search.strip().lower()}%"
        search_parts = [
            "LOWER(title) LIKE ?",
            "LOWER(summary) LIKE ?",
            "LOWER(product_name) LIKE ?",
            "LOWER(insight_type) LIKE ?",
        ]
        search_params = [like, like, like, like]
        extra_types = [str(t).strip() for t in (matching_types or []) if str(t).strip()]
        if extra_types:
            placeholders = ", ".join("?" for _ in extra_types)
            search_parts.append(f"insight_type IN ({placeholders})")
            search_params.extend(extra_types)
        clauses.append("(" + " OR ".join(search_parts) + ")")
        params.extend(search_params)

    if isinstance(start_date, str) and start_date.strip():
        clauses.append("DATE(created_at) >= ?")
        params.append(start_date.strip())

    if isinstance(end_date, str) and end_date.strip():
        clauses.append("DATE(created_at) <= ?")
        params.append(end_date.strip())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    safe_limit = max(1, min(250, int(limit or 100)))
    params.append(safe_limit)

    conn = get_connection()
    try:
        rows = conn.execute(
            f"""
            SELECT id, insight_type, product_name, title, summary,
                   details_json, snapshot_signature, created_at
            FROM insight_history
            {where_sql}
            ORDER BY id DESC
            LIMIT ?
            """,
            tuple(params),
        ).fetchall()
        return [_hydrate_insight_history_row(row, include_details=False) for row in rows]
    finally:
        conn.close()


def get_insight_history_by_id(history_id):
    """Retrieve one full insight history record (with parsed details) by ID."""
    if isinstance(history_id, bool):
        return None
    try:
        numeric_id = int(history_id)
    except (TypeError, ValueError):
        return None
    if numeric_id <= 0:
        return None

    conn = get_connection()
    try:
        row = conn.execute(
            """
            SELECT id, insight_type, product_name, title, summary,
                   details_json, snapshot_signature, created_at
            FROM insight_history
            WHERE id = ?
            """,
            (numeric_id,),
        ).fetchone()
        return _hydrate_insight_history_row(row, include_details=True) if row is not None else None
    finally:
        conn.close()


def clear_demo_sandbox_tables():
    """Safely wipe and reinitialize only the isolated demo_sandbox.db tables.

    Never connects to or deletes anything from the real product_manager.db file.
    """
    with use_demo_sandbox(True):
        init_db()
        conn = get_connection()
        try:
            with conn:
                conn.execute("DELETE FROM insight_history")
                conn.execute("DELETE FROM notifications")
                conn.execute("DELETE FROM roadmap_items")
                conn.execute("DELETE FROM feedback")
                conn.execute("DELETE FROM products")
                conn.execute("DELETE FROM sqlite_sequence WHERE name IN ('insight_history', 'notifications', 'roadmap_items', 'feedback', 'products')")
        finally:
            conn.close()
        init_db()


if __name__ == "__main__":
    init_db()
    print(f"Database initialized at: {DB_PATH}")
