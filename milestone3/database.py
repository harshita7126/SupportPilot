"""
SupportPilot Milestone 3 - SQLite Persistence Layer
---------------------------------------------------
Dedicated SQLite database for Milestone 3 multi-agent workflows, storing
diagnosis outputs, retrieval metrics, validation confidence, Jira/Email results,
integration mode, and timestamped agent execution logs.
"""

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_PATH = os.path.join(BASE_DIR, "supportpilot_m3.db")


def get_connection():
    conn = sqlite3.connect(DATABASE_PATH, timeout=10)
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    return conn


@contextmanager
def get_db(row_factory=None):
    conn = get_connection()
    if row_factory:
        conn.row_factory = row_factory
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """Initialize Milestone 3 SQLite tables and indexes automatically."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS m3_tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                description TEXT NOT NULL,
                user_email TEXT,
                diagnosis_category TEXT NOT NULL,
                diagnosis_confidence REAL NOT NULL,
                retrieved_article TEXT,
                retrieval_similarity REAL NOT NULL,
                resolution_steps_json TEXT NOT NULL,
                final_confidence REAL NOT NULL,
                resolution_status TEXT NOT NULL,
                jira_ticket_key TEXT,
                email_status TEXT,
                integration_mode TEXT NOT NULL,
                agent_logs_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_m3_status ON m3_tickets(resolution_status)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_m3_category ON m3_tickets(diagnosis_category)")


def _safe_json_loads(raw, default):
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return default


def _parse_row(row):
    if row is None:
        return None
    item = dict(row)
    item["ticket_code"] = f"#M3-{item['id']:04d}"
    item["resolution_steps"] = _safe_json_loads(item.get("resolution_steps_json"), [])
    item["agent_logs"] = _safe_json_loads(item.get("agent_logs_json"), [])
    return item


def insert_ticket(record):
    """Insert a processed Milestone 3 ticket and return its new integer ID."""
    init_db()
    created_at = record.get("created_at") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    steps_json = json.dumps(record.get("resolution_steps") or [])
    logs_json = json.dumps(record.get("agent_logs") or [])

    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO m3_tickets (
                description,
                user_email,
                diagnosis_category,
                diagnosis_confidence,
                retrieved_article,
                retrieval_similarity,
                resolution_steps_json,
                final_confidence,
                resolution_status,
                jira_ticket_key,
                email_status,
                integration_mode,
                agent_logs_json,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["description"],
                record.get("user_email"),
                record["diagnosis_category"],
                float(record["diagnosis_confidence"]),
                record.get("retrieved_article"),
                float(record["retrieval_similarity"]),
                steps_json,
                float(record["final_confidence"]),
                record["resolution_status"],
                record.get("jira_ticket_key"),
                record.get("email_status"),
                record.get("integration_mode", "demo"),
                logs_json,
                created_at,
            ),
        )
        return cursor.lastrowid


def get_all_tickets(limit=None):
    """Retrieve stored Milestone 3 ticket history ordered newest first."""
    init_db()
    with get_db(row_factory=sqlite3.Row) as conn:
        cursor = conn.cursor()
        if limit is not None:
            cursor.execute("SELECT * FROM m3_tickets ORDER BY id DESC LIMIT ?", (int(limit),))
        else:
            cursor.execute("SELECT * FROM m3_tickets ORDER BY id DESC")
        return [_parse_row(r) for r in cursor.fetchall()]


def get_ticket_by_id(ticket_id):
    """Retrieve a single Milestone 3 ticket by integer ID."""
    init_db()
    with get_db(row_factory=sqlite3.Row) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM m3_tickets WHERE id = ?", (int(ticket_id),))
        return _parse_row(cursor.fetchone())


def get_dashboard_stats():
    """Compute real integration & resolution counters directly from SQLite."""
    init_db()
    with get_db(row_factory=sqlite3.Row) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT
                COUNT(*) AS total_tickets,
                SUM(CASE WHEN resolution_status = 'AUTO_RESOLVE' THEN 1 ELSE 0 END) AS auto_resolved_count,
                SUM(CASE WHEN resolution_status = 'ESCALATE' THEN 1 ELSE 0 END) AS escalated_count,
                SUM(CASE WHEN jira_ticket_key IS NOT NULL AND TRIM(jira_ticket_key) != '' THEN 1 ELSE 0 END) AS jira_issues_count,
                SUM(CASE WHEN email_status IN ('Sent', 'Simulated (Demo Mode)') THEN 1 ELSE 0 END) AS emails_count,
                AVG(final_confidence) AS avg_confidence
            FROM m3_tickets
        """)
        row = cursor.fetchone()

    total = (row["total_tickets"] or 0) if row else 0
    return {
        "total_tickets": total,
        "auto_resolved_count": (row["auto_resolved_count"] or 0) if row else 0,
        "escalated_count": (row["escalated_count"] or 0) if row else 0,
        "jira_issues_count": (row["jira_issues_count"] or 0) if row else 0,
        "emails_count": (row["emails_count"] or 0) if row else 0,
        "avg_confidence": round(float(row["avg_confidence"]), 2) if (row and row["avg_confidence"] is not None) else None,
    }


# Ensure SQLite schema exists on import
init_db()
