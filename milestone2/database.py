"""
SupportPilot - SQLite Database Module (Milestone 2)
---------------------------------------------------
Manages SQLite persistence for submitted IT support tickets, including
safe schema migration for Milestone 2 RAG structured outputs, stage timings,
augmented context, and Human-in-the-Loop feedback status.
"""

import json
import os
import sqlite3
from contextlib import contextmanager

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_NAME = os.path.join(BASE_DIR, "tickets.db")

CATEGORIES = ["Network", "VPN", "Password", "Software", "Hardware"]
SEVERITIES = ["Critical", "High", "Medium", "Low"]
PRIORITIES = ["P1", "P2", "P3", "P4"]


def get_connection():
    """
    Create and return an optimized SQLite connection to tickets.db.
    Enables Write-Ahead Logging (WAL) and synchronous=NORMAL for fast disk writes.
    """
    connection = sqlite3.connect(DATABASE_NAME, timeout=10)
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = NORMAL")
    return connection


@contextmanager
def get_db(row_factory=None):
    """Context manager for SQLite connections with auto-commit, rollback, and close."""
    connection = get_connection()
    if row_factory:
        connection.row_factory = row_factory
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def create_table():
    """
    Create the tickets table if needed, safely migrate existing columns,
    and create performance indexes.
    """
    with get_db() as connection:
        cursor = connection.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                employee_name TEXT,
                employee_email TEXT,
                employee_id TEXT,
                department TEXT,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                category TEXT NOT NULL,
                category_auto INTEGER DEFAULT 1,
                confidence REAL,
                severity TEXT,
                priority TEXT,
                processing_time_ms REAL,
                resolution_text TEXT,
                resolution_json TEXT,
                retrieved_kb_json TEXT,
                stage_timings_json TEXT,
                augmented_context TEXT,
                keywords_json TEXT,
                search_query TEXT,
                rag_status TEXT,
                rag_response_time_ms REAL,
                resolution_feedback TEXT DEFAULT 'Pending',
                feedback_status TEXT DEFAULT 'Pending',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        cursor.execute("PRAGMA table_info(tickets)")
        existing_columns = {row[1] for row in cursor.fetchall()}

        migrations = {
            "category_auto": "INTEGER DEFAULT 1",
            "processing_time_ms": "REAL",
            "resolution_text": "TEXT",
            "resolution_json": "TEXT",
            "retrieved_kb_json": "TEXT",
            "stage_timings_json": "TEXT",
            "augmented_context": "TEXT",
            "keywords_json": "TEXT",
            "search_query": "TEXT",
            "rag_status": "TEXT",
            "rag_response_time_ms": "REAL",
            "resolution_feedback": "TEXT DEFAULT 'Pending'",
            "feedback_status": "TEXT DEFAULT 'Pending'",
        }
        for col_name, col_type in migrations.items():
            if col_name not in existing_columns:
                cursor.execute(f"ALTER TABLE tickets ADD COLUMN {col_name} {col_type}")

        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_category ON tickets(category)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_severity ON tickets(severity)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_priority ON tickets(priority)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_rag_status ON tickets(rag_status)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_feedback_status ON tickets(feedback_status)")


def clear_legacy_tickets():
    """Remove old pre-Milestone 2 rows (missing stage_timings_json) during setup."""
    with get_db() as connection:
        cursor = connection.cursor()
        cursor.execute(
            "DELETE FROM tickets WHERE stage_timings_json IS NULL OR rag_status IS NULL"
        )
        return cursor.rowcount


def clear_all_tickets():
    """Delete all tickets and reset AUTOINCREMENT sequence for a clean demo reset."""
    with get_db() as connection:
        cursor = connection.cursor()
        cursor.execute("DELETE FROM tickets")
        cursor.execute("DELETE FROM sqlite_sequence WHERE name = 'tickets'")


def save_ticket(ticket_data):
    """Insert a processed ticket record (M1 + M2 RAG) into SQLite and return its new ID."""
    def _to_json(val):
        if val is None:
            return None
        return val if isinstance(val, str) else json.dumps(val)

    fb = ticket_data.get("feedback_status") or ticket_data.get("resolution_feedback") or "Pending"

    with get_db() as connection:
        cursor = connection.cursor()
        cursor.execute("""
            INSERT INTO tickets (
                employee_name, employee_email, employee_id,
                department, title, description, category, category_auto,
                confidence, severity, priority, processing_time_ms,
                resolution_text, resolution_json, retrieved_kb_json,
                stage_timings_json, augmented_context, keywords_json,
                search_query, rag_status, rag_response_time_ms,
                resolution_feedback, feedback_status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            ticket_data.get("employee_name", "Helpdesk User"),
            ticket_data.get("employee_email", "user@company.com"),
            ticket_data.get("employee_id", "EMP000"),
            ticket_data.get("department", "IT"),
            ticket_data["title"],
            ticket_data["description"],
            ticket_data["category"],
            1 if ticket_data.get("category_auto", True) else 0,
            ticket_data.get("confidence", 0.0),
            ticket_data.get("severity", "Medium"),
            ticket_data.get("priority", "P3"),
            ticket_data.get("processing_time_ms"),
            ticket_data.get("resolution_text"),
            _to_json(ticket_data.get("resolution_json")),
            _to_json(ticket_data.get("retrieved_kb_json")),
            _to_json(ticket_data.get("stage_timings_json")),
            ticket_data.get("augmented_context"),
            _to_json(ticket_data.get("keywords_json")),
            ticket_data.get("search_query"),
            ticket_data.get("rag_status"),
            ticket_data.get("rag_response_time_ms"),
            fb,
            fb,
        ))
        return cursor.lastrowid


def update_ticket_feedback(ticket_id, status):
    """Update a ticket's feedback_status / resolution_feedback ('Solved' or 'Escalated')."""
    valid_statuses = {"Pending", "Solved", "Escalated"}
    if status not in valid_statuses:
        raise ValueError(f"Invalid feedback status '{status}'.")

    with get_db() as connection:
        cursor = connection.cursor()
        cursor.execute(
            "UPDATE tickets SET feedback_status = ?, resolution_feedback = ? WHERE id = ?",
            (status, status, ticket_id),
        )
        return cursor.rowcount > 0


def _safe_json_loads(raw, default):
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return default


def _parse_ticket_row(row):
    """Convert a sqlite3.Row into a template/JSON-friendly dictionary."""
    if row is None:
        return None
    item = dict(row)
    fb = item.get("feedback_status") or item.get("resolution_feedback") or "Pending"
    item["feedback_status"] = fb
    item["resolution_feedback"] = fb
    item["ticket_code"] = f"#T-2026-{item['id']:04d}"
    item["category_auto"] = bool(item.get("category_auto", 1))
    item["retrieved_kb"] = _safe_json_loads(item.get("retrieved_kb_json"), [])
    item["resolution"] = _safe_json_loads(item.get("resolution_json"), {})
    item["stage_timings"] = _safe_json_loads(item.get("stage_timings_json"), {})
    item["keywords"] = _safe_json_loads(item.get("keywords_json"), [])
    return item


def get_all_tickets():
    """Return all submitted tickets ordered by newest first as parsed dicts."""
    with get_db(row_factory=sqlite3.Row) as connection:
        cursor = connection.cursor()
        cursor.execute("SELECT * FROM tickets ORDER BY id DESC")
        return [_parse_ticket_row(r) for r in cursor.fetchall()]


def get_ticket_by_id(ticket_id):
    """Return a single parsed ticket dictionary, or None."""
    with get_db(row_factory=sqlite3.Row) as connection:
        cursor = connection.cursor()
        cursor.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,))
        return _parse_ticket_row(cursor.fetchone())


def get_dashboard_stats():
    """Compute real dashboard analytics from SQLite."""
    with get_db() as connection:
        cursor = connection.cursor()
        cursor.execute("""
            SELECT
                COUNT(*),
                AVG(COALESCE(processing_time_ms, 0) + COALESCE(rag_response_time_ms, 0)),
                COUNT(rag_status),
                SUM(CASE WHEN rag_status = 'RESOLVED_WITH_KB' THEN 1 ELSE 0 END),
                SUM(CASE WHEN COALESCE(feedback_status, resolution_feedback, 'Pending') = 'Solved' THEN 1 ELSE 0 END),
                SUM(CASE WHEN COALESCE(feedback_status, resolution_feedback, 'Pending') = 'Escalated' OR rag_status = 'INSUFFICIENT_KNOWLEDGE' THEN 1 ELSE 0 END),
                SUM(CASE WHEN rag_status = 'RESOLVED_WITH_KB' AND COALESCE(feedback_status, resolution_feedback, 'Pending') != 'Escalated' THEN 1 ELSE 0 END)
            FROM tickets
        """)
        (
            total_tickets,
            avg_total_ms,
            kb_evaluated_count,
            kb_resolved_count,
            solved_count,
            escalated_count,
            ai_resolved_count,
        ) = cursor.fetchone()

        total_tickets = total_tickets or 0
        kb_evaluated_count = kb_evaluated_count or 0
        kb_resolved_count = kb_resolved_count or 0
        solved_count = solved_count or 0
        escalated_count = escalated_count or 0
        ai_resolved_count = ai_resolved_count or 0

        avg_processing_time_ms = round(avg_total_ms, 2) if (total_tickets > 0 and avg_total_ms is not None) else None
        resolution_rate = (
            round((ai_resolved_count * 100.0) / kb_evaluated_count, 1)
            if kb_evaluated_count > 0
            else None
        )

        # Average top-KB relevance across resolved tickets
        cursor.execute("""
            SELECT retrieved_kb_json
            FROM tickets
            WHERE rag_status = 'RESOLVED_WITH_KB' AND retrieved_kb_json IS NOT NULL
        """)
        top_scores = []
        for (raw_json,) in cursor.fetchall():
            docs = _safe_json_loads(raw_json, [])
            used = [d for d in docs if d.get("used", True)]
            if used and "relevance_pct" in used[0]:
                top_scores.append(float(used[0]["relevance_pct"]))

        avg_retrieval_confidence = (
            round(sum(top_scores) / len(top_scores), 1) if top_scores else None
        )

        category_counts = {cat: 0 for cat in CATEGORIES}
        cursor.execute("SELECT category, COUNT(*) FROM tickets GROUP BY category")
        for category, count in cursor.fetchall():
            if category in category_counts:
                category_counts[category] = count
            else:
                category_counts[category or "Unknown"] = count

        severity_counts = {sev: 0 for sev in SEVERITIES}
        cursor.execute("SELECT severity, COUNT(*) FROM tickets GROUP BY severity")
        for severity, count in cursor.fetchall():
            if severity in severity_counts:
                severity_counts[severity] = count

        priority_counts = {prio: 0 for prio in PRIORITIES}
        cursor.execute("SELECT priority, COUNT(*) FROM tickets GROUP BY priority")
        for priority, count in cursor.fetchall():
            if priority in priority_counts:
                priority_counts[priority] = count

    return {
        "total_tickets": total_tickets,
        "avg_processing_time_ms": avg_processing_time_ms,
        "kb_evaluated_count": kb_evaluated_count,
        "kb_resolved_count": kb_resolved_count,
        "solved_count": solved_count,
        "escalated_count": escalated_count,
        "ai_resolved_count": ai_resolved_count,
        "resolution_rate": resolution_rate,
        "avg_retrieval_confidence": avg_retrieval_confidence,
        "category_counts": category_counts,
        "severity_counts": severity_counts,
        "priority_counts": priority_counts,
    }


create_table()
