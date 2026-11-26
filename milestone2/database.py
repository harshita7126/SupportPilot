"""
SupportPilot - SQLite Database Module (Milestone 2)
---------------------------------------------------
Manages SQLite persistence for submitted IT support tickets, including
safe schema migration for Milestone 1 (`processing_time_ms`) and Milestone 2
RAG columns (`resolution_text`, `retrieved_kb_json`, `rag_status`, `rag_response_time_ms`),
plus real-time dashboard analytics.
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
    Enables Write-Ahead Logging (WAL) and synchronous=NORMAL to drastically
    speed up concurrent reads and disk write transactions.
    """
    connection = sqlite3.connect(DATABASE_NAME, timeout=10)
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = NORMAL")
    return connection


@contextmanager
def get_db(row_factory=None):
    """
    Context manager for SQLite connections that guarantees:
    - Automatic commit on successful completion
    - Automatic rollback if an exception occurs
    - Deterministic connection closing to prevent connection leaks
    """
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
    Create the tickets table if it does not exist, safely migrate
    existing databases by adding missing Milestone 1 / Milestone 2 columns,
    and create performance indexes for high-speed dashboard analytics.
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
                confidence REAL,
                severity TEXT,
                priority TEXT,
                processing_time_ms REAL,
                resolution_text TEXT,
                retrieved_kb_json TEXT,
                rag_status TEXT,
                rag_response_time_ms REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Safe schema migration for existing tickets.db without overwriting existing data
        cursor.execute("PRAGMA table_info(tickets)")
        existing_columns = {row[1] for row in cursor.fetchall()}

        migrations = {
            "processing_time_ms": "REAL",
            "resolution_text": "TEXT",
            "retrieved_kb_json": "TEXT",
            "rag_status": "TEXT",
            "rag_response_time_ms": "REAL",
        }
        for col_name, col_type in migrations.items():
            if col_name not in existing_columns:
                cursor.execute(f"ALTER TABLE tickets ADD COLUMN {col_name} {col_type}")

        # Performance indexes for GROUP BY and aggregation queries on dashboard load
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_category ON tickets(category)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_severity ON tickets(severity)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_priority ON tickets(priority)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_processing_time ON tickets(processing_time_ms)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_rag_status ON tickets(rag_status)")


def save_ticket(ticket_data):
    """Insert a processed ticket record (M1 + M2 RAG) into SQLite and return its new ID."""
    retrieved_kb = ticket_data.get("retrieved_kb_json")
    if isinstance(retrieved_kb, (list, dict)):
        retrieved_kb = json.dumps(retrieved_kb)

    with get_db() as connection:
        cursor = connection.cursor()
        cursor.execute("""
            INSERT INTO tickets (
                employee_name, employee_email, employee_id,
                department, title, description, category,
                confidence, severity, priority, processing_time_ms,
                resolution_text, retrieved_kb_json, rag_status, rag_response_time_ms
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            ticket_data["employee_name"],
            ticket_data["employee_email"],
            ticket_data["employee_id"],
            ticket_data["department"],
            ticket_data["title"],
            ticket_data["description"],
            ticket_data["category"],
            ticket_data["confidence"],
            ticket_data["severity"],
            ticket_data["priority"],
            ticket_data.get("processing_time_ms"),
            ticket_data.get("resolution_text"),
            retrieved_kb,
            ticket_data.get("rag_status"),
            ticket_data.get("rag_response_time_ms"),
        ))
        return cursor.lastrowid


def _parse_ticket_row(row):
    """Convert a sqlite3.Row into a template/JSON-friendly dictionary."""
    if row is None:
        return None
    item = dict(row)
    raw_kb = item.get("retrieved_kb_json")
    if raw_kb:
        try:
            item["retrieved_kb"] = json.loads(raw_kb)
        except (ValueError, TypeError):
            item["retrieved_kb"] = []
    else:
        item["retrieved_kb"] = []
    return item


def get_all_tickets():
    """Return all submitted tickets ordered by newest first."""
    with get_db(row_factory=sqlite3.Row) as connection:
        cursor = connection.cursor()
        cursor.execute("SELECT * FROM tickets ORDER BY id DESC")
        return cursor.fetchall()


def get_ticket_by_id(ticket_id):
    """Return a single ticket as a dictionary (with parsed `retrieved_kb`), or None."""
    with get_db(row_factory=sqlite3.Row) as connection:
        cursor = connection.cursor()
        cursor.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,))
        row = cursor.fetchone()
        return _parse_ticket_row(row)


def get_dashboard_stats():
    """
    Compute real dashboard analytics from the SQLite tickets table.
    Includes Milestone 1 classification/timing stats and Milestone 2 RAG coverage/confidence.
    """
    with get_db() as connection:
        cursor = connection.cursor()

        # Combined aggregation query for total tickets, M1 timing, and M2 RAG timing
        cursor.execute("""
            SELECT
                COUNT(*),
                AVG(processing_time_ms),
                COUNT(processing_time_ms),
                AVG(rag_response_time_ms),
                COUNT(rag_status),
                SUM(CASE WHEN rag_status = 'RESOLVED_WITH_KB' THEN 1 ELSE 0 END)
            FROM tickets
        """)
        (
            total_tickets,
            avg_time,
            measured_count,
            avg_rag_time,
            kb_evaluated_count,
            kb_resolved_count,
        ) = cursor.fetchone()

        total_tickets = total_tickets or 0
        measured_count = measured_count or 0
        kb_evaluated_count = kb_evaluated_count or 0
        kb_resolved_count = kb_resolved_count or 0

        avg_processing_time_ms = round(avg_time, 2) if avg_time is not None else None
        avg_rag_time_ms = round(avg_rag_time, 2) if avg_rag_time is not None else None
        kb_coverage_rate = (
            round((kb_resolved_count * 100.0) / kb_evaluated_count, 1)
            if kb_evaluated_count > 0
            else None
        )

        # Compute real average top-KB retrieval confidence across resolved tickets
        cursor.execute("""
            SELECT retrieved_kb_json
            FROM tickets
            WHERE rag_status = 'RESOLVED_WITH_KB' AND retrieved_kb_json IS NOT NULL
        """)
        top_scores = []
        for (raw_json,) in cursor.fetchall():
            try:
                docs = json.loads(raw_json)
                if docs and isinstance(docs, list) and "relevance_pct" in docs[0]:
                    top_scores.append(float(docs[0]["relevance_pct"]))
            except (ValueError, TypeError, KeyError):
                continue

        avg_retrieval_confidence = (
            round(sum(top_scores) / len(top_scores), 1) if top_scores else None
        )

        # Category counts (ensure all 5 core categories are always present)
        category_counts = {cat: 0 for cat in CATEGORIES}
        cursor.execute("SELECT category, COUNT(*) FROM tickets GROUP BY category")
        for category, count in cursor.fetchall():
            if category in category_counts:
                category_counts[category] = count
            else:
                category_counts[category or "Unknown"] = count

        # Severity counts
        severity_counts = {sev: 0 for sev in SEVERITIES}
        cursor.execute("SELECT severity, COUNT(*) FROM tickets GROUP BY severity")
        for severity, count in cursor.fetchall():
            if severity in severity_counts:
                severity_counts[severity] = count

        # Priority distribution
        priority_counts = {prio: 0 for prio in PRIORITIES}
        cursor.execute("SELECT priority, COUNT(*) FROM tickets GROUP BY priority")
        for priority, count in cursor.fetchall():
            if priority in priority_counts:
                priority_counts[priority] = count

    return {
        "total_tickets": total_tickets,
        "category_counts": category_counts,
        "severity_counts": severity_counts,
        "priority_counts": priority_counts,
        "avg_processing_time_ms": avg_processing_time_ms,
        "measured_tickets_count": measured_count,
        "kb_evaluated_count": kb_evaluated_count,
        "kb_resolved_count": kb_resolved_count,
        "kb_coverage_rate": kb_coverage_rate,
        "avg_rag_time_ms": avg_rag_time_ms,
        "avg_retrieval_confidence": avg_retrieval_confidence,
    }


create_table()
