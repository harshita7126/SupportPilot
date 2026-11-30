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
from datetime import datetime, timedelta, timezone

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
                source_type TEXT DEFAULT 'user_submission',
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
            "source_type": "TEXT DEFAULT 'user_submission'",
        }
        for col_name, col_type in migrations.items():
            if col_name not in existing_columns:
                cursor.execute(f"ALTER TABLE tickets ADD COLUMN {col_name} {col_type}")

        # Backfill source_type for existing Kaggle-seeded rows
        cursor.execute("""
            UPDATE tickets
            SET source_type = 'kaggle_import'
            WHERE employee_id LIKE 'KGL-%' AND (source_type IS NULL OR source_type = 'user_submission')
        """)

        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_category ON tickets(category)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_severity ON tickets(severity)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_priority ON tickets(priority)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_rag_status ON tickets(rag_status)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_feedback_status ON tickets(feedback_status)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_source_type ON tickets(source_type)")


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
                resolution_feedback, feedback_status, source_type
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            ticket_data.get("source_type", "user_submission"),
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


def _format_local_timestamp(ts_str):
    """Convert SQLite UTC timestamp ('YYYY-MM-DD HH:MM:SS') to local display format."""
    if not ts_str:
        return ""
    try:
        dt_utc = datetime.strptime(str(ts_str)[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        return dt_utc.astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return str(ts_str)


def _parse_ticket_row(row):
    """Convert a sqlite3.Row into a template/JSON-friendly dictionary."""
    if row is None:
        return None
    item = dict(row)
    fb = item.get("feedback_status") or item.get("resolution_feedback") or "Pending"
    item["feedback_status"] = fb
    item["resolution_feedback"] = fb
    item["display_status"] = "Resolved" if fb == "Solved" else ("Escalated" if fb == "Escalated" else "Pending")
    src = item.get("source_type") or ("kaggle_import" if str(item.get("employee_id", "")).startswith("KGL-") else "user_submission")
    item["source_type"] = src
    item["source_label"] = "Imported dataset record" if src == "kaggle_import" else "Submitted through SupportPilot"
    item["ticket_code"] = f"#T-2026-{item['id']:04d}"
    local_ts = _format_local_timestamp(item.get("created_at"))
    item["created_at_local"] = f"Imported on {local_ts}" if src == "kaggle_import" else local_ts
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


RANGE_DELTAS = {
    "24h": "-24 hours",
    "7d": "-7 days",
    "30d": "-30 days",
    "all": None,
}

RANGE_LABELS = {
    "24h": "Last 24 Hours",
    "7d": "Last 7 Days",
    "30d": "Last 30 Days",
    "all": "All Time",
}


def get_dashboard_stats(time_range="all", include_imported=False):
    """
    Compute real dashboard analytics from SQLite for the selected `time_range`
    ('24h', '7d', '30d', or 'all') using parameterized SQL queries.

    By default (`include_imported=False`), operational metrics and 24h activity
    count only live user-submitted tickets (`source_type != 'kaggle_import'`)
    so imported historical Kaggle examples are never presented as newly received
    operational tickets. When `include_imported=True`, imported records are included
    and counted transparently.
    """
    if time_range not in RANGE_DELTAS:
        time_range = "all"

    delta_expr = RANGE_DELTAS[time_range]
    conditions = []
    params = []
    if delta_expr:
        conditions.append("created_at >= datetime('now', ?)")
        params.append(delta_expr)
    if not include_imported:
        conditions.append("COALESCE(source_type, 'user_submission') != 'kaggle_import'")

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    params_tuple = tuple(params)

    with get_db(row_factory=sqlite3.Row) as connection:
        cursor = connection.cursor()

        # Separate population totals
        cursor.execute("""
            SELECT
                COUNT(*),
                SUM(CASE WHEN COALESCE(source_type, 'user_submission') = 'kaggle_import' THEN 1 ELSE 0 END),
                SUM(CASE WHEN COALESCE(source_type, 'user_submission') != 'kaggle_import' THEN 1 ELSE 0 END)
            FROM tickets
        """)
        all_time_total, imported_total, all_time_user_total = cursor.fetchone()
        all_time_total = all_time_total or 0
        imported_total = imported_total or 0
        all_time_user_total = all_time_user_total or 0

        # Period KPIs
        cursor.execute(
            f"""
            SELECT
                COUNT(*),
                AVG(COALESCE(processing_time_ms, 0) + COALESCE(rag_response_time_ms, 0)),
                SUM(CASE WHEN COALESCE(feedback_status, resolution_feedback, 'Pending') = 'Solved' THEN 1 ELSE 0 END),
                SUM(CASE WHEN COALESCE(feedback_status, resolution_feedback, 'Pending') = 'Escalated' THEN 1 ELSE 0 END),
                SUM(CASE WHEN COALESCE(feedback_status, resolution_feedback, 'Pending') NOT IN ('Solved', 'Escalated') THEN 1 ELSE 0 END)
            FROM tickets
            {where_clause}
            """,
            params_tuple,
        )
        total_tickets, avg_total_ms, solved_count, escalated_count, pending_count = cursor.fetchone()

        total_tickets = total_tickets or 0
        solved_count = solved_count or 0
        escalated_count = escalated_count or 0
        pending_count = pending_count or 0

        avg_processing_time_ms = round(avg_total_ms, 2) if (total_tickets > 0 and avg_total_ms is not None) else None
        resolution_rate = round((solved_count * 100.0) / total_tickets, 1) if total_tickets > 0 else 0.0

        # Category counts for period
        category_counts = {cat: 0 for cat in CATEGORIES}
        cursor.execute(
            f"SELECT category, COUNT(*) FROM tickets {where_clause} GROUP BY category",
            params_tuple,
        )
        for category, count in cursor.fetchall():
            if category in category_counts:
                category_counts[category] = count
            else:
                category_counts[category or "Unknown"] = count

        # Priority counts for period
        priority_counts = {prio: 0 for prio in PRIORITIES}
        cursor.execute(
            f"SELECT priority, COUNT(*) FROM tickets {where_clause} GROUP BY priority",
            params_tuple,
        )
        for priority, count in cursor.fetchall():
            if priority in priority_counts:
                priority_counts[priority] = count

        # Average measured processing time (M1 + RAG, ms) by category for period
        category_avg_processing_ms = {cat: None for cat in CATEGORIES}
        proc_where = (
            f"{where_clause} AND processing_time_ms IS NOT NULL"
            if where_clause
            else "WHERE processing_time_ms IS NOT NULL"
        )
        cursor.execute(
            f"""
            SELECT category, AVG(processing_time_ms + COALESCE(rag_response_time_ms, 0))
            FROM tickets
            {proc_where}
            GROUP BY category
            """,
            params_tuple,
        )
        for category, avg_ms in cursor.fetchall():
            if category in category_avg_processing_ms and avg_ms is not None and avg_ms >= 0:
                category_avg_processing_ms[category] = round(avg_ms, 2)

        # Recent 5 ticket activities for the selected period & population
        cursor.execute(
            f"SELECT id, title, category, priority, feedback_status, resolution_feedback, source_type, employee_id, created_at FROM tickets {where_clause} ORDER BY id DESC LIMIT 5",
            params_tuple,
        )
        recent_activity = []
        for row in cursor.fetchall():
            fb = row["feedback_status"] or row["resolution_feedback"] or "Pending"
            d_status = "Resolved" if fb == "Solved" else ("Escalated" if fb == "Escalated" else "Pending")
            src = row["source_type"] or ("kaggle_import" if str(row["employee_id"] or "").startswith("KGL-") else "user_submission")
            recent_activity.append({
                "id": row["id"],
                "ticket_code": f"#T-2026-{row['id']:04d}",
                "title": row["title"],
                "category": row["category"],
                "priority": row["priority"] or "P3",
                "display_status": d_status,
                "source_type": src,
                "source_label": "Imported dataset record" if src == "kaggle_import" else "Submitted through SupportPilot",
                "created_at_local": f"Imported on {_format_local_timestamp(row['created_at'])}" if src == "kaggle_import" else _format_local_timestamp(row["created_at"]),
            })

        # Hourly Ticket Activity — Last 24 Hours (live user submissions only; imported records lack original timestamps)
        now_local = datetime.now().astimezone().replace(minute=0, second=0, microsecond=0)
        hour_buckets = [(now_local - timedelta(hours=i)) for i in range(23, -1, -1)]
        hourly_map = {b.strftime("%Y-%m-%d %H"): 0 for b in hour_buckets}

        cursor.execute(
            "SELECT created_at FROM tickets WHERE created_at >= datetime('now', '-24 hours') "
            "AND COALESCE(source_type, 'user_submission') != 'kaggle_import'"
        )
        for (ts_str,) in cursor.fetchall():
            if not ts_str:
                continue
            try:
                dt_utc = datetime.strptime(str(ts_str)[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
                key = dt_utc.astimezone().strftime("%Y-%m-%d %H")
                if key in hourly_map:
                    hourly_map[key] += 1
            except ValueError:
                continue

        hourly_labels = [b.strftime("%H:00") for b in hour_buckets]
        hourly_counts = [hourly_map[b.strftime("%Y-%m-%d %H")] for b in hour_buckets]

        # Ticket Volume Over Time for Analytics (live user submissions only; never plot import timestamps)
        if time_range == "24h":
            volume_labels = hourly_labels
            volume_counts = hourly_counts
        else:
            vol_conditions = ["COALESCE(source_type, 'user_submission') != 'kaggle_import'"]
            vol_params = []
            if delta_expr:
                vol_conditions.append("created_at >= datetime('now', ?)")
                vol_params.append(delta_expr)
            vol_where = "WHERE " + " AND ".join(vol_conditions)
            cursor.execute(
                f"SELECT created_at FROM tickets {vol_where} ORDER BY created_at ASC",
                tuple(vol_params),
            )
            daily_map = {}
            for (ts_str,) in cursor.fetchall():
                if not ts_str:
                    continue
                try:
                    dt_utc = datetime.strptime(str(ts_str)[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
                    day_key = dt_utc.astimezone().strftime("%Y-%m-%d")
                    daily_map[day_key] = daily_map.get(day_key, 0) + 1
                except ValueError:
                    continue
            volume_labels = list(daily_map.keys())
            volume_counts = list(daily_map.values())

    return {
        "time_range": time_range,
        "range_label": RANGE_LABELS[time_range],
        "include_imported": include_imported,
        "all_time_total": all_time_total,
        "imported_total": imported_total,
        "all_time_user_total": all_time_user_total,
        "total_tickets": total_tickets,
        "solved_count": solved_count,
        "ai_resolved_count": solved_count,
        "escalated_count": escalated_count,
        "pending_count": pending_count,
        "resolution_rate": resolution_rate,
        "avg_processing_time_ms": avg_processing_time_ms,
        "category_counts": category_counts,
        "priority_counts": priority_counts,
        "category_avg_processing_ms": category_avg_processing_ms,
        "recent_activity": recent_activity,
        "hourly_labels": hourly_labels,
        "hourly_counts": hourly_counts,
        "volume_labels": volume_labels,
        "volume_counts": volume_counts,
    }


create_table()
