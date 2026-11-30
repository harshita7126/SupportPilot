"""
SupportPilot - Main Flask Application (Milestone 2: RAG Resolution Agent)
------------------------------------------------------------------------
Clean IT Helpdesk RAG Workspace combining:
- Milestone 1: Zero-overhead NumPy TF-IDF + Logistic Regression classification
  and rule-based severity/priority assignment.
- Milestone 2: Sub-4ms 4-stage RAG pipeline (Analysis -> Sparse Dot-Product
  Retrieval -> Context Augmentation -> Grounded Resolution) + HITL Feedback.
"""

import os
import time
from dotenv import load_dotenv
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from classifier import classify_ticket
from severity import calculate_severity, calculate_priority
from database import (
    create_table,
    clear_legacy_tickets,
    clear_all_tickets,
    save_ticket,
    get_all_tickets,
    get_ticket_by_id,
    update_ticket_feedback,
    get_dashboard_stats,
)
from rag import get_retriever, run_rag_pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))
app.secret_key = "supportpilot-dev-key"

PRIORITY_TO_SEVERITY = {
    "P1": "Critical",
    "P2": "High",
    "P3": "Medium",
    "P4": "Low",
}

# Initialize SQLite schema, clear pre-Milestone 2 legacy rows, and warm up engines
create_table()
clear_legacy_tickets()
if not get_all_tickets():
    try:
        from prepare_kaggle_data import restore_kaggle_baseline
        restore_kaggle_baseline()
    except Exception as exc:
        print(f"[WARN] Auto-seed baseline skipped: {exc}")
get_retriever()


def _warmup_engines():
    """Run one dummy classification + RAG retrieval at startup to warm NumPy/SciPy buffers."""
    try:
        cls_res = classify_ticket(title="WiFi warmup", description="Corporate WiFi connection slow")
        run_rag_pipeline({
            "title": "WiFi warmup",
            "description": "Corporate WiFi connection slow",
            "category": cls_res["category"],
            "severity": "Medium",
            "priority": "P3",
        })
    except Exception as exc:
        print(f"[WARN] Startup warmup skipped: {exc}")


_warmup_engines()


def _build_stages_for_ticket(ticket_dict):
    """Build 4-stage pipeline checklist with exact per-stage ms timings."""
    if not ticket_dict:
        return []

    timings = ticket_dict.get("stage_timings") or {}
    rag_status = ticket_dict.get("rag_status")
    kb_docs = ticket_dict.get("retrieved_kb") or []
    has_match = rag_status == "RESOLVED_WITH_KB" and any(d.get("used", True) for d in kb_docs)

    return [
        {
            "step": 1,
            "name": "Ticket Analysis & Query Generation",
            "status": "completed",
            "time_ms": timings.get("analysis_ms", 0.0),
        },
        {
            "step": 2,
            "name": "Knowledge Base Retrieval",
            "status": "completed" if has_match else "insufficient",
            "time_ms": timings.get("retrieval_ms", 0.0),
        },
        {
            "step": 3,
            "name": "Context Augmentation",
            "status": "completed" if has_match else "skipped",
            "time_ms": timings.get("augmentation_ms", 0.0),
        },
        {
            "step": 4,
            "name": "Response Generation",
            "status": "completed" if has_match else "fallback",
            "time_ms": timings.get("generation_ms", 0.0),
        },
    ]


@app.route("/")
def home():
    tickets = get_all_tickets()
    time_range = request.args.get("range", "all")
    if time_range not in {"24h", "7d", "30d", "all"}:
        time_range = "all"
    include_imported = request.args.get("include_imported", "0").strip().lower() in {"1", "true", "yes"}
    stats = get_dashboard_stats(time_range=time_range, include_imported=include_imported)

    requested_id = request.args.get("ticket_id", type=int)
    selected_ticket = get_ticket_by_id(requested_id) if requested_id is not None else None
    active_view = request.args.get("view", "")

    if selected_ticket is not None:
        selected_ticket["stages"] = _build_stages_for_ticket(selected_ticket)
        active_view = "agentView"
    elif active_view not in {"overviewView", "agentView", "historyView", "analyticsView"}:
        active_view = "overviewView"

    return render_template(
        "index.html",
        tickets=tickets,
        stats=stats,
        selected_ticket=selected_ticket,
        active_view=active_view,
    )


@app.route("/api/stats")
def api_stats():
    """Return real-time SQLite KPI & chart stats for the requested date range."""
    time_range = request.args.get("range", "all")
    include_imported = request.args.get("include_imported", "0").strip().lower() in {"1", "true", "yes"}
    return jsonify(get_dashboard_stats(time_range=time_range, include_imported=include_imported))


@app.route("/ticket/<int:ticket_id>")
def view_ticket(ticket_id):
    ticket = get_ticket_by_id(ticket_id)
    if ticket is None:
        flash(f"Ticket #{ticket_id} was not found.", "danger")
        return redirect(url_for("home"))
    return redirect(url_for("home", ticket_id=ticket_id))


@app.route("/api/ticket/<int:ticket_id>")
def api_ticket_detail(ticket_id):
    """Return full ticket + RAG analysis details as JSON."""
    ticket = get_ticket_by_id(ticket_id)
    if ticket is None:
        return jsonify({"error": f"Ticket #{ticket_id} not found"}), 404

    ticket["stages"] = _build_stages_for_ticket(ticket)
    return jsonify(ticket)


@app.route("/api/ticket/<int:ticket_id>/feedback", methods=["POST"])
def api_ticket_feedback(ticket_id):
    """Update HITL feedback ('Solved' or 'Escalated') and return refreshed KPI stats."""
    payload = request.get_json(silent=True) or {}
    action = str(payload.get("action", "")).strip().lower()

    action_map = {
        "solved": "Solved",
        "helpful": "Solved",
        "escalate": "Escalated",
        "escalated": "Escalated",
        "not_helpful": "Escalated",
    }
    if action not in action_map:
        return jsonify({"error": "Invalid feedback action."}), 400

    new_status = action_map[action]
    if not update_ticket_feedback(ticket_id, new_status):
        return jsonify({"error": f"Ticket #{ticket_id} not found"}), 404

    time_range = payload.get("range", "all")
    include_imported = bool(payload.get("include_imported", False))
    stats = get_dashboard_stats(time_range=time_range, include_imported=include_imported)
    message = (
        "Ticket marked as Resolved — feedback saved."
        if new_status == "Solved"
        else "Ticket marked as Escalated for human support review."
    )

    return jsonify({
        "ticket_id": ticket_id,
        "feedback_status": new_status,
        "display_status": "Resolved" if new_status == "Solved" else "Escalated",
        "resolution_feedback": new_status,
        "message": message,
        "stats": stats,
    })


@app.route("/submit", methods=["POST"])
def submit_ticket():
    title = request.form.get("title", "").strip()
    description = request.form.get("description", "").strip()
    category_override = request.form.get("category", "").strip()
    priority_override = request.form.get("priority", "").strip()

    if not title or not description:
        flash("Please enter both a ticket title and description.", "danger")
        return redirect(url_for("home"))

    try:
        # Milestone 1: Classification & Severity/Priority (auto-detect unless overridden)
        m1_start = time.perf_counter()
        cls_result = classify_ticket(title=title, description=description)

        if category_override and category_override in {"Network", "VPN", "Password", "Software", "Hardware"}:
            category = category_override
            category_auto = False
            confidence = 100.0
        else:
            category = cls_result["category"]
            category_auto = True
            confidence = cls_result["confidence"]

        if priority_override and priority_override in PRIORITY_TO_SEVERITY:
            priority = priority_override
            severity = PRIORITY_TO_SEVERITY[priority]
        else:
            severity = calculate_severity(description, title=title)
            priority = calculate_priority(severity)

        processing_time_ms = round((time.perf_counter() - m1_start) * 1000, 2)

        # Milestone 2: 4-Stage RAG Pipeline
        rag_result = run_rag_pipeline({
            "title": title,
            "description": description,
            "category": category,
            "severity": severity,
            "priority": priority,
        })

        total_pipeline_ms = round(processing_time_ms + rag_result["rag_response_time_ms"], 2)

        ticket_data = {
            "employee_name": request.form.get("employee_name", "Helpdesk User").strip() or "Helpdesk User",
            "employee_email": request.form.get("employee_email", "user@company.com").strip() or "user@company.com",
            "employee_id": request.form.get("employee_id", "EMP001").strip() or "EMP001",
            "department": request.form.get("department", "IT").strip() or "IT",
            "title": title,
            "description": description,
            "category": category,
            "category_auto": category_auto,
            "confidence": confidence,
            "severity": severity,
            "priority": priority,
            "processing_time_ms": processing_time_ms,
            "resolution_text": rag_result["resolution_text"],
            "resolution_json": rag_result["resolution"],
            "retrieved_kb_json": rag_result["retrieved_docs"],
            "stage_timings_json": rag_result["stage_timings"],
            "augmented_context": rag_result["augmented_context"],
            "keywords_json": rag_result["keywords"],
            "search_query": rag_result["search_query"],
            "rag_status": rag_result["rag_status"],
            "rag_response_time_ms": rag_result["rag_response_time_ms"],
            "feedback_status": "Pending",
            "source_type": "user_submission",
        }

        ticket_id = save_ticket(ticket_data)
        print(
            f"[PERF] Ticket #{ticket_id} | M1: {processing_time_ms:.2f} ms | "
            f"M2 RAG: {rag_result['rag_response_time_ms']:.2f} ms | "
            f"Total: {total_pipeline_ms:.2f} ms"
        )
        return redirect(url_for("home", ticket_id=ticket_id))
    except Exception as exc:
        flash(f"Error processing ticket: {exc}", "danger")
        return redirect(url_for("home", view="agentView"))


@app.route("/restore-baseline", methods=["POST"])
def restore_baseline():
    """Clear extra submissions and re-seed the 13 held-out real Kaggle tickets."""
    try:
        from prepare_kaggle_data import restore_kaggle_baseline
        count = restore_kaggle_baseline()
        flash(f"Restored {count} baseline Kaggle IT support tickets.", "success")
    except Exception as exc:
        clear_all_tickets()
        flash(f"Could not restore Kaggle baseline ({exc}). Cleared database.", "danger")
    return redirect(url_for("home"))


if __name__ == "__main__":
    app.run(debug=True)
