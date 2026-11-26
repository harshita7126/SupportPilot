"""
SupportPilot - Main Flask Application (Milestone 2: RAG Resolution Agent)
------------------------------------------------------------------------
Combines Milestone 1 (TF-IDF + Logistic Regression classification, rule-based
severity/priority, SQLite WAL storage) with Milestone 2 (4-stage RAG pipeline:
Ticket Analysis -> KB Retrieval -> Context Augmentation -> Grounded Resolution).
"""

import json
import os
import re
import time
from dotenv import load_dotenv
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from classifier import classify_ticket
from severity import calculate_severity, calculate_priority
from database import (
    create_table,
    save_ticket,
    get_all_tickets,
    get_ticket_by_id,
    get_dashboard_stats,
)
from rag import get_retriever, run_rag_pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))
app.secret_key = "supportpilot-dev-key"

# Initialize SQLite schema/indexes and pre-warm in-memory KB TF-IDF index + NumPy buffers at startup
create_table()
get_retriever()


def _warmup_engines():
    """Run a single dummy warmup prediction + RAG retrieval so NumPy/SciPy buffers are warm."""
    try:
        warmup_cls = classify_ticket(title="WiFi warmup check", description="Office network connection slow")
        run_rag_pipeline({
            "title": "WiFi warmup check",
            "description": "Office network connection slow",
            "category": warmup_cls["category"],
            "severity": "Medium",
            "priority": "P3",
        })
    except Exception as exc:
        print(f"[WARN] Startup warmup skipped: {exc}")


_warmup_engines()

VALID_DEPARTMENTS = {"IT", "HR", "Finance", "Sales", "Operations", "Other"}
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def validate_ticket_form(form_data):
    """Validate all required ticket submission fields and return a list of errors."""
    errors = []
    required_labels = {
        "employee_name": "Employee Name",
        "employee_email": "Employee Email",
        "employee_id": "Employee ID",
        "department": "Department",
        "title": "Ticket Title",
        "description": "Ticket Description",
    }

    missing = [
        label for field, label in required_labels.items()
        if not form_data.get(field)
    ]
    if missing:
        errors.append("Please fill in all required fields: " + ", ".join(missing) + ".")

    email = form_data.get("employee_email", "")
    if email and not EMAIL_PATTERN.match(email):
        errors.append("Please enter a valid Employee Email address.")

    department = form_data.get("department", "")
    if department and department not in VALID_DEPARTMENTS:
        errors.append("Please select a valid Department from the list.")

    return errors


def _build_stages_for_ticket(ticket_dict):
    """Build 4-step RAG workflow status metadata for a stored ticket."""
    if not ticket_dict:
        return []

    rag_status = ticket_dict.get("rag_status")
    kb_docs = ticket_dict.get("retrieved_kb") or []

    if not rag_status:
        return [
            {"step": 1, "name": "Ticket Analysis", "status": "legacy", "detail": "Pre-Milestone 2 ticket"},
            {"step": 2, "name": "Knowledge Retrieval", "status": "legacy", "detail": "Not run"},
            {"step": 3, "name": "Context Augmentation", "status": "legacy", "detail": "Not run"},
            {"step": 4, "name": "Response Generation", "status": "legacy", "detail": "Not run"},
        ]

    has_match = rag_status == "RESOLVED_WITH_KB" and len(kb_docs) > 0
    top_pct = kb_docs[0]["relevance_pct"] if has_match else 0.0
    return [
        {"step": 1, "name": "Ticket Analysis", "status": "completed", "detail": "Keywords & query generated"},
        {
            "step": 2,
            "name": "Knowledge Retrieval",
            "status": "completed" if has_match else "insufficient",
            "detail": f"{len(kb_docs)} match(es) (Top: {top_pct}%)" if has_match else "Below 25% threshold",
        },
        {
            "step": 3,
            "name": "Context Augmentation",
            "status": "completed" if has_match else "skipped",
            "detail": f"{len(kb_docs)} grounded source(s)" if has_match else "Skipped",
        },
        {
            "step": 4,
            "name": "Response Generation",
            "status": "completed" if has_match else "fallback",
            "detail": "Grounded resolution ready" if has_match else "Escalation guidance",
        },
    ]


@app.route("/")
def home():
    t_start = time.perf_counter()
    tickets = get_all_tickets()
    stats = get_dashboard_stats()

    requested_id = request.args.get("ticket_id", type=int)
    selected_ticket = None

    if requested_id is not None:
        selected_ticket = get_ticket_by_id(requested_id)

    if selected_ticket is None and tickets:
        # Prefer the most recent ticket that has a RAG resolution, otherwise newest ticket
        rag_ticket = next((t for t in tickets if t["rag_status"]), tickets[0])
        selected_ticket = get_ticket_by_id(rag_ticket["id"])

    if selected_ticket is not None:
        selected_ticket["stages"] = _build_stages_for_ticket(selected_ticket)

    rendered = render_template(
        "index.html",
        tickets=tickets,
        stats=stats,
        selected_ticket=selected_ticket,
    )
    t_total_ms = (time.perf_counter() - t_start) * 1000
    print(f"[PERF] Dashboard loaded in {t_total_ms:.2f} ms | Tickets: {len(tickets)} | RAG Index: Cached")
    return rendered


@app.route("/ticket/<int:ticket_id>")
def view_ticket(ticket_id):
    """Load the dashboard with a specific ticket selected in the AI Resolution panel."""
    ticket = get_ticket_by_id(ticket_id)
    if ticket is None:
        flash(f"Ticket #{ticket_id} was not found.", "danger")
        return redirect(url_for("home"))
    return redirect(url_for("home", ticket_id=ticket_id))


@app.route("/api/ticket/<int:ticket_id>")
def api_ticket_detail(ticket_id):
    """Return full ticket + RAG resolution details as JSON for instant UI switching."""
    ticket = get_ticket_by_id(ticket_id)
    if ticket is None:
        return jsonify({"error": f"Ticket #{ticket_id} not found"}), 404

    ticket["stages"] = _build_stages_for_ticket(ticket)
    return jsonify(ticket)


@app.route("/submit", methods=["POST"])
def submit_ticket():
    t_submit_start = time.perf_counter()
    form_data = {
        "employee_name": request.form.get("employee_name", "").strip(),
        "employee_email": request.form.get("employee_email", "").strip(),
        "employee_id": request.form.get("employee_id", "").strip(),
        "department": request.form.get("department", "").strip(),
        "title": request.form.get("title", "").strip(),
        "description": request.form.get("description", "").strip(),
    }

    validation_errors = validate_ticket_form(form_data)
    if validation_errors:
        for err in validation_errors:
            flash(err, "danger")
        return redirect(url_for("home"))

    try:
        # Milestone 1: Classification + Rule-based Severity & Priority
        start_time = time.perf_counter()
        result = classify_ticket(
            title=form_data["title"],
            description=form_data["description"],
        )
        severity = calculate_severity(
            form_data["description"],
            title=form_data["title"],
        )
        priority = calculate_priority(severity)
        processing_time_ms = round((time.perf_counter() - start_time) * 1000, 2)

        # Milestone 2: 4-Stage RAG Pipeline
        rag_result = run_rag_pipeline({
            "title": form_data["title"],
            "description": form_data["description"],
            "category": result["category"],
            "severity": severity,
            "priority": priority,
        })

        ticket_data = {
            "employee_name": form_data["employee_name"],
            "employee_email": form_data["employee_email"],
            "employee_id": form_data["employee_id"],
            "department": form_data["department"],
            "title": form_data["title"],
            "description": form_data["description"],
            "category": result["category"],
            "confidence": result["confidence"],
            "severity": severity,
            "priority": priority,
            "processing_time_ms": processing_time_ms,
            "resolution_text": rag_result["resolution_text"],
            "retrieved_kb_json": json.dumps(rag_result["retrieved_docs"]),
            "rag_status": rag_result["rag_status"],
            "rag_response_time_ms": rag_result["rag_response_time_ms"],
        }

        t_db_start = time.perf_counter()
        ticket_id = save_ticket(ticket_data)
        db_time_ms = (time.perf_counter() - t_db_start) * 1000
        total_submit_ms = (time.perf_counter() - t_submit_start) * 1000

        print(
            f"[PERF] Ticket #{ticket_id} submitted | "
            f"M1 Classify+Severity: {processing_time_ms:.2f} ms | "
            f"M2 RAG ({rag_result['rag_status']}): {rag_result['rag_response_time_ms']:.2f} ms | "
            f"DB Insert: {db_time_ms:.2f} ms | "
            f"Total: {total_submit_ms:.2f} ms"
        )

        flash(
            f"Ticket #{ticket_id} submitted! "
            f"Category: {result['category']} ({result['confidence']}%) | "
            f"Priority: {priority} ({severity}) | "
            f"RAG: {rag_result['rag_status']} in {rag_result['rag_response_time_ms']:.2f} ms",
            "success",
        )
        return redirect(url_for("home", ticket_id=ticket_id))
    except Exception as exc:
        flash(f"An error occurred while processing the ticket: {exc}", "danger")
        return redirect(url_for("home"))


if __name__ == "__main__":
    app.run(debug=True)
