"""
SupportPilot Milestone 3 - Flask Backend Application
----------------------------------------------------
Coordinates the 5-agent SupportPilot orchestrator, JiraService, EmailService,
and dedicated SQLite persistence.
"""

import os
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

from agents import SupportPilot
from database import get_all_tickets, get_dashboard_stats, init_db, insert_ticket
from email_service import EmailService
from jira_service import JiraService

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
)

init_db()
orchestrator = SupportPilot()
jira_service = JiraService()
email_service = EmailService()


@app.route("/", methods=["GET"])
def dashboard():
    """Render the Milestone 3 enterprise dashboard."""
    tickets = get_all_tickets(limit=50)
    stats = get_dashboard_stats()
    integrations = {
        "jira": jira_service.get_status(),
        "email": email_service.get_status(),
    }
    return render_template(
        "dashboard.html",
        tickets=tickets,
        stats=stats,
        integrations=integrations,
    )


@app.route("/health", methods=["GET"])
def health():
    """Service healthcheck endpoint."""
    return jsonify({
        "status": "running",
        "service": "SupportPilot AI - Milestone 3",
    }), 200


@app.route("/api/tickets", methods=["GET"])
def api_tickets():
    """Return stored Milestone 3 ticket history and counters from SQLite."""
    tickets = get_all_tickets()
    stats = get_dashboard_stats()
    return jsonify({
        "success": True,
        "tickets": tickets,
        "stats": stats,
    }), 200


@app.route("/api/ticket", methods=["POST"])
def api_process_ticket():
    """Execute the 5-agent workflow, trigger Jira/Email integrations, and persist to SQLite."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"success": False, "error": "Invalid JSON request body."}), 400

    ticket_text = str(payload.get("ticket", "")).strip()
    user_email = str(payload.get("email", "")).strip()

    if not ticket_text:
        return jsonify({"success": False, "error": "Ticket description is required."}), 400
    if len(ticket_text) < 5:
        return jsonify({"success": False, "error": "Please provide a more detailed ticket description (at least 5 characters)."}), 400

    try:
        workflow = orchestrator.process_ticket(ticket_text)
        diagnosis = workflow["diagnosis"]
        retrieval = workflow["retrieval"]
        resolution = workflow["resolution"]
        validation = workflow["validation"]
        escalation = workflow["escalation"]
        confidence = validation["confidence"]
        decision = validation["status"]

        email_result = None
        jira_result = None
        jira_ticket_key = None
        email_status = "Not Triggered"

        if decision == "AUTO_RESOLVE":
            email_result = email_service.send_resolution_email(
                recipient_email=user_email,
                diagnosis=diagnosis,
                steps=resolution["steps"],
                confidence=confidence,
            )
            email_status = email_result["status"]
            workflow["logs"].append({
                "timestamp": workflow["completed_at"],
                "agent": "EmailService",
                "status": email_status,
                "detail": email_result["message"],
            })
        else:
            jira_result = jira_service.create_issue(
                ticket_text=ticket_text,
                diagnosis=diagnosis,
                steps=resolution["steps"],
                confidence=confidence,
                priority=escalation.get("priority", "Medium"),
            )
            jira_ticket_key = jira_result.get("ticket_id")
            workflow["logs"].append({
                "timestamp": workflow["completed_at"],
                "agent": "JiraService",
                "status": jira_result.get("status", "Completed"),
                "detail": jira_result.get("message", ""),
            })

        integration_mode = "demo" if (jira_service.is_demo_mode or email_service.is_demo_mode) else "live"

        ticket_id = insert_ticket({
            "description": ticket_text,
            "user_email": user_email or None,
            "diagnosis_category": diagnosis["category"],
            "diagnosis_confidence": diagnosis["confidence"],
            "retrieved_article": retrieval["title"] if retrieval["found"] else None,
            "retrieval_similarity": retrieval["similarity"],
            "resolution_steps": resolution["steps"],
            "final_confidence": confidence,
            "resolution_status": decision,
            "jira_ticket_key": jira_ticket_key,
            "email_status": email_status,
            "integration_mode": integration_mode,
            "agent_logs": workflow["logs"],
        })

        stats = get_dashboard_stats()
        return jsonify({
            "success": True,
            "ticket_id": ticket_id,
            "ticket_code": f"#M3-{ticket_id:04d}",
            "diagnosis": diagnosis,
            "retrieval": retrieval,
            "resolution": resolution,
            "validation": validation,
            "escalation": escalation,
            "confidence": confidence,
            "decision": decision,
            "logs": workflow["logs"],
            "email_result": email_result,
            "jira_result": jira_result,
            "stats": stats,
        }), 201
    except Exception as exc:
        return jsonify({
            "success": False,
            "error": f"Failed to process ticket: {exc}",
        }), 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=True)
