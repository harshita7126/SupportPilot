"""
SupportPilot Milestone 3 - Jira REST API v3 Integration
-------------------------------------------------------
Creates Jira issues in Atlassian Document Format (ADF) for escalated tickets,
with safe fallback to Demo Mode when credentials are missing or placeholders.
"""

import os
import time
import requests
from requests.auth import HTTPBasicAuth


def _is_placeholder(value):
    if not value:
        return True
    lowered = value.strip().lower()
    placeholders = (
        "your-domain",
        "your-email",
        "your-jira-api-token",
        "example.com",
        "changeme",
        "placeholder",
    )
    return any(p in lowered for p in placeholders)


class JiraService:
    """Handles Jira Cloud REST API v3 issue creation with Demo Mode fallback."""

    def __init__(self):
        self.jira_url = os.getenv("JIRA_URL", "").strip().rstrip("/")
        self.jira_email = os.getenv("JIRA_EMAIL", "").strip()
        self.jira_api_token = os.getenv("JIRA_API_TOKEN", "").strip()
        self.project_key = (os.getenv("JIRA_PROJECT_KEY", "SUP").strip() or "SUP").upper()
        self._demo_counter = 100

    @property
    def is_demo_mode(self):
        return (
            _is_placeholder(self.jira_url)
            or _is_placeholder(self.jira_email)
            or _is_placeholder(self.jira_api_token)
            or not self.jira_url.startswith("http")
        )

    def get_status(self):
        return {
            "mode": "demo" if self.is_demo_mode else "live",
            "connected": not self.is_demo_mode,
            "project_key": self.project_key,
            "endpoint": f"{self.jira_url}/rest/api/3/issue" if not self.is_demo_mode else "Simulated (Demo Mode)",
        }

    @staticmethod
    def build_adf_description(ticket_text, diagnosis, steps, confidence):
        """Build valid Atlassian Document Format (ADF) payload."""
        step_items = [
            {
                "type": "listItem",
                "content": [
                    {
                        "type": "paragraph",
                        "content": [{"type": "text", "text": str(step)}],
                    }
                ],
            }
            for step in (steps or [])
        ]

        content = [
            {
                "type": "heading",
                "attrs": {"level": 3},
                "content": [{"type": "text", "text": "SupportPilot Escalated Ticket"}],
            },
            {
                "type": "paragraph",
                "content": [
                    {"type": "text", "text": "Original Issue: ", "marks": [{"type": "strong"}]},
                    {"type": "text", "text": str(ticket_text)},
                ],
            },
            {
                "type": "paragraph",
                "content": [
                    {"type": "text", "text": "AI Diagnosis: ", "marks": [{"type": "strong"}]},
                    {"type": "text", "text": f"{diagnosis.get('category', 'General IT Issue')} ({diagnosis.get('reason', '')})"},
                ],
            },
            {
                "type": "paragraph",
                "content": [
                    {"type": "text", "text": "Confidence Score: ", "marks": [{"type": "strong"}]},
                    {"type": "text", "text": f"{float(confidence):.2f}%"},
                ],
            },
            {
                "type": "heading",
                "attrs": {"level": 4},
                "content": [{"type": "text", "text": "Generated Troubleshooting Steps"}],
            },
        ]

        if step_items:
            content.append({"type": "orderedList", "content": step_items})
        else:
            content.append({
                "type": "paragraph",
                "content": [{"type": "text", "text": "No automated steps generated."}],
            })

        return {"type": "doc", "version": 1, "content": content}

    def create_issue(self, ticket_text, diagnosis, steps, confidence, priority="Medium"):
        """Create a Jira issue via REST API v3, or return a clearly labeled Demo Mode simulation."""
        summary_snippet = (ticket_text or "IT Support Escalation").strip().replace("\n", " ")[:90]
        summary = f"[SupportPilot] {diagnosis.get('category', 'General IT Issue')}: {summary_snippet}"
        adf_description = self.build_adf_description(ticket_text, diagnosis, steps, confidence)

        if self.is_demo_mode:
            self._demo_counter += 1
            sim_key = f"{self.project_key}-SIM-{self._demo_counter + int(time.time()) % 1000}"
            return {
                "success": True,
                "demo_mode": True,
                "simulated": True,
                "ticket_id": sim_key,
                "priority": priority,
                "diagnosis": diagnosis.get("category", "General IT Issue"),
                "confidence": round(float(confidence), 2),
                "status": "Simulated (Demo Mode)",
                "message": (
                    f"Demo Mode active: simulated Jira ticket {sim_key} generated "
                    "(not created in a live Jira instance)."
                ),
            }

        endpoint = f"{self.jira_url}/rest/api/3/issue"
        payload = {
            "fields": {
                "project": {"key": self.project_key},
                "summary": summary,
                "description": adf_description,
                "issuetype": {"name": "Task"},
                "priority": {"name": priority},
            }
        }

        try:
            resp = requests.post(
                endpoint,
                json=payload,
                auth=HTTPBasicAuth(self.jira_email, self.jira_api_token),
                headers={"Accept": "application/json", "Content-Type": "application/json"},
                timeout=10,
            )
            if resp.status_code in (200, 201):
                data = resp.json()
                issue_key = data.get("key", f"{self.project_key}-LIVE")
                return {
                    "success": True,
                    "demo_mode": False,
                    "simulated": False,
                    "ticket_id": issue_key,
                    "priority": priority,
                    "diagnosis": diagnosis.get("category", "General IT Issue"),
                    "confidence": round(float(confidence), 2),
                    "status": "Created in Jira",
                    "message": f"Jira issue {issue_key} created successfully.",
                }
            return {
                "success": False,
                "demo_mode": False,
                "simulated": False,
                "ticket_id": None,
                "priority": priority,
                "diagnosis": diagnosis.get("category", "General IT Issue"),
                "confidence": round(float(confidence), 2),
                "status": f"API Error ({resp.status_code})",
                "message": f"Jira API returned HTTP {resp.status_code}: {resp.text[:200]}",
            }
        except requests.RequestException as exc:
            return {
                "success": False,
                "demo_mode": False,
                "simulated": False,
                "ticket_id": None,
                "priority": priority,
                "diagnosis": diagnosis.get("category", "General IT Issue"),
                "confidence": round(float(confidence), 2),
                "status": "Connection Failed",
                "message": f"Jira request failed: {exc}",
            }
