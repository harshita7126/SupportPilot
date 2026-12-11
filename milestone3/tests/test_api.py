import os
import shutil
import sys
import tempfile
import unittest

M3_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if M3_DIR not in sys.path:
    sys.path.insert(0, M3_DIR)

import database
import app as app_module


class TestMilestone3APIAndDatabase(unittest.TestCase):
    def setUp(self):
        self.orig_db = database.DATABASE_PATH
        self.tmpdir = tempfile.mkdtemp(prefix="sp_m3_test_")
        database.DATABASE_PATH = os.path.join(self.tmpdir, "test_m3.db")
        database.init_db()
        self.client = app_module.app.test_client()

    def tearDown(self):
        database.DATABASE_PATH = self.orig_db
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    # Test 5: GET / and GET /health and invalid POST /api/ticket
    def test_health_home_and_validation_errors(self):
        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.get_json(), {
            "status": "running",
            "service": "SupportPilot AI - Milestone 3",
        })

        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        home_html = r_home.get_data(as_text=True)
        self.assertIn("SupportPilot", home_html)
        for agent_name in (
            "Diagnosis Agent",
            "Retrieval Agent",
            "Resolution Agent",
            "Validation Agent",
            "Escalation Agent",
        ):
            self.assertIn(agent_name, home_html)
        # In Demo Mode (no live credentials), counters use Demo Mode labels
        self.assertIn("Simulated Issues", home_html)
        self.assertIn("Email Previews", home_html)

        r_bad = self.client.post("/api/ticket", json={"ticket": ""})
        self.assertEqual(r_bad.status_code, 400)

    # Test 5, 6, 7: End-to-End API + SQLite Persistence
    def test_api_auto_resolve_escalate_and_persistence(self):
        # 1. AUTO_RESOLVE workflow
        r_auto = self.client.post("/api/ticket", json={
            "ticket": "My VPN is not connecting to the company network. I can access the internet, but the VPN client keeps failing.",
            "email": "user@company.com",
        })
        self.assertEqual(r_auto.status_code, 201)
        d_auto = r_auto.get_json()
        self.assertTrue(d_auto["success"])
        self.assertEqual(d_auto["decision"], "AUTO_RESOLVE")
        self.assertGreaterEqual(d_auto["confidence"], 70.0)
        self.assertIsNotNone(d_auto["email_result"])
        self.assertIsNone(d_auto["jira_result"])

        # 2. ESCALATE workflow
        r_esc = self.client.post("/api/ticket", json={
            "ticket": "The internal enterprise application is behaving unexpectedly. I cannot identify the cause of the problem.",
            "email": "",
        })
        self.assertEqual(r_esc.status_code, 201)
        d_esc = r_esc.get_json()
        self.assertTrue(d_esc["success"])
        self.assertEqual(d_esc["decision"], "ESCALATE")
        self.assertLess(d_esc["confidence"], 70.0)
        self.assertFalse(d_esc["retrieval"]["relevant"])
        self.assertEqual(d_esc["retrieval"]["title"], "No sufficiently relevant knowledge-base article found.")
        self.assertGreater(d_esc["retrieval"]["similarity"], 0.0)
        self.assertIsNotNone(d_esc["jira_result"])
        self.assertTrue(d_esc["jira_result"]["ticket_id"])
        self.assertIsNone(d_esc["email_result"])

        # 3. Verify GET /api/tickets and SQLite persistence
        r_list = self.client.get("/api/tickets")
        self.assertEqual(r_list.status_code, 200)
        d_list = r_list.get_json()
        self.assertEqual(len(d_list["tickets"]), 2)
        self.assertEqual(d_list["stats"]["total_tickets"], 2)
        self.assertEqual(d_list["stats"]["auto_resolved_count"], 1)
        self.assertEqual(d_list["stats"]["escalated_count"], 1)
        self.assertEqual(d_list["stats"]["jira_issues_count"], 1)
        self.assertEqual(d_list["stats"]["emails_count"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
