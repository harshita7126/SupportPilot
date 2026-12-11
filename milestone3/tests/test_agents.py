import os
import sys
import unittest

M3_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if M3_DIR not in sys.path:
    sys.path.insert(0, M3_DIR)

from agents import (
    DiagnosisAgent,
    EscalationAgent,
    ResolutionAgent,
    RetrievalAgent,
    SupportPilot,
    ValidationAgent,
)
from email_service import EmailService
from jira_service import JiraService


class TestMilestone3Agents(unittest.TestCase):
    def setUp(self):
        self.diagnosis = DiagnosisAgent()
        self.retrieval = RetrievalAgent()
        self.resolution = ResolutionAgent()
        self.validation = ValidationAgent()
        self.escalation = EscalationAgent()
        self.pilot = SupportPilot()

    # Test 1: Diagnosis
    def test_diagnosis_categories_and_confidence(self):
        cases = [
            ("My VPN client cannot connect to the company network.", "Network / VPN", 0.80),
            ("I forgot my password and need a password reset for login.", "Authentication", 0.80),
            ("Outlook email is not sending or receiving messages.", "Email", 0.80),
            ("The office printer is not printing and shows offline.", "Printer", 0.80),
            ("My computer is very slow and CPU usage is high.", "Performance", 0.80),
        ]
        for text, expected_cat, expected_conf in cases:
            res = self.diagnosis.diagnose(text)
            self.assertEqual(res["category"], expected_cat)
            self.assertEqual(res["confidence"], expected_conf)

        unknown = self.diagnosis.diagnose("The internal enterprise application is behaving unexpectedly.")
        self.assertEqual(unknown["category"], "General IT Issue")
        self.assertLess(unknown["confidence"], 0.80)
        self.assertEqual(unknown["confidence"], 0.40)

    # Test 2: Retrieval
    def test_retrieval_tfidf_and_empty_query(self):
        res = self.retrieval.retrieve("VPN client fails to connect to company network while internet works")
        self.assertTrue(res["found"])
        self.assertEqual(res["title"], "VPN Connection Troubleshooting")
        self.assertGreater(res["similarity"], 0.0)

        empty_res = self.retrieval.retrieve("")
        self.assertFalse(empty_res["found"])
        self.assertEqual(empty_res["similarity"], 0.0)

        stopword_res = self.retrieval.retrieve("the and or is")
        self.assertFalse(stopword_res["found"])
        self.assertFalse(stopword_res["relevant"])
        self.assertEqual(stopword_res["similarity"], 0.0)

    def test_low_relevance_retrieval_display(self):
        vague = "The internal enterprise application is behaving unexpectedly. I cannot identify the cause of the problem."
        res = self.retrieval.retrieve(vague)
        self.assertFalse(res["relevant"])
        self.assertFalse(res["found"])
        self.assertEqual(res["title"], "No sufficiently relevant knowledge-base article found.")
        self.assertIsNone(res["article_id"])
        self.assertGreater(res["similarity"], 0.0)
        self.assertLess(res["similarity"], RetrievalAgent.MIN_RELEVANCE_THRESHOLD)

    # Test 3: Validation formula
    def test_validation_formula_and_threshold(self):
        # (0.40 * 0.80 + 0.40 * 0.50 + 0.20 * 1.0) * 100 = 72.0
        high = self.validation.validate(0.80, 0.50, 6)
        self.assertEqual(high["confidence"], 72.0)
        self.assertEqual(high["status"], "AUTO_RESOLVE")

        # Exact boundary: 0.40*0.80 + 0.40*0.45 + 0.20*1.0 = 0.70 -> 70.0
        boundary = self.validation.validate(0.80, 0.45, 6)
        self.assertEqual(boundary["confidence"], 70.0)
        self.assertEqual(boundary["status"], "AUTO_RESOLVE")

        # Below 70: (0.40 * 0.40 + 0.40 * 0.10 + 0.20 * (3/6)) * 100 = 30.0
        low = self.validation.validate(0.40, 0.10, 3)
        self.assertEqual(low["confidence"], 30.0)
        self.assertEqual(low["status"], "ESCALATE")

    # Test 4: Integrations in Demo Mode (no real credentials)
    def test_integrations_demo_mode(self):
        saved_env = {k: os.environ.pop(k, None) for k in (
            "JIRA_URL", "JIRA_EMAIL", "JIRA_API_TOKEN",
            "SMTP_SERVER", "SMTP_EMAIL", "SMTP_PASSWORD",
        )}
        try:
            jira = JiraService()
            self.assertTrue(jira.is_demo_mode)
            j_res = jira.create_issue(
                ticket_text="Unknown enterprise app failure",
                diagnosis={"category": "General IT Issue", "reason": "Ambiguous"},
                steps=["Step 1", "Step 2"],
                confidence=35.0,
                priority="High",
            )
            self.assertTrue(j_res["success"])
            self.assertTrue(j_res["demo_mode"])
            self.assertTrue(j_res["ticket_id"])

            email_svc = EmailService()
            self.assertTrue(email_svc.is_demo_mode)
            e_res = email_svc.send_resolution_email(
                recipient_email="user@company.com",
                diagnosis={"category": "Network / VPN"},
                steps=["Step 1", "Step 2"],
                confidence=75.0,
            )
            self.assertTrue(e_res["success"])
            self.assertTrue(e_res["demo_mode"])
            self.assertFalse(e_res["delivered"])
            self.assertIn("Simulated", e_res["status"])
            self.assertIn("Step 1", e_res["preview"])

            skipped = email_svc.send_resolution_email(
                recipient_email="",
                diagnosis={"category": "Network / VPN"},
                steps=["Step 1"],
                confidence=75.0,
            )
            self.assertEqual(skipped["status"], "Skipped (No Email)")
        finally:
            for k, v in saved_env.items():
                if v is not None:
                    os.environ[k] = v

    # Test 7: End-to-End Orchestrator workflows
    def test_orchestrator_auto_resolve_and_escalate(self):
        auto_res = self.pilot.process_ticket(
            "My VPN is not connecting to the company network. I can access the internet, but the VPN client keeps failing."
        )
        self.assertEqual(auto_res["diagnosis"]["category"], "Network / VPN")
        self.assertGreaterEqual(auto_res["validation"]["confidence"], 70.0)
        self.assertEqual(auto_res["validation"]["status"], "AUTO_RESOLVE")
        self.assertFalse(auto_res["escalation"]["escalate"])
        self.assertEqual(len(auto_res["logs"]), 5)

        esc_res = self.pilot.process_ticket(
            "The internal enterprise application is behaving unexpectedly. I cannot identify the cause of the problem."
        )
        self.assertEqual(esc_res["diagnosis"]["category"], "General IT Issue")
        self.assertFalse(esc_res["retrieval"]["relevant"])
        self.assertEqual(esc_res["retrieval"]["title"], "No sufficiently relevant knowledge-base article found.")
        self.assertGreater(esc_res["retrieval"]["similarity"], 0.0)
        self.assertLess(esc_res["validation"]["confidence"], 70.0)
        self.assertEqual(esc_res["validation"]["status"], "ESCALATE")
        self.assertTrue(esc_res["escalation"]["escalate"])
        self.assertEqual(len(esc_res["logs"]), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
