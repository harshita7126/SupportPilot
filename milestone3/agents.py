"""
SupportPilot Milestone 3 - Multi-Agent Workflow Architecture
----------------------------------------------------------
Implements five independent specialized agents and the SupportPilot orchestrator:
1. DiagnosisAgent
2. RetrievalAgent
3. ResolutionAgent
4. ValidationAgent
5. EscalationAgent
"""

import json
import os
import re
from datetime import datetime, timezone

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_KB_PATH = os.path.join(BASE_DIR, "knowledge_base", "knowledge.json")


def _utc_timestamp():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class DiagnosisAgent:
    """Agent 1: Classifies IT support tickets into categories with rule-based confidence."""

    CATEGORY_KEYWORDS = {
        "Network / VPN": [
            "vpn", "wifi", "wi-fi", "wireless", "network", "internet", "dns",
            "ip address", "gateway", "ethernet", "firewall", "proxy", "cisco anyconnect",
            "globalprotect", "openvpn", "tunnel", "packet", "ssid", "intranet",
        ],
        "Authentication": [
            "password", "login", "log in", "sign in", "signin", "mfa", "2fa",
            "two-factor", "locked out", "lockout", "account locked", "credential",
            "sso", "active directory", "reset password", "expired password", "otp",
        ],
        "Email": [
            "email", "e-mail", "outlook", "mailbox", "inbox", "smtp", "imap",
            "exchange", "o365", "microsoft 365", "ost", "mail client", "spam",
            "calendar invite", "not sending", "not receiving",
        ],
        "Printer": [
            "printer", "print", "printing", "spooler", "toner", "paper jam",
            "scanner", "scan", "print queue", "offline printer", "driver",
        ],
        "Performance": [
            "slow", "sluggish", "lag", "lagging", "freeze", "freezing", "frozen",
            "crash", "crashing", "bsod", "blue screen", "high cpu", "memory",
            "ram", "disk usage", "boot", "hang", "unresponsive", "fan loud",
        ],
    }

    GENERAL_KNOWN_KEYWORDS = [
        "software center", "install", "installer", "usb-c", "docking station",
        "monitor", "keyboard", "mouse", "headset", "peripheral", "battery",
    ]

    def diagnose(self, ticket_text):
        """Analyze ticket text and return category, confidence, and matched keywords."""
        text = (ticket_text or "").strip()
        lowered = text.lower()
        if not lowered:
            return {
                "category": "General IT Issue",
                "confidence": 0.40,
                "matched_keywords": [],
                "reason": "Empty ticket description.",
            }

        scores = {}
        matched_map = {}
        for category, keywords in self.CATEGORY_KEYWORDS.items():
            hits = []
            for kw in keywords:
                if re.search(r"\b" + re.escape(kw) + r"\b", lowered):
                    hits.append(kw)
            if hits:
                scores[category] = len(hits)
                matched_map[category] = hits

        if scores:
            best_category = max(scores, key=lambda c: scores[c])
            return {
                "category": best_category,
                "confidence": 0.80,
                "matched_keywords": matched_map[best_category],
                "reason": f"Matched domain keywords: {', '.join(matched_map[best_category])}.",
            }

        general_hits = [
            kw for kw in self.GENERAL_KNOWN_KEYWORDS
            if re.search(r"\b" + re.escape(kw) + r"\b", lowered)
        ]
        if general_hits:
            return {
                "category": "General IT Issue",
                "confidence": 0.65,
                "matched_keywords": general_hits,
                "reason": f"Matched general IT hardware/software keywords: {', '.join(general_hits)}.",
            }

        return {
            "category": "General IT Issue",
            "confidence": 0.40,
            "matched_keywords": [],
            "reason": "No specific category keywords matched; treated as ambiguous/unrecognized issue.",
        }


class RetrievalAgent:
    """Agent 2: Uses TF-IDF + cosine similarity over knowledge_base/knowledge.json."""

    MIN_RELEVANCE_THRESHOLD = 0.20

    def __init__(self, kb_path=DEFAULT_KB_PATH):
        self.kb_path = kb_path
        self.articles = self._load_articles(kb_path)
        self.vectorizer = TfidfVectorizer(stop_words="english")
        if self.articles:
            corpus = [
                f"{a.get('title', '')} {a.get('category', '')} {a.get('content', '')}"
                for a in self.articles
            ]
            self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        else:
            self.tfidf_matrix = None

    @staticmethod
    def _load_articles(kb_path):
        if not os.path.exists(kb_path):
            return []
        with open(kb_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, list) else data.get("articles", [])

    def retrieve(self, query_text):
        """Retrieve the single most relevant knowledge base article and its cosine similarity."""
        query = (query_text or "").strip()
        if not query or self.tfidf_matrix is None or not self.articles:
            return {
                "found": False,
                "relevant": False,
                "min_relevance_threshold": self.MIN_RELEVANCE_THRESHOLD,
                "article_id": None,
                "title": "No sufficiently relevant knowledge-base article found.",
                "category": None,
                "content": "",
                "similarity": 0.0,
            }

        query_vec = self.vectorizer.transform([query])
        if query_vec.nnz == 0:
            return {
                "found": False,
                "relevant": False,
                "min_relevance_threshold": self.MIN_RELEVANCE_THRESHOLD,
                "article_id": None,
                "title": "No sufficiently relevant knowledge-base article found.",
                "category": None,
                "content": "",
                "similarity": 0.0,
            }

        sims = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        best_idx = int(sims.argmax())
        best_score = round(float(sims[best_idx]), 4)
        best_article = self.articles[best_idx]
        is_relevant = best_score >= self.MIN_RELEVANCE_THRESHOLD

        if not is_relevant:
            return {
                "found": False,
                "relevant": False,
                "min_relevance_threshold": self.MIN_RELEVANCE_THRESHOLD,
                "article_id": None,
                "title": "No sufficiently relevant knowledge-base article found.",
                "category": None,
                "content": "",
                "similarity": best_score,
            }

        return {
            "found": True,
            "relevant": True,
            "min_relevance_threshold": self.MIN_RELEVANCE_THRESHOLD,
            "article_id": best_article.get("id"),
            "title": best_article.get("title", ""),
            "category": best_article.get("category", ""),
            "content": best_article.get("content", ""),
            "similarity": best_score,
        }


class ResolutionAgent:
    """Agent 3: Generates numbered troubleshooting steps and user-facing resolution response."""

    CATEGORY_STEPS = {
        "Network / VPN": [
            "Confirm your device has an active local internet or Wi-Fi connection before launching the VPN client.",
            "Restart the corporate VPN client service and verify your domain credentials and MFA prompt.",
            "Switch to an alternate corporate VPN gateway or toggle split-tunnel settings if available.",
            "Flush the DNS cache (`ipconfig /flushdns`) and renew your local IP address (`ipconfig /renew`).",
            "Ensure local firewall or antivirus rules are not blocking corporate VPN ports (UDP 500/4500 or TCP 443).",
            "Attempt to reconnect to the company network and verify access to internal resources.",
        ],
        "Authentication": [
            "Navigate to the corporate self-service identity portal to initiate a password reset or unlock check.",
            "Verify your registered MFA authenticator app or hardware token is synced and responding.",
            "Wait 2-3 minutes for Active Directory and SSO replication across identity providers.",
            "Clear cached credentials in Windows Credential Manager or browser password storage.",
            "Disconnect any mapped network drives or mobile mail apps holding an outdated password.",
            "Sign in with the updated credentials and confirm access to corporate applications.",
        ],
        "Email": [
            "Verify corporate network/VPN connectivity and check Microsoft 365 / Exchange service health.",
            "Confirm Outlook is not set to 'Work Offline' under the Send/Receive tab.",
            "Check mailbox storage quota to ensure incoming/outgoing mail is not blocked.",
            "Re-authenticate your email profile and approve any pending MFA sign-in prompts.",
            "Restart Outlook or test sending/receiving via Outlook Web Access (OWA) to isolate client cache issues.",
            "Rebuild or repair the local OST cache if mail synchronization remains stalled.",
        ],
        "Printer": [
            "Verify the printer is powered on, connected to the network/USB, and free of paper jams or toner alerts.",
            "Open the Windows Print Queue and cancel any stuck or errored print jobs.",
            "Restart the Windows Print Spooler service (`services.msc` -> Print Spooler -> Restart).",
            "Confirm the intended corporate printer is set as the default device in Printers & Scanners.",
            "Remove and re-add the network printer or reinstall the latest approved printer driver.",
            "Print a test page to confirm normal print queue operation.",
        ],
        "Performance": [
            "Open Task Manager (`Ctrl+Shift+Esc`) to identify processes consuming excessive CPU, memory, or disk.",
            "Close unused browser tabs and resource-intensive background applications.",
            "Check available free disk space on the system drive and clear temporary files.",
            "Disable unnecessary startup programs in Task Manager -> Startup Apps.",
            "Install pending OS and driver updates via Windows Update / Company Software Center.",
            "Perform a full system restart and verify workstation responsiveness.",
        ],
    }

    FALLBACK_STEPS = [
        "Document the exact error message, affected application name, and time the issue began.",
        "Restart the affected application and perform a full workstation reboot if safe to do so.",
        "Verify network connectivity and confirm no pending updates are blocking normal operation.",
    ]

    def generate(self, ticket_text, diagnosis, retrieval):
        """Combine diagnosis and retrieved KB article into contextual troubleshooting instructions."""
        category = diagnosis.get("category", "General IT Issue")
        diag_conf = float(diagnosis.get("confidence", 0.40))
        article_title = retrieval.get("title", "")
        article_cat = retrieval.get("category")
        similarity = float(retrieval.get("similarity", 0.0))

        article_matches_diagnosis = (
            retrieval.get("found")
            and article_cat == category
            and similarity >= 0.15
        )

        if category in self.CATEGORY_STEPS and diag_conf >= 0.65:
            steps = list(self.CATEGORY_STEPS[category])
            kb_note = (
                f"Grounded in Knowledge Base article '{article_title}' ({retrieval.get('article_id')})."
                if article_matches_diagnosis
                else f"Guided by standard {category} remediation procedures."
            )
            response = (
                f"Based on our analysis, this issue falls under {category}. {kb_note} "
                f"Please follow the numbered troubleshooting steps below to resolve the issue."
            )
        elif category == "General IT Issue" and diag_conf >= 0.65 and article_matches_diagnosis:
            steps = [
                f"Review the guidance from Knowledge Base article '{article_title}'.",
                "Verify physical cables, power state, or software installation permissions as applicable.",
                "Test with an alternate port, approved installer from Company Software Center, or updated driver.",
                "Restart the workstation and confirm whether normal operation is restored.",
            ]
            response = (
                f"This request was categorized as {category} using '{article_title}'. "
                "Follow the recommended diagnostic steps below."
            )
        else:
            steps = list(self.FALLBACK_STEPS)
            response = (
                "The issue description does not closely match a verified self-service resolution pattern. "
                "Initial diagnostic steps are provided below, and this ticket may require human support review."
            )

        return {
            "category": category,
            "steps": steps,
            "step_count": len(steps),
            "kb_aligned": bool(article_matches_diagnosis),
            "response": response,
        }


class ValidationAgent:
    """Agent 4: Computes exact weighted confidence score and AUTO_RESOLVE / ESCALATE decision."""

    THRESHOLD = 70.0

    def validate(self, diagnosis_confidence, retrieval_similarity, step_count):
        """
        Confidence = (0.40 * Diagnosis Confidence + 0.40 * Retrieval Similarity + 0.20 * min(Number of Steps / 6, 1)) * 100
        """
        diag_c = max(0.0, min(1.0, float(diagnosis_confidence)))
        ret_s = max(0.0, min(1.0, float(retrieval_similarity)))
        steps_norm = min(max(0, int(step_count)) / 6.0, 1.0)

        confidence = round((0.40 * diag_c + 0.40 * ret_s + 0.20 * steps_norm) * 100.0, 2)
        status = "AUTO_RESOLVE" if confidence >= self.THRESHOLD else "ESCALATE"

        return {
            "confidence": confidence,
            "status": status,
            "threshold": self.THRESHOLD,
            "components": {
                "diagnosis_confidence": round(diag_c, 4),
                "retrieval_similarity": round(ret_s, 4),
                "steps_factor": round(steps_norm, 4),
            },
        }


class EscalationAgent:
    """Agent 5: Evaluates validation status and produces a structured escalation decision."""

    def evaluate(self, diagnosis, validation):
        status = validation.get("status", "ESCALATE")
        confidence = float(validation.get("confidence", 0.0))
        category = diagnosis.get("category", "General IT Issue")

        if status == "ESCALATE":
            priority = "High" if confidence < 50.0 else "Medium"
            return {
                "escalate": True,
                "status": "TRIGGERED",
                "priority": priority,
                "target_queue": f"L2 Support - {category}",
                "reason": (
                    f"Confidence score ({confidence:.2f}%) is below the {ValidationAgent.THRESHOLD:.0f}% "
                    "auto-resolution threshold."
                ),
            }

        return {
            "escalate": False,
            "status": "NOT_REQUIRED",
            "priority": "Low",
            "target_queue": "Self-Service / Automated Resolution",
            "reason": (
                f"Confidence score ({confidence:.2f}%) meets or exceeds the "
                f"{ValidationAgent.THRESHOLD:.0f}% auto-resolution threshold."
            ),
        }


class SupportPilot:
    """Orchestrator coordinating Diagnosis -> Retrieval -> Resolution -> Validation -> Escalation."""

    def __init__(self, kb_path=DEFAULT_KB_PATH):
        self.diagnosis_agent = DiagnosisAgent()
        self.retrieval_agent = RetrievalAgent(kb_path=kb_path)
        self.resolution_agent = ResolutionAgent()
        self.validation_agent = ValidationAgent()
        self.escalation_agent = EscalationAgent()

    def process_ticket(self, ticket_text):
        """Execute all five agents sequentially and return structured workflow outputs and logs."""
        logs = []
        started_at = _utc_timestamp()

        # 1. Diagnosis
        diagnosis = self.diagnosis_agent.diagnose(ticket_text)
        logs.append({
            "timestamp": _utc_timestamp(),
            "agent": "DiagnosisAgent",
            "status": "Completed",
            "detail": f"Classified as '{diagnosis['category']}' (confidence={diagnosis['confidence']:.2f}).",
        })

        # 2. Knowledge Retrieval
        retrieval = self.retrieval_agent.retrieve(ticket_text)
        logs.append({
            "timestamp": _utc_timestamp(),
            "agent": "RetrievalAgent",
            "status": "Completed",
            "detail": (
                f"Top article: '{retrieval['title']}' (similarity={retrieval['similarity']:.4f})."
                if retrieval.get("relevant")
                else f"No sufficiently relevant knowledge-base article found (top similarity={retrieval['similarity']:.4f} < {RetrievalAgent.MIN_RELEVANCE_THRESHOLD:.2f})."
            ),
        })

        # 3. Resolution Generation
        resolution = self.resolution_agent.generate(ticket_text, diagnosis, retrieval)
        logs.append({
            "timestamp": _utc_timestamp(),
            "agent": "ResolutionAgent",
            "status": "Completed",
            "detail": f"Generated {resolution['step_count']} troubleshooting steps.",
        })

        # 4. Validation
        validation = self.validation_agent.validate(
            diagnosis["confidence"],
            retrieval["similarity"],
            resolution["step_count"],
        )
        logs.append({
            "timestamp": _utc_timestamp(),
            "agent": "ValidationAgent",
            "status": "Completed",
            "detail": f"Confidence={validation['confidence']:.2f}% -> Decision={validation['status']}.",
        })

        # 5. Escalation Decision
        escalation = self.escalation_agent.evaluate(diagnosis, validation)
        logs.append({
            "timestamp": _utc_timestamp(),
            "agent": "EscalationAgent",
            "status": "Triggered" if escalation["escalate"] else "Standby",
            "detail": escalation["reason"],
        })

        completed_at = _utc_timestamp()
        return {
            "started_at": started_at,
            "completed_at": completed_at,
            "diagnosis": diagnosis,
            "retrieval": retrieval,
            "resolution": resolution,
            "validation": validation,
            "escalation": escalation,
            "logs": logs,
        }
