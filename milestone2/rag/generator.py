"""
SupportPilot Milestone 2 - Stage 3 & 4: Context Augmentation & Resolution Generator
---------------------------------------------------------------------------------
Formats retrieved KB documents into grounded context (`build_context`) and
generates step-by-step IT resolutions (`generate_resolution`) using Google Gemini
when GOOGLE_API_KEY is configured, with automatic fallback to a deterministic
extractive grounded generator so offline demos work 100% reliably.
"""

import os
import re
import requests

GEMINI_API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-2.5-flash:generateContent"
)

STEP_LINE_PATTERN = re.compile(r"^\s*\d+\.\s+(.*)$")


def build_context(results):
    """
    Stage 3 (Context Augmentation):
    Format retrieved KB articles with IDs, titles, categories, and relevance scores.
    """
    if not results:
        return ""

    sections = []
    for doc in results:
        section = (
            f"[{doc['id']}] {doc['title']} "
            f"(Category: {doc['category']} | Relevance: {doc['relevance_pct']}% | Updated: {doc['last_updated']})\n"
            f"{doc['content']}"
        )
        sections.append(section)

    return "\n\n---\n\n".join(sections)


def _call_gemini_api(api_key, ticket, context_text):
    """Call Google Gemini REST API with strict KB-grounding instructions."""
    prompt = (
        "You are SupportPilot, an enterprise IT support resolution assistant.\n"
        "Generate a concise, clear, step-by-step troubleshooting resolution for the IT ticket below.\n"
        "STRICT RULES:\n"
        "1. Rely ONLY on the Retrieved Knowledge Base Context below. Do not invent commands, URLs, or policies.\n"
        "2. Format the resolution as numbered steps (1., 2., 3., ...).\n"
        "3. Include explicit source citations in the format: Source: KBxxx – Article Title.\n\n"
        f"Ticket Title: {ticket.get('title', '')}\n"
        f"Ticket Description: {ticket.get('description', '')}\n"
        f"Predicted Category: {ticket.get('category', '')} | Severity: {ticket.get('severity', '')} ({ticket.get('priority', '')})\n\n"
        f"Retrieved Knowledge Base Context:\n{context_text}\n"
    )

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 600,
        },
    }

    response = requests.post(
        GEMINI_API_URL,
        params={"key": api_key},
        json=payload,
        timeout=12,
    )
    response.raise_for_status()
    data = response.json()

    candidates = data.get("candidates", [])
    if not candidates:
        raise ValueError("Gemini API returned no candidates.")

    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts).strip()
    if not text:
        raise ValueError("Gemini API returned empty text.")
    return text


def _extractive_grounded_resolution(ticket, retrieved_docs):
    """
    Deterministic offline grounded generator:
    Extracts numbered troubleshooting steps directly from the top retrieved KB
    articles and attaches explicit KB source citations.
    """
    title = ticket.get("title", "IT Support Request")
    category = ticket.get("category", "General")
    priority = ticket.get("priority", "P3")

    steps = []
    seen_steps = set()

    # Prioritize steps from the highest-scoring KB article, then supplement from 2nd if needed
    for doc_idx, doc in enumerate(retrieved_docs):
        doc_lines = doc["content"].splitlines()
        limit_for_doc = 5 if doc_idx == 0 else 2
        added_from_doc = 0

        for line in doc_lines:
            match = STEP_LINE_PATTERN.match(line)
            if not match:
                continue
            step_body = match.group(1).strip()
            normalized = step_body.lower()
            if normalized not in seen_steps:
                seen_steps.add(normalized)
                steps.append((step_body, doc["id"], doc["title"]))
                added_from_doc += 1
            if added_from_doc >= limit_for_doc:
                break

        if len(steps) >= 6:
            break

    lines = [
        f"Recommended Resolution for: {title} ({category} | {priority})",
        "",
    ]
    for idx, (step_body, doc_id, _) in enumerate(steps, start=1):
        lines.append(f"{idx}. {step_body} [{doc_id}]")

    lines.append("")
    lines.append("Sources:")
    for doc in retrieved_docs:
        lines.append(f"- Source: {doc['id']} – {doc['title']} (Relevance: {doc['relevance_pct']}%)")

    return "\n".join(lines)


def generate_resolution(ticket, retrieved_docs, context_text=None):
    """
    Stage 4 (Response Generation):
    Generate a grounded resolution from `retrieved_docs`.
    - Returns an insufficient-knowledge escalation message if `retrieved_docs` is empty.
    - Uses Google Gemini API if GOOGLE_API_KEY is set in environment/.env.
    - Automatically falls back to the offline extractive grounded generator otherwise.
    """
    if not retrieved_docs:
        category = ticket.get("category", "Unknown")
        priority = ticket.get("priority", "P3")
        insufficient_msg = (
            "Insufficient Knowledge Base Coverage (INSUFFICIENT_KNOWLEDGE)\n\n"
            "No internal knowledge base articles met the minimum relevance threshold (25.0%) "
            "for this ticket.\n\n"
            "Recommended Next Steps:\n"
            f"1. Route this {category} ({priority}) ticket to Tier-2 IT Support for manual triage.\n"
            "2. Request any relevant screenshots, error codes, or device asset tags from the user.\n"
            "3. Once resolved, document the fix as a new KB article to improve future RAG coverage."
        )
        return {
            "resolution_text": insufficient_msg,
            "citations": [],
            "generator_mode": "insufficient_knowledge",
        }

    if context_text is None:
        context_text = build_context(retrieved_docs)

    citations = [
        {
            "id": doc["id"],
            "title": doc["title"],
            "category": doc["category"],
            "relevance_pct": doc["relevance_pct"],
        }
        for doc in retrieved_docs
    ]

    api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if api_key:
        try:
            gemini_text = _call_gemini_api(api_key, ticket, context_text)
            return {
                "resolution_text": gemini_text,
                "citations": citations,
                "generator_mode": "gemini",
            }
        except Exception as exc:
            print(f"[RAG] Gemini API unavailable ({exc}); falling back to offline grounded generator.")

    extractive_text = _extractive_grounded_resolution(ticket, retrieved_docs)
    return {
        "resolution_text": extractive_text,
        "citations": citations,
        "generator_mode": "extractive_grounded",
    }
