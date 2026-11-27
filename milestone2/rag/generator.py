"""
SupportPilot Milestone 2 - Stage 3 & 4: Context Augmentation & Resolution Generator
---------------------------------------------------------------------------------
Formats retrieved KB documents into grounded context (`build_context`) and
generates structured IT resolutions (`likely_cause`, `steps`, `escalate_if`)
using Google Gemini when GOOGLE_API_KEY is configured, with automatic fallback
to a deterministic extractive grounded generator for sub-millisecond offline demos.
"""

import json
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
    Format qualifying KB articles with IDs, titles, categories, dates, and relevance scores.
    """
    if not results:
        return "No internal knowledge base articles met the minimum relevance threshold (25%)."

    sections = []
    for doc in results:
        section = (
            f"[{doc['id']}] {doc['title']} "
            f"(Category: {doc['category']} | Relevance: {doc['relevance_pct']}% | Updated: {doc['last_updated']})\n"
            f"{doc['content']}"
        )
        sections.append(section)

    return "\n\n---\n\n".join(sections)


def _call_gemini_structured(api_key, ticket, retrieved_docs, context_text):
    """Call Google Gemini REST API requesting strict JSON output grounded in KB context."""
    prompt = (
        "You are SupportPilot, an enterprise IT support resolution assistant.\n"
        "Respond ONLY with valid JSON matching this schema:\n"
        "{\n"
        '  "likely_cause": "1-2 concise sentences grounded in the KB context",\n'
        '  "steps": [{"text": "Actionable step", "source_id": "KB001", "source_title": "Article Title"}],\n'
        '  "escalate_if": "1-2 sentences describing when to escalate to Tier-2"\n'
        "}\n"
        "Rely ONLY on the Retrieved Knowledge Base Context below.\n\n"
        f"Ticket Title: {ticket.get('title', '')}\n"
        f"Ticket Description: {ticket.get('description', '')}\n"
        f"Category: {ticket.get('category', '')} | Priority: {ticket.get('priority', '')}\n\n"
        f"Retrieved Knowledge Base Context:\n{context_text}\n"
    )

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.15,
            "maxOutputTokens": 650,
            "responseMimeType": "application/json",
        },
    }

    response = requests.post(
        GEMINI_API_URL,
        params={"key": api_key},
        json=payload,
        timeout=10,
    )
    response.raise_for_status()
    data = response.json()
    text = "".join(
        part.get("text", "")
        for part in data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    ).strip()
    parsed = json.loads(text)
    if not isinstance(parsed.get("steps"), list) or not parsed.get("likely_cause"):
        raise ValueError("Incomplete JSON from Gemini.")
    return parsed


def _build_plain_text(likely_cause, steps, escalate_if):
    """Build a clean plain-text representation for copy/export."""
    lines = [f"Likely cause: {likely_cause}", "", "Recommended resolution:"]
    for idx, st in enumerate(steps, start=1):
        lines.append(f"{idx}. {st['text']}")
        if st.get("source_id"):
            lines.append(f"   Source: {st['source_id']} - {st.get('source_title', '')}")
    lines.extend(["", f"Escalate if: {escalate_if}"])
    return "\n".join(lines)


def _extractive_grounded_resolution(ticket, retrieved_docs):
    """
    Deterministic offline grounded generator:
    Produces `likely_cause`, cited `steps`, and `escalate_if` directly from
    qualifying KB articles in sub-millisecond time.
    """
    top_doc = retrieved_docs[0]
    category = ticket.get("category", top_doc["category"])
    priority = ticket.get("priority", "P3")

    likely_cause = (
        f"Based on {top_doc['id']} ({top_doc['title']}), this {category} issue is commonly "
        f"caused by client configuration drift, stale session/cache state, or local connectivity "
        f"interruptions matching the reported symptoms."
    )

    steps = []
    seen_steps = set()
    for doc_idx, doc in enumerate(retrieved_docs):
        limit_for_doc = 4 if doc_idx == 0 else 2
        added = 0
        for line in doc["content"].splitlines():
            match = STEP_LINE_PATTERN.match(line)
            if not match:
                continue
            step_body = match.group(1).strip()
            norm = step_body.lower()
            if norm not in seen_steps:
                seen_steps.add(norm)
                steps.append({
                    "text": step_body,
                    "source_id": doc["id"],
                    "source_title": doc["title"],
                })
                added += 1
            if added >= limit_for_doc:
                break
        if len(steps) >= 5:
            break

    escalate_if = (
        f"Escalate to Tier-2 {category} Support (Priority {priority}) if the issue persists after "
        f"completing all steps above, affects multiple employees simultaneously, or requires "
        f"administrative firewall/directory/hardware replacement."
    )

    return {
        "likely_cause": likely_cause,
        "steps": steps,
        "escalate_if": escalate_if,
    }


def generate_resolution(ticket, retrieved_docs, context_text=None):
    """
    Stage 4 (Response Generation):
    Return structured resolution (`likely_cause`, `steps`, `escalate_if`, `resolution_text`).
    """
    if not retrieved_docs:
        category = ticket.get("category", "IT")
        priority = ticket.get("priority", "P3")
        likely_cause = (
            "No internal knowledge base articles met the minimum 25% relevance threshold "
            "for this ticket description, so an automated root cause cannot be safely confirmed."
        )
        steps = [
            {
                "text": f"Route this {category} ({priority}) ticket directly to a Tier-2 Human Support Engineer for manual diagnosis.",
                "source_id": "",
                "source_title": "",
            },
            {
                "text": "Collect exact error screenshots, timestamps, and affected device/application identifiers from the user.",
                "source_id": "",
                "source_title": "",
            },
        ]
        escalate_if = (
            "Immediate human escalation required — below 25% KB relevance threshold. "
            "Document the final resolution as a new KB article once closed."
        )
        return {
            "likely_cause": likely_cause,
            "steps": steps,
            "escalate_if": escalate_if,
            "resolution_text": _build_plain_text(likely_cause, steps, escalate_if),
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
            structured = _call_gemini_structured(api_key, ticket, retrieved_docs, context_text)
            return {
                "likely_cause": structured["likely_cause"],
                "steps": structured["steps"],
                "escalate_if": structured["escalate_if"],
                "resolution_text": _build_plain_text(
                    structured["likely_cause"],
                    structured["steps"],
                    structured["escalate_if"],
                ),
                "citations": citations,
                "generator_mode": "gemini",
            }
        except Exception as exc:
            print(f"[RAG] Gemini API unavailable ({exc}); using offline grounded generator.")

    structured = _extractive_grounded_resolution(ticket, retrieved_docs)
    return {
        "likely_cause": structured["likely_cause"],
        "steps": structured["steps"],
        "escalate_if": structured["escalate_if"],
        "resolution_text": _build_plain_text(
            structured["likely_cause"],
            structured["steps"],
            structured["escalate_if"],
        ),
        "citations": citations,
        "generator_mode": "extractive_grounded",
    }
