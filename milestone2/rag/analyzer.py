"""
SupportPilot Milestone 2 - Stage 1: Ticket Analyzer & Query Generator
-------------------------------------------------------------------
Extracts technical keywords from the submitted ticket text and combines
them with Milestone 1's predicted category and priority to build a clean,
high-signal search query for Knowledge Base retrieval.
"""

import re
from preprocess import clean_text

# Common conversational filler words that add noise to KB retrieval queries
DOMAIN_STOPWORDS = {
    "hi", "hello", "hey", "please", "help", "thanks", "thank", "you",
    "dear", "team", "support", "issue", "problem", "having", "facing",
    "unable", "cannot", "cant", "could", "would", "need", "needs",
    "today", "yesterday", "since", "morning", "currently", "getting",
    "working", "work", "does", "doesnt", "doesn", "not", "very", "really",
    "keep", "keeps", "showing", "error", "message", "tried", "trying",
    "also", "just", "now", "when", "with", "from", "that", "this", "the",
    "and", "for", "are", "was", "were", "has", "have", "had", "my", "our",
    "your", "its", "it", "all", "can", "but", "into", "onto", "about",
}

TOKEN_PATTERN = re.compile(r"[a-z0-9][a-z0-9\-/+]*")


def extract_technical_keywords(title, description, max_keywords=12):
    """Extract deduplicated technical keywords from ticket title and description."""
    cleaned = clean_text(f"{title or ''} {description or ''}")
    tokens = TOKEN_PATTERN.findall(cleaned)

    keywords = []
    seen = set()
    for token in tokens:
        if len(token) < 2:
            continue
        if token in DOMAIN_STOPWORDS:
            continue
        if token not in seen:
            seen.add(token)
            keywords.append(token)
        if len(keywords) >= max_keywords:
            break

    return keywords


def analyze_ticket(title, description, predicted_category="", priority=""):
    """
    Stage 1 of the RAG pipeline:
    Analyze the ticket, extract technical keywords, and generate a clean
    search query enriched with Milestone 1's predicted category.
    """
    keywords = extract_technical_keywords(title, description)
    cleaned_title = clean_text(title)
    cleaned_desc = clean_text(description)

    query_parts = []
    if predicted_category and predicted_category != "Unknown":
        query_parts.append(predicted_category.lower())

    if keywords:
        query_parts.extend(keywords)
    else:
        # Fallback if all tokens were filtered as stopwords
        fallback_text = f"{cleaned_title} {cleaned_desc}".strip()
        if fallback_text:
            query_parts.append(fallback_text)

    # Deduplicate while preserving order
    ordered_terms = []
    seen_terms = set()
    for term in query_parts:
        if term not in seen_terms:
            seen_terms.add(term)
            ordered_terms.append(term)

    search_query = " ".join(ordered_terms).strip()

    return {
        "search_query": search_query,
        "keywords": keywords,
        "predicted_category": predicted_category or "Unknown",
        "priority": priority or "P3",
    }
