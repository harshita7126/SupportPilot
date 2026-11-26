"""
SupportPilot Milestone 2 - 4-Stage RAG Pipeline Orchestrator
------------------------------------------------------------
Runs the complete Retrieval-Augmented Generation workflow:
  1. Ticket Analysis & Query Generation
  2. Knowledge Base Retrieval (TF-IDF + Cosine Similarity, MIN_RELEVANCE = 0.25)
  3. Context Augmentation
  4. Grounded Response Generation (Gemini API or Offline Extractive Fallback)
"""

import time
from .analyzer import analyze_ticket
from .retriever import get_retriever, MIN_RELEVANCE
from .generator import build_context, generate_resolution


def run_rag_pipeline(ticket, top_k=3, min_relevance=MIN_RELEVANCE):
    """
    Execute the 4-stage RAG pipeline for a ticket dictionary containing:
    title, description, category, severity, priority.
    Returns structured results, stage statuses, and real elapsed time in ms.
    """
    pipeline_start = time.perf_counter()
    stages = []

    # Stage 1: Ticket Analysis & Query Generation
    s1_start = time.perf_counter()
    analysis = analyze_ticket(
        title=ticket.get("title", ""),
        description=ticket.get("description", ""),
        predicted_category=ticket.get("category", ""),
        priority=ticket.get("priority", ""),
    )
    s1_ms = round((time.perf_counter() - s1_start) * 1000, 2)
    stages.append({
        "step": 1,
        "name": "Ticket Analysis",
        "status": "completed",
        "detail": f"Query: '{analysis['search_query'][:60]}'",
        "time_ms": s1_ms,
    })

    # Stage 2: Knowledge Base Retrieval
    s2_start = time.perf_counter()
    retriever = get_retriever()
    retrieval = retriever.retrieve(
        query=analysis["search_query"],
        category=ticket.get("category"),
        top_k=top_k,
        min_relevance=min_relevance,
    )
    retrieved_docs = retrieval["results"]
    s2_ms = round((time.perf_counter() - s2_start) * 1000, 2)
    has_kb_match = retrieval["status"] == "SUCCESS" and len(retrieved_docs) > 0
    stages.append({
        "step": 2,
        "name": "Knowledge Retrieval",
        "status": "completed" if has_kb_match else "insufficient",
        "detail": (
            f"Matched {len(retrieved_docs)} article(s) (Top: {retrieved_docs[0]['relevance_pct']}%)"
            if has_kb_match
            else f"No match >= {int(min_relevance * 100)}% threshold"
        ),
        "time_ms": s2_ms,
    })

    # Stage 3: Context Augmentation
    s3_start = time.perf_counter()
    context_text = build_context(retrieved_docs)
    s3_ms = round((time.perf_counter() - s3_start) * 1000, 2)
    stages.append({
        "step": 3,
        "name": "Context Augmentation",
        "status": "completed" if has_kb_match else "skipped",
        "detail": (
            f"Augmented {len(retrieved_docs)} grounded KB source(s)"
            if has_kb_match
            else "Skipped (no qualifying KB context)"
        ),
        "time_ms": s3_ms,
    })

    # Stage 4: Response Generation
    s4_start = time.perf_counter()
    generation = generate_resolution(ticket, retrieved_docs, context_text=context_text)
    s4_ms = round((time.perf_counter() - s4_start) * 1000, 2)
    stages.append({
        "step": 4,
        "name": "Response Generation",
        "status": "completed" if has_kb_match else "fallback",
        "detail": (
            f"Mode: {generation['generator_mode']}"
        ),
        "time_ms": s4_ms,
    })

    rag_response_time_ms = round((time.perf_counter() - pipeline_start) * 1000, 2)
    rag_status = "RESOLVED_WITH_KB" if has_kb_match else "INSUFFICIENT_KNOWLEDGE"
    top_relevance_pct = retrieved_docs[0]["relevance_pct"] if has_kb_match else 0.0

    return {
        "rag_status": rag_status,
        "query_analysis": analysis,
        "retrieved_docs": retrieved_docs,
        "top_relevance_pct": top_relevance_pct,
        "context": context_text,
        "resolution_text": generation["resolution_text"],
        "citations": generation["citations"],
        "generator_mode": generation["generator_mode"],
        "stages": stages,
        "rag_response_time_ms": rag_response_time_ms,
    }
