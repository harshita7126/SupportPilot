"""
SupportPilot Milestone 2 - 4-Stage RAG Pipeline Orchestrator
------------------------------------------------------------
Runs the complete Retrieval-Augmented Generation workflow:
  1. Ticket Analysis & Query Generation
  2. Knowledge Base Retrieval (TF-IDF + sparse dot product, MIN_RELEVANCE = 0.25)
  3. Context Augmentation
  4. Grounded Response Generation (Structured: likely_cause, steps, escalate_if)
"""

import time
from .analyzer import analyze_ticket
from .retriever import get_retriever, MIN_RELEVANCE
from .generator import build_context, generate_resolution


def run_rag_pipeline(ticket, top_k=3, min_relevance=MIN_RELEVANCE):
    """Execute the 4-stage RAG pipeline and return structured outputs + per-stage timings."""
    pipeline_start = time.perf_counter()

    # Stage 1: Ticket Analysis & Query Generation
    s1_start = time.perf_counter()
    analysis = analyze_ticket(
        title=ticket.get("title", ""),
        description=ticket.get("description", ""),
        predicted_category=ticket.get("category", ""),
        priority=ticket.get("priority", ""),
    )
    analysis_ms = round((time.perf_counter() - s1_start) * 1000, 2)

    # Stage 2: Knowledge Base Retrieval (top 3 articles annotated with used=True/False)
    s2_start = time.perf_counter()
    retriever = get_retriever()
    retrieval = retriever.retrieve(
        query=analysis["search_query"],
        category=ticket.get("category"),
        top_k=top_k,
        min_relevance=min_relevance,
    )
    used_docs = retrieval["results"]
    top_articles = retrieval["top_articles"]
    retrieval_ms = round((time.perf_counter() - s2_start) * 1000, 2)
    has_kb_match = retrieval["status"] == "SUCCESS" and len(used_docs) > 0

    # Stage 3: Context Augmentation
    s3_start = time.perf_counter()
    augmented_context = build_context(used_docs)
    augmentation_ms = round((time.perf_counter() - s3_start) * 1000, 2)

    # Stage 4: Response Generation
    s4_start = time.perf_counter()
    generation = generate_resolution(ticket, used_docs, context_text=augmented_context)
    generation_ms = round((time.perf_counter() - s4_start) * 1000, 2)

    total_ms = round((time.perf_counter() - pipeline_start) * 1000, 2)
    rag_status = "RESOLVED_WITH_KB" if has_kb_match else "INSUFFICIENT_KNOWLEDGE"
    top_relevance_pct = used_docs[0]["relevance_pct"] if has_kb_match else (
        top_articles[0]["relevance_pct"] if top_articles else 0
    )

    stage_timings = {
        "analysis_ms": analysis_ms,
        "retrieval_ms": retrieval_ms,
        "augmentation_ms": augmentation_ms,
        "generation_ms": generation_ms,
        "total_ms": total_ms,
    }

    stages = [
        {
            "step": 1,
            "name": "Ticket Analysis & Query Generation",
            "status": "completed",
            "time_ms": analysis_ms,
        },
        {
            "step": 2,
            "name": "Knowledge Base Retrieval",
            "status": "completed" if has_kb_match else "insufficient",
            "time_ms": retrieval_ms,
        },
        {
            "step": 3,
            "name": "Context Augmentation",
            "status": "completed" if has_kb_match else "skipped",
            "time_ms": augmentation_ms,
        },
        {
            "step": 4,
            "name": "Response Generation",
            "status": "completed" if has_kb_match else "fallback",
            "time_ms": generation_ms,
        },
    ]

    return {
        "rag_status": rag_status,
        "keywords": analysis["keywords"],
        "search_query": analysis["search_query"],
        "retrieved_docs": top_articles,
        "used_kb_count": len(used_docs),
        "top_relevance_pct": top_relevance_pct,
        "augmented_context": augmented_context,
        "resolution": {
            "likely_cause": generation["likely_cause"],
            "steps": generation["steps"],
            "escalate_if": generation["escalate_if"],
            "resolution_text": generation["resolution_text"],
            "generator_mode": generation["generator_mode"],
        },
        "resolution_text": generation["resolution_text"],
        "citations": generation["citations"],
        "generator_mode": generation["generator_mode"],
        "stage_timings": stage_timings,
        "stages": stages,
        "rag_response_time_ms": total_ms,
    }
