"""
SupportPilot Milestone 2 - RAG Package
--------------------------------------
Provides Ticket Analysis, TF-IDF Cosine Similarity Knowledge Retrieval,
Grounded Resolution Generation (Gemini + Offline Extractive Fallback),
and the 4-Stage RAG Pipeline orchestrator.
"""

from .analyzer import analyze_ticket
from .retriever import KnowledgeRetriever, get_retriever, MIN_RELEVANCE
from .generator import build_context, generate_resolution
from .pipeline import run_rag_pipeline

__all__ = [
    "analyze_ticket",
    "KnowledgeRetriever",
    "get_retriever",
    "MIN_RELEVANCE",
    "build_context",
    "generate_resolution",
    "run_rag_pipeline",
]
