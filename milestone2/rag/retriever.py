"""
SupportPilot Milestone 2 - Stage 2: Knowledge Base Retriever
------------------------------------------------------------
Implements in-memory TF-IDF + fast sparse dot-product retrieval over
`data/knowledge_base.json`, enforcing MIN_RELEVANCE = 0.25.
"""

import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_KB_PATH = os.path.join(BASE_DIR, "data", "knowledge_base.json")

MIN_RELEVANCE = 0.25


class KnowledgeRetriever:
    """In-memory TF-IDF + fast sparse dot-product retriever for IT knowledge base articles."""

    def __init__(self, kb_path=DEFAULT_KB_PATH):
        self.kb_path = kb_path
        self.articles = []
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.kb_matrix = None
        self.doc_vectors_T = None
        self._load_and_index()

    def _load_and_index(self):
        if not os.path.exists(self.kb_path):
            raise FileNotFoundError(f"Knowledge base file not found at '{self.kb_path}'.")

        with open(self.kb_path, "r", encoding="utf-8") as f:
            self.articles = json.load(f)

        if not self.articles:
            self.kb_matrix = None
            self.doc_vectors_T = None
            return

        # Combine title (weighted twice for strong topic matching), category, and content
        # TfidfVectorizer L2-normalizes rows by default, so dot product == cosine similarity
        corpus = [
            f"{art['title']} {art['title']} {art['category']} {art['content']}"
            for art in self.articles
        ]
        self.kb_matrix = self.vectorizer.fit_transform(corpus)
        self.doc_vectors_T = self.kb_matrix.T.tocsc()

    def retrieve(self, query, category=None, top_k=3, min_relevance=MIN_RELEVANCE):
        """
        Retrieve the top-k KB articles matching `query` and annotate each with
        `used = (score >= min_relevance)`.
        `results` contains only qualifying (`used`) articles; `top_articles` contains
        all top-k candidates so the UI can display both used and below-threshold rows.
        """
        if not query or not str(query).strip() or self.kb_matrix is None or not self.articles:
            return {
                "status": "INSUFFICIENT_KNOWLEDGE",
                "top_score": 0.0,
                "min_relevance": min_relevance,
                "results": [],
                "top_articles": [],
            }

        query_vec = self.vectorizer.transform([str(query)])
        if query_vec.nnz == 0:
            return {
                "status": "INSUFFICIENT_KNOWLEDGE",
                "top_score": 0.0,
                "min_relevance": min_relevance,
                "results": [],
                "top_articles": [],
            }

        # Fast sparse dot product on L2-normalized TF-IDF vectors (avoids sklearn validation overhead)
        similarities = (query_vec @ self.doc_vectors_T).toarray().ravel()
        ranked_indices = similarities.argsort()[::-1][:top_k]

        top_score = float(similarities[ranked_indices[0]]) if len(ranked_indices) > 0 else 0.0
        top_articles = []
        used_results = []

        for idx in ranked_indices:
            score = float(similarities[idx])
            article = self.articles[idx]
            is_used = score >= min_relevance
            entry = {
                "id": article["id"],
                "title": article["title"],
                "category": article["category"],
                "last_updated": article["last_updated"],
                "content": article["content"],
                "relevance_score": round(score, 4),
                "relevance_pct": round(score * 100),
                "used": is_used,
            }
            top_articles.append(entry)
            if is_used:
                used_results.append(entry)

        if not used_results:
            return {
                "status": "INSUFFICIENT_KNOWLEDGE",
                "top_score": round(top_score, 4),
                "min_relevance": min_relevance,
                "results": [],
                "top_articles": top_articles,
            }

        return {
            "status": "SUCCESS",
            "top_score": round(top_score, 4),
            "min_relevance": min_relevance,
            "results": used_results,
            "top_articles": top_articles,
        }


_cached_retriever = None


def get_retriever(kb_path=DEFAULT_KB_PATH):
    """Return a cached KnowledgeRetriever instance so the TF-IDF KB index is built once."""
    global _cached_retriever
    if _cached_retriever is None:
        _cached_retriever = KnowledgeRetriever(kb_path=kb_path)
    return _cached_retriever
