"""Query routing across RAG, analytics, and rejection handlers."""

from services.analytics import HRAnalyticsEngine
from services.cache import TTLCache
from services.classifier import QueryClassifier
from services.evaluation import EvaluationHook
from services.rag_pipeline import RAGPipeline
from utils.logging import get_logger

logger = get_logger(__name__)


class QueryRouter:
    """Route user queries to the correct subsystem."""

    def __init__(
        self,
        classifier: QueryClassifier,
        rag_pipeline: RAGPipeline,
        analytics_engine: HRAnalyticsEngine,
        default_top_k: int,
        cache: TTLCache | None = None,
        evaluator: EvaluationHook | None = None,
    ) -> None:
        """Initialize query router dependencies."""

        self.classifier = classifier
        self.rag_pipeline = rag_pipeline
        self.analytics_engine = analytics_engine
        self.default_top_k = default_top_k
        self.cache = cache or TTLCache()
        self.evaluator = evaluator or EvaluationHook()

    def route(self, query: str, top_k: int | None = None) -> dict[str, object]:
        """Classify and route a query, returning a structured response."""

        cache_key = f"{query}:{top_k or self.default_top_k}"
        cached = self.cache.get(cache_key)
        if cached:
            return cached

        classification = self.classifier.classify(query)
        logger.info("query=%r classification=%s confidence=%.2f", query, classification.label, classification.confidence)

        if classification.label == "rag":
            result = self.rag_pipeline.answer(query=query, top_k=top_k or self.default_top_k)
            response = {
                "type": "rag",
                "answer": result.answer,
                "sources": result.sources,
                "confidence": result.confidence,
            }
            logger.info("rag_sources=%s", result.sources)
        elif classification.label == "analytics":
            result = self.analytics_engine.answer(query)
            response = {
                "type": "analytics",
                "answer": result["answer"],
                "sources": [],
                "confidence": result["confidence"],
            }
        else:
            response = {
                "type": "reject",
                "answer": "I can help with HR policies and HR dataset analytics only.",
                "sources": [],
                "confidence": classification.confidence,
            }

        self.evaluator.record(
            query=query,
            answer=str(response["answer"]),
            context_count=len(response["sources"]),
            confidence=float(response["confidence"]),
        )
        logger.info("response_type=%s confidence=%.2f", response["type"], response["confidence"])
        if response["type"] != "reject":
            self.cache.set(cache_key, response)
        return response
