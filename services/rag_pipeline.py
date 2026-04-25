"""Retrieval-augmented answering for HR policy questions."""

from dataclasses import dataclass

from google import genai

from services.chunking import TextChunk
from services.embeddings import BaseEmbedder
from services.vector_store import FAISSVectorStore


@dataclass(frozen=True)
class RAGResult:
    """RAG answer payload."""

    answer: str
    sources: list[dict[str, str | int | float | None]]
    confidence: float


class RAGPipeline:
    """Retrieve policy chunks and answer with strict context guardrails."""

    def __init__(
        self,
        embedder: BaseEmbedder,
        vector_store: FAISSVectorStore,
        similarity_threshold: float,
        llm_provider: str = "none",
        gemini_api_key: str | None = None,
        gemini_model: str = "gemini-2.5-flash",
    ) -> None:
        """Initialize the RAG pipeline."""

        self.embedder = embedder
        self.vector_store = vector_store
        self.similarity_threshold = similarity_threshold
        self.llm_provider = llm_provider.lower()
        self.gemini_model = gemini_model
        if self.llm_provider not in {"none", "gemini"}:
            raise ValueError("LLM_PROVIDER must be 'gemini' or 'none'")
        if self.llm_provider == "gemini" and not gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        self.gemini_client = genai.Client(api_key=gemini_api_key) if self.llm_provider == "gemini" and gemini_api_key else None

    def answer(self, query: str, top_k: int) -> RAGResult:
        """Answer a policy query using retrieved context only."""

        query_embedding = self.embedder.embed_query(query)
        matches = [
            (chunk, score)
            for chunk, score in self.vector_store.search(query_embedding, top_k=top_k)
            if score >= self.similarity_threshold
        ]
        if not matches:
            answer = self._generate_hr_fallback_answer(query)
            confidence = 0.35 if self.gemini_client else 0.0
            return RAGResult(answer=answer, sources=[], confidence=confidence)

        answer = self._generate_answer(query, matches)
        sources = [self._source_payload(chunk, score) for chunk, score in matches]
        confidence = round(sum(score for _, score in matches) / len(matches), 3)
        return RAGResult(answer=answer, sources=sources, confidence=confidence)

    def _generate_answer(self, query: str, matches: list[tuple[TextChunk, float]]) -> str:
        """Generate an answer with a configured LLM, otherwise return an extractive answer."""

        context = self._format_context(matches)
        if self.gemini_client:
            prompt = self._build_prompt(query=query, context=context)
            response = self.gemini_client.models.generate_content(
                model=self.gemini_model,
                contents=prompt,
            )
            return response.text or "I don't know."
        return self._extractive_answer(matches)

    def _generate_hr_fallback_answer(self, query: str) -> str:
        """Answer an HR query with Gemini when no policy chunks are retrieved."""

        if not self.gemini_client:
            return "I don't know."
        prompt = self._build_hr_fallback_prompt(query)
        response = self.gemini_client.models.generate_content(
            model=self.gemini_model,
            contents=prompt,
        )
        return response.text or "I don't know."

    @staticmethod
    def _build_prompt(query: str, context: str) -> str:
        """Build a guarded RAG prompt."""

        return (
            "Use only the context below to answer the question.\n"
            "If the answer is not explicitly supported by the context, say \"I don't know.\"\n"
            "Keep the answer concise and cite policy facts, not assumptions.\n\n"
            f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
        )

    @staticmethod
    def _build_hr_fallback_prompt(query: str) -> str:
        """Build a general HR-only fallback prompt."""

        return (
            "You are an enterprise HR assistant.\n"
            "The policy vector search did not find a relevant internal policy chunk.\n"
            "Answer only if the question is about HR, workplace policies, employee benefits, "
            "leave, attendance, conduct, payroll, reimbursement, hiring, training, performance, "
            "or employee lifecycle topics.\n"
            "If the question is not HR-related, reply exactly: "
            "\"I can help with HR policies and HR dataset analytics only.\"\n"
            "When answering without internal policy context, be concise and say that the user "
            "should confirm company-specific rules with HR.\n\n"
            f"Question: {query}\nAnswer:"
        )

    @staticmethod
    def _format_context(matches: list[tuple[TextChunk, float]]) -> str:
        """Format retrieved chunks for the prompt."""

        blocks = []
        for chunk, score in matches:
            blocks.append(
                f"[{chunk.metadata.get('file_name')} page {chunk.metadata.get('page_number')} score {score:.3f}]\n"
                f"{chunk.text}"
            )
        return "\n\n".join(blocks)

    @staticmethod
    def _extractive_answer(matches: list[tuple[TextChunk, float]]) -> str:
        """Return a compact extractive answer when no chat model is configured."""

        best_chunk = matches[0][0]
        snippet = best_chunk.text.strip()
        if len(snippet) > 900:
            snippet = snippet[:900].rsplit(" ", 1)[0] + "..."
        return snippet or "I don't know."

    @staticmethod
    def _source_payload(chunk: TextChunk, score: float) -> dict[str, str | int | float | None]:
        """Convert a chunk into an API source object."""

        return {
            "file_name": str(chunk.metadata.get("file_name")),
            "page_number": chunk.metadata.get("page_number"),
            "chunk_id": chunk.chunk_id,
            "score": round(score, 3),
        }
