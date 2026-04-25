"""Semantic-aware chunking for policy documents."""

from dataclasses import dataclass, field
import hashlib
import re

from services.pdf_processor import DocumentPage


@dataclass(frozen=True)
class TextChunk:
    """A searchable text chunk with source metadata."""

    chunk_id: str
    text: str
    metadata: dict[str, str | int | float | None] = field(default_factory=dict)


class SemanticChunker:
    """Build chunks from sentence and paragraph boundaries with token overlap."""

    def __init__(self, chunk_size_tokens: int = 500, overlap_tokens: int = 100) -> None:
        """Initialize chunker sizing."""

        self.chunk_size_tokens = chunk_size_tokens
        self.overlap_tokens = overlap_tokens

    def chunk_pages(self, pages: list[DocumentPage]) -> list[TextChunk]:
        """Chunk all document pages into structured chunks."""

        chunks: list[TextChunk] = []
        for page in pages:
            chunks.extend(self._chunk_page(page))
        return chunks

    def _chunk_page(self, page: DocumentPage) -> list[TextChunk]:
        """Chunk one document page by semantic boundaries."""

        sentences = self._split_semantic_units(page.text)
        chunks: list[TextChunk] = []
        current: list[str] = []
        current_tokens = 0
        chunk_index = 0

        for sentence in sentences:
            token_count = self._count_tokens(sentence)
            if current and current_tokens + token_count > self.chunk_size_tokens:
                chunks.append(self._build_chunk(page, current, chunk_index))
                chunk_index += 1
                current = self._overlap_units(current)
                current_tokens = sum(self._count_tokens(unit) for unit in current)
            current.append(sentence)
            current_tokens += token_count

        if current:
            chunks.append(self._build_chunk(page, current, chunk_index))
        return chunks

    def _build_chunk(self, page: DocumentPage, units: list[str], chunk_index: int) -> TextChunk:
        """Create a chunk and stable ID from source metadata and text."""

        text = " ".join(units).strip()
        raw_id = f"{page.file_name}:{page.page_number}:{chunk_index}:{text[:64]}"
        chunk_id = hashlib.sha1(raw_id.encode("utf-8")).hexdigest()[:16]
        return TextChunk(
            chunk_id=chunk_id,
            text=text,
            metadata={
                "file_name": page.file_name,
                "page_number": page.page_number,
                "source_path": page.source_path,
                "chunk_index": chunk_index,
            },
        )

    def _overlap_units(self, units: list[str]) -> list[str]:
        """Return trailing units that approximately satisfy overlap token count."""

        overlap: list[str] = []
        total = 0
        for unit in reversed(units):
            total += self._count_tokens(unit)
            overlap.insert(0, unit)
            if total >= self.overlap_tokens:
                break
        return overlap

    @staticmethod
    def _split_semantic_units(text: str) -> list[str]:
        """Split text into paragraphs and sentences instead of fixed character windows."""

        units: list[str] = []
        paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n", text) if paragraph.strip()]
        for paragraph in paragraphs:
            sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", paragraph)
            units.extend(sentence.strip() for sentence in sentences if sentence.strip())
        return units or [text]

    @staticmethod
    def _count_tokens(text: str) -> int:
        """Estimate token count with word-like units."""

        return max(1, len(re.findall(r"\w+|[^\w\s]", text)))
