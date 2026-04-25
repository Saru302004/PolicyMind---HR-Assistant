"""Request and response schemas for the HTTP API."""

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Incoming user query."""

    query: str = Field(..., min_length=2)
    top_k: int | None = Field(default=None, ge=1, le=20)


class Source(BaseModel):
    """Source citation returned by the assistant."""

    file_name: str
    page_number: int | None = None
    chunk_id: str | None = None
    score: float | None = None


class QueryResponse(BaseModel):
    """Structured assistant response."""

    type: str
    answer: str
    sources: list[Source] = Field(default_factory=list)
    confidence: float


class IngestRequest(BaseModel):
    """Optional ingest override."""

    docs_path: str | None = None


class IngestResponse(BaseModel):
    """Document ingestion summary."""

    documents_processed: int
    chunks_created: int
    vector_store_path: str
