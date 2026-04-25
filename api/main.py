"""FastAPI backend for the Enterprise HR Assistant."""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from api.schemas import IngestRequest, IngestResponse, QueryRequest, QueryResponse
from services.analytics import HRAnalyticsEngine
from services.chunking import SemanticChunker
from services.classifier import QueryClassifier
from services.embeddings import BaseEmbedder, build_embedder
from services.pdf_processor import PDFProcessor
from services.rag_pipeline import RAGPipeline
from services.router import QueryRouter
from services.vector_store import FAISSVectorStore
from utils.config import Settings, get_settings
from utils.logging import configure_logging, get_logger

settings = get_settings()
configure_logging(settings)
logger = get_logger(__name__)

app = FastAPI(title="Enterprise HR Assistant", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://127.0.0.1:8001",
        "http://localhost:8001",
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _resolve_path(path: Path | str) -> Path:
    """Resolve a configured path relative to the project root."""

    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = Path.cwd() / resolved
    return resolved


def _build_embedder(settings: Settings) -> BaseEmbedder:
    """Build the configured embedder."""

    return build_embedder()


def _build_router(settings: Settings, embedder: BaseEmbedder, vector_store: FAISSVectorStore) -> QueryRouter:
    """Build a router from current services."""

    rag_pipeline = RAGPipeline(
        embedder=embedder,
        vector_store=vector_store,
        similarity_threshold=settings.similarity_threshold,
        llm_provider=settings.llm_provider,
        gemini_api_key=settings.gemini_api_key,
        gemini_model=settings.gemini_chat_model,
    )
    analytics_engine = HRAnalyticsEngine(_resolve_path(settings.hr_dataset_path))
    return QueryRouter(
        classifier=QueryClassifier(),
        rag_pipeline=rag_pipeline,
        analytics_engine=analytics_engine,
        default_top_k=settings.retrieval_top_k,
    )


@app.on_event("startup")
def startup() -> None:
    """Initialize services when the API starts."""

    embedder = _build_embedder(settings)
    vector_store = FAISSVectorStore.load(_resolve_path(settings.vector_store_path), dimension=embedder.dimension)
    app.state.settings = settings
    app.state.embedder = embedder
    app.state.vector_store = vector_store
    app.state.router = _build_router(settings, embedder, vector_store)
    logger.info("startup complete vector_count=%s", vector_store.index.ntotal)


@app.get("/health")
def health() -> dict[str, object]:
    """Return service health and index status."""

    vector_store: FAISSVectorStore = app.state.vector_store
    return {"status": "ok", "vectors": vector_store.index.ntotal}


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Redirect browser users to the interactive API docs."""

    return RedirectResponse(url="/docs")


@app.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest) -> IngestResponse:
    """Ingest policy documents into the local FAISS vector store."""

    current_settings: Settings = app.state.settings
    docs_path = _resolve_path(request.docs_path or current_settings.policy_docs_path)
    processor = PDFProcessor()
    chunker = SemanticChunker(
        chunk_size_tokens=current_settings.chunk_size_tokens,
        overlap_tokens=current_settings.chunk_overlap_tokens,
    )

    pages = processor.load_documents(docs_path)
    chunks = chunker.chunk_pages(pages)
    if not chunks:
        raise HTTPException(status_code=400, detail="No supported document text found to ingest")

    embedder: BaseEmbedder = app.state.embedder
    embeddings = embedder.embed_texts([chunk.text for chunk in chunks])
    vector_store = FAISSVectorStore(dimension=embedder.dimension)
    vector_store.add(embeddings=embeddings, chunks=chunks)
    vector_store.save(_resolve_path(current_settings.vector_store_path))

    app.state.vector_store = vector_store
    app.state.router = _build_router(current_settings, embedder, vector_store)
    logger.info("ingested documents=%s chunks=%s", len({page.file_name for page in pages}), len(chunks))

    return IngestResponse(
        documents_processed=len({page.file_name for page in pages}),
        chunks_created=len(chunks),
        vector_store_path=str(_resolve_path(current_settings.vector_store_path)),
    )


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> dict[str, object]:
    """Answer an HR policy or analytics query."""

    router: QueryRouter = app.state.router
    return router.route(query=request.query, top_k=request.top_k)
