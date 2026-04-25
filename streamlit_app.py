"""Streamlit web UI for the Enterprise HR Assistant."""

from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st


DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"


def get_api_base_url() -> str:
    return os.getenv("HR_ASSIST_API_URL", DEFAULT_API_BASE_URL).rstrip("/")


def get_health(api_base_url: str) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch API health and vector-store status."""

    try:
        response = requests.get(f"{api_base_url}/health", timeout=5)
        response.raise_for_status()
        return response.json(), None
    except requests.RequestException as exc:
        return None, str(exc)


def ingest_documents(api_base_url: str) -> dict[str, Any]:
    """Trigger policy document ingestion."""

    response = requests.post(f"{api_base_url}/ingest", json={}, timeout=120)
    response.raise_for_status()
    return response.json()


def ask_query(api_base_url: str, query: str, top_k: int) -> dict[str, Any]:
    """Send a query to the FastAPI backend."""

    response = requests.post(
        f"{api_base_url}/query",
        json={"query": query, "top_k": top_k},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def render_vector_status(health: dict[str, Any] | None, error: str | None) -> None:
    """Render API and vector-store status in the sidebar."""

    st.sidebar.subheader("System Status")
    if health is None:
        st.sidebar.error("FastAPI is not reachable")
        st.sidebar.caption("Start it with: uvicorn app:app --reload")
        if error:
            st.sidebar.caption(error)
        return

    vector_count = int(health.get("vectors", 0))
    st.sidebar.success("FastAPI connected")
    st.sidebar.metric("FAISS vectors", vector_count)
    if vector_count > 0:
        st.sidebar.info("Vector DB is loaded and available for policy RAG.")
    else:
        st.sidebar.warning("Vector DB is empty. Run ingestion first.")


def render_sources(sources: list[dict[str, Any]]) -> None:
    """Render retrieved vector chunks used by a RAG answer."""

    if not sources:
        st.info("No vector sources were returned for this response.")
        return

    st.subheader("Retrieved Vector Sources")
    st.caption("These source chunks prove the FAISS vector store was searched for this RAG answer.")
    for index, source in enumerate(sources, start=1):
        page = source.get("page_number") or "N/A"
        score = source.get("score")
        with st.expander(f"{index}. {source.get('file_name')} | page {page} | score {score}"):
            st.json(source)


def main() -> None:
    """Run the Streamlit app."""

    st.set_page_config(page_title="Enterprise HR Assistant", page_icon="HR", layout="wide")
    st.title("Enterprise HR Assistant")
    st.caption("Ask questions about your HR policies and employee analytics.")

    api_base_url = st.sidebar.text_input("FastAPI URL", value=get_api_base_url())
    health, health_error = get_health(api_base_url)
    render_vector_status(health, health_error)

    if st.sidebar.button("Re-ingest policies", use_container_width=True):
        with st.spinner("Indexing policy documents into FAISS..."):
            try:
                result = ingest_documents(api_base_url)
                st.sidebar.success(f"Indexed {result['chunks_created']} chunks")
                st.sidebar.json(result)
            except requests.RequestException as exc:
                st.sidebar.error(f"Ingestion failed: {exc}")

    top_k = st.sidebar.slider("Top-k retrieval", min_value=1, max_value=10, value=5)

    examples = [
        "What does the work from home policy say?",
        "What are the employee benefits?",
        "What are the rules for attendance?",
        "Show attrition by department",
        "Give salary analysis by department and attrition",
        "Compare overtime and attrition",
    ]
    selected_example = st.selectbox("Try an example", options=[""] + examples)
    default_query = selected_example or "What does the work from home policy say?"
    query = st.text_area("Ask an HR policy or analytics question", value=default_query, height=110)

    if st.button("Ask", type="primary", use_container_width=True):
        if not query.strip():
            st.warning("Please enter a question.")
            return

        with st.spinner("Routing query..."):
            try:
                result = ask_query(api_base_url, query=query.strip(), top_k=top_k)
            except requests.RequestException as exc:
                st.error(f"Query failed: {exc}")
                return

        response_type = result.get("type", "unknown")
        confidence = result.get("confidence", 0.0)
        sources = result.get("sources", [])

        col1, col2, col3 = st.columns(3)
        col1.metric("Route", response_type)
        col2.metric("Confidence", confidence)
        col3.metric("Vector sources", len(sources))

        if response_type == "rag":
            st.success("Vector DB used: FAISS retrieval returned policy chunks." if sources else "RAG route used, but no chunks passed the similarity threshold.")
        elif response_type == "analytics":
            st.info("Vector DB not used: this answer was calculated directly from the CSV with pandas.")
        else:
            st.warning("Vector DB not used: query was rejected as out of domain.")

        st.subheader("Answer")
        st.write(result.get("answer", "No answer returned."))

        render_sources(sources)

        with st.expander("Raw API response"):
            st.json(result)


if __name__ == "__main__":
    main()
