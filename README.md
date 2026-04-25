# Enterprise HR Assistant

Production-style FastAPI backend that combines HR policy RAG with deterministic analytics over the IBM HR attrition CSV.

## Folder Structure

```text
hr-assist/
  api/
    main.py
    schemas.py
  services/
    analytics.py
    cache.py
    chunking.py
    classifier.py
    embeddings.py
    evaluation.py
    pdf_processor.py
    rag_pipeline.py
    router.py
    vector_store.py
  utils/
    config.py
    logging.py
  data/
    vector_store/
  policies/
  app.py
  streamlit_app.py
  requirements.txt
  .env.example
  WA_Fn-UseC_-HR-Employee-Attrition.csv
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

By default the project uses a local deterministic hashing embedder so ingestion works without an embedding API key. Gemini is used for RAG answer generation while FAISS handles retrieval:

```env
GEMINI_API_KEY=your_key
LLM_PROVIDER=gemini
GEMINI_CHAT_MODEL=gemini-2.5-flash
```

Put real keys in `.env`, not `.env.example`. If a key is accidentally pasted into `.env.example`, rotate it in Google AI Studio and replace it with the new key in `.env`.

Use `LLM_PROVIDER=none` for local extractive answers without an LLM. The vector database is still used for policy retrieval in both modes.

## Run

```powershell
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000/docs`.

## Run Streamlit UI

Keep FastAPI running in one terminal, then start the web UI in a second terminal:

```powershell
streamlit run streamlit_app.py
```

Open `http://localhost:8501`.

The sidebar shows the FAISS vector count from `/health`. For policy questions, the UI displays retrieved source chunks and similarity scores, which confirms the vector DB was searched. For analytics questions, the UI says the vector DB was not used because pandas calculates the answer from the CSV.

## Ingest Documents

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ingest -ContentType 'application/json' -Body '{}'
```

## Query

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/query -ContentType 'application/json' -Body '{"query":"What does the leave policy say about vacation?"}'
```

Response shape:

```json
{
  "type": "rag",
  "answer": "...",
  "sources": [
    {
      "file_name": "Employee-leave-of-absence-policy-template-1.pdf",
      "page_number": 2,
      "chunk_id": "...",
      "score": 0.72
    }
  ],
  "confidence": 0.72
}
```

## Example Queries

- What does the company policy say about work from home?
- What are the rules for employee attendance?
- What benefits and perks are available?
- Show attrition by department.
- Give salary analysis by department and attrition.
- What are the performance rating insights?
- Compare overtime and attrition.
- What is the weather today? This should be rejected as out of domain.

## Notes

- `/ingest` processes all PDFs and DOCX files in `policies/`, preserving file and page metadata where available.
- RAG answers are constrained to retrieved context and return `"I don't know."` when no chunk passes the similarity threshold.
- Analytics are calculated with pandas functions, not an LLM.
- `services/evaluation.py` is a placeholder for future RAGAS-style evaluation integration.
