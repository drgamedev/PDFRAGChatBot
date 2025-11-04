# PDF RAG Chatbot Pro

A production-grade reference implementation of a **PDF-powered Retrieval-Augmented Generation (RAG) chatbot** with a Streamlit dark-mode UI, FastAPI microservice, FAISS vector store, and automation agents. Upload handbooks or playbooks, ask questions, and receive concise answers with citations.

> **Screenshot placeholder:** capture your own Streamlit UI screenshot after running the app and place it in `docs/images/` if you need visuals for demos. Binary assets are omitted from version control to keep PR tooling happy.

## Features

- 📚 **PDF Ingestion Pipeline** – Text extraction with OCR fallback, smart chunking (800–1200 tokens), optional PII redaction, and FAISS persistence.
- 💬 **Cited Chatbot** – Configurable retrieval depth, reranking toggle, answer modes (concise, steps, quote-and-explain), and strict guardrails to avoid hallucinations.
- 🛠️ **FastAPI Microservice** – `/ingest`, `/chat`, `/docs`, `/admin/stats`, `/admin/feedback` endpoints with OpenAPI documentation.
- 📊 **Admin Dashboard** – Password-protected analytics and feedback review directly inside Streamlit.
- 🤖 **Automation Agents** – YAML-driven ingest, evaluation, and maintenance workflows (`agents/run_agents.py`).
- ✅ **Quality Tooling** – mypy (strict), ruff, black, pytest with coverage, Docker, docker-compose, and GitHub Actions CI.
- ☁️ **1-Click Deploy** – Render, Railway, and Hugging Face Spaces manifests included.

## Repository Structure

```
pdf-rag-chatbot-pro/
  app/                # Streamlit UI components & styling
  backend/            # FastAPI server, routers, and RAG services
  agents/             # Declarative agent config and runner CLI
  data/sample/        # Drop-in location for your demo PDFs
  data/eval/          # Seed QA dataset for evaluation harness
  deploy/             # Render, Railway, HF Spaces deployment guides
  devtools/           # Makefile, Postman collection
  docs/               # Architecture, API spec, UI screenshots
  tests/              # Pytest suite (pipeline, loader, guardrails, vector store)
```

## Quick Start

### 1. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Populate `.env` with your OpenAI credentials if available. Without keys, deterministic fallbacks keep the app functional for testing.

### 2. Seed the Knowledge Base

Add a few of your own PDFs to `data/sample/` (the repository ships without binaries) and ingest them using the automation agents:

```bash
make ingest
```

Or run the API & UI stack with Docker:

```bash
docker compose up --build
```

The FastAPI service is available on `http://localhost:8000` and Streamlit UI on `http://localhost:8501`.

### 3. Launch Services Locally

**Option A – Manual shells**

```bash
# Terminal 1
uvicorn backend.server:app --host 0.0.0.0 --port 8000

# Terminal 2
BACKEND_URL=http://localhost:8000 streamlit run app/main.py
```

**Option B – Docker Compose**

```bash
docker compose up
```

### 4. Demo Script (Client Testing)

1. Visit `http://localhost:8501` and upload one of the PDFs you placed in `data/sample/`.
2. Wait for the toast notification confirming chunks indexed.
3. Ask: **“How many days of PTO are available each year?”** – Verify the answer references the uploaded document with `[DocName p.X]` citation.
4. Switch to **“quote-and-explain”** mode and ask: **“What should employees report within 30 minutes?”** – Observe inline quotes and citations.
5. Open the **Admin Dashboard** (top-right) with the password from `.env` to review latency stats and feedback entries.

## Testing & Quality

```bash
ruff check .
black --check .
mypy backend app agents
pytest -q --cov=backend/services --cov-report=term-missing
```

GitHub Actions (`.github/workflows/ci.yml`) runs the same suite on every push.

## Automation Agents

Three automation agents are defined in `agents/agents.yaml`:

- **IndexerAgent** – Monitors `data/sample` and `data/uploads` directories and runs ingestion.
- **EvalAgent** – Executes the evaluation harness against `data/eval/seed_qa.json` and writes JSON reports in `reports/`.
- **MaintenanceAgent** – Prunes orphaned vectors, rotates logs, verifies `.env` secrets, and smoke-tests the chat pipeline.

Execute all agents:

```bash
python -m agents.run_agents run
```

Cron-style scheduling instructions are documented in the YAML (currently manual).

## Evaluation Harness

```bash
python -m backend.services.eval_harness --index data/indices --qas data/eval/seed_qa.json
```

Outputs `reports/eval_<timestamp>.json` with helpfulness, citation correctness, groundedness, and remediation hints if thresholds fall below 0.8/0.9.

## Deployment

### Render

- Import the repo into Render using `deploy/render.yaml`.
- Deploy both `pdf-rag-chatbot-pro-api` and `pdf-rag-chatbot-pro-ui` services.
- Set `ADMIN_PASSWORD`, `OPENAI_API_KEY`, and any toggles in the dashboard.

### Railway

- Use `deploy/railway.json` as a template for two services (backend + Streamlit).
- Update `BACKEND_URL` in the Streamlit service to point at the deployed API.

### Hugging Face Spaces

- Follow `deploy/hf_spaces/README.md` to host only the Streamlit front-end.
- Configure `BACKEND_URL` to the live API endpoint.

## Environment Variables

| Variable | Description |
| --- | --- |
| `OPENAI_API_KEY` | OpenAI API key for embeddings/LLM (optional).
| `EMBEDDINGS_PROVIDER` | `openai` or `hf`; defaults to OpenAI with fallback to deterministic embeddings.
| `LLM_PROVIDER` | `openai`, `hf_local`, or fallback `template`.
| `CITATION_REQUIRED` | Enforce citation requirement guardrail.
| `ENABLE_RERANK` | Enable cross-encoder reranker.
| `PII_REDACTION` | Toggle regex/NER redaction during ingestion and generation.
| `ADMIN_PASSWORD` | Password to unlock admin dashboard & API endpoints.
| `PORT` | Streamlit port in local/dev contexts.
| `BACKEND_URL` | Base URL for Streamlit to reach the API.

## License

Released under the [MIT License](LICENSE).

## Support

For questions or enhancements, open an issue or contact the maintainers. Contributions (bug fixes, documentation, new adapters) are welcome via pull requests.
