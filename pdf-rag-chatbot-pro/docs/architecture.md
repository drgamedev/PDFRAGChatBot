# Architecture Overview

The **PDF RAG Chatbot Pro** repository is organized around a clean separation of concerns between the UI, API services, retrieval pipeline, and automation tooling.

## High-Level Components

- **Streamlit UI (`app/`)** – A dark-mode chat experience with upload, settings, and admin dashboard panes.
- **FastAPI backend (`backend/`)** – REST endpoints for ingest, chat, feedback, and stats, powered by the `RAGPipeline` service layer.
- **RAG Services (`backend/services/`)** – Modular building blocks for PDF ingestion, chunking, embeddings, vector storage, guardrails, LLM interaction, and evaluation harnesses.
- **Automation Agents (`agents/`)** – Declarative YAML-driven workflows for ingestion, evaluation, and maintenance tasks.
- **Infrastructure (`deploy/`, `Dockerfile`, `docker-compose.yml`)** – Deployment manifests for Render, Railway, and Hugging Face Spaces alongside containerization assets.
- **Docs & Tooling (`docs/`, `devtools/`)** – Technical documentation, screenshots, API references, and local developer tooling.

## Data Flow

1. **Ingestion** – PDFs uploaded via UI or `/ingest` are saved under `data/`, parsed with `pdf_loader`, chunked (`chunker`), optionally redacted, embedded, and persisted to the FAISS store (`vector_store`). Document metadata is tracked in `metadata.json`.
2. **Retrieval** – User questions are embedded, matched against the FAISS index, optionally reranked, and packaged with citations.
3. **Generation** – The `llm` module handles model abstraction (OpenAI, HF local, or deterministic template) and enforces the system prompt.
4. **Guardrails & Post-processing** – Responses flow through `guardrails` for scope checks and citation enforcement, plus optional PII redaction.
5. **Admin & Analytics** – Usage stats and feedback are aggregated in-memory for demo purposes and surfaced via `/admin` endpoints and the Streamlit admin dashboard.
6. **Evaluation** – The evaluation harness loads gold QA pairs, runs the pipeline, and emits JSON reports with helpfulness, citation accuracy, and groundedness metrics.

## Key Design Choices

- **Pluggable Providers** – Embeddings and LLM implementations share a lightweight adapter interface, enabling OpenAI, Hugging Face, or deterministic fallbacks without changing pipeline code.
- **Deterministic Defaults** – When API keys are absent the system uses deterministic embeddings and template-based responses to keep tests hermetic.
- **Persisted Vector Index** – FAISS indexes and metadata are stored under `data/indices/` for reuse across sessions and deployments.
- **Automation Agents** – Routine tasks (ingestion refresh, nightly evals, maintenance) are encoded in `agents.yaml` and executed through `run_agents.py`.

## Execution Paths

- **Local Development** – Run `docker compose up` or launch FastAPI (`uvicorn backend.server:app`) and Streamlit (`streamlit run app/main.py`) separately.
- **CI/CD** – GitHub Actions lint, type-check, and test the project on every push.
- **Deployments** – Render and Railway manifests define one-click deployment flows with environment variable configuration documented in the README.

Refer to `docs/api_spec.md` for endpoint-level contracts and `docs/ui_screens.md` for UI snapshots and design notes.
