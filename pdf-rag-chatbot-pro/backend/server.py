from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routers import admin, chat, ingest
from backend.services.pipeline import PipelineConfig, RAGPipeline

load_dotenv()


def create_app() -> FastAPI:
    app = FastAPI(title="PDF RAG Chatbot", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[origin.strip() for origin in os.getenv("CORS_ORIGINS", "*").split(",")],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    pipeline = RAGPipeline(
        PipelineConfig(
            index_dir=Path(os.getenv("INDEX_DIR", "data/indices")),
            citation_required=os.getenv("CITATION_REQUIRED", "true").lower() == "true",
            rerank_enabled=os.getenv("ENABLE_RERANK", "false").lower() == "true",
        )
    )
    app.state.pipeline = pipeline
    app.state.feedback_store: list[dict[str, Any]] = []

    app.include_router(chat.router)
    app.include_router(ingest.router)
    app.include_router(admin.router)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()


__all__ = ["app", "create_app"]
