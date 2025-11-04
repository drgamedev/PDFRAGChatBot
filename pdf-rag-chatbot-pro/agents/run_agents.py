from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List

import typer
import yaml

from backend.models.schemas import ChatRequest
from backend.services.eval_harness import evaluate
from backend.services.pipeline import PipelineConfig, RAGPipeline

app = typer.Typer(help="Automation agents for ingestion, evaluation, and maintenance")

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s - %(message)s")


def load_agents_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _ingest_directory(pipeline: RAGPipeline, directory: Path) -> None:
    if not directory.exists():
        logging.warning("Ingest path %s missing", directory)
        return
    pdfs = list(directory.glob("*.pdf"))
    if not pdfs:
        logging.info("No PDFs found in %s", directory)
        return
    for pdf in pdfs:
        logging.info("Ingesting %s", pdf.name)
        pipeline.ingest_pdf(pdf)


def _prune_vectors(pipeline: RAGPipeline) -> None:
    known_docs = {doc.doc_id for doc in pipeline.list_documents()}
    # For this lightweight store, we ensure metadata aligns with the FAISS index.
    removed = 0
    for metadata in list(pipeline.metadata.values()):
        if metadata.doc_id not in known_docs:
            pipeline.delete_document(metadata.doc_id)
            removed += 1
    logging.info("Vector pruning complete. Removed %s docs", removed)


def _rotate_logs() -> None:
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    archive_dir = reports_dir / "archive"
    archive_dir.mkdir(exist_ok=True)
    for report in reports_dir.glob("*.json"):
        target = archive_dir / report.name
        report.rename(target)
    logging.info("Archived reports to %s", archive_dir)


def _verify_env_keys(required: Iterable[str]) -> None:
    env_path = Path(".env")
    content = env_path.read_text() if env_path.exists() else ""
    missing = [key for key in required if key not in content]
    if missing:
        logging.warning("Missing keys in .env: %s", ", ".join(missing))
    else:
        logging.info("All required environment keys present.")


def _smoke_test(pipeline: RAGPipeline, question: str) -> None:
    response = pipeline.answer_question(ChatRequest(question=question))
    logging.info("Smoke test answer: %s", response.answer[:120])


def _write_log(lines: List[str]) -> None:
    log_path = Path("reports") / f"maintenance_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(line + "\n")
    logging.info("Maintenance log written to %s", log_path)


@app.command()
def run(path: Path = typer.Argument(Path("agents/agents.yaml"), exists=True)) -> None:
    config = load_agents_config(path)
    agents = config.get("agents", [])
    pipeline = RAGPipeline(PipelineConfig())
    for agent in agents:
        name = agent.get("name")
        tasks = agent.get("tasks", [])
        logging.info("Running agent %s", name)
        notes: List[str] = [f"Agent: {name}"]
        for task in tasks:
            if "ingest_path" in task:
                directory = Path(task["ingest_path"])
                _ingest_directory(pipeline, directory)
                notes.append(f"Ingested directory {directory}")
            if "eval_index" in task and "eval_qas" in task:
                report = evaluate(Path(task["eval_index"]), Path(task["eval_qas"]))
                notes.append(
                    f"Eval report -> helpfulness: {report.helpfulness:.2f}, citations: {report.citation_correctness:.2f}"
                )
            if task.get("prune_vectors"):
                _prune_vectors(pipeline)
                notes.append("Pruned orphaned vectors")
            if task.get("rotate_logs"):
                _rotate_logs()
                notes.append("Rotated logs")
            if "smoke_test_chat" in task:
                _smoke_test(pipeline, task["smoke_test_chat"])
                notes.append(f"Smoke test question '{task['smoke_test_chat']}' executed")
            if "verify_env" in task:
                keys = task["verify_env"]
                _verify_env_keys(keys)
                notes.append(f"Verified env keys: {', '.join(keys)}")
        _write_log(notes)


if __name__ == "__main__":  # pragma: no cover - CLI entry
    app()
