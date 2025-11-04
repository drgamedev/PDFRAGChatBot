from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import List

from backend.models.schemas import ChatRequest, EvalReport, EvalTask
from backend.services.pipeline import PipelineConfig, RAGPipeline


def load_qa(path: Path) -> List[EvalTask]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return [EvalTask(**item) for item in data]


def evaluate(index_dir: Path, qa_path: Path, output_dir: Path | None = None) -> EvalReport:
    pipeline = RAGPipeline(PipelineConfig(index_dir=index_dir))
    qas = load_qa(qa_path)
    evaluations = []
    helpful_hits = 0
    citation_hits = 0
    grounded_hits = 0

    for qa in qas:
        response = pipeline.answer_question(ChatRequest(question=qa.question))
        answer_lower = response.answer.lower()
        expected_lower = qa.expected.lower()
        helpful = expected_lower in answer_lower
        if helpful:
            helpful_hits += 1
        citation_ok = bool(response.citations) and all(
            any(ref.lower() in citation.doc_name.lower() for ref in qa.doc_refs)
            for citation in response.citations
        )
        if citation_ok:
            citation_hits += 1
        grounded = response.answer != "I don’t have that in the provided documents." and bool(response.citations)
        if grounded:
            grounded_hits += 1
        evaluations.append(
            {
                "question": qa.question,
                "answer": response.answer,
                "expected": qa.expected,
                "helpful": helpful,
                "citation_ok": citation_ok,
                "grounded": grounded,
                "citations": [citation.dict() for citation in response.citations],
            }
        )

    total = max(1, len(qas))
    report = EvalReport(
        timestamp=datetime.utcnow(),
        helpfulness=helpful_hits / total,
        citation_correctness=citation_hits / total,
        groundedness=grounded_hits / total,
        evaluations=evaluations,
    )

    target_dir = output_dir or Path("reports")
    target_dir.mkdir(parents=True, exist_ok=True)
    report_path = target_dir / f"eval_{report.timestamp.strftime('%Y%m%d_%H%M%S')}.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report.dict(), handle, indent=2, default=str)

    if report.helpfulness < 0.8 or report.citation_correctness < 0.9:
        remediation = [
            "Review embedding quality and consider re-indexing PDFs.",
            "Verify that documents contain the expected answers.",
            "Inspect guardrail settings for overly aggressive blocking.",
        ]
        print("Evaluation below threshold. Remediation checklist:")
        for item in remediation:
            print(f" - {item}")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG evaluation harness")
    parser.add_argument("--index", type=Path, default=Path("data/indices"), help="Path to FAISS index directory")
    parser.add_argument("--qas", type=Path, default=Path("data/eval/seed_qa.json"), help="Path to QA dataset")
    parser.add_argument("--output", type=Path, default=Path("reports"), help="Directory to write reports")
    args = parser.parse_args()
    evaluate(args.index, args.qas, args.output)


if __name__ == "__main__":  # pragma: no cover - CLI entry
    main()
