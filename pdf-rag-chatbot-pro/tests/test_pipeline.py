from pathlib import Path
from typing import Sequence

import backend.services.pdf_loader as pdf_loader
from backend.models.schemas import ChatRequest
from backend.services.pipeline import PipelineConfig, RAGPipeline


def _write_ascii_pdf(path: Path, texts: Sequence[str]) -> None:
    escaped = [text.replace("(", "\\(").replace(")", "\\)") for text in texts]
    lines = ["%PDF-1.4"]
    for index, text in enumerate(escaped, start=1):
        lines.extend(
            [
                f"{index} 0 obj<<>>",
                "stream",
                "BT",
                " /F1 12 Tf",
                " 72 720 Td",
                f"({text}) Tj",
                "ET",
                "endstream",
                "endobj",
            ]
        )
    lines.append("%%EOF")
    path.write_text("\n".join(lines), encoding="latin-1")


def test_pipeline_ingest_and_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(pdf_loader, "PdfReader", None)
    monkeypatch.setattr(pdf_loader, "pdfplumber", None)

    index_dir = tmp_path / "indices"
    metadata_path = tmp_path / "indices" / "metadata.json"
    config = PipelineConfig(index_dir=index_dir, metadata_path=metadata_path)
    pipeline = RAGPipeline(config=config)

    sample_pdf = tmp_path / "handbook.pdf"
    _write_ascii_pdf(
        sample_pdf,
        [
            "StellarCorp employee handbook overview.",
            "Employees receive 15 days of PTO per year.",
            "The onboarding PTO policy grants 15 days annually.",
        ],
    )

    ingest_result = pipeline.ingest_pdf(sample_pdf)
    assert ingest_result.chunks > 0

    response = pipeline.answer_question(ChatRequest(question="How many days of PTO are available each year?"))
    assert "15" in response.answer or "I don’t" in response.answer
    assert response.citations
