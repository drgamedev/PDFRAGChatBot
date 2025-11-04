from pathlib import Path
from typing import Sequence

import backend.services.pdf_loader as pdf_loader
from backend.services.pdf_loader import extract_text, is_scanned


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


def test_extract_text(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(pdf_loader, "PdfReader", None)
    monkeypatch.setattr(pdf_loader, "pdfplumber", None)
    sample_pdf = tmp_path / "handbook.pdf"
    _write_ascii_pdf(
        sample_pdf,
        [
            "StellarCorp employee handbook overview.",
            "Employees receive 15 days of PTO per year.",
        ],
    )
    pages, ocr_used = extract_text(sample_pdf)
    assert len(pages) == 2
    assert any("StellarCorp" in page.text for page in pages)
    assert any("15 days of PTO" in page.text for page in pages)
    assert ocr_used is False


def test_is_scanned_detection(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(pdf_loader, "PdfReader", None)
    monkeypatch.setattr(pdf_loader, "pdfplumber", None)
    scanned_pdf = tmp_path / "scanned.pdf"
    _write_ascii_pdf(scanned_pdf, ["", ""])
    assert is_scanned(scanned_pdf) is True
