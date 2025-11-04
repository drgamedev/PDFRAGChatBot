from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

try:  # pragma: no cover - optional dependency
    import pdfplumber  # type: ignore
except Exception:  # pragma: no cover - fallback
    pdfplumber = None  # type: ignore

try:  # pragma: no cover - optional dependency
    from PIL import Image
except Exception:  # pragma: no cover - fallback
    Image = None  # type: ignore

try:  # pragma: no cover - optional dependency
    from pypdf import PdfReader  # type: ignore
except Exception:  # pragma: no cover - fallback
    PdfReader = None  # type: ignore

try:
    import pytesseract
except ImportError:  # pragma: no cover - optional dependency in tests
    pytesseract = None  # type: ignore

LOGGER = logging.getLogger(__name__)


@dataclass
class PageContent:
    page_number: int
    text: str
    ocr_used: bool


class PDFExtractionError(Exception):
    """Raised when a PDF cannot be processed."""


def extract_text(pdf_path: Path) -> Tuple[List[PageContent], bool]:
    """Extract text from a PDF, performing OCR on pages without text when dependencies exist."""

    if not pdf_path.exists():
        raise PDFExtractionError(f"PDF not found: {pdf_path}")

    if PdfReader is not None and pdfplumber is not None:
        try:
            reader = PdfReader(str(pdf_path))
        except Exception as exc:  # pragma: no cover
            raise PDFExtractionError(f"Unable to read PDF: {exc}") from exc

        pages: List[PageContent] = []
        ocr_any = False
        plumber_pdf = pdfplumber.open(str(pdf_path))
        try:
            for index, page in enumerate(reader.pages):
                page_number = index + 1
                extracted = page.extract_text() or ""
                ocr_used = False
                if not extracted.strip():
                    plumber_page = plumber_pdf.pages[index]
                    extracted = plumber_page.extract_text() or ""

                if (
                    not extracted.strip()
                    and pytesseract is not None
                    and Image is not None
                ):
                    LOGGER.debug("Running OCR on %s page %s", pdf_path.name, page_number)
                    images = plumber_pdf.pages[index].images
                    pil_image = None
                    if images:
                        image_dict = images[0]
                        x0, top, x1, bottom = (
                            image_dict["x0"],
                            image_dict["top"],
                            image_dict["x1"],
                            image_dict["bottom"],
                        )
                        cropped = plumber_pdf.pages[index].crop((x0, top, x1, bottom)).to_image(resolution=300)
                        if Image is not None:
                            pil_image = Image.open(io.BytesIO(cropped.original))
                    elif Image is not None:
                        pil_image = plumber_pdf.pages[index].to_image(resolution=300).original

                    if pil_image is not None:
                        extracted = pytesseract.image_to_string(pil_image)
                        ocr_used = bool(extracted.strip())

                pages.append(PageContent(page_number=page_number, text=extracted.strip(), ocr_used=ocr_used))
                ocr_any = ocr_any or ocr_used
        finally:
            plumber_pdf.close()

        return pages, ocr_any

    return _simple_extract(pdf_path)


def _simple_extract(pdf_path: Path) -> Tuple[List[PageContent], bool]:
    content = pdf_path.read_bytes().decode("latin-1", errors="ignore")
    streams = re.findall(r"stream\n(.*?)endstream", content, re.DOTALL)
    pages: List[PageContent] = []
    for index, stream in enumerate(streams, start=1):
        texts = re.findall(r"\((.*?)\)\s*Tj", stream)
        joined = " ".join(texts)
        pages.append(PageContent(page_number=index, text=joined.strip(), ocr_used=False))
    return pages, False


def write_text_preview(pages: List[PageContent], limit: int = 160) -> str:
    joined = " ".join(page.text for page in pages if page.text)
    if len(joined) <= limit:
        return joined
    return joined[:limit].rstrip() + "…"


def is_scanned(pdf_path: Path) -> bool:
    try:
        pages, _ = extract_text(pdf_path)
    except PDFExtractionError:
        return False

    empty_pages = sum(1 for page in pages if not page.text)
    return empty_pages >= max(1, len(pages) // 2)


__all__ = ["extract_text", "PageContent", "PDFExtractionError", "is_scanned", "write_text_preview"]
