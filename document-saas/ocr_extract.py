"""
Text extraction with OCR fallback.

Strategy:
1. If it's a PDF with a real text layer (digital PDF), use that — fast and accurate.
2. If the PDF has little/no extractable text (scanned PDF), rasterize pages and OCR them.
3. If it's an image (jpg/png), OCR it directly.

Requires system packages: tesseract-ocr, poppler-utils (see Dockerfile).
"""

import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from pdf2image import convert_from_path
import pytesseract
from PIL import Image

logger = logging.getLogger("document-saas.ocr")

MIN_CHARS_PER_PAGE_TO_TRUST_TEXT_LAYER = 20


def extract_text_pdf(file_path: str) -> tuple[list[Document], bool]:
    """
    Returns (documents, used_ocr).
    Tries the embedded text layer first; falls back to OCR per-page if the
    text layer looks empty or near-empty (typical of scanned PDFs).
    """
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    total_chars = sum(len(d.page_content.strip()) for d in docs)
    avg_chars_per_page = total_chars / max(len(docs), 1)

    if avg_chars_per_page >= MIN_CHARS_PER_PAGE_TO_TRUST_TEXT_LAYER:
        return docs, False

    logger.info(f"{file_path}: text layer too sparse ({avg_chars_per_page:.1f} chars/page avg) — falling back to OCR")
    return _ocr_pdf(file_path), True


def _ocr_pdf(file_path: str) -> list[Document]:
    images = convert_from_path(file_path, dpi=300)
    docs = []
    for i, img in enumerate(images):
        text = pytesseract.image_to_string(img)
        docs.append(Document(page_content=text, metadata={"page": i, "source": file_path, "ocr": True}))
    return docs


def extract_text_image(file_path: str) -> list[Document]:
    """OCR a single image file (jpg/png/etc.) directly."""
    img = Image.open(file_path)
    text = pytesseract.image_to_string(img)
    return [Document(page_content=text, metadata={"page": 0, "source": file_path, "ocr": True})]


def extract_text(file_path: str) -> tuple[list[Document], bool]:
    """Dispatch by file extension. Returns (documents, used_ocr)."""
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        return extract_text_pdf(file_path)
    elif ext in (".jpg", ".jpeg", ".png"):
        return extract_text_image(file_path), True
    else:
        raise ValueError(f"Unsupported file type: {ext}")
