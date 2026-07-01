"""
Test suite for the Document SaaS app.

Run with:
    pip install -r requirements.txt -r requirements-dev.txt
    pytest -v

These tests mock the OpenAI calls (embeddings + chat) so they run for free,
without a real API key, and verify: the app boots, routes respond correctly,
file-type/size validation works, OCR genuinely extracts text from a scanned
image, and the classify_and_extract JSON-parsing logic is robust to bad
output. This does NOT verify real-world classification accuracy — that
depends on the live OpenAI model and should be spot-checked manually with a
real API key before you demo this to anyone.
"""
import io
import json
import os
from unittest.mock import patch, MagicMock

import pytest
from PIL import Image, ImageDraw
from fastapi.testclient import TestClient

os.environ.setdefault("OPENAI_API_KEY", "sk-test-key-not-real")

import main  # noqa: E402
import extraction  # noqa: E402


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def sample_image_bytes():
    img = Image.new("RGB", (400, 200), color="white")
    d = ImageDraw.Draw(img)
    d.text((10, 10), "INVOICE", fill="black")
    d.text((10, 40), "Invoice Number: INV-001", fill="black")
    d.text((10, 70), "Total: 500 USD", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_document_types(client):
    res = client.get("/document-types")
    assert res.status_code == 200
    types = res.json()["supported_types"]
    for expected in ["invoice", "resume", "id_card", "receipt", "contract", "other"]:
        assert expected in types


def test_upload_rejects_unsupported_extension(client):
    res = client.post(
        "/upload",
        files={"file": ("resume.docx", b"fake content", "application/octet-stream")},
    )
    assert res.status_code == 400
    assert "Unsupported file type" in res.json()["detail"]


def test_upload_rejects_oversized_file(client):
    big_content = b"0" * (main.MAX_FILE_SIZE_BYTES + 1024)
    res = client.post(
        "/upload",
        files={"file": ("big.pdf", big_content, "application/pdf")},
    )
    assert res.status_code == 413


def test_status_404_for_unknown_doc(client):
    res = client.get("/status/does-not-exist")
    assert res.status_code == 404


def test_query_400_for_not_ready_doc(client):
    main.PROJECT_DB["fake-doc"] = {"status": "queued", "vectorstore": None}
    res = client.post("/query", json={"doc_id": "fake-doc", "question": "hi"})
    assert res.status_code == 400


def test_ocr_genuinely_extracts_text_from_image():
    """Real OCR test (no mocking) — proves Tesseract is wired up correctly."""
    from ocr_extract import extract_text_image

    img = Image.new("RGB", (400, 100), color="white")
    d = ImageDraw.Draw(img)
    d.text((10, 10), "HELLO WORLD TEST", fill="black")
    img.save("_ocr_test_tmp.png")

    docs = extract_text_image("_ocr_test_tmp.png")
    os.remove("_ocr_test_tmp.png")

    assert len(docs) == 1
    assert "HELLO" in docs[0].page_content.upper()


def test_classify_and_extract_handles_malformed_llm_output():
    """The LLM occasionally returns junk; this must never crash the pipeline."""
    with patch("extraction.ChatOpenAI") as MockLLM:
        instance = MockLLM.return_value
        instance.invoke.return_value = MagicMock(content="not valid json at all")
        result = extraction.classify_and_extract("some document text")

    assert result["document_type"] == "other"
    assert "summary" in result["fields"]


def test_classify_and_extract_happy_path():
    with patch("extraction.ChatOpenAI") as MockLLM:
        instance = MockLLM.return_value
        instance.invoke.return_value = MagicMock(content=json.dumps({
            "document_type": "invoice",
            "fields": {"invoice_number": "INV-001", "total": 500},
        }))
        result = extraction.classify_and_extract("Invoice Number: INV-001, Total: 500")

    assert result["document_type"] == "invoice"
    assert result["fields"]["invoice_number"] == "INV-001"


def test_full_upload_pipeline_with_mocked_openai(client, sample_image_bytes, monkeypatch):
    """
    End-to-end: upload an image -> OCR -> mocked classification -> mocked
    embeddings -> status becomes 'ready'. Mocks OpenAI so this costs nothing
    and needs no real API key.
    """
    monkeypatch.setattr(
        "extraction.classify_and_extract",
        lambda text: {"document_type": "invoice", "fields": {"invoice_number": "INV-001"}},
    )
    # main.py imports classify_and_extract by name, so patch it there too.
    monkeypatch.setattr(
        "main.classify_and_extract",
        lambda text: {"document_type": "invoice", "fields": {"invoice_number": "INV-001"}},
    )

    with patch("main.OpenAIEmbeddings"), patch("main.Chroma") as MockChroma:
        MockChroma.from_documents.return_value = MagicMock()

        res = client.post(
            "/upload",
            files={"file": ("invoice.png", sample_image_bytes, "image/png")},
        )
        assert res.status_code == 200
        doc_id = res.json()["doc_id"]

        # BackgroundTasks run synchronously under TestClient, so it should
        # already be processed by the time we check status.
        status_res = client.get(f"/status/{doc_id}")
        assert status_res.status_code == 200
        data = status_res.json()
        assert data["status"] == "ready"
        assert data["used_ocr"] is True
        assert data["document_type"] == "invoice"
