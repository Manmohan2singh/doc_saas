"""
Intelligent Document SaaS - FastAPI backend
RAG + OCR + structured extraction for invoices, resumes, ID cards, receipts,
contracts, and general documents.

Run locally:
    pip install -r requirements.txt
    # also install system packages: tesseract-ocr, poppler-utils (see README)
    export OPENAI_API_KEY="sk-..."
    uvicorn main:app --reload

Then open http://127.0.0.1:8000
"""

import os
import uuid
import logging
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.messages import SystemMessage, HumanMessage

from ocr_extract import extract_text
from extraction import classify_and_extract, DOC_TYPES

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("document-saas")

load_dotenv()  # reads .env in the project root, if present

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploaded_docs"
UPLOAD_DIR.mkdir(exist_ok=True)

MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png"}

app = FastAPI(title="Intelligent Document SaaS")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# In-memory store. Swap for PostgreSQL + a real task queue (Celery/Redis) in production.
PROJECT_DB: dict[str, dict] = {}


def get_openai_key() -> str:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise HTTPException(
            status_code=500,
            detail="Server is missing OPENAI_API_KEY. Set it as an environment variable.",
        )
    return key


def process_document_background(doc_id: str, file_path: str):
    """Runs off the request thread: OCR-aware extract -> classify+extract fields -> embed for chat."""
    try:
        PROJECT_DB[doc_id]["status"] = "extracting_text"
        docs, used_ocr = extract_text(file_path)
        PROJECT_DB[doc_id]["used_ocr"] = used_ocr

        full_text = "\n\n".join(d.page_content for d in docs).strip()
        if not full_text:
            PROJECT_DB[doc_id]["status"] = "failed: no readable text found, even after OCR"
            return

        PROJECT_DB[doc_id]["status"] = "classifying_and_extracting_fields"
        result = classify_and_extract(full_text)
        PROJECT_DB[doc_id]["document_type"] = result["document_type"]
        PROJECT_DB[doc_id]["extracted_fields"] = result["fields"]

        PROJECT_DB[doc_id]["status"] = "chunking_and_embedding"
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = splitter.split_documents(docs)

        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=OpenAIEmbeddings(),
            collection_name=f"col_{doc_id}",
            persist_directory=str(UPLOAD_DIR / "chroma" / doc_id),
        )

        PROJECT_DB[doc_id]["vectorstore"] = vectorstore
        PROJECT_DB[doc_id]["num_chunks"] = len(splits)
        PROJECT_DB[doc_id]["status"] = "ready"
        logger.info(f"doc {doc_id}: ready as '{result['document_type']}' with {len(splits)} chunks (ocr={used_ocr})")

    except Exception as e:
        logger.exception(f"doc {doc_id} processing failed")
        PROJECT_DB[doc_id]["status"] = f"failed: {e}"
    finally:
        try:
            os.remove(file_path)
        except OSError:
            pass


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/document-types")
async def document_types():
    return {"supported_types": DOC_TYPES}


@app.post("/upload")
async def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    get_openai_key()  # fail fast with a clear message if not configured

    doc_id = str(uuid.uuid4())
    file_path = UPLOAD_DIR / f"{doc_id}{ext}"

    size = 0
    with open(file_path, "wb") as buffer:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_FILE_SIZE_BYTES:
                buffer.close()
                os.remove(file_path)
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds {MAX_FILE_SIZE_MB}MB limit.",
                )
            buffer.write(chunk)

    PROJECT_DB[doc_id] = {
        "filename": file.filename,
        "status": "queued",
        "vectorstore": None,
        "num_chunks": 0,
        "document_type": None,
        "extracted_fields": None,
        "used_ocr": None,
    }

    background_tasks.add_task(process_document_background, doc_id, str(file_path))
    return {"doc_id": doc_id, "filename": file.filename, "status": "queued"}


@app.get("/status/{doc_id}")
async def get_status(doc_id: str):
    if doc_id not in PROJECT_DB:
        raise HTTPException(status_code=404, detail="Document not found")
    record = PROJECT_DB[doc_id]
    return {
        "status": record["status"],
        "num_chunks": record.get("num_chunks", 0),
        "document_type": record.get("document_type"),
        "extracted_fields": record.get("extracted_fields"),
        "used_ocr": record.get("used_ocr"),
    }


class QueryRequest(BaseModel):
    doc_id: str
    question: str


@app.post("/query")
async def query_document(payload: QueryRequest):
    record = PROJECT_DB.get(payload.doc_id)
    if not record or record["status"] != "ready" or record["vectorstore"] is None:
        raise HTTPException(status_code=400, detail="Document is not ready yet.")

    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        # similarity_search is a stable, version-independent vectorstore method —
        # avoids the legacy langchain.chains retriever/chain wrapper API, which has
        # been removed/restructured across recent LangChain releases.
        relevant_docs = record["vectorstore"].similarity_search(payload.question, k=3)
    except Exception as e:
        logger.exception("Vector search failed")
        raise HTTPException(status_code=502, detail=f"Vector search error: {e}")

    context = "\n\n".join(doc.page_content for doc in relevant_docs)
    system_prompt = (
        "You are an expert document assistant. Use the retrieved context below to "
        "answer the question. If the answer isn't in the context, say you don't know "
        f"instead of guessing.\n\n{context}"
    )

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    try:
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=payload.question),
        ])
    except Exception as e:
        logger.exception("RAG query failed")
        raise HTTPException(status_code=502, detail=f"AI provider error: {e}")

    sources = sorted({doc.metadata.get("page", "?") for doc in relevant_docs})

    return {"answer": response.content, "source_pages": sources}


@app.delete("/document/{doc_id}")
async def delete_document(doc_id: str):
    if doc_id not in PROJECT_DB:
        raise HTTPException(status_code=404, detail="Document not found")
    del PROJECT_DB[doc_id]
    return {"deleted": doc_id}
