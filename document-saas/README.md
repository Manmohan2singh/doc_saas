# DocuMind AI — Intelligent Document SaaS

A full-stack RAG + OCR + structured-extraction application. Upload a PDF, JPG, or PNG —
digital or scanned, invoice, resume, ID card, receipt, or contract — and it will:

1. Extract the text (native PDF text layer, or OCR if it's a scan/image)
2. Classify the document type and pull structured fields (e.g. invoice totals,
   resume skills, ID number) into JSON, shown on the page
3. Index the content into a vector store so you can chat with the document

**Stack:** FastAPI · LangChain · ChromaDB · OpenAI · Tesseract OCR (pytesseract + pdf2image)
· vanilla JS/Tailwind frontend · Docker

## Architecture

```
Browser (index.html)
   │  upload PDF/JPG/PNG
   ▼
FastAPI /upload  ──background task──▶
   1. extract_text()      — native PDF text, OR rasterize+Tesseract OCR for scans/images
   2. classify_and_extract() — LLM (JSON mode) picks doc type, extracts schema fields
   3. chunk + embed (OpenAI) → ChromaDB
   │  poll /status/{doc_id}  →  status, document_type, extracted_fields
   ▼
FastAPI /query  ──▶  retriever (top-k chunks) → LLM (gpt-4o-mini) → answer + source pages
```

## Supported document types

`invoice`, `resume`, `id_card`, `receipt`, `contract`, and a generic `other` fallback
(summary + key entities) for anything that doesn't match. Schemas live in `extraction.py` —
add a new type there if you want to extend it (e.g. `bank_statement`, `prescription`).

OCR (`ocr_extract.py`) automatically kicks in when a PDF's text layer is sparse (a strong
signal it's a scan), or for any JPG/PNG upload.

## Run locally

You need the Tesseract OCR engine and Poppler installed as **system** packages (Python
libraries alone aren't enough):

```bash
# macOS
brew install tesseract poppler

# Ubuntu/Debian
sudo apt-get install tesseract-ocr poppler-utils

# Windows: install Tesseract from https://github.com/UB-Mannheim/tesseract/wiki
# and Poppler from https://github.com/oschwartz10612/poppler-windows, then add both to PATH
```

Then:

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # then put your real OpenAI key in .env
export OPENAI_API_KEY=$(grep OPENAI_API_KEY .env | cut -d '=' -f2)
uvicorn main:app --reload
```

Open http://127.0.0.1:8000.

### Verify it actually works before you put it on your resume

```bash
pip install -r requirements-dev.txt
pytest -v
```

This runs a real test suite (`tests/test_app.py`) against the live FastAPI app: route
validation, file-type/size limits, a genuine OCR pass (no mocking — it actually renders
text into an image and confirms Tesseract reads it back), and the LLM JSON-parsing logic
including malformed-output edge cases. The OpenAI calls are mocked in these tests so they
run for free without burning API credits — they prove the *pipeline* is wired correctly,
not that classification accuracy is good on real documents. After `pytest` passes, do one
manual end-to-end test with a real OpenAI key and a real invoice/resume/ID to confirm
classification quality.

## Run with Docker (recommended — system deps are pre-installed in the image)

```bash
docker build -t documind-ai .
docker run -p 8000:8000 -e OPENAI_API_KEY=sk-your-key documind-ai
```

---

## Windows setup, step by step

If you're not using Docker, do this exactly in order — OCR depends on two system tools
that pip cannot install for you.

**1. Install Python 3.11+**
Download from https://www.python.org/downloads/. During install, check "Add python.exe
to PATH". Confirm in a new Command Prompt:
```
python --version
```

**2. Install Tesseract OCR**
Download the installer from https://github.com/UB-Mannheim/tesseract/wiki (e.g.
`tesseract-ocr-w64-setup-5.x.x.exe`). Run it, keep the default install path
(`C:\Program Files\Tesseract-OCR`). Add that folder to your PATH:
- Search "Environment Variables" in the Start menu → Edit the system environment variables
- Under "System variables", select `Path` → Edit → New → paste
  `C:\Program Files\Tesseract-OCR`
- Click OK on all dialogs, then open a **new** Command Prompt and confirm:
```
tesseract --version
```

**3. Install Poppler (needed by pdf2image to rasterize scanned PDFs)**
Download a Windows build from https://github.com/oschwartz10612/poppler-windows/releases.
Unzip it somewhere permanent, e.g. `C:\poppler`. Add `C:\poppler\Library\bin` to your PATH
the same way as step 2. Confirm in a new Command Prompt:
```
pdftoppm -v
```

**4. Clone/unzip this project, then set up a virtual environment**
```
cd path\to\document-saas
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**5. Set your OpenAI API key**
```
set OPENAI_API_KEY=sk-your-real-key-here
```
(This only lasts for the current terminal session. For something persistent, set it
under Environment Variables like you did for PATH in steps 2–3, or use a `.env` file with
`python-dotenv` — already in requirements.txt; add `from dotenv import load_dotenv;
load_dotenv()` near the top of `main.py` if you'd rather not set it manually each time.)

**6. Verify everything is wired correctly**
```
pip install -r requirements-dev.txt
pytest -v
```
All tests should pass. If `tesseract` or `pdftoppm` aren't found, the OCR test will fail —
double check PATH and restart your terminal (PATH changes don't apply to already-open
windows).

**7. Run the app**
```
uvicorn main:app --reload
```
Open http://127.0.0.1:8000 in your browser. Upload a PDF, JPG, or PNG and try it.

---

## Deploying for free (so you can put a live link on your resume)

Both options below give you a public URL. Render is simpler for a first deploy; Hugging
Face Spaces is slightly more ML-community-recognizable on a resume.

### Option A: Render.com

1. Push this project to a GitHub repository (create one on github.com, then from your
   project folder: `git init`, `git add .`, `git commit -m "initial commit"`, follow
   GitHub's instructions to add the remote and push).
2. Go to https://render.com, sign up/sign in, click **New → Web Service**, connect your
   GitHub account, and select the repo.
3. Render auto-detects Python; if asked, set:
   - **Build Command:** `apt-get update && apt-get install -y tesseract-ocr poppler-utils && pip install -r requirements.txt`
   - **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`

   (Render's native runtime may not let you run `apt-get`. If the build command above is
   rejected, switch the service type to **Docker** instead — Render will use the
   `Dockerfile` in this repo directly, which already installs Tesseract/Poppler. This is
   the more reliable path.)
4. Under **Environment**, add a variable: key `OPENAI_API_KEY`, value your real key.
5. Click **Create Web Service**. First deploy takes a few minutes. You'll get a URL like
   `https://documind-ai.onrender.com` — that's your resume link.

Free tier note: Render's free web services spin down after inactivity and take ~30-60
seconds to wake up on the next request. Mention this if a recruiter says "it's loading
slowly" — it's expected, not a bug.

### Option B: Hugging Face Spaces (Docker SDK)

1. Go to https://huggingface.co/new-space.
2. Name it, choose **Docker** as the Space SDK (not Gradio/Streamlit — this project has
   its own FastAPI server).
3. Either connect the GitHub repo or upload the project files directly through the web UI
   (Files tab → Add file).
4. In the Space settings, go to **Variables and secrets** → add a secret:
   key `OPENAI_API_KEY`, value your real key.
5. The Space will build using your `Dockerfile` automatically. Once built, you get a URL
   like `https://huggingface.co/spaces/yourname/documind-ai`.

Either way: test the live link yourself with a real document before sending it to anyone.

## Deploying for free (so you can put a live link on your resume)

**Render.com**
1. Push this folder to a GitHub repo.
2. Render → New → Web Service → connect the repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Add environment variable `OPENAI_API_KEY`.

**Hugging Face Spaces (Docker SDK)** also works well — push the same files, select
"Docker" as the Space SDK, and add `OPENAI_API_KEY` as a secret.

## What's actually been tested vs. what you still need to verify

I ran real tests against this code before handing it to you (OCR engine, JSON parsing,
the full background-processing pipeline, error-handling paths) and fixed one real bug
found in the process: if the LLM returned a `document_type` outside the known list, the
code was coercing the type label to `"other"` but leaving the original (mismatched)
fields in place — now it correctly resets both together. `tests/test_app.py` captures
these checks so you can re-run them yourself.

What I could **not** test in my sandbox (no network access): the actual OpenAI API calls
— classification accuracy, embedding quality, and chat answer quality on real invoices/
resumes/ID cards. Run the manual end-to-end test described above with a real API key
before considering this resume-ready.

## Known limitations (be upfront about these in interviews — it shows maturity)

- In-memory `PROJECT_DB` means state is lost on restart and won't scale across multiple
  server instances. Swap for PostgreSQL for persistence.
- Classification/extraction uses a general-purpose LLM prompt, not a fine-tuned model —
  it's fast to build and flexible across document types, but less consistent at scale
  than a purpose-built model (e.g. LayoutLMv3, Amazon Textract, Google Document AI) would
  be for a single high-volume document type like invoices.
- OCR quality depends on scan resolution/skew; very poor-quality scans may extract
  garbled text. A production system would add image preprocessing (deskew, denoise).
- No auth/user accounts — every visitor shares the same upload space. Add an auth layer
  (e.g. fastapi-users or Clerk/Auth0) before treating this as multi-tenant.
- No automated tests included yet — adding `pytest` + a couple of endpoint tests with
  `TestClient` is a good next step if you want to mention CI/CD on your resume.

## Suggested resume bullets

- Built a full-stack document intelligence application (FastAPI, LangChain, ChromaDB,
  Tesseract OCR, OpenAI) that classifies and extracts structured fields from invoices,
  resumes, ID cards, receipts, and contracts — both digital and scanned.
- Designed an OCR-fallback pipeline that automatically detects scanned vs. digital PDFs
  and routes accordingly, plus a schema-driven LLM extraction layer covering 5+ document
  types with a generic fallback for unrecognized formats.
- Built a RAG chat interface over the same indexed documents using vector search, with
  asynchronous ingestion to avoid upload timeouts on large files.
- Containerized the application with Docker (including OCR system dependencies) and
  deployed it to [Render/HF Spaces] with a public demo link.

Only claim what's actually true for your build — if you fine-tune a real model, add
hybrid search, or wire up a real task queue, add those bullets; if not, leave them out.
Recruiters and interviewers will ask you to walk through whatever you list.
