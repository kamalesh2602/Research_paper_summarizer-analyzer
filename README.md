# Research Paper Summarizer & Analyzer using RAG

## Overview

A Retrieval-Augmented Generation (RAG) application for summarizing and analyzing research papers. The project uses:

* **FastAPI** – Backend API
* **Streamlit** – Frontend UI
* **Qdrant** – Vector Database
* **Google Gemini** – Embeddings & LLM

## Features

- **Research paper summarization** – Generate structured summaries covering the paper's key contributions and findings.
- **Critical analysis** – Analyze research papers and extract important insights.
- **Document-grounded Q&A** – Ask questions about an uploaded paper and receive answers supported by retrieved content.
- **Page-level citations** – Return source excerpts with PDF page references to make answers traceable.
- **Document isolation** – Scope retrieval to the selected paper; when multiple papers are indexed, the user must select which document to query.
- **Duplicate detection** – Use SHA-256 document identifiers and deterministic chunk IDs to avoid indexing the same paper repeatedly.
- **Multiple document formats** – Load PDF, DOCX, and TXT research documents.
- **Streamlit interface + FastAPI backend** – Upload, select, summarize, analyze, and chat with research papers through the application UI.

## Technical Implementation

- **Backend:** FastAPI
- **Frontend:** Streamlit
- **RAG orchestration:** LangChain
- **LLM:** Google Gemini 2.5 Flash
- **Embeddings:** `gemini-embedding-2` (3072 dimensions)
- **Vector database:** Qdrant with cosine similarity
- **Validation:** Pytest

The ingestion pipeline extracts document text, tracks page numbers, splits content into chunks, and stores chunk metadata in Qdrant. Retrieval filters by document ID so context from other indexed papers is not mixed into a response. Summary and analysis outputs use structured schemas, while Q&A responses include retrieved source excerpts and page references. When the retrieved evidence is insufficient, the application abstains rather than inventing an answer.

## Validation

- **8 automated tests passed** for the RAG pipeline.
- **Live integration smoke test passed** for Gemini authentication, 3072-dimensional embeddings, Qdrant connectivity and indexing, PDF upload, duplicate detection, summarization, critical analysis, Q&A, citation grounding, and document isolation.
- End-to-end isolation was verified with **2 research papers and 144 indexed chunks**.
- Citation excerpts were checked against the corresponding extracted PDF pages.

> Live integration testing used a temporary local Qdrant instance. For normal local use, start a persistent Qdrant service before launching the application. Existing documents indexed before document-level metadata was introduced may need to be re-indexed.

---

# Setup

## 1. Clone the repository

```bash
git clone https://github.com/kamalesh2602/Research_paper_summarizer-analyzer
cd Research_paper_summarizer-analyzer
```

---

## 2. Create a Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Configure Environment Variables

Copy the example environment file.

```bash
cp .env.example .env
```

(or create `.env` manually on Windows.)

Update the values accordingly.

### Option A – Qdrant Cloud

```env
GEMINI_API_KEY=your_gemini_api_key

QDRANT_URL=https://your-cluster.cloud.qdrant.io
QDRANT_API_KEY=your_qdrant_api_key
```

### Option B – Local Qdrant using Docker

```env
GEMINI_API_KEY=your_gemini_api_key

QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
```

> Leave `QDRANT_API_KEY` empty when using a local Docker instance.

---

## 5. Start Qdrant

### Option A – Qdrant Cloud

No additional setup is required. Ensure your `.env` contains the correct Cloud URL and API key.

---

### Option B – Local Docker

Make sure Docker Desktop is installed and running.

```bash
docker run -d \
  --name qdrant \
  -p 6333:6333 \
  -v qdrant_storage:/qdrant/storage \
  qdrant/qdrant
```

Verify that Qdrant is running:

```bash
docker ps
```

You can also access the dashboard at:

```
http://localhost:6333/dashboard
```

---

## 6. Run the Backend

```bash
uvicorn backend.main:app --reload
```

---

## 7. Run the Frontend

```bash
streamlit run frontend/app.py
```

---

## Project Structure

```
backend/
frontend/
data/
uploads/
.env
requirements.txt
README.md
```
