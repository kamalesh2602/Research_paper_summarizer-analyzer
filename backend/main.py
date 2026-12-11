import os
import shutil
import uuid
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel

from backend.agents import run_analyzer_agent, run_chat_agent, run_summarizer_agent
from backend.config import UPLOAD_DIR
from backend.loaders import load_documents, sanitize_filename, split_documents
from backend.rag import QdrantConnectionError, rag_pipeline

app = FastAPI(title="Research Paper Analyzer API")
os.makedirs(UPLOAD_DIR, exist_ok=True)


class ChatRequest(BaseModel):
    query: str
    doc_id: str | None = None


def _resolve_doc_id(doc_id: str | None) -> str:
    """Resolve an explicit doc_id or auto-select when exactly one document exists."""
    if doc_id:
        if not rag_pipeline.document_exists(doc_id):
            raise HTTPException(
                status_code=404,
                detail=f"Document '{doc_id}' was not found in the index.",
            )
        return doc_id

    docs = rag_pipeline.list_documents()
    if not docs:
        raise HTTPException(
            status_code=404,
            detail="No documents are indexed. Please upload a document first.",
        )
    if len(docs) > 1:
        raise HTTPException(
            status_code=400,
            detail="Multiple documents are indexed. Please specify 'doc_id'.",
        )
    return docs[0]["doc_id"]


@app.get("/documents")
def list_documents():
    try:
        return {"documents": rag_pipeline.list_documents()}
    except QdrantConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/upload")
def upload_files(files: Annotated[list[UploadFile], File(...)]):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    upload_root = os.path.abspath(UPLOAD_DIR)
    saved_paths: list[str] = []
    original_filenames: dict[str, str] = {}

    try:
        for file in files:
            safe_name = sanitize_filename(file.filename or "")
            unique_name = f"{uuid.uuid4().hex}_{safe_name}"
            file_path = os.path.abspath(os.path.join(upload_root, unique_name))
            if not file_path.startswith(upload_root + os.sep):
                raise ValueError("Invalid upload destination path.")

            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            saved_paths.append(file_path)
            original_filenames[file_path] = safe_name

        docs = load_documents(saved_paths, original_filenames=original_filenames)
        chunks = split_documents(docs)
        ingest_result = rag_pipeline.add_documents(chunks)

        return {
            "message": f"Successfully processed {len(files)} file(s).",
            "chunks_count": len(chunks),
            "added_chunks": ingest_result["added_chunks"],
            "skipped_duplicates": ingest_result["skipped_duplicates"],
            "documents": ingest_result["documents"],
        }
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except QdrantConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        for path in saved_paths:
            if os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass


@app.get("/summarize")
def summarize(doc_id: Annotated[str | None, Query()] = None):
    try:
        resolved_doc_id = _resolve_doc_id(doc_id)
        return run_summarizer_agent(resolved_doc_id, pipeline=rag_pipeline)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except QdrantConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/analyze")
def analyze(doc_id: Annotated[str | None, Query()] = None):
    try:
        resolved_doc_id = _resolve_doc_id(doc_id)
        return run_analyzer_agent(resolved_doc_id, pipeline=rag_pipeline)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except QdrantConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/chat")
def chat(request: ChatRequest):
    if not request.query or not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")
    try:
        resolved_doc_id = _resolve_doc_id(request.doc_id)
        return run_chat_agent(request.query, resolved_doc_id, pipeline=rag_pipeline)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except QdrantConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/")
def read_root():
    return {"message": "Welcome to the Research Paper RAG API"}
