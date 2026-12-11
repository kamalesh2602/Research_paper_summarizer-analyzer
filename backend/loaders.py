import hashlib
import os
import re
from typing import Dict, List, Optional

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


def sanitize_filename(filename: str) -> str:
    """Sanitize an uploaded filename to prevent path traversal and invalid names."""
    if not filename or not isinstance(filename, str):
        raise ValueError("Uploaded filename is missing.")

    # Normalize both Windows and POSIX separators before extracting basename.
    normalized = filename.replace("\\", "/")
    if ".." in normalized.split("/"):
        raise ValueError(f"Invalid filename containing path traversal: {filename}")

    base = os.path.basename(normalized).strip()
    if not base or base in {".", ".."}:
        raise ValueError(f"Invalid filename: {filename}")

    ext = os.path.splitext(base)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext or 'none'}' for '{base}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )

    stem = os.path.splitext(base)[0]
    safe_stem = re.sub(r"[^A-Za-z0-9._-]", "_", stem).strip("._")
    if not safe_stem:
        safe_stem = "document"

    return f"{safe_stem}{ext}"


def compute_doc_id(file_path: str) -> str:
    """Compute a stable SHA-256 document ID from the raw file contents."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _extract_page_number(metadata: dict) -> int:
    """Normalize loader page metadata to a 1-indexed integer page number."""
    raw_page = metadata.get("page")
    if isinstance(raw_page, int) and raw_page >= 0:
        return raw_page + 1
    if isinstance(raw_page, str) and raw_page.isdigit():
        return int(raw_page) + 1
    return 1


def load_documents(
    file_paths: List[str],
    original_filenames: Optional[Dict[str, str]] = None,
) -> List[Document]:
    """Load documents from file paths and attach doc_id, filename, and 1-indexed page_number."""
    if not file_paths:
        raise ValueError("No files provided for loading.")

    documents: List[Document] = []
    for path in file_paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"File not found: {path}")

        display_name = (
            original_filenames[path]
            if original_filenames and path in original_filenames
            else sanitize_filename(path)
        )
        ext = os.path.splitext(display_name)[1].lower()

        if ext == ".pdf":
            loader = PyPDFLoader(path)
        elif ext == ".txt":
            loader = TextLoader(path, encoding="utf-8")
        elif ext == ".docx":
            loader = Docx2txtLoader(path)
        else:
            raise ValueError(f"Unsupported file format for '{display_name}'.")

        try:
            docs = loader.load()
        except Exception as exc:
            raise RuntimeError(f"Failed to load '{display_name}': {exc}") from exc

        non_empty_docs = [doc for doc in docs if doc.page_content and doc.page_content.strip()]
        if not non_empty_docs:
            raise ValueError(f"No extractable text found in '{display_name}'.")

        doc_id = compute_doc_id(path)
        for doc in non_empty_docs:
            doc.metadata["doc_id"] = doc_id
            doc.metadata["filename"] = display_name
            doc.metadata["page_number"] = _extract_page_number(doc.metadata)

        documents.extend(non_empty_docs)

    return documents


def split_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Document]:
    """Split documents into chunks while preserving metadata and assigning per-document chunk_index."""
    if not documents:
        raise ValueError("No documents provided for splitting.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)

    per_doc_index: Dict[str, int] = {}
    valid_chunks: List[Document] = []
    for chunk in chunks:
        if not chunk.page_content or not chunk.page_content.strip():
            continue

        doc_id = chunk.metadata.get("doc_id")
        if not doc_id:
            raise ValueError("Document chunk is missing 'doc_id' metadata.")

        chunk_index = per_doc_index.get(doc_id, 0)
        per_doc_index[doc_id] = chunk_index + 1

        chunk.metadata["chunk_index"] = chunk_index
        chunk.metadata["filename"] = chunk.metadata.get("filename", "Unknown")
        chunk.metadata["page_number"] = int(chunk.metadata.get("page_number", 1))
        valid_chunks.append(chunk)

    if not valid_chunks:
        raise ValueError("Document splitting produced no non-empty chunks.")

    return valid_chunks
