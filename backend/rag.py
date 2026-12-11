import uuid
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    VectorParams,
)

from backend.config import (
    COLLECTION_NAME,
    EMBEDDING_DIMENSION,
    GEMINI_API_KEY,
    QDRANT_API_KEY,
    QDRANT_URL,
)


class QdrantConnectionError(RuntimeError):
    """Raised when Qdrant cannot be reached or collection setup fails."""


def build_doc_filter(doc_id: str) -> Filter:
    """Build a Qdrant payload filter scoped to a single doc_id."""
    return Filter(
        must=[
            FieldCondition(
                key="metadata.doc_id",
                match=MatchValue(value=doc_id),
            )
        ]
    )


def make_point_id(doc_id: str, chunk_index: int) -> str:
    """Generate a deterministic UUIDv5 point ID for a (doc_id, chunk_index) pair."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{chunk_index}"))


class RAGPipeline:
    def __init__(
        self,
        qdrant_client: Optional[QdrantClient] = None,
        embeddings: Optional[Any] = None,
        vector_store: Optional[QdrantVectorStore] = None,
        collection_name: str = COLLECTION_NAME,
        embedding_dimension: int = EMBEDDING_DIMENSION,
    ):
        self._qdrant_client = qdrant_client
        self._embeddings = embeddings
        self._vector_store = vector_store
        self.collection_name = collection_name
        self.embedding_dimension = embedding_dimension
        self._collection_ready = False

    def _get_qdrant_client(self) -> QdrantClient:
        if self._qdrant_client is None:
            self._qdrant_client = QdrantClient(
                url=QDRANT_URL,
                api_key=QDRANT_API_KEY,
                timeout=60,
            )
        return self._qdrant_client

    def _get_embeddings(self) -> Any:
        if self._embeddings is None:
            if not GEMINI_API_KEY:
                raise RuntimeError("GEMINI_API_KEY is not configured.")
            self._embeddings = GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-2",
                google_api_key=GEMINI_API_KEY,
            )
        return self._embeddings

    def _ensure_collection(self) -> QdrantClient:
        """Verify Qdrant connectivity and ensure the target collection and indexes exist."""
        client = self._get_qdrant_client()
        if self._collection_ready:
            return client

        try:
            collections = client.get_collections().collections
            exists = any(c.name == self.collection_name for c in collections)
            if not exists:
                client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.embedding_dimension,
                        distance=Distance.COSINE,
                    ),
                )
            else:
                info = client.get_collection(collection_name=self.collection_name)
                vectors_cfg = getattr(getattr(info, "config", None), "params", None)
                vectors = getattr(vectors_cfg, "vectors", None)
                size = getattr(vectors, "size", None)
                if size is not None and size != self.embedding_dimension:
                    raise QdrantConnectionError(
                        f"Qdrant collection '{self.collection_name}' has vector size {size}, "
                        f"expected {self.embedding_dimension}."
                    )

            for field_name, schema_type in (
                ("metadata.doc_id", PayloadSchemaType.KEYWORD),
                ("metadata.chunk_index", PayloadSchemaType.INTEGER),
            ):
                try:
                    client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name=field_name,
                        field_schema=schema_type,
                    )
                except (NotImplementedError, AttributeError):
                    pass

            self._collection_ready = True
            return client
        except QdrantConnectionError:
            raise
        except Exception as exc:
            raise QdrantConnectionError(
                f"Failed to connect to or initialize Qdrant at {QDRANT_URL}: {exc}"
            ) from exc

    def _get_vector_store(self) -> QdrantVectorStore:
        client = self._ensure_collection()
        if self._vector_store is None:
            self._vector_store = QdrantVectorStore(
                client=client,
                collection_name=self.collection_name,
                embedding=self._get_embeddings(),
            )
        return self._vector_store

    def count_document_chunks(self, doc_id: str) -> int:
        """Count indexed chunks for a specific doc_id."""
        client = self._ensure_collection()
        try:
            result = client.count(
                collection_name=self.collection_name,
                count_filter=build_doc_filter(doc_id),
                exact=True,
            )
            return int(result.count)
        except QdrantConnectionError:
            raise
        except Exception as exc:
            raise QdrantConnectionError(f"Failed to count chunks in Qdrant: {exc}") from exc

    def document_exists(self, doc_id: str) -> bool:
        """Return True if at least one chunk is indexed for doc_id."""
        return self.count_document_chunks(doc_id) > 0

    def add_documents(self, documents: List[Document]) -> Dict[str, Any]:
        """Add chunked Document objects to Qdrant with per-doc deduplication and deterministic IDs."""
        if not documents:
            return {"added_chunks": 0, "skipped_duplicates": 0, "documents": []}

        client = self._ensure_collection()
        grouped: Dict[str, List[Document]] = defaultdict(list)
        for doc in documents:
            doc_id = doc.metadata.get("doc_id")
            if not doc_id:
                raise ValueError("All documents must include 'doc_id' metadata.")
            grouped[doc_id].append(doc)

        added_chunks = 0
        skipped_duplicates = 0
        doc_summaries: List[Dict[str, Any]] = []

        for doc_id, doc_chunks in grouped.items():
            doc_chunks.sort(key=lambda d: int(d.metadata.get("chunk_index", 0)))
            filename = doc_chunks[0].metadata.get("filename", "Unknown")
            existing_count = self.count_document_chunks(doc_id)

            if existing_count == len(doc_chunks) and existing_count > 0:
                skipped_duplicates += len(doc_chunks)
                doc_summaries.append(
                    {
                        "doc_id": doc_id,
                        "filename": filename,
                        "chunks_count": len(doc_chunks),
                        "duplicate": True,
                    }
                )
                continue

            if existing_count > 0:
                try:
                    client.delete(
                        collection_name=self.collection_name,
                        points_selector=FilterSelector(filter=build_doc_filter(doc_id)),
                    )
                except Exception as exc:
                    raise QdrantConnectionError(
                        f"Failed to clean stale chunks for '{doc_id}': {exc}"
                    ) from exc

            vector_store = self._get_vector_store()
            point_ids = [
                make_point_id(doc_id, int(chunk.metadata["chunk_index"]))
                for chunk in doc_chunks
            ]
            try:
                vector_store.add_documents(doc_chunks, ids=point_ids)
            except QdrantConnectionError:
                raise
            except Exception as exc:
                raise QdrantConnectionError(
                    f"Failed to index chunks in Qdrant for '{filename}': {exc}"
                ) from exc

            added_chunks += len(doc_chunks)
            doc_summaries.append(
                {
                    "doc_id": doc_id,
                    "filename": filename,
                    "chunks_count": len(doc_chunks),
                    "duplicate": False,
                }
            )

        return {
            "added_chunks": added_chunks,
            "skipped_duplicates": skipped_duplicates,
            "documents": doc_summaries,
        }

    def retrieve(
        self,
        query: str,
        doc_id: str,
        k: int = 5,
    ) -> List[Tuple[Document, float]]:
        """Retrieve top-k chunks and similarity scores filtered to a single doc_id."""
        if not doc_id:
            raise ValueError("doc_id is required for retrieval.")
        vector_store = self._get_vector_store()
        try:
            return vector_store.similarity_search_with_score(
                query,
                k=k,
                filter=build_doc_filter(doc_id),
            )
        except QdrantConnectionError:
            raise
        except Exception as exc:
            raise QdrantConnectionError(f"Failed to query Qdrant: {exc}") from exc

    def get_retriever(self, k: int = 5, doc_id: Optional[str] = None):
        """Return a LangChain retriever interface, optionally scoped to doc_id."""
        vector_store = self._get_vector_store()
        search_kwargs: Dict[str, Any] = {"k": k}
        if doc_id:
            search_kwargs["filter"] = build_doc_filter(doc_id)
        return vector_store.as_retriever(search_kwargs=search_kwargs)

    def get_document_chunks(self, doc_id: str) -> List[Document]:
        """Retrieve all chunks for doc_id from Qdrant sorted in document order."""
        if not doc_id:
            raise ValueError("doc_id is required.")
        client = self._ensure_collection()
        doc_filter = build_doc_filter(doc_id)
        records = []
        offset = None

        try:
            while True:
                batch, next_offset = client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=doc_filter,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                records.extend(batch)
                if next_offset is None or not batch:
                    break
                offset = next_offset
        except QdrantConnectionError:
            raise
        except Exception as exc:
            raise QdrantConnectionError(
                f"Failed to scroll chunks from Qdrant for '{doc_id}': {exc}"
            ) from exc

        docs: List[Document] = []
        for record in records:
            payload = record.payload or {}
            metadata = dict(payload.get("metadata") or {})
            page_content = payload.get("page_content") or ""
            if page_content:
                docs.append(Document(page_content=page_content, metadata=metadata))

        docs.sort(
            key=lambda d: (
                int(d.metadata.get("chunk_index", 0)),
                int(d.metadata.get("page_number", 1)),
            )
        )
        return docs

    def list_documents(self) -> List[Dict[str, Any]]:
        """List all indexed documents with their doc_id, filename, and chunk count."""
        client = self._ensure_collection()
        counts: Dict[str, Dict[str, Any]] = {}
        offset = None

        try:
            while True:
                batch, next_offset = client.scroll(
                    collection_name=self.collection_name,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for record in batch:
                    payload = record.payload or {}
                    metadata = payload.get("metadata") or {}
                    doc_id = metadata.get("doc_id")
                    if not doc_id:
                        continue
                    entry = counts.setdefault(
                        doc_id,
                        {
                            "doc_id": doc_id,
                            "filename": metadata.get("filename", "Unknown"),
                            "chunks_count": 0,
                        },
                    )
                    entry["chunks_count"] += 1

                if next_offset is None or not batch:
                    break
                offset = next_offset
        except QdrantConnectionError:
            raise
        except Exception as exc:
            raise QdrantConnectionError(
                f"Failed to list documents from Qdrant: {exc}"
            ) from exc

        return sorted(counts.values(), key=lambda item: (item["filename"].lower(), item["doc_id"]))


# Global lazy pipeline instance (connects on demand, not at import time)
rag_pipeline = RAGPipeline()
