import json
from pathlib import Path
from typing import Any, List
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from qdrant_client import QdrantClient

from backend import agents, main
from backend.agents import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    PaperAnalysis,
    PaperSummary,
    parse_structured_output,
    run_analyzer_agent,
    run_chat_agent,
    run_summarizer_agent,
)
from backend.loaders import compute_doc_id, load_documents, sanitize_filename, split_documents
from backend.rag import QdrantConnectionError, RAGPipeline


class DeterministicFakeEmbeddings(Embeddings):
    """Keyword-sensitive 8-dim embeddings for in-memory Qdrant tests."""

    def _encode(self, text: str) -> List[float]:
        t = text.lower()
        vec = [
            1.0 if "transformer" in t or "attention" in t else 0.0,
            1.0 if "diffusion" in t or "denoising" in t else 0.0,
            1.0 if "dataset" in t or "benchmark" in t else 0.0,
            1.0 if "accuracy" in t or "bleu" in t else 0.0,
            1.0 if "limitation" in t or "weakness" in t else 0.0,
            1.0 if "conclusion" in t else 0.0,
            1.0 if "method" in t else 0.0,
            0.1,
        ]
        norm = sum(x * x for x in vec) ** 0.5
        return [x / norm for x in vec]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._encode(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._encode(text)


class FakeChatModel:
    """Minimal runnable chat model supporting with_structured_output."""

    def __init__(self, summary_payload=None, analysis_payload=None, chat_reply=None):
        self.summary_payload = summary_payload or {
            "Title": "Attention Study",
            "Abstract": "Studies attention mechanisms.",
            "Methodology": "Evaluates encoder-decoder models.",
            "Key Findings": "Achieves 28.4 BLEU.",
            "Conclusion": "Self-attention improves translation.",
        }
        self.analysis_payload = analysis_payload or {
            "Strengths": ["Strong empirical benchmarks"],
            "Weaknesses": ["High memory cost on long sequences"],
            "Novelty": "Replaces recurrence with self-attention.",
            "Limitations": ["Evaluated mostly on translation"],
            "Suggestions": ["Explore sparse attention"],
        }
        self.chat_reply = chat_reply or "The model achieved 28.4 BLEU [p. 1]."
        self.calls: List[str] = []

    def with_structured_output(self, schema, method="json_schema"):
        def _invoke(prompt_value):
            prompt_text = str(prompt_value)
            self.calls.append(prompt_text)
            if schema is PaperSummary:
                return PaperSummary.model_validate(self.summary_payload)
            if schema is PaperAnalysis:
                return PaperAnalysis.model_validate(self.analysis_payload)
            raise ValueError(f"Unsupported schema: {schema}")

        return RunnableLambda(_invoke)

    def __ror__(self, other):
        # Support `prompt | fake_llm`
        return other | RunnableLambda(self.invoke)

    def invoke(self, prompt_value, config=None):
        self.calls.append(str(prompt_value))
        return AIMessage(content=self.chat_reply)


@pytest.fixture
def in_memory_pipeline() -> RAGPipeline:
    client = QdrantClient(":memory:")
    return RAGPipeline(
        qdrant_client=client,
        embeddings=DeterministicFakeEmbeddings(),
        collection_name="test_papers",
        embedding_dimension=8,
    )


def test_sanitize_filename_blocks_path_traversal_and_bad_extensions():
    assert sanitize_filename("my research paper (v2).pdf") == "my_research_paper__v2_.pdf"
    with pytest.raises(ValueError, match="path traversal"):
        sanitize_filename("../../etc/passwd.pdf")
    with pytest.raises(ValueError, match="path traversal"):
        sanitize_filename("..\\secret\\paper.txt")
    with pytest.raises(ValueError, match="Unsupported file format"):
        sanitize_filename("malware.exe")


def test_upload_validation_cleanup_and_debug_removed(tmp_path, monkeypatch, in_memory_pipeline):
    upload_dir = tmp_path / "uploads"
    monkeypatch.setattr(main, "UPLOAD_DIR", str(upload_dir))
    monkeypatch.setattr(main, "rag_pipeline", in_memory_pipeline)
    client = TestClient(main.app)

    # /debug endpoint must be removed
    assert client.get("/debug").status_code == 404

    # Unsupported extension returns 400 and leaves no temp files
    bad_ext = client.post(
        "/upload",
        files=[("files", ("script.py", b"print('hi')", "text/x-python"))],
    )
    assert bad_ext.status_code == 400
    assert not list(upload_dir.glob("*")) if upload_dir.exists() else True

    # Empty text file is not silently swallowed as 0 chunks; returns 400 and cleans temp file
    empty_res = client.post(
        "/upload",
        files=[("files", ("empty.txt", b"   \n\t  ", "text/plain"))],
    )
    assert empty_res.status_code == 400
    assert "No extractable text" in empty_res.json()["detail"]
    assert not list(upload_dir.glob("*"))


def test_duplicate_uploads_prevent_duplicate_vectors(tmp_path, monkeypatch, in_memory_pipeline):
    upload_dir = tmp_path / "uploads"
    monkeypatch.setattr(main, "UPLOAD_DIR", str(upload_dir))
    monkeypatch.setattr(main, "rag_pipeline", in_memory_pipeline)
    client = TestClient(main.app)

    content = b"Transformer self-attention architecture achieves 28.4 BLEU on WMT14."
    res1 = client.post(
        "/upload",
        files=[("files", ("paper1.txt", content, "text/plain"))],
    )
    assert res1.status_code == 200
    body1 = res1.json()
    assert body1["added_chunks"] == 1
    assert body1["skipped_duplicates"] == 0
    doc_id = body1["documents"][0]["doc_id"]

    # Re-upload the exact same paper
    res2 = client.post(
        "/upload",
        files=[("files", ("paper1_copy.txt", content, "text/plain"))],
    )
    assert res2.status_code == 200
    body2 = res2.json()
    assert body2["documents"][0]["doc_id"] == doc_id
    assert body2["added_chunks"] == 0
    assert body2["skipped_duplicates"] == 1
    assert in_memory_pipeline.count_document_chunks(doc_id) == 1


def test_document_isolation_across_summarize_analyze_and_chat(
    tmp_path, monkeypatch, in_memory_pipeline
):
    upload_dir = tmp_path / "uploads"
    monkeypatch.setattr(main, "UPLOAD_DIR", str(upload_dir))
    monkeypatch.setattr(main, "rag_pipeline", in_memory_pipeline)

    fake_llm = FakeChatModel()
    monkeypatch.setattr(agents, "rag_pipeline", in_memory_pipeline)
    monkeypatch.setattr(agents, "get_llm", lambda: fake_llm)

    client = TestClient(main.app)

    res_a = client.post(
        "/upload",
        files=[
            (
                "files",
                (
                    "transformer.txt",
                    b"Transformer model uses self-attention and achieves 28.4 BLEU accuracy.",
                    "text/plain",
                ),
            )
        ],
    )
    doc_a = res_a.json()["documents"][0]["doc_id"]

    # Single document auto-resolution works for summarize/analyze/chat
    sum_single = client.get("/summarize")
    assert sum_single.status_code == 200
    assert sum_single.json()["doc_id"] == doc_a
    assert sum_single.json()["Key Findings"] == "Achieves 28.4 BLEU."

    res_b = client.post(
        "/upload",
        files=[
            (
                "files",
                (
                    "diffusion.txt",
                    b"Diffusion probabilistic models generate images via iterative denoising.",
                    "text/plain",
                ),
            )
        ],
    )
    doc_b = res_b.json()["documents"][0]["doc_id"]
    assert doc_a != doc_b

    # Ambiguous request without doc_id fails with 400 when multiple papers exist
    assert client.get("/summarize").status_code == 400
    assert client.get("/analyze").status_code == 400
    assert client.post("/chat", json={"query": "What is the method?"}).status_code == 400

    # Filtered retrieval operates strictly on the selected paper
    chat_b = client.post(
        "/chat",
        json={"query": "What does transformer attention achieve?", "doc_id": doc_b},
    )
    assert chat_b.status_code == 200
    chat_payload = chat_b.json()
    assert chat_payload["doc_id"] == doc_b
    for src in chat_payload["sources"]:
        assert src["doc_id"] == doc_b
        assert src["filename"] == "diffusion.txt"

    # Analyze with explicit doc_id succeeds and returns structured keys
    analyze_a = client.get("/analyze", params={"doc_id": doc_a})
    assert analyze_a.status_code == 200
    assert analyze_a.json()["doc_id"] == doc_a
    assert isinstance(analyze_a.json()["Strengths"], list)


def test_full_paper_ordered_chunks_and_map_reduce_for_long_papers(in_memory_pipeline):
    # Create 15 ordered chunks (>10 to prove we don't truncate to top-10 similarity)
    doc_id = "doc-long-paper"
    chunks = [
        Document(
            page_content=f"Section chunk {i}: method and accuracy detail {i}.",
            metadata={
                "doc_id": doc_id,
                "filename": "long_paper.pdf",
                "page_number": (i // 3) + 1,
                "chunk_index": i,
            },
        )
        for i in range(15)
    ]
    # Insert shuffled to ensure Qdrant scroll output is re-ordered by chunk_index
    in_memory_pipeline.add_documents(list(reversed(chunks)))

    ordered = in_memory_pipeline.get_document_chunks(doc_id)
    assert [c.metadata["chunk_index"] for c in ordered] == list(range(15))

    fake_llm = FakeChatModel()
    # Force batching with small max_context_chars to trigger map-reduce across all 15 chunks
    summary = run_summarizer_agent(
        doc_id=doc_id,
        max_context_chars=250,
        pipeline=in_memory_pipeline,
        llm_client=fake_llm,
    )
    assert summary["chunks_processed"] == 15
    assert summary["Title"] == "Attention Study"
    # Multiple map calls + 1 reduce call must have executed
    assert len(fake_llm.calls) > 2

    fake_llm_analyze = FakeChatModel()
    analysis = run_analyzer_agent(
        doc_id=doc_id,
        max_context_chars=250,
        pipeline=in_memory_pipeline,
        llm_client=fake_llm_analyze,
    )
    assert analysis["chunks_processed"] == 15
    assert len(fake_llm_analyze.calls) > 2


def test_chat_citations_and_insufficient_evidence_abstention(in_memory_pipeline):
    doc_id = "doc-citations"
    chunks = [
        Document(
            page_content="Transformer self-attention achieved 28.4 BLEU on WMT14.",
            metadata={
                "doc_id": doc_id,
                "filename": "attention.pdf",
                "page_number": 4,
                "chunk_index": 2,
            },
        )
    ]
    in_memory_pipeline.add_documents(chunks)

    fake_llm = FakeChatModel(chat_reply="It achieved 28.4 BLEU [p. 4].")
    res = run_chat_agent(
        query="What BLEU score did the transformer achieve?",
        doc_id=doc_id,
        min_score=0.2,
        pipeline=in_memory_pipeline,
        llm_client=fake_llm,
    )
    assert "[p. 4]" in res["response"]
    assert res["sources"] == [
        {
            "doc_id": doc_id,
            "filename": "attention.pdf",
            "page_number": 4,
            "chunk_index": 2,
            "score": res["sources"][0]["score"],
            "excerpt": "Transformer self-attention achieved 28.4 BLEU on WMT14.",
        }
    ]
    assert "Page 4 | Chunk 2" in res["context_used"]

    # High threshold triggers deterministic abstention without calling the LLM
    fake_llm_unused = FakeChatModel()
    abstain_res = run_chat_agent(
        query="Unrelated topic with zero support",
        doc_id=doc_id,
        min_score=0.99,
        pipeline=in_memory_pipeline,
        llm_client=fake_llm_unused,
    )
    assert abstain_res["response"] == INSUFFICIENT_EVIDENCE_MESSAGE
    assert abstain_res["sources"] == []
    assert fake_llm_unused.calls == []


def test_structured_output_parsing_and_metadata_normalization(tmp_path):
    # Test robust JSON extraction even with surrounding markdown/text
    fenced = """Here is the summary:
    ```json
    {
      "Title": "Test Paper",
      "Abstract": "Summary text",
      "Methodology": "Method text",
      "Key Findings": "Result text",
      "Conclusion": "Conclusion text"
    }
    ```
    """
    parsed = parse_structured_output(fenced, PaperSummary)
    assert parsed["Title"] == "Test Paper"
    assert parsed["Key Findings"] == "Result text"

    with pytest.raises(ValueError, match="Failed to parse structured"):
        parse_structured_output("not valid json at all", PaperSummary)

    # Test load_documents + split_documents metadata preservation
    sample_file = tmp_path / "sample.txt"
    sample_file.write_text("Paragraph one.\n\nParagraph two about datasets.", encoding="utf-8")
    docs = load_documents([str(sample_file)])
    assert docs[0].metadata["doc_id"] == compute_doc_id(str(sample_file))
    assert docs[0].metadata["page_number"] == 1
    chunks = split_documents(docs, chunk_size=25, chunk_overlap=0)
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_qdrant_connection_failure_surfaces_503(monkeypatch):
    broken_client = MagicMock()
    broken_client.get_collections.side_effect = ConnectionError("Qdrant refused connection")
    broken_pipeline = RAGPipeline(
        qdrant_client=broken_client,
        embeddings=DeterministicFakeEmbeddings(),
        collection_name="test_papers",
        embedding_dimension=8,
    )
    monkeypatch.setattr(main, "rag_pipeline", broken_pipeline)

    client = TestClient(main.app)
    res = client.get("/documents")
    assert res.status_code == 503
    assert "Qdrant" in res.json()["detail"]

    with pytest.raises(QdrantConnectionError):
        broken_pipeline.list_documents()
