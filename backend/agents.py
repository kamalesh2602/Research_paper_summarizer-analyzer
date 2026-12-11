import json
import re
from typing import Any, TypeVar

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.config import GEMINI_API_KEY, MAX_CONTEXT_CHARS, MIN_RELEVANCE_SCORE
from backend.rag import RAGPipeline, rag_pipeline

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "The selected paper does not provide sufficient information to answer this question."
)

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class PaperSummary(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    Title: str = Field(description="Title of the paper, or 'Unknown Title' if absent.")
    Abstract: str = Field(description="Concise summary of the paper's objective and scope.")
    Methodology: str = Field(description="Methods, models, datasets, or experimental setup.")
    Key_Findings: str = Field(
        alias="Key Findings",
        description="Main empirical results, metrics, and discoveries.",
    )
    Conclusion: str = Field(description="Final conclusions drawn by the authors.")


class PaperAnalysis(BaseModel):
    Strengths: list[str] = Field(description="Key technical and methodological strengths.")
    Weaknesses: list[str] = Field(description="Key weaknesses, gaps, or methodological flaws.")
    Novelty: str = Field(description="What is new or innovative about this research.")
    Limitations: list[str] = Field(description="Stated or implied limitations of the study.")
    Suggestions: list[str] = Field(description="Concrete suggestions or future work.")


_llm: ChatGoogleGenerativeAI | None = None


def get_llm() -> ChatGoogleGenerativeAI:
    """Lazily initialize and return the Gemini chat model."""
    global _llm
    if _llm is None:
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        _llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=GEMINI_API_KEY,
            temperature=0.2,
        )
    return _llm


def _extract_text(raw: Any) -> str:
    """Normalize LangChain/Gemini response content into a plain string."""
    if isinstance(raw, str):
        return raw
    content = getattr(raw, "content", raw)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def parse_structured_output(raw: Any, schema: type[SchemaT]) -> dict[str, Any]:
    """Parse and validate LLM output into a dictionary matching schema."""
    if isinstance(raw, schema):
        return raw.model_dump(by_alias=True)
    if isinstance(raw, dict):
        return schema.model_validate(raw).model_dump(by_alias=True)

    text = _extract_text(raw).strip()
    if not text:
        raise ValueError(f"Empty LLM response when expecting {schema.__name__}.")

    candidates = [text]
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        candidates.append(match.group(0))

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            return schema.model_validate(parsed).model_dump(by_alias=True)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc

    raise ValueError(
        f"Failed to parse structured {schema.__name__} output: {last_error}"
    )


def _invoke_structured(
    prompt: PromptTemplate,
    variables: dict[str, Any],
    schema: type[SchemaT],
    llm_client: Any | None = None,
) -> dict[str, Any]:
    """Invoke LLM using native structured output with schema validation fallback."""
    active_llm = llm_client or get_llm()
    if hasattr(active_llm, "with_structured_output"):
        try:
            structured_llm = active_llm.with_structured_output(schema, method="json_schema")
            chain = prompt | structured_llm
            result = chain.invoke(variables)
            return parse_structured_output(result, schema)
        except NotImplementedError:
            pass

    chain = prompt | active_llm
    raw = chain.invoke(variables)
    return parse_structured_output(raw, schema)


def format_chunks_with_citations(docs: list[Document]) -> str:
    """Format retrieved or ordered chunks with filename, page number, and chunk index."""
    formatted_parts = []
    for doc in docs:
        filename = doc.metadata.get("filename", "Unknown")
        page_number = doc.metadata.get("page_number", 1)
        chunk_index = doc.metadata.get("chunk_index", 0)
        formatted_parts.append(
            f"[Source: {filename} | Page {page_number} | Chunk {chunk_index}]\n{doc.page_content}"
        )
    return "\n\n".join(formatted_parts)


def batch_documents_by_chars(
    docs: list[Document],
    max_chars: int = MAX_CONTEXT_CHARS,
) -> list[list[Document]]:
    """Group ordered chunks into contiguous batches within max_chars without dropping chunks."""
    if not docs:
        return []
    if max_chars <= 0:
        raise ValueError("max_chars must be positive.")

    batches: list[list[Document]] = []
    current_batch: list[Document] = []
    current_len = 0

    for doc in docs:
        formatted_len = len(format_chunks_with_citations([doc])) + 2
        if current_batch and current_len + formatted_len > max_chars:
            batches.append(current_batch)
            current_batch = [doc]
            current_len = formatted_len
        else:
            current_batch.append(doc)
            current_len += formatted_len

    if current_batch:
        batches.append(current_batch)

    return batches


def _summarize_batches(
    batches: list[list[Document]],
    llm_client: Any | None = None,
) -> dict[str, Any]:
    single_prompt = PromptTemplate(
        template=(
            "You are an expert Research Paper Summarizer.\n"
            "Based strictly on the provided ordered paper excerpts, generate an accurate, "
            "structured summary covering Title, Abstract, Methodology, Key Findings, and Conclusion.\n"
            "Do not invent facts not present in the text.\n\n"
            "Paper Excerpts:\n{context}"
        ),
        input_variables=["context"],
    )

    if len(batches) == 1:
        context = format_chunks_with_citations(batches[0])
        return _invoke_structured(single_prompt, {"context": context}, PaperSummary, llm_client)

    partial_summaries = []
    total = len(batches)
    map_prompt = PromptTemplate(
        template=(
            "You are summarizing section batch {batch_num} of {total_batches} of a single research paper.\n"
            "Extract everything relevant from this batch accurately without inventing details from missing sections.\n\n"
            "Excerpts:\n{context}"
        ),
        input_variables=["batch_num", "total_batches", "context"],
    )
    for idx, batch in enumerate(batches, start=1):
        context = format_chunks_with_citations(batch)
        partial = _invoke_structured(
            map_prompt,
            {"batch_num": idx, "total_batches": total, "context": context},
            PaperSummary,
            llm_client,
        )
        partial_summaries.append({"batch": idx, "summary": partial})

    reduce_prompt = PromptTemplate(
        template=(
            "You are synthesizing section-by-section summaries of a single research paper "
            "into one coherent, non-redundant final summary.\n"
            "Preserve key quantitative findings, methods, and conclusions from all batches.\n\n"
            "Section Summaries:\n{partials}"
        ),
        input_variables=["partials"],
    )
    return _invoke_structured(
        reduce_prompt,
        {"partials": json.dumps(partial_summaries, indent=2)},
        PaperSummary,
        llm_client,
    )


def _analyze_batches(
    batches: list[list[Document]],
    llm_client: Any | None = None,
) -> dict[str, Any]:
    single_prompt = PromptTemplate(
        template=(
            "You are an expert Research Paper Analyzer.\n"
            "Based strictly on the provided ordered paper excerpts, critically evaluate the paper's "
            "Strengths, Weaknesses, Novelty, Limitations, and Suggestions for future work.\n"
            "Ground every point in the paper text and do not invent claims.\n\n"
            "Paper Excerpts:\n{context}"
        ),
        input_variables=["context"],
    )

    if len(batches) == 1:
        context = format_chunks_with_citations(batches[0])
        return _invoke_structured(single_prompt, {"context": context}, PaperAnalysis, llm_client)

    partial_analyses = []
    total = len(batches)
    map_prompt = PromptTemplate(
        template=(
            "You are critically analyzing section batch {batch_num} of {total_batches} of a single research paper.\n"
            "Identify Strengths, Weaknesses, Novelty, Limitations, and Suggestions supported by this batch.\n\n"
            "Excerpts:\n{context}"
        ),
        input_variables=["batch_num", "total_batches", "context"],
    )
    for idx, batch in enumerate(batches, start=1):
        context = format_chunks_with_citations(batch)
        partial = _invoke_structured(
            map_prompt,
            {"batch_num": idx, "total_batches": total, "context": context},
            PaperAnalysis,
            llm_client,
        )
        partial_analyses.append({"batch": idx, "analysis": partial})

    reduce_prompt = PromptTemplate(
        template=(
            "You are synthesizing section-by-section critical analyses of a single research paper "
            "into one unified, deduplicated analysis.\n\n"
            "Section Analyses:\n{partials}"
        ),
        input_variables=["partials"],
    )
    return _invoke_structured(
        reduce_prompt,
        {"partials": json.dumps(partial_analyses, indent=2)},
        PaperAnalysis,
        llm_client,
    )


def run_summarizer_agent(
    doc_id: str,
    max_context_chars: int = MAX_CONTEXT_CHARS,
    pipeline: RAGPipeline | None = None,
    llm_client: Any | None = None,
) -> dict[str, Any]:
    """Summarize the complete selected paper in document order."""
    active_pipeline = pipeline or rag_pipeline
    docs = active_pipeline.get_document_chunks(doc_id)
    if not docs:
        raise ValueError(f"No chunks found for document '{doc_id}'.")

    batches = batch_documents_by_chars(docs, max_chars=max_context_chars)
    result = _summarize_batches(batches, llm_client=llm_client)
    result["doc_id"] = doc_id
    result["chunks_processed"] = len(docs)
    return result


def run_analyzer_agent(
    doc_id: str,
    max_context_chars: int = MAX_CONTEXT_CHARS,
    pipeline: RAGPipeline | None = None,
    llm_client: Any | None = None,
) -> dict[str, Any]:
    """Critically analyze the complete selected paper in document order."""
    active_pipeline = pipeline or rag_pipeline
    docs = active_pipeline.get_document_chunks(doc_id)
    if not docs:
        raise ValueError(f"No chunks found for document '{doc_id}'.")

    batches = batch_documents_by_chars(docs, max_chars=max_context_chars)
    result = _analyze_batches(batches, llm_client=llm_client)
    result["doc_id"] = doc_id
    result["chunks_processed"] = len(docs)
    return result


def run_chat_agent(
    query: str,
    doc_id: str,
    k: int = 5,
    min_score: float = MIN_RELEVANCE_SCORE,
    pipeline: RAGPipeline | None = None,
    llm_client: Any | None = None,
) -> dict[str, Any]:
    """Answer user questions grounded strictly in the selected document with page citations."""
    if not query or not query.strip():
        raise ValueError("Query must not be empty.")

    active_pipeline = pipeline or rag_pipeline
    results = active_pipeline.retrieve(query=query, doc_id=doc_id, k=k)
    relevant_results = [
        (doc, float(score) if score is not None else 1.0)
        for doc, score in results
        if score is None or float(score) >= min_score
    ]

    if not relevant_results:
        return {
            "response": INSUFFICIENT_EVIDENCE_MESSAGE,
            "doc_id": doc_id,
            "sources": [],
            "context_used": "",
        }

    relevant_docs = [doc for doc, _ in relevant_results]
    context = format_chunks_with_citations(relevant_docs)

    prompt = PromptTemplate(
        template=(
            "You are a research assistant answering questions about a single research paper.\n"
            "Rules:\n"
            "1. Use ONLY the provided context excerpts to answer the question.\n"
            "2. Cite supporting page numbers inline for factual claims (e.g., [p. 3]).\n"
            "3. If the context does not contain sufficient evidence to answer the question, "
            "respond exactly with: \"" + INSUFFICIENT_EVIDENCE_MESSAGE + "\"\n\n"
            "Context:\n{context}\n\n"
            "Question:\n{query}\n\n"
            "Answer:"
        ),
        input_variables=["context", "query"],
    )

    active_llm = llm_client or get_llm()
    chain = prompt | active_llm
    raw_response = chain.invoke({"context": context, "query": query})
    response_text = _extract_text(raw_response).strip() or INSUFFICIENT_EVIDENCE_MESSAGE

    sources = [
        {
            "doc_id": doc.metadata.get("doc_id", doc_id),
            "filename": doc.metadata.get("filename", "Unknown"),
            "page_number": int(doc.metadata.get("page_number", 1)),
            "chunk_index": int(doc.metadata.get("chunk_index", 0)),
            "score": round(score, 4),
            "excerpt": doc.page_content[:300],
        }
        for doc, score in relevant_results
    ]

    return {
        "response": response_text,
        "doc_id": doc_id,
        "sources": sources,
        "context_used": context,
    }
