import os

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Research Paper Analyzer", layout="wide")

st.title("📚 Research Paper Summarizer & Analyzer")
st.markdown(
    "Upload your research papers (PDF, TXT, DOCX) and use AI to summarize, analyze, and chat with a selected paper."
)


def fetch_documents():
    try:
        res = requests.get(f"{BACKEND_URL}/documents", timeout=15)
        if res.status_code == 200:
            return res.json().get("documents", []), None
        return [], f"Backend error ({res.status_code}): {res.text}"
    except (requests.RequestException, ValueError) as exc:
        return [], f"Connection error: {exc}"


def render_list_or_text(value):
    if isinstance(value, list):
        if not value:
            st.write("N/A")
        else:
            for item in value:
                st.markdown(f"- {item}")
    else:
        st.write(value or "N/A")


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for src in sources:
            filename = src.get("filename", "Unknown")
            page = src.get("page_number", 1)
            chunk = src.get("chunk_index", 0)
            score = src.get("score")
            score_label = f" | Relevance: {score:.2f}" if isinstance(score, (int, float)) else ""
            st.markdown(f"**{filename}** — Page {page}, Chunk {chunk}{score_label}")
            if src.get("excerpt"):
                st.caption(src["excerpt"])


if "selected_doc_id" not in st.session_state:
    st.session_state.selected_doc_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("1. Document Ingestion")
    uploaded_files = st.file_uploader(
        "Upload Papers",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
    )

    if st.button("Process Documents"):
        if uploaded_files:
            with st.spinner("Processing & embedding documents..."):
                files_payload = [
                    ("files", (file.name, file.getvalue(), file.type or "application/octet-stream"))
                    for file in uploaded_files
                ]
                try:
                    res = requests.post(f"{BACKEND_URL}/upload", files=files_payload, timeout=120)
                    if res.status_code == 200:
                        payload = res.json()
                        added = payload.get("added_chunks", 0)
                        skipped = payload.get("skipped_duplicates", 0)
                        docs_info = payload.get("documents", [])
                        if docs_info:
                            st.session_state.selected_doc_id = docs_info[0]["doc_id"]
                        st.success(
                            f"Processed! Added {added} chunk(s), skipped {skipped} duplicate chunk(s)."
                        )
                    else:
                        st.error(f"Error: {res.text}")
                except (requests.RequestException, ValueError) as exc:
                    st.error(f"Connection error: {exc}")
        else:
            st.warning("Please upload at least one file first.")

    st.divider()
    st.header("2. Select Document")
    if st.button("Refresh Documents"):
        st.rerun()

    indexed_docs, doc_err = fetch_documents()
    if doc_err:
        st.warning(doc_err)
    elif indexed_docs:
        doc_ids = [d["doc_id"] for d in indexed_docs]
        labels = {
            d["doc_id"]: f"{d['filename']} ({d['doc_id'][:8]}) · {d['chunks_count']} chunks"
            for d in indexed_docs
        }
        default_index = (
            doc_ids.index(st.session_state.selected_doc_id)
            if st.session_state.selected_doc_id in doc_ids
            else 0
        )
        selected_doc_id = st.selectbox(
            "Active Paper",
            options=doc_ids,
            index=default_index,
            format_func=lambda did: labels.get(did, did),
        )
        if selected_doc_id != st.session_state.selected_doc_id:
            st.session_state.selected_doc_id = selected_doc_id
            st.session_state.messages = []
    else:
        st.session_state.selected_doc_id = None
        st.info("No indexed papers yet. Upload a paper above.")

selected_doc_id = st.session_state.selected_doc_id

st.divider()

tab1, tab2, tab3 = st.tabs(["📝 Summarize", "🔍 Analyze", "💬 Chat"])

with tab1:
    st.header("Document Summary")
    if not selected_doc_id:
        st.info("Upload and select a paper in the sidebar to generate a summary.")
    elif st.button("Generate Summary"):
        with st.spinner("Summarizing selected paper..."):
            try:
                res = requests.get(
                    f"{BACKEND_URL}/summarize",
                    params={"doc_id": selected_doc_id},
                    timeout=120,
                )
                if res.status_code == 200:
                    data = res.json()
                    st.subheader("Title")
                    st.write(data.get("Title", "N/A"))
                    st.subheader("Abstract")
                    st.write(data.get("Abstract", "N/A"))
                    st.subheader("Methodology")
                    st.write(data.get("Methodology", "N/A"))
                    st.subheader("Key Findings")
                    st.write(data.get("Key Findings", "N/A"))
                    st.subheader("Conclusion")
                    st.write(data.get("Conclusion", "N/A"))
                else:
                    st.error(f"Error: {res.text}")
            except (requests.RequestException, ValueError) as exc:
                st.error(f"Connection error: {exc}")

with tab2:
    st.header("Critical Analysis")
    if not selected_doc_id:
        st.info("Upload and select a paper in the sidebar to run critical analysis.")
    elif st.button("Generate Analysis"):
        with st.spinner("Analyzing selected paper..."):
            try:
                res = requests.get(
                    f"{BACKEND_URL}/analyze",
                    params={"doc_id": selected_doc_id},
                    timeout=120,
                )
                if res.status_code == 200:
                    data = res.json()
                    st.subheader("Strengths")
                    render_list_or_text(data.get("Strengths"))
                    st.subheader("Weaknesses")
                    render_list_or_text(data.get("Weaknesses"))
                    st.subheader("Novelty")
                    render_list_or_text(data.get("Novelty"))
                    st.subheader("Limitations")
                    render_list_or_text(data.get("Limitations"))
                    st.subheader("Suggestions")
                    render_list_or_text(data.get("Suggestions"))
                else:
                    st.error(f"Error: {res.text}")
            except (requests.RequestException, ValueError) as exc:
                st.error(f"Connection error: {exc}")

with tab3:
    st.header("Chat with Selected Document")
    if not selected_doc_id:
        st.info("Upload and select a paper in the sidebar to ask questions.")
    else:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant":
                    render_sources(message.get("sources", []))

        if prompt := st.chat_input("Ask a question about the selected paper..."):
            st.chat_message("user").markdown(prompt)
            st.session_state.messages.append({"role": "user", "content": prompt})

            with st.spinner("Searching paper & generating cited answer..."):
                try:
                    res = requests.post(
                        f"{BACKEND_URL}/chat",
                        json={"query": prompt, "doc_id": selected_doc_id},
                        timeout=120,
                    )
                    if res.status_code == 200:
                        payload = res.json()
                        response_text = payload.get("response", "No response.")
                        sources = payload.get("sources", [])
                        with st.chat_message("assistant"):
                            st.markdown(response_text)
                            render_sources(sources)
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": response_text,
                                "sources": sources,
                            }
                        )
                    else:
                        st.error(f"Error: {res.text}")
                except (requests.RequestException, ValueError) as exc:
                    st.error(f"Connection error: {exc}")
