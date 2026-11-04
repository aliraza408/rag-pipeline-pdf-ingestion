import html
import os
import requests
import streamlit as st
from chromadb_vector_store import (
    collection,
    clear_collection,
    store_embeddings,
)

# ---------- CONFIG ----------
st.set_page_config(
    page_title="PDF Question Answering",
    page_icon="📄",
    layout="wide"
)

API_BASE_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT = (10, 600)


# ---------- SESSION STATE ----------
defaults = {
    "indexed_pdf": None,
    "pdf_bytes": None,
    "pdf_name": None,
    "pdf_size": None,
    "document_id": None,
    "chunks": [],
    "chat_history": [],
    "status": "",
    "status_type": "info",
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def is_current_pdf_processed():
    return (
        st.session_state.document_id is not None
        and st.session_state.indexed_pdf == (
            st.session_state.pdf_name,
            st.session_state.pdf_size
        )
    )


ready = is_current_pdf_processed()


# ---------- STYLING ----------
st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 175px;
}
.app-title {
    font-size: 2.25rem;
    font-weight: 650;
    line-height: 1.25;
    margin: 0 0 .35rem 0;
}
.app-subtitle {
    color: #9298a3;
    margin-bottom: 1rem;
}
.st-key-bottom_composer {
    position: fixed;
    bottom: 16px;
    left: 50%;
    transform: translateX(-50%);
    box-sizing: border-box;
    z-index: 999;
    background: #212121;
    border: 1px solid #414141;
    border-radius: 20px;
    padding: 12px 14px;
}
.st-key-bottom_composer [data-testid="stHorizontalBlock"] {
    align-items: center;
    gap: 8px;
}
.st-key-bottom_composer [data-testid="stFileUploader"] { padding: 0; }
.st-key-bottom_composer [data-testid="stFileUploaderDropzone"] {
    min-height: 38px; padding: 0; border: none; background: transparent;
}
.st-key-bottom_composer [data-testid="stFileUploaderDropzoneInstructions"] {
    display: none;
}
.st-key-bottom_composer [data-testid="stFileUploaderFile"] { display: none; }
.st-key-bottom_composer button { white-space: nowrap; }
.st-key-bottom_composer button[kind="primary"] {
    min-height: 40px; border-radius: 12px;
}
.st-key-bottom_composer [data-testid="stTextInputRootElement"] {
    background: #27272f; border: 1px solid #383840;
    border-radius: 12px 0 0 12px; min-height: 48px;
}
.st-key-bottom_composer [data-testid="stTextInputRootElement"] input {
    background: transparent; color: #fff; border: none;
    box-shadow: none; min-height: 46px; padding-left: 14px;
}
.st-key-bottom_composer [data-testid="stFormSubmitButton"] button {
    min-height: 48px; min-width: 48px; padding: 0;
    border-radius: 0 12px 12px 0; font-size: 22px;
}
.st-key-bottom_composer [data-testid="stFormSubmitButton"] button:not(:disabled) {
    background: #16a34a; color: white; border-color: #16a34a;
}
.st-key-bottom_composer [data-testid="stFormSubmitButton"] button:disabled {
    background: #414141; color: #999; border-color: #414141;
}
.st-key-bottom_composer [data-testid="stForm"] {
    border: none; padding: 0;
}
.panel {
    border: 1px solid rgba(128,128,128,.28);
    border-radius: 14px;
    padding: 16px;
}
.panel-subtitle { color: #9ca3af; font-size: .85rem; }
.chunk-content {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    font-size: .88rem;
}
@media (max-width: 900px) {
    .app-title { font-size: 1.8rem; }
}
</style>
""", unsafe_allow_html=True)

# State-dependent width: centered/narrow at first; wider only after processing.
if ready:
    st.markdown("""
    <style>
    .block-container { max-width: 1600px; margin: 0 auto; }
    .st-key-bottom_composer { width: min(1450px, 96vw); }
    </style>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <style>
    .block-container { max-width: 760px; margin: 0 auto; }
    .st-key-bottom_composer { width: min(760px, 94vw); }
    </style>
    """, unsafe_allow_html=True)


# ---------- HEADER ----------
st.markdown('<div class="app-title">PDF Question Answering</div>', unsafe_allow_html=True)
if not ready and not st.session_state.chat_history:
    st.markdown(
        '<div class="app-subtitle">Upload a PDF and ask questions about its content.</div>',
        unsafe_allow_html=True
    )


# ---------- CHAT RENDERING ----------
def render_chat_history():
    if not st.session_state.chat_history:
        st.markdown(
            '<div class="panel-subtitle">Your conversation will appear here after you ask a question.</div>',
            unsafe_allow_html=True
        )
        return

    for message in st.session_state.chat_history:
        if message["role"] == "user":
            _, user_col = st.columns([1, 3])
            with user_col:
                safe = html.escape(message["content"])
                st.markdown(
                    f"<div style='text-align:right;margin:8px 0 14px;'>"
                    f"<span style='display:inline-block;background:#2f65a7;color:white;"
                    f"padding:10px 16px;border-radius:18px;max-width:100%;"
                    f"overflow-wrap:anywhere;'>{safe}</span></div>",
                    unsafe_allow_html=True
                )
        else:
            answer_col, _ = st.columns([3, 1])
            with answer_col:
                st.markdown(message["content"])


def render_chunk_inspector():
    chunks = st.session_state.chunks
    st.subheader("Chunk Inspector")
    st.markdown(
        '<div class="panel-subtitle">Inspect the extracted content and metadata stored for each chunk.</div>',
        unsafe_allow_html=True
    )

    if not chunks:
        st.info("No chunks are available. Process a PDF first.")
        return

    text_count = sum(c.get("metadata", {}).get("content_type") == "text" for c in chunks)
    table_count = sum(c.get("metadata", {}).get("content_type") == "table" for c in chunks)
    image_count = sum(c.get("metadata", {}).get("content_type") == "image" for c in chunks)

    metrics = st.columns(3)
    metrics[0].metric("Total chunks", len(chunks))
    metrics[1].metric("Text / tables", f"{text_count} / {table_count}")
    metrics[2].metric("Images", image_count)

    filter_col, type_col = st.columns([1.6, 1])
    with filter_col:
        query = st.text_input(
            "Search chunks",
            placeholder="Search chunk content or metadata",
            key="chunk_search"
        ).strip().lower()
    with type_col:
        selected_type = st.selectbox(
            "Content type", ["All", "text", "table", "image"], key="chunk_type"
        )

    filtered = []
    for chunk in chunks:
        metadata = chunk.get("metadata", {})
        content = str(chunk.get("content", ""))
        searchable = (
            str(chunk.get("chunk_id", "")) + " " + content + " " + str(metadata)
        ).lower()
        if query and query not in searchable:
            continue
        if selected_type != "All" and metadata.get("content_type") != selected_type:
            continue
        filtered.append(chunk)

    st.caption(f"Showing {len(filtered)} of {len(chunks)} chunks")

    # Limit visual clutter: individual chunk cards expand on demand.
    for chunk in filtered:
        metadata = chunk.get("metadata", {})
        chunk_id = chunk.get("chunk_id", "unknown")
        kind = metadata.get("content_type", "unknown")
        page = metadata.get("page_number", "N/A")
        with st.expander(f"{chunk_id}  ·  {kind.title()}  ·  Page {page}"):
            st.markdown("**Chunk content**")
            st.text(chunk.get("content", ""))
            st.markdown("**Metadata**")
            st.json(metadata)


# ---------- MAIN CONTENT ----------
if ready:
    chat_col, chunks_col = st.columns([0.95, 1.25], gap="large")

    with chat_col:
        with st.container(border=True):
            st.subheader("Chatbot")
            st.markdown(
                f'<div class="panel-subtitle">Document: {html.escape(st.session_state.pdf_name or "")}</div>',
                unsafe_allow_html=True
            )
            # Scrollable history keeps the two-column layout compact and usable.
            with st.container(height=510, border=False):
                render_chat_history()

    with chunks_col:
        with st.container(border=True):
            render_chunk_inspector()
else:
    # Initial view intentionally stays narrow and close to the original UI.
    render_chat_history()


# ---------- BOTTOM COMPOSER ----------
with st.container(key="bottom_composer"):
    upload_col, details_col, process_col = st.columns(
        [1.2, 4.0, 1.7], vertical_alignment="center", gap="small"
    )

    with upload_col:
        new_file = st.file_uploader(
            "Upload PDF", type=["pdf"], key="pdf_uploader",
            label_visibility="collapsed", disabled=ready
        )

    if new_file is not None:
        identity = (new_file.name, new_file.size)
        old_identity = (st.session_state.pdf_name, st.session_state.pdf_size)
        if identity != old_identity:
            st.session_state.pdf_bytes = new_file.getvalue()
            st.session_state.pdf_name = new_file.name
            st.session_state.pdf_size = new_file.size
            st.session_state.indexed_pdf = None
            st.session_state.document_id = None
            st.session_state.chunks = []
            st.session_state.chat_history = []
            st.session_state.status = ""
            st.session_state.status_type = "info"
            st.rerun()

    ready = is_current_pdf_processed()
    has_file = st.session_state.pdf_bytes is not None

    with details_col:
        status_slot = st.empty()
        if has_file:
            st.markdown(
                f"<div style='color:#f3f4f6;font-size:13px;overflow-wrap:anywhere;'>"
                f"📄 {html.escape(st.session_state.pdf_name or '')}</div>"
                f"<div style='color:#9ca3af;font-size:11px;'>"
                f"{st.session_state.pdf_size / 1024:.1f} KB</div>",
                unsafe_allow_html=True
            )
            if ready:
                status_slot.success("Processed successfully")
            elif st.session_state.status_type == "error":
                status_slot.error(st.session_state.status)
        else:
            st.caption("No PDF selected")

    with process_col:
        process_clicked = False
        if has_file and not ready:
            process_clicked = st.button(
                "Process PDF", key="process_pdf_button",
                type="primary", use_container_width=True
            )

    if process_clicked:
        try:
            with st.spinner("Processing PDF through FastAPI..."):
                response = requests.post(
                    f"{API_BASE_URL}/process",
                    files={
                        "file": (
                            st.session_state.pdf_name,
                            st.session_state.pdf_bytes,
                            "application/pdf"
                        )
                    },
                    timeout=REQUEST_TIMEOUT
                )
                response.raise_for_status()
                payload = response.json()

            st.session_state.document_id = payload["document_id"]
            st.session_state.chunks = payload["chunks"]
            st.session_state.indexed_pdf = (
                st.session_state.pdf_name,
                st.session_state.pdf_size
            )
            st.session_state.status = ""
            st.session_state.status_type = "success"
            st.rerun()
        except requests.RequestException as exc:
            detail = "Could not connect to FastAPI. Start the API with: uvicorn api:app --reload"
            if getattr(exc, "response", None) is not None:
                try:
                    detail = exc.response.json().get("detail", detail)
                except ValueError:
                    detail = exc.response.text or detail
            st.session_state.status = detail
            st.session_state.status_type = "error"
            st.rerun()
        except Exception as exc:
            st.session_state.status = str(exc)
            st.session_state.status_type = "error"
            st.rerun()

    with st.form("question_form", clear_on_submit=True, border=False):
        question_col, arrow_col = st.columns(
            [12, 0.8], vertical_alignment="center", gap="small"
        )
        with question_col:
            question = st.text_input(
                "Question",
                placeholder=(
                    "Ask a question about your PDF..."
                    if ready else "Upload and process a PDF first..."
                ),
                label_visibility="collapsed",
                disabled=not ready
            )
        with arrow_col:
            submitted = st.form_submit_button(
                "↑", type="primary", disabled=not ready, help="Generate answer"
            )


# ---------- QUESTION ANSWERING THROUGH FASTAPI ----------
if submitted and question.strip() and ready:
    user_question = question.strip()
    st.session_state.chat_history.append(
        {
            "role": "user",
            "content": user_question
        }
    )

    try:
        with st.spinner("Finding information and generating answer..."):
            response = requests.post(
                f"{API_BASE_URL}/ask",
                json={
                    "document_id": st.session_state.document_id,
                    "question": user_question,
                    "history": st.session_state.chat_history[:-1],
                    "n_results": 50,
                },
                timeout=300,
            )
            response.raise_for_status()
            answer = response.json()["answer"]

        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": answer
            }
        )
        st.session_state.status = ""
        st.session_state.status_type = "info"
        st.rerun()

    except requests.RequestException as exc:
        detail = "Could not connect to FastAPI. Check that the API server is running."
        if getattr(exc, "response", None) is not None:
            try:
                detail = exc.response.json().get("detail", detail)
            except ValueError:
                detail = exc.response.text or detail
        st.session_state.status = detail
        st.session_state.status_type = "error"
        st.rerun()




























#Basic stream ui
# import streamlit as st
# from ingestion import extract_pdf
# from chunking import create_recursive_character_chunks
# from embedding import create_embeddings
# from chromadb_vector_store import collection, store_embeddings
# from retrieval_query_embedding import retrieve_chunks
# from generation import generate_answer
# from image_processing import extract_images, create_image_chunks
#
# st.title("PDF Question Answering")
# st.write("Upload a PDF and ask questions about its content.")
#
# # Upload PDF
# uploaded_file = st.file_uploader("Upload a PDF", type="pdf")
#
#
# # Process the PDF
# if uploaded_file is not None:
#     if st.button("Process the PDF file"):
#         with st.spinner("Extracting and indexing your PDF..."):
#
#             # Extract text and tables
#             final_text = extract_pdf(uploaded_file)
#
#             # Check whether any content was extracted
#             if not final_text:
#                 st.error("No content could be extracted from this PDF.")
#                 st.stop()
#
#
#             # Create text and table chunks
#             text_table_chunks = create_recursive_character_chunks(final_text)
#
#             if not text_table_chunks:
#                 st.error("No chunks could be created from this PDF.")
#                 st.stop()
#
#
#             # Extract images and create image chunks
#             images = extract_images(uploaded_file)
#             image_chunks = create_image_chunks(images)
#
#
#             # Combine all chunks
#             all_chunks = text_table_chunks + image_chunks
#
#
#             # Generate embeddings
#             embeddings = create_embeddings(all_chunks)
#
#
#             # Remove old PDF chunks
#             old_ids = collection.get()["ids"]
#             if old_ids:
#                 collection.delete(ids=old_ids)
#
#
#             # Store chunks and embeddings
#             store_embeddings(all_chunks, embeddings)
#
#
#             # Save the processed PDF information
#             st.session_state["indexed_pdf"] = (
#                 uploaded_file.name,
#                 uploaded_file.size
#             )
#
#         st.success("PDF processed successfully!")
#
#
# # Enter a question
# question = st.text_input("Enter your question:")
#
#
# # Style the buttons
# st.markdown(
#     """
#     <style>
#     .stButton button {
#         background-color: #008000;
#         color: white;
#         border-radius: 5px;
#     }
#     .stButton button:hover {
#         background-color: #009900;
#         color: white;
#     }
#     </style>
#     """,
#     unsafe_allow_html=True,
# )
#
#
# # Generate an answer
# if st.button("Generate Answer"):
#
#     current_pdf = (
#         (uploaded_file.name, uploaded_file.size)
#         if uploaded_file is not None else None
#     )
#
#     if not uploaded_file:
#         st.warning("Please upload a PDF first.")
#
#     elif st.session_state.get("indexed_pdf") != current_pdf:
#         st.warning("Please process the PDF before asking questions.")
#
#     elif not question.strip():
#         st.warning("Please enter a question.")
#
#     else:
#         with st.spinner("Finding information and generating answer..."):
#
#             # # Retrieve relevant chunks
#             # results = retrieve_chunks(question, n_results=20)
#             #
#             # # Generate the answer
#             # answer = generate_answer(question, results)
#
#             results = retrieve_chunks(question, n_results=50)
#
#             # print("\n--- RETRIEVED CHUNKS ---")
#             #
#             # if results and results.get("documents"):
#             #     for i, document in enumerate(results["documents"][0], start=1):
#             #         print(f"\nChunk {i}:")
#             #         print(document)
#             #         print("-" * 50)
#
#             answer = generate_answer(question, results)
#
#         st.subheader("Answer")
#         st.markdown(answer)




















# import streamlit as st
# from ingestion import extract_pdf
# from chunking import create_recursive_character_chunks
# from embedding import create_embeddings
# from chromadb_vector_store import collection, store_embeddings
# from retrieval_query_embedding import retrieve_chunks
# from generation import generate_answer
#
#
# st.title("PDF Question Answering")
# st.write("Upload a PDF and ask questions about its content.")
#
# #upload pdf
# uploaded_file = st.file_uploader("Upload a PDF", type="pdf")
#
# #process the pdf
# if uploaded_file is not None:
#     if st.button("Process the 'PDF' file"):
#         with st.spinner("Extracting and indexing your PDF..."):
#
#             # extract text and table
#             final_text = extract_pdf(uploaded_file)
#
#
#             #Incase no extracted text found then is logic stop the chunking
#             if not final_text or not final_text.strip():
#                 st.error("No text could be extracted from this PDF.")
#                 st.stop()
#
#             # create chunks
#             chunks = create_recursive_character_chunks(final_text)
#             for i, chunk in enumerate(chunks):
#                 if "Routine vaccination" in chunk:
#                     print(f"\nChunk No: {i + 1}")
#                     print(chunk)
#
#             # generate embeddings
#             embeddings = create_embeddings(chunks)
#
#             # Remove old PDF chunks
#             old_ids = collection.get()["ids"]
#             if old_ids:
#                 collection.delete(ids=old_ids)
#
#             #store chunks and embeddings in chromadb
#             store_embeddings(chunks, embeddings)
#
#             st.session_state["indexed_pdf"] = (
#                 uploaded_file.name,
#                 uploaded_file.size
#             )
#
#         st.success("PDF processed successfully!")
#
# #Ask a question
# # question = input("\n\nAsk a question related to your pdf: ")
# question = st.text_input("Enter your question:")
#
#
# #Retrieve relevant chunks
# # result = retrieve_chunks(question, n_results=1)
#
# st.markdown(
#     """
#     <style>
#     .stButton button {
#         background-color: #008000;
#         color: white;
#         border-radius: 5px;
#     }
#     .stButton button:hover {
#         background-color: #009900;
#         color: white;
#     }
#     </style>
#     """,
#     unsafe_allow_html=True,
# )
#
#
# if st.button("Generate Answer"):
#
#     current_pdf =(
#     (uploaded_file.name, uploaded_file.size)
#         if uploaded_file is not None else None
#     )
#
#     if not uploaded_file:
#         st.warning("Please upload a PDF first.")
#
#     elif st.session_state.get("indexed_pdf") != current_pdf:
#         st.warning("Please click 'Process PDF' before asking questions.")
#
#     elif not question.strip():
#         st.warning("Please enter a question.")
#
#     else:
#         with st.spinner("Finding information and generating answer..."):
#             # result = retrieve_chunks(question, n_results=1)
#             result = retrieve_chunks(question, n_results=20)
#
#             answer = generate_answer(question, result)
#         st.subheader("Answer")
#         st.markdown(answer)
#         # st.write(answer)







    # if question.strip():
    #     with st.spinner("Finding information and generating answer..."):
    #         result = retrieve_chunks(question, n_results=1)
    #         answer = generate_answer(question, result)
    #     st.subheader("Answer")
    #     st.write(answer)
    # else:
    #     st.warning("Please enter a question.")

#Generate answer
# answer = generate_answer(question, result)
# print("\nFinal Answer is:")
# print(answer)

