
import io
import streamlit as st

from ingestion import extract_pdf
from chunking import create_recursive_character_chunks
from embedding import create_embeddings
from chromadb_vector_store import collection, store_embeddings
from retrieval_query_embedding import retrieve_chunks
from generation import generate_answer
from image_processing import extract_images, create_image_chunks


# ---------- PAGE CONFIG ----------
st.set_page_config(
    page_title="PDF Question Answering",
    page_icon="📄",
    layout="centered"
)


# ---------- SESSION STATE ----------
defaults = {
    "indexed_pdf": None,
    "pdf_bytes": None,
    "pdf_name": None,
    "pdf_size": None,
    "chat_history": [],
    "status": "",
    "status_type": "info",
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------- CSS ----------
st.markdown("""
<style>
.block-container {
    padding-bottom: 230px;
}

/* Fixed bottom composer */
.st-key-bottom_composer {
    position: fixed;
    bottom: 18px;
    left: 50%;
    transform: translateX(-50%);
    width: min(760px, 94vw);
    box-sizing: border-box;
    z-index: 999;
    background: #212121;
    border: 1px solid #414141;
    border-radius: 20px;
    padding: 12px 14px;
}

/* Align composer rows */
.st-key-bottom_composer [data-testid="stHorizontalBlock"] {
    align-items: center;
    gap: 8px;
}

/* Compact upload area */
.st-key-bottom_composer [data-testid="stFileUploader"] {
    padding: 0;
}

.st-key-bottom_composer [data-testid="stFileUploaderDropzone"] {
    min-height: 38px;
    padding: 0;
    border: none;
    background: transparent;
}

.st-key-bottom_composer [data-testid="stFileUploaderDropzoneInstructions"] {
    display: none;
}

/* Hide Streamlit's duplicate file card */
.st-key-bottom_composer [data-testid="stFileUploaderFile"] {
    display: none;
}

/* File information */
.file-name {
    color: #f3f4f6;
    font-size: 13px;
    overflow-wrap: anywhere;
}

.file-size {
    color: #9ca3af;
    font-size: 11px;
}

.file-processing {
    color: #d1d5db;
    font-size: 12px;
}

.file-success {
    color: #4ade80;
    font-size: 12px;
}

.file-error {
    color: #f87171;
    font-size: 12px;
}

/* Process button: prevent label wrapping */
.st-key-bottom_composer button {
    white-space: nowrap;
}

.st-key-bottom_composer button[kind="primary"] {
    min-height: 40px;
    border-radius: 12px;
}

/* Question input */
.st-key-bottom_composer [data-testid="stTextInputRootElement"] {
    background: #27272f;
    border: 1px solid #383840;
    border-radius: 12px 0 0 12px;
    min-height: 48px;
}

.st-key-bottom_composer [data-testid="stTextInputRootElement"] input {
    background: transparent;
    color: #ffffff;
    border: none;
    box-shadow: none;
    min-height: 46px;
    padding-left: 14px;
}

/* Arrow button beside the input */
.st-key-bottom_composer button[kind="primaryFormSubmit"] {
    min-height: 48px;
    min-width: 48px;
    padding: 0;
    border-radius: 0 12px 12px 0;
    font-size: 22px;
}

/* Fallback selector for Streamlit versions using primary button kind */
.st-key-bottom_composer [data-testid="stFormSubmitButton"] button {
    min-height: 48px;
    min-width: 48px;
    padding: 0;
    border-radius: 12px;
    font-size: 22px;
}

/* Green arrow when enabled */
.st-key-bottom_composer [data-testid="stFormSubmitButton"] button:not(:disabled) {
    background: #16a34a;
    color: white;
    border-color: #16a34a;
}

.st-key-bottom_composer [data-testid="stFormSubmitButton"] button:disabled {
    background: #414141;
    color: #999999;
    border-color: #414141;
}

/* Remove unnecessary form border and padding */
.st-key-bottom_composer [data-testid="stForm"] {
    border: none;
    padding: 0;
}


/* Reduce the space above and below the page content */


/* Compact application title */
.app-title {
    font-size: 2.5rem;
    font-weight: 650;
    line-height: 1.3;
    margin: 0 0 0.25rem 0;
    color: var(--text-color);
}

/* Subtitle */
.app-subtitle {
    font-size: 1rem;
    color: #9298a3;
    margin: 0 0 1rem 0;
}

/* Less space before the conversation */
[data-testid="stChatMessage"] {
    margin-top: 0.5rem;
}
</style>
""", unsafe_allow_html=True)


# ---------- HEADER ----------
# st.title("File Question Answering")
# st.caption("Upload a PDF and ask questions about its content.")
st.markdown(
    '<div class="app-title">PDF Question Answering</div>',
    unsafe_allow_html=True
)

if not st.session_state.chat_history:
    st.markdown(
        '<div class="app-subtitle">'
        'Upload a PDF and ask questions about its content.'
        '</div>',
        unsafe_allow_html=True
    )



# ---------- CHAT HISTORY ----------
for message in st.session_state.chat_history:

    if message["role"] == "user":
        left_space, right_side = st.columns([1, 3])

        with right_side:
            st.markdown(
                f"<div style='text-align:right; "
                f"margin-bottom:12px;'>"
                f"<span style='display:inline-block; "
                f"background:#2f65a7; color:white; "
                f"padding:10px 16px; border-radius:18px; "
                f"max-width:100%; overflow-wrap:anywhere;'>"
                f"{message['content']}</span></div>",
                unsafe_allow_html=True
            )

    else:
        left_side, right_space = st.columns([3, 1])

        with left_side:
            st.markdown(message["content"])

    st.write("")




# ---------- PDF PROCESSING FUNCTION ----------
def process_pdf():
    pdf_file = io.BytesIO(st.session_state.pdf_bytes)
    pdf_file.name = st.session_state.pdf_name

    # Extract text and tables
    text = extract_pdf(pdf_file)

    if not text:
        raise ValueError("No content could be extracted from the PDF.")

    # Create text and table chunks
    text_chunks = create_recursive_character_chunks(text)

    if not text_chunks:
        raise ValueError("No chunks could be created from the PDF.")

    # Extract images
    pdf_file.seek(0)
    images = extract_images(pdf_file)
    image_chunks = create_image_chunks(images)

    chunks = text_chunks + image_chunks

    # Generate embeddings
    embeddings = create_embeddings(chunks)

    # Replace old indexed content
    old_ids = collection.get()["ids"]

    if old_ids:
        collection.delete(ids=old_ids)

    store_embeddings(chunks, embeddings)

    # Mark the PDF as processed
    st.session_state.indexed_pdf = (
        st.session_state.pdf_name,
        st.session_state.pdf_size
    )


# ---------- CURRENT PDF STATE ----------
ready = (
    st.session_state.indexed_pdf is not None
    and st.session_state.indexed_pdf == (
        st.session_state.pdf_name,
        st.session_state.pdf_size
    )
)

has_file = st.session_state.pdf_bytes is not None


# ---------- BOTTOM COMPOSER ----------
with st.container(key="bottom_composer"):

    # TOP ROW: upload, file details, process button
    upload_col, details_col, process_col = st.columns(
        [1.2, 4.0, 1.7],
        vertical_alignment="center",
        gap="small"
    )

    with upload_col:
        new_file = st.file_uploader(
            "Upload PDF",
            type=["pdf"],
            key="pdf_uploader",
            label_visibility="collapsed",
            disabled=ready
        )

    # Save newly selected PDF
    if new_file is not None:
        identity = (new_file.name, new_file.size)
        previous_identity = (
            st.session_state.pdf_name,
            st.session_state.pdf_size
        )

        if identity != previous_identity:
            st.session_state.pdf_bytes = new_file.getvalue()
            st.session_state.pdf_name = new_file.name
            st.session_state.pdf_size = new_file.size
            st.session_state.indexed_pdf = None
            st.session_state.chat_history = []
            st.session_state.status = ""
            st.session_state.status_type = "info"
            st.rerun()

    ready = (
        st.session_state.indexed_pdf is not None
        and st.session_state.indexed_pdf == (
            st.session_state.pdf_name,
            st.session_state.pdf_size
        )
    )

    has_file = st.session_state.pdf_bytes is not None

    # File name, size, and processing status
    with details_col:
        status_slot = st.empty()

        if has_file:
            st.markdown(
                f"<div class='file-name'>📄 "
                f"{st.session_state.pdf_name}</div>"
                f"<div class='file-size'>"
                f"{st.session_state.pdf_size / 1024:.1f} KB</div>",
                unsafe_allow_html=True
            )

            if ready:
                status_slot.markdown(
                    "<div class='file-success'>"
                    "✓ Processed successfully</div>",
                    unsafe_allow_html=True
                )

            elif st.session_state.status_type == "error":
                status_slot.markdown(
                    f"<div class='file-error'>"
                    f"{st.session_state.status}</div>",
                    unsafe_allow_html=True
                )
        else:
            st.caption("No PDF selected")

    # Show Process PDF only when required
    with process_col:
        process_clicked = False

        if has_file and not ready:
            process_clicked = st.button(
                "Process PDF",
                key="process_pdf_button",
                type="primary",
                use_container_width=True
            )

    # Process the PDF
    if process_clicked:
        status_slot.markdown(
            "<div class='file-processing'>"
            "⏳ Processing PDF...</div>",
            unsafe_allow_html=True
        )

        try:
            with st.spinner("Processing PDF..."):
                process_pdf()

            st.session_state.status = ""
            st.session_state.status_type = "success"
            st.rerun()

        except Exception as error:
            st.session_state.status = str(error)
            st.session_state.status_type = "error"
            st.rerun()

    # BOTTOM ROW: question field and arrow button
    with st.form("question_form", clear_on_submit=True, border=False):
        question_col, arrow_col = st.columns(
            [12, 0.8],
            vertical_alignment="center",
            gap="small"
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
                "↑",
                type="primary",
                disabled=not ready,
                help="Generate answer"
            )


# ---------- GENERATE ANSWER ----------
if submitted and question.strip() and ready:
    user_question = question.strip()

    st.session_state.chat_history.append({
        "role": "user",
        "content": user_question
    })

    try:
        with st.spinner("Finding information and generating answer..."):
            results = retrieve_chunks(user_question, n_results=50)
            answer = generate_answer(user_question, results)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer
        })

        st.session_state.status = ""
        st.session_state.status_type = "info"
        st.rerun()

    except Exception as error:
        st.session_state.status = (
            f"Could not generate answer: {error}"
        )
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

