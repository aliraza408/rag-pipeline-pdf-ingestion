import html
import os

import requests
import streamlit as st


# ---------- CONFIG ----------
st.set_page_config(
    page_title="PDF Question Answering",
    page_icon="📄",
    layout="wide",
)

API_BASE_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT = (10, 600)


# ---------- SESSION STATE ----------
defaults = {
    "processed_documents": [],
    "chunks": [],
    "chat_history": [],
    "status": "",
    "status_type": "info",
    "access_token": None,
    "current_user": None,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

has_processed_documents = bool(st.session_state.processed_documents)


# ---------- STYLING ----------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.3rem;
        padding-bottom: 175px;
        
        /* Reduce left and right margins */
        max-width: 99vw;
        width: 100%;
        padding-left: 1.5rem;
        padding-right: 1.5rem;
        margin: 0 auto;
        box-sizing: border-box;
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

    .st-key-bottom_composer [data-testid="stFileUploaderFile"] {
        display: none;
    }

    .st-key-bottom_composer button {
        white-space: nowrap;
    }

    .st-key-bottom_composer button[kind="primary"] {
        min-height: 40px;
        border-radius: 12px;
    }

    .st-key-bottom_composer [data-testid="stTextInputRootElement"] {
        background: #27272f;
        border: 1px solid #383840;
        border-radius: 12px 0 0 12px;
        min-height: 48px;
    }

    .st-key-bottom_composer [data-testid="stTextInputRootElement"] input {
        background: transparent;
        color: #fff;
        border: none;
        box-shadow: none;
        min-height: 46px;
        padding-left: 14px;
    }

    .st-key-bottom_composer [data-testid="stFormSubmitButton"] button {
        min-height: 48px;
        min-width: 48px;
        padding: 0;
        border-radius: 0 12px 12px 0;
        font-size: 22px;
    }

    .st-key-bottom_composer [data-testid="stFormSubmitButton"] button:not(:disabled) {
        background: #16a34a;
        color: white;
        border-color: #16a34a;
    }

    .st-key-bottom_composer [data-testid="stFormSubmitButton"] button:disabled {
        background: #414141;
        color: #999;
        border-color: #414141;
    }

    .st-key-bottom_composer [data-testid="stForm"] {
        border: none;
        padding: 0;
    }

    .panel-subtitle {
        color: #9ca3af;
        font-size: .85rem;
    }
    .st-key-auth_screen_ui {
            width: min(460px, 94vw);
            position: fixed;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
        }
    # Login and Register buttons
    # .st-key-auth_screen_ui .stFormSubmitButton button {
    #     background-color: #2563EB !important;
    #     color: white;
    # }
    
    @media (max-width: 900px) {
        .app-title {
            font-size: 1.8rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if has_processed_documents:
    st.markdown(
    """
        <style>
        .st-key-bottom_composer {
            # width: min(1450px, 96vw);
            width: min(1024px, 96vw);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <style>
        .st-key-bottom_composer {
            width: min(760px, 94vw);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

#---------- Streamlit frontend to send JWT ----------

def get_auth_headers():
    return {
        "Authorization": (
            f"Bearer {st.session_state.access_token}"
        )
    }


# ---------- AUTHENTICATION UI ----------

def get_api_error(response, fallback):
    try:
        return response.json().get("detail", fallback)
    except (ValueError, AttributeError):
        return fallback

with st.container(key="auth_screen_ui"):
    if not st.session_state.access_token:

        st.title("Welcome to PDF Question Answering")
        st.caption("Login or create an account to continue.")

        login_tab, register_tab = st.tabs(["Login", "Register"])

        # ---------- LOGIN ----------
        with login_tab:
            with st.form("login_form"):
                st.subheader("Login to your account")

                email = st.text_input(
                    "Email",
                    placeholder="Enter your email"
                )

                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password"
                )

                login_clicked = st.form_submit_button(
                    "Login",
                    type="primary",
                    use_container_width=True
                )

            if login_clicked:
                if not email.strip() or not password:
                    st.error("Please enter your email and password.")

                else:
                    try:
                        response = requests.post(
                            f"{API_BASE_URL}/auth/login",
                            data={
                                "username": email.strip(),
                                "password": password
                            },
                            timeout=REQUEST_TIMEOUT
                        )

                        response.raise_for_status()

                        token = response.json()["access_token"]

                        user_response = requests.get(
                            f"{API_BASE_URL}/auth/me",
                            headers={
                                "Authorization": f"Bearer {token}"
                            },
                            timeout=REQUEST_TIMEOUT
                        )

                        user_response.raise_for_status()

                        st.session_state.access_token = token
                        st.session_state.current_user = user_response.json()

                        st.success("Login successful!")
                        st.rerun()

                    except requests.RequestException as exc:
                        detail = "Login failed. Please try again."

                        if exc.response is not None:
                            detail = get_api_error(exc.response, detail)

                        st.error(detail)

                    except (ValueError, KeyError):
                        st.error("Invalid response received from the API.")

        # ---------- REGISTRATION ----------
        with register_tab:
            with st.form("register_form"):
                st.subheader("Create a new account")

                username = st.text_input(
                    "Username",
                    placeholder="Enter username"
                )

                register_email = st.text_input(
                    "Email",
                    placeholder="Enter email"
                )

                register_password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Minimum 8 characters"
                )

                confirm_password = st.text_input(
                    "Confirm Password",
                    type="password",
                    placeholder="Confirm your password"
                )

                register_clicked = st.form_submit_button(
                    "Create Account",
                    type="primary",
                    use_container_width=True
                )

            if register_clicked:

                if not all([
                    username.strip(),
                    register_email.strip(),
                    register_password,
                    confirm_password
                ]):
                    st.error("Please fill in all fields.")

                elif register_password != confirm_password:
                    st.error("Passwords do not match.")

                elif len(register_password) < 8:
                    st.error("Password must contain at least 8 characters.")

                else:
                    try:
                        response = requests.post(
                            f"{API_BASE_URL}/auth/register",
                            json={
                                "username": username.strip(),
                                "email": register_email.strip(),
                                "password": register_password
                            },
                            timeout=REQUEST_TIMEOUT
                        )

                        response.raise_for_status()

                        st.success(
                            "Account created successfully! "
                            "Please log in using your credentials."
                        )

                    except requests.RequestException as exc:
                        detail = "Registration failed. Please try again."

                        if exc.response is not None:
                            detail = get_api_error(exc.response, detail)

                        st.error(detail)

        st.stop()


# ---------- AUTHENTICATED USER ----------

current_user = st.session_state.current_user

with st.sidebar:
    st.write(f"**Logged in as:** {current_user['username']}")
    st.caption(current_user["email"])
    st.caption(f"Role: {current_user['role']}")

    if st.button("Logout", use_container_width=True):
        st.session_state.access_token = None
        st.session_state.current_user = None

        st.session_state.processed_documents = []
        st.session_state.chunks = []
        st.session_state.chat_history = []

        st.rerun()




# ---------- HEADER ----------
st.markdown(
    '<div class="app-title">PDF Question Answering</div>',
    unsafe_allow_html=True,
)

if not has_processed_documents and not st.session_state.chat_history:
    st.markdown(
        '<div class="app-subtitle">Upload PDFs and ask questions about their content.</div>',
        unsafe_allow_html=True,
    )


# ---------- CHAT RENDERING ----------
def render_chat_history():
    if not st.session_state.chat_history:
        st.markdown(
            '<div class="panel-subtitle">Your conversation will appear here after you ask a question.</div>',
            unsafe_allow_html=True,
        )
        return

    for message_index, message in enumerate(st.session_state.chat_history):
        if message["role"] == "user":
            _, user_col = st.columns([1, 3])
            with user_col:
                safe_message = html.escape(message["content"])
                st.markdown(
                    f"""
                    <div style="text-align:right;margin:8px 0 14px;">
                        <span style="
                            display:inline-block;
                            background:#2f65a7;
                            color:white;
                            padding:10px 16px;
                            border-radius:18px;
                            max-width:100%;
                            overflow-wrap:anywhere;
                        ">{safe_message}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            with st.container():
                sections = message.get("sections", [])

                if sections:
                    for section_index, section in enumerate(sections):

                        # Display the individual question.
                        st.markdown(f"**{section['question']}**")

                        # Display its answer.
                        st.markdown(section["answer"])

                        # Display sources belonging to this answer only.
                        sources = section.get("sources", [])

                        if sources:
                            # answer generation source expander
                            with st.container(key=f"source_expander_{message_index}_{section_index}"):
                                with st.expander(
                                        f"Sources ({len(sources)})",
                                        expanded=False
                                ):
                                    for index, source in enumerate(sources, start=1):

                                        st.markdown(f"**Source {index}**")

                                        st.caption(
                                            f"ID: {source.get('id') or 'N/A'}"
                                        )

                                        st.caption(
                                            f"Filename: {source.get('filename') or 'N/A'}"
                                        )

                                        st.caption(
                                            f"Page number: {source.get('page_number') or 'N/A'}"
                                        )

                                        st.caption(
                                            f"Content type: {source.get('content_type') or 'N/A'}"
                                        )

                                        if source.get("table_id") is not None:
                                            st.caption(
                                                f"Table ID: {source['table_id']}"
                                            )

                                        st.caption(
                                            f"Document ID: {source.get('document_id') or 'N/A'}"
                                        )

                                        if index < len(sources):
                                            st.divider()


                        else:
                            st.caption("Source: Not verified")

                        if section_index < len(sections) - 1:
                            st.divider()

                else:
                    # Backward compatibility for older chat messages.
                    st.markdown(message["content"])


def render_chunk_inspector():
    chunks = st.session_state.chunks

    st.subheader("Chunk Inspector")
    st.markdown(
        '<div class="panel-subtitle">Inspect extracted content and metadata stored for each chunk.</div>',
        unsafe_allow_html=True,
    )

    if not chunks:
        st.info(
            "The API did not return chunk data. Update /process to return chunks "
            "or add an endpoint to fetch them."
        )
        return

    text_count = sum(
        chunk.get("metadata", {}).get("content_type") == "text"
        for chunk in chunks
    )
    table_count = sum(
        chunk.get("metadata", {}).get("content_type") == "table"
        for chunk in chunks
    )
    image_count = sum(
        chunk.get("metadata", {}).get("content_type") == "image"
        for chunk in chunks
    )

    metrics = st.columns(3)
    metrics[0].metric("Total chunks", len(chunks))
    metrics[1].metric("Text / tables", f"{text_count} / {table_count}")
    metrics[2].metric("Images", image_count)

    filter_col, type_col = st.columns([1.6, 1])

    with filter_col:
        query = st.text_input(
            "Search chunks",
            placeholder="Search chunk content or metadata",
            key="chunk_search",
        ).strip().lower()

    with type_col:
        selected_type = st.selectbox(
            "Content type",
            ["All", "text", "table", "image"],
            key="chunk_type",
        )

    filtered_chunks = []

    for chunk in chunks:
        metadata = chunk.get("metadata", {})
        content = str(chunk.get("content", ""))
        searchable = (
            str(chunk.get("chunk_id", ""))
            + " "
            + content
            + " "
            + str(metadata)
        ).lower()

        if query and query not in searchable:
            continue

        if (
            selected_type != "All"
            and metadata.get("content_type") != selected_type
        ):
            continue

        filtered_chunks.append(chunk)

    st.caption(f"Showing {len(filtered_chunks)} of {len(chunks)} chunks")

    for chunk in filtered_chunks:
        metadata = chunk.get("metadata", {})
        chunk_id = chunk.get("chunk_id", "unknown")
        content_type = metadata.get("content_type", "unknown")
        page_number = metadata.get("page_number", "N/A")

        with st.expander(
            f"{chunk_id}  ·  {content_type.title()}  ·  Page {page_number}"
        ):
            st.markdown("**Chunk content**")
            st.text(chunk.get("content", ""))
            st.markdown("**Metadata**")
            st.json(metadata)


# ---------- MAIN CONTENT ----------
if has_processed_documents:
    chat_col, chunks_col = st.columns([0.95, 1.25], gap="small")

    with chat_col:
        with st.container(border=True):
            st.subheader("Chatbot")

            document_names = ", ".join(
                doc.get("filename", "Unnamed PDF")
                for doc in st.session_state.processed_documents
            )

            st.markdown(
                f'<div class="panel-subtitle">Documents: {html.escape(document_names)}</div>',
                unsafe_allow_html=True,
            )

            with st.container(height=510, border=False):
                render_chat_history()

    with chunks_col:
        with st.container(border=True):
            render_chunk_inspector()
else:
    render_chat_history()


# ---------- BOTTOM COMPOSER ----------
with st.container(key="bottom_composer"):
    upload_col, details_col, process_col = st.columns(
        [1.2, 4.0, 1.7],
        vertical_alignment="center",
        gap="small",
    )

    with upload_col:
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            key="pdf_uploader",
            label_visibility="collapsed",
        )

    with details_col:
        if uploaded_files:
            st.caption(
                "Selected: " + ", ".join(file.name for file in uploaded_files)
            )
        else:
            st.caption("No PDFs selected")

    with process_col:
        process_clicked = bool(uploaded_files) and st.button(
            "Process PDFs",
            key="process_pdf_button",
            type="primary",
            use_container_width=True,
        )

    # This form is outside the processing conditional, so it appears on reruns.
    with st.form("question_form", clear_on_submit=True, border=False):
        question_col, arrow_col = st.columns(
            [12, 0.8],
            vertical_alignment="center",
            gap="small",
        )

        with question_col:
            question = st.text_input(
                "Question",
                placeholder=(
                    "Ask a question about your PDFs..."
                    if has_processed_documents
                    else "Upload and process PDFs first..."
                ),
                label_visibility="collapsed",
                disabled=not has_processed_documents,
            )
        #Ask questiion button
        with arrow_col:
            submitted = st.form_submit_button(
                "↑",
                type="primary",
                disabled=not has_processed_documents,
                help="Generate answer",
            )


# ---------- PROCESS PDFs ----------
if process_clicked:
    try:
        files_payload = [
            ("files", (file.name, file.getvalue(), "application/pdf"))
            for file in uploaded_files
        ]

        with st.spinner("Processing PDFs is in progress..."):
            # response = requests.post(
            #     f"{API_BASE_URL}/process",
            #     files=files_payload,
            #     timeout=REQUEST_TIMEOUT,
            # )
            response = requests.post(
                f"{API_BASE_URL}/process",
                files=files_payload,
                headers=get_auth_headers(),
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()
            payload = response.json()

        documents = payload.get("documents", [])
        if not documents:
            raise ValueError("The API did not return any processed documents.")

        # Preserve previously processed PDFs and update reprocessed PDFs.
        existing_documents = {
            doc["document_id"]: doc
            for doc in st.session_state.processed_documents
        }

        for document in documents:
            existing_documents[document["document_id"]] = document

        st.session_state.processed_documents = list(
            existing_documents.values()
        )

        # Rebuild chunks for all processed PDFs.
        st.session_state.chunks = [
            chunk
            for document in st.session_state.processed_documents
            for chunk in document.get("chunks", [])
        ]

        st.session_state.chat_history = []
        st.session_state.status = ""
        st.session_state.status_type = "success"
        st.rerun()

    except (requests.RequestException, ValueError, KeyError) as exc:
        detail = "Could not process the PDFs. Check the FastAPI server and response."

        if isinstance(exc, requests.RequestException) and exc.response is not None:
            try:
                detail = exc.response.json().get("detail", detail)
            except ValueError:
                detail = exc.response.text or detail

        st.session_state.status = detail
        st.session_state.status_type = "error"
        st.error(detail)


# ---------- QUESTION ANSWERING ----------
if submitted and question.strip() and has_processed_documents:
    user_question = question.strip()

    st.session_state.chat_history.append(
        {"role": "user", "content": user_question}
    )

    try:
        with st.spinner("Finding information and generating answer..."):
            response = requests.post(
                f"{API_BASE_URL}/ask",
                json={
                    "document_ids": [
                        doc["document_id"]
                        for doc in st.session_state.processed_documents
                    ],
                    "question": user_question,
                    "history": [
                        {
                            "role": message["role"],
                            "content": message["content"]
                        }
                        for message in st.session_state.chat_history[:-1]
                    ],
                    "n_results": 20,
                },
                headers=get_auth_headers(),
                timeout=300,
            )
            response.raise_for_status()
            result = response.json()

        answer = result["answer"]
        sections = result.get("sections", [])

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "sections": sections
        })

        st.session_state.status = ""
        st.session_state.status_type = "info"
        st.rerun()

    except requests.RequestException as exc:
        detail = "Could not connect to FastAPI. Check that the API server is running."

        if exc.response is not None:
            try:
                detail = exc.response.json().get("detail", detail)
            except ValueError:
                detail = exc.response.text or detail

        st.session_state.status = detail
        st.session_state.status_type = "error"
        st.error(detail)




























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

