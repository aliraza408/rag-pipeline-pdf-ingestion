import json
import re

from langchain_google_genai import ChatGoogleGenerativeAI
from sentence_transformers import SentenceTransformer

from rag.chromadb_vector_store import collection


# ---------- MODELS ----------
# gemini-3.8-flash
# gemini-3.6-flash
# gemini-3.5-flash-lite
# gemini-3.1-flash-lite

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


# ---------- RESPONSE HELPERS ----------
def get_response_text(response):
    content = response.content

    if isinstance(content, list):
        content = "".join(
            item if isinstance(item, str) else item.get("text", "")
            for item in content
            if isinstance(item, (str, dict))
        )

    return content.strip()


def parse_json_response(response):
    response = get_response_text(response)

    response = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        response,
        flags=re.IGNORECASE
    )

    return json.loads(response)


# ---------- QUESTION DECOMPOSITION ----------
def decompose_question(question, history=None):
    """
    Split a combined question into independent questions.
    Resolve follow-up questions using conversation history.
    """

    history_text = "\n".join(
        f"{item.get('role', 'user')}: {item.get('content', '')}"
        for item in (history or [])
        if isinstance(item, dict)
    )

    prompt = f"""
        Convert the latest user message into independent, self-contained questions.
        
        Rules:
        1. Split the message only if it contains multiple distinct questions or requests.
        2. Keep a single question as one question.
        3. Resolve follow-up references using conversation history.
        4. Each question must be understandable independently.
        5. Preserve the original meaning and do not add unrelated questions.
        6. Do not answer the questions.
        
        Return valid JSON with exactly one key:
        "questions": a list of question strings.
        
        Conversation history:
        {history_text or "No previous conversation."}
        
        Latest user message:
        {question}
        """

    try:
        result = parse_json_response(llm.invoke(prompt))
        questions = result.get("questions", [])

        if isinstance(questions, list):
            questions = [
                item.strip()
                for item in questions
                if isinstance(item, str) and item.strip()
            ]

            if questions:
                return questions

    except (json.JSONDecodeError, TypeError, AttributeError):
        pass

    # Fallback: process the original question as one question.
    return [question]


# ---------- SOURCE METADATA ----------
def get_sources(chunks, evidence_ids):
    """Return metadata only for chunks supporting this answer."""

    sources = []

    for chunk in chunks:
        if chunk["evidence_id"] not in evidence_ids:
            continue

        metadata = chunk["metadata"]

        source = {
            "id": chunk["chunk_id"],
            "filename": (
                metadata.get("filename")
                or metadata.get("source")
            ),
            "page_number": metadata.get("page_number"),
            "content_type": metadata.get("content_type", "unknown"),
            "document_id": metadata.get("document_id"),
        }

        if metadata.get("table_id") is not None:
            source["table_id"] = metadata["table_id"]

        sources.append(source)

    return sources


# ---------- INDIVIDUAL QUESTION ANSWERING ----------
def generate_single_answer(question, document_ids, user_id, n_results=5):
    """
    Retrieve relevant chunks and generate an answer
    for one independent question.
    """

    query_embedding = embedding_model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where={
            "$and": [
                {"document_id": {"$in": document_ids}},
                {"user_id": str(user_id)}
            ]
        },
        include=["documents", "metadatas"],
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    chunk_ids = results.get("ids", [[]])[0]

    if not documents:
        return {
            "question": question,
            "answer": "I couldn't find relevant information in the selected PDFs.",
            "sources": []
        }

    # Prepare retrieved chunks with temporary evidence IDs.
    chunks = []

    for index, (chunk_id, document, metadata) in enumerate(
        zip(chunk_ids, documents, metadatas),
        start=1
    ):
        chunks.append({
            "evidence_id": f"C{index}",
            "chunk_id": chunk_id,
            "text": document,
            "metadata": metadata or {}
        })

    context = "\n\n".join(
        f"[{chunk['evidence_id']}]\n{chunk['text']}"
        for chunk in chunks
    )

    prompt = f"""
        Answer ONLY the following question using the supplied PDF excerpts.
        
        Instructions:
        - Provide a clear, readable and well-structured answer.
        - Use numbered steps or bullet points when appropriate.
        - Do not answer any other question.
        - Do not use information outside the supplied excerpts.
        - Do not invent facts or citations.
        
        Return valid JSON with exactly these keys:
        - "answer": the answer to the question.
        - "evidence_ids": a list of excerpt IDs that directly support the answer.
        
        Use only the excerpt IDs provided.
        If the excerpts do not contain enough information, explain this
        and return an empty evidence_ids list.
        
        Question:
        {question}
        
        PDF excerpts:
        {context}
        """

    try:
        result = parse_json_response(llm.invoke(prompt))

        answer = str(result.get("answer", "")).strip()
        evidence_ids = result.get("evidence_ids", [])

        if not isinstance(evidence_ids, list):
            evidence_ids = []

    except (json.JSONDecodeError, TypeError, AttributeError):
        answer = ""
        evidence_ids = []

    # Validate the evidence IDs returned by Gemini.
    valid_ids = {
        chunk["evidence_id"]
        for chunk in chunks
    }

    evidence_ids = {
        item for item in evidence_ids
        if isinstance(item, str) and item in valid_ids
    }

    if not answer:
        answer = "I couldn't verify an answer from the retrieved PDF excerpts."

    # Get sources belonging only to this answer.
    sources = get_sources(chunks, evidence_ids)

    return {
        "question": question,
        "answer": answer,
        "sources": sources
    }


# ---------- MAIN ANSWER GENERATION ----------
def generate_answer(question, document_ids, user_id, history=None, n_results=5):
    """
    Decompose combined questions, retrieve independently,
    and return individual answers with their own sources.
    """

    if not document_ids:
        return {
            "answer": "Please select at least one PDF.",
            "sections": []
        }

    # Step 1: Decompose the user's question.
    questions = decompose_question(question, history)

    # Step 2: Process each question independently.
    sections = []

    for sub_question in questions:
        section = generate_single_answer(
            question=sub_question,
            document_ids=document_ids,
            user_id=user_id,
            n_results=n_results
        )

        sections.append(section)

    # Step 3: Combine answer text for API compatibility.
    combined_answer = "\n\n".join(
        section["answer"]
        for section in sections
    )

    # Keep sources separate inside their respective sections.
    return {
        "answer": combined_answer,
        "sections": sections
    }



















# import json
# import os
#
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_core.messages import HumanMessage, AIMessage
# from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
#
# from retrieval_query_embedding import retrieve_chunks
#
#
# llm = ChatGoogleGenerativeAI(
#     model="gemini-3.5-flash-lite",
#     google_api_key=os.environ["GEMINI_API_KEY"],
# )
#
#
# def content_to_text(content):
#     """Convert Gemini response content into plain text."""
#     if isinstance(content, str):
#         return content.strip()
#
#     if isinstance(content, list):
#         text_parts = []
#
#         for item in content:
#             if isinstance(item, str):
#                 text_parts.append(item)
#             elif isinstance(item, dict):
#                 text_parts.append(item.get("text", ""))
#
#         return "\n".join(part for part in text_parts if part).strip()
#
#     return str(content).strip()
#
#
# contextualize_prompt = ChatPromptTemplate.from_messages([
#     (
#         "system",
#         "Rewrite the latest question as a standalone question using "
#         "the conversation history when needed. Do not answer it. "
#         "Preserve its meaning and all relevant details.",
#     ),
#     MessagesPlaceholder("chat_history"),
#     ("human", "{input}"),
# ])
#
#
# decompose_prompt = ChatPromptTemplate.from_messages([
#     (
#         "system",
#         """Split the user's question into the smallest set of independent
# questions needed to answer every part.
#
# Return ONLY a valid JSON array of strings.
# If the question asks one thing, return one string.
# If it asks multiple things, return one string for each part.
# Keep each question self-contained and preserve important details.
# Do not answer the questions.""",
#     ),
#     ("human", "{input}"),
# ])
#
#
# answer_prompt = ChatPromptTemplate.from_messages([
#     (
#         "system",
#         """You answer questions using only the supplied PDF context.
#
# Answer the specific question directly and completely.
# Do not use outside knowledge or information from other questions.
# If the context does not contain the answer, say:
# "That information was not found in the retrieved PDF content."
#
# Do not invent details or sources.
#
# PDF context:
# {context}""",
#     ),
#     ("human", "{input}"),
# ])
#
#
# def make_chat_history(history):
#     chat_history = []
#
#     for message in history or []:
#         role = message.get("role")
#         content = message.get("content", "")
#
#         if role == "user":
#             chat_history.append(HumanMessage(content=content))
#         elif role == "assistant":
#             chat_history.append(AIMessage(content=content))
#
#     return chat_history
#
#
# def get_source_list(metadatas):
#     sources = []
#     seen = set()
#
#     for metadata in metadatas:
#         metadata = metadata or {}
#         filename = metadata.get("filename")
#         document_id = metadata.get("document_id")
#         key = (document_id, filename)
#
#         if filename and key not in seen:
#             seen.add(key)
#             sources.append({
#                 "filename": filename,
#                 "document_id": document_id,
#             })
#
#     return sources
#
#
# def generate_answer(question, document_ids, history=None, n_results=5):
#     chat_history = make_chat_history(history)
#
#     # 1. Rewrite follow-up questions so they make sense on their own.
#     rewritten_response = (contextualize_prompt | llm).invoke({
#         "input": question,
#         "chat_history": chat_history,
#     })
#     rewritten = content_to_text(rewritten_response.content) or question
#
#     # 2. Split combined questions into separate retrieval tasks.
#     decomposition_response = (decompose_prompt | llm).invoke({
#         "input": rewritten,
#     })
#     decomposition_text = content_to_text(decomposition_response.content)
#
#     try:
#         search_queries = json.loads(decomposition_text)
#
#         if not isinstance(search_queries, list):
#             raise ValueError("Expected a JSON array.")
#
#         search_queries = [
#             item.strip()
#             for item in search_queries
#             if isinstance(item, str) and item.strip()
#         ]
#     except (json.JSONDecodeError, ValueError):
#         search_queries = [rewritten]
#
#     if not search_queries:
#         search_queries = [rewritten]
#
#     # 3. Retrieve and answer each part independently.
#     answer_parts = []
#     all_sources = []
#     seen_sources = set()
#
#     for index, search_query in enumerate(search_queries, start=1):
#         results = retrieve_chunks(
#             question=search_query,
#             document_ids=document_ids,
#             n_results=n_results,
#         )
#
#         documents = results.get("documents", [[]])[0] or []
#         metadatas = results.get("metadatas", [[]])[0] or []
#
#         context = "\n\n".join(
#             document for document in documents if document
#         )
#
#         if context.strip():
#             answer_response = (answer_prompt | llm).invoke({
#                 "input": search_query,
#                 "context": context,
#             })
#             part_answer = content_to_text(answer_response.content)
#         else:
#             part_answer = (
#                 "That information was not found in the retrieved PDF content."
#             )
#
#         part_sources = get_source_list(metadatas)
#
#         # Keep the source list for this part separate from other parts.
#         if part_sources:
#             source_text = ", ".join(
#                 source["filename"] for source in part_sources
#             )
#         else:
#             source_text = "No source file was retrieved for this part."
#
#         answer_parts.append(
#             f"**Part {index}**\n\n"
#             f"{part_answer}\n\n"
#             f"**Source:** {source_text}"
#         )
#
#         for source in part_sources:
#             key = (source["document_id"], source["filename"])
#             if key not in seen_sources:
#                 seen_sources.add(key)
#                 all_sources.append(source)
#
#         # Debugging: inspect the exact retrieval for each part.
#         print(f"\n--- Part {index}: {search_query} ---")
#         for chunk_number, document in enumerate(documents, start=1):
#             print(f"\nChunk {chunk_number}:\n{document}")
#         print(f"Sources: {source_text}")
#
#     return {
#         "answer": "\n\n---\n\n".join(answer_parts),
#         "sources": all_sources,
#     }



















# import json
# import os
#
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_core.messages import HumanMessage, AIMessage
# from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
#
# from retrieval_query_embedding import retrieve_chunks
#
#
# llm = ChatGoogleGenerativeAI(
#     model="gemini-3.5-flash-lite",
#     google_api_key=os.environ["GEMINI_API_KEY"],
# )
#
#
# def content_to_text(content):
#     """Convert Gemini response content into plain text."""
#     if isinstance(content, str):
#         return content.strip()
#
#     if isinstance(content, list):
#         text_parts = []
#
#         for item in content:
#             if isinstance(item, str):
#                 text_parts.append(item)
#             elif isinstance(item, dict):
#                 text_parts.append(item.get("text", ""))
#
#         return "\n".join(part for part in text_parts if part).strip()
#
#     return str(content).strip()
#
#
# # Preserves follow-up question handling.
# contextualize_prompt = ChatPromptTemplate.from_messages([
#     (
#         "system",
#         "Rewrite the latest question as a standalone search query using "
#         "the conversation history when needed. Do not answer it. "
#         "Preserve its meaning and relevant details.",
#     ),
#     MessagesPlaceholder("chat_history"),
#     ("human", "{input}"),
# ])
#
#
# # Splits combined questions into independent searches.
# decompose_prompt = ChatPromptTemplate.from_messages([
#     (
#         "system",
#         """Turn the user's question into the smallest set of independent
# search queries needed to answer every part.
#
# Return ONLY a valid JSON array of strings. Do not answer the question.
# If the question asks one thing, return one query.
# If it asks multiple things, return a query for each part.
# Preserve important details.""",
#     ),
#     ("human", "{input}"),
# ])
#
#
# answer_prompt = ChatPromptTemplate.from_messages([
#     (
#         "system",
#         """You are a PDF question-answering assistant.
#
# Use only the retrieved PDF context to answer questions about the PDF.
# Answer every part of the user's question. If the context supports one part
# but not another, answer the supported part and clearly say which
# information was not found in the provided content.
#
# Answer naturally and directly. Do not repeat the question or add an
# introduction. Use clear, simple language. Use bullets or tables when helpful.
# Do not say "Based on the document" or similar phrases.
#
# Retrieved PDF context:
# {context}""",
#     ),
#     MessagesPlaceholder("chat_history"),
#     ("human", "{input}"),
# ])
#
#
# def generate_answer(question, document_ids, history=None, n_results=5):
#     chat_history = []
#
#     for message in history or []:
#         role = message.get("role")
#         content = message.get("content", "")
#
#         if role == "user":
#             chat_history.append(HumanMessage(content=content))
#         elif role == "assistant":
#             chat_history.append(AIMessage(content=content))
#
#     # Step 1: Resolve follow-ups using the conversation history.
#     rewritten_response = (contextualize_prompt | llm).invoke({
#         "input": question,
#         "chat_history": chat_history,
#     })
#     rewritten = content_to_text(rewritten_response.content) or question
#
#     # Step 2: Split the standalone question into search queries.
#     decomposition_response = (decompose_prompt | llm).invoke({
#         "input": rewritten,
#     })
#     decomposition_text = content_to_text(decomposition_response.content)
#
#     try:
#         search_queries = json.loads(decomposition_text)
#         if not isinstance(search_queries, list):
#             raise ValueError("Expected a JSON array.")
#
#         search_queries = [
#             item.strip()
#             for item in search_queries
#             if isinstance(item, str) and item.strip()
#         ]
#     except (json.JSONDecodeError, ValueError):
#         search_queries = [rewritten]
#
#     if not search_queries:
#         search_queries = [rewritten]
#
#     # Step 3: Retrieve for each part and merge unique chunks.
#     combined = {}
#
#     for search_query in search_queries:
#         results = retrieve_chunks(
#             question=search_query,
#             document_ids=document_ids,
#             n_results=n_results,
#         )
#
#         ids = results.get("ids", [[]])[0]
#         documents = results.get("documents", [[]])[0]
#         metadatas = results.get("metadatas", [[]])[0]
#
#         for chunk_id, document, metadata in zip(ids, documents, metadatas):
#             if chunk_id not in combined:
#                 combined[chunk_id] = {
#                     "document": document or "",
#                     "metadata": metadata or {},
#                 }
#
#     retrieved_items = list(combined.values())
#     documents = [item["document"] for item in retrieved_items]
#     metadatas = [item["metadata"] for item in retrieved_items]
#     context = "\n\n".join(documents)
#
#     # Debug output for checking retrieval.
#     print("\n--- Search queries ---")
#     for search_query in search_queries:
#         print(search_query)
#
#     print("\n--- Retrieved chunks ---")
#     for i, document in enumerate(documents, start=1):
#         print(f"\nChunk {i}:\n{document}")
#
#     # Step 4: Answer the original question using the combined context.
#     answer_response = (answer_prompt | llm).invoke({
#         "input": question,
#         "chat_history": chat_history,
#         "context": context,
#     })
#     answer = content_to_text(answer_response.content)
#
#     # Keep the existing source collection behavior.
#     sources = []
#     seen = set()
#
#     for metadata in metadatas:
#         filename = metadata.get("filename")
#         source_id = metadata.get("document_id")
#         key = (source_id, filename)
#
#         if filename and key not in seen:
#             seen.add(key)
#             sources.append({
#                 "filename": filename,
#                 "document_id": source_id,
#             })
#
#     return {
#         "answer": answer,
#         "sources": sources,
#     }



























# import os
# from google import genai
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_core.messages import HumanMessage, AIMessage
# from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
#
# from retrieval_query_embedding import retrieve_chunks
#
# client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
#
# llm = ChatGoogleGenerativeAI(
#     model="gemini-3.5-flash-lite",
#     google_api_key=os.environ["GEMINI_API_KEY"],
# )
#
#
# def content_to_text(content):
#     """Convert Gemini response content into plain text."""
#     if isinstance(content, str):
#         return content.strip()
#
#     if isinstance(content, list):
#         text_parts = []
#
#         for item in content:
#             if isinstance(item, str):
#                 text_parts.append(item)
#             elif isinstance(item, dict):
#                 text_parts.append(item.get("text", ""))
#             else:
#                 text_parts.append(str(item))
#
#         return "\n".join(part for part in text_parts if part).strip()
#
#     return str(content).strip()
#
#
# contextualize_prompt = ChatPromptTemplate.from_messages([
#     (
#         "system",
#         "Rewrite the latest question as a standalone search query using "
#         "the conversation history when needed. Do not answer it. "
#         "Preserve its meaning and relevant details.",
#     ),
#     MessagesPlaceholder("chat_history"),
#     ("human", "{input}"),
# ])
#
# answer_prompt = ChatPromptTemplate.from_messages([
#     (
#         "system",
#         """You are a PDF question-answering assistant.
#
# Use only the retrieved PDF context to answer questions about the PDF.
# If the context does not contain the answer, clearly say the information
# was not found in the provided content.
#
# Answer naturally and directly. Do not repeat the question or add an
# introduction. Use clear, simple language. Use bullets or tables when helpful.
# Do not say "Based on the document" or similar phrases.
#
# Retrieved PDF context:
# {context}""",
#     ),
#     MessagesPlaceholder("chat_history"),
#     ("human", "{input}"),
# ])
#
#
# def generate_answer(question, document_ids, history=None, n_results=5):
#     chat_history = []
#
#     for message in history or []:
#         role = message.get("role")
#         content = message.get("content", "")
#
#         if role == "user":
#             chat_history.append(HumanMessage(content=content))
#         elif role == "assistant":
#             chat_history.append(AIMessage(content=content))
#
#     rewritten_response = (contextualize_prompt | llm).invoke({
#         "input": question,
#         "chat_history": chat_history,
#     })
#     rewritten = content_to_text(rewritten_response.content)
#
#     results = retrieve_chunks(
#         question=question,
#         document_ids=document_ids,
#         n_results=10,
#     )
#
#     #debug code
#     print("\n--- Retrieved chunks ---")
#     for i, document in enumerate(results.get("documents", [[]])[0], start=1):
#         print(f"\nChunk {i}:\n{document}")
#
#     documents = results.get("documents", [[]])[0]
#     metadatas = results.get("metadatas", [[]])[0]
#
#     context = "\n\n".join(documents)
#
#     answer_response = (answer_prompt | llm).invoke({
#         "input": question,
#         "chat_history": chat_history,
#         "context": context,
#     })
#     answer = content_to_text(answer_response.content)
#
#     # Cite only filenames represented in the retrieved chunks.
#     sources = []
#     seen = set()
#
#     for metadata in metadatas:
#         filename = metadata.get("filename")
#         source_id = metadata.get("document_id")
#         key = (source_id, filename)
#
#         if filename and key not in seen:
#             seen.add(key)
#             sources.append({
#                 "filename": filename,
#                 "document_id": source_id,
#             })
#
#     return {
#         "answer": answer,
#         "sources": sources,
#     }



















# import os
# from google import genai
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_core.documents import Document
# from langchain_core.messages import HumanMessage, AIMessage
# from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
# from langchain_core.runnables import RunnableLambda
# from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
#
# from langchain_classic.chains.combine_documents import create_stuff_documents_chain
#
# from retrieval_query_embedding import retrieve_chunks
#
#
# # Keep your existing Gemini SDK client for compatibility if needed elsewhere.
# client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
#
#
# # LangChain Gemini chat model
# llm = ChatGoogleGenerativeAI(
#     model="gemini-3.5-flash-lite",
#     google_api_key=os.environ["GEMINI_API_KEY"],
#     temperature=0,
# )
#
#
# def chroma_retrieve(query: str) -> list[Document]:
#     """Adapt the existing Chroma retrieval result into LangChain Documents."""
#     results = retrieve_chunks(query, n_results=50)
#
#     #debug code
#     print("\nQUESTION:", query)
#     print("\n--- RETRIEVED CHUNKS ---")
#
#     documents = results.get("documents", [[]])[0]
#     metadatas = results.get("metadatas", [[]])[0]
#     ids = results.get("ids", [[]])[0]
#
#     for i, content in enumerate(documents):
#         metadata = metadatas[i] if i < len(metadatas) else {}
#         chunk_id = ids[i] if i < len(ids) else "unknown"
#
#         print(f"\nCHUNK {i + 1}")
#         print("chunk_id:", chunk_id)
#         print("table_id:", metadata.get("table_id"))
#         print("section_id:", metadata.get("section_id"))
#         print("row_start:", metadata.get("row_start"))
#         print("row_end:", metadata.get("row_end"))
#         print("content:\n", content)
#
#     documents = results.get("documents", [[]])[0]
#     metadatas = results.get("metadatas", [[]])[0]
#
#     #debugg code
#     print("\n--- CHUNKS SENT TO ANSWER CHAIN ---")
#     for i, text in enumerate(documents):
#         metadata = metadatas[i] if i < len(metadatas) else {}
#         print(f"\nChunk {i + 1} | Metadata: {metadata}\n{text}")
#
#     return [
#         Document(
#             page_content=text,
#             metadata=metadatas[i] if i < len(metadatas) else {},
#         )
#         for i, text in enumerate(documents)
#     ]
#
#
# # Convert the existing retrieval function into a LangChain retriever.
# retriever = RunnableLambda(chroma_retrieve)
#
# contextualize_prompt = ChatPromptTemplate.from_messages([
#     (
#         "system",
#         "Given the conversation history and the latest question, "
#         "rewrite the latest question as a standalone search query if needed. "
#         "Do not answer it. Preserve its meaning and relevant details."
#     ),
#     MessagesPlaceholder("chat_history"),
#     ("human", "{input}"),
# ])
#
# history_aware_retriever = create_history_aware_retriever(
#     llm,
#     retriever,
#     contextualize_prompt,
# )
#
# answer_prompt = ChatPromptTemplate.from_messages([
#     (
#         "system",
#         """You are a PDF question-answering assistant.
#
# Use only the retrieved PDF context to answer questions about the PDF.
# If the context does not contain the answer, clearly say the information
# was not found in the provided content.
#
# Answer naturally and directly. Do not repeat the question or add an
# introduction. Use clear, simple language. Use bullets or tables when helpful.
# Do not say "Based on the document" or similar phrases.
#
# Retrieved PDF context:
# {context}"""
#     ),
#     MessagesPlaceholder("chat_history"),
#     ("human", "{input}"),
# ])
#
# question_answer_chain = create_stuff_documents_chain(llm, answer_prompt)
#
# rag_chain = create_retrieval_chain(
#     history_aware_retriever,
#     question_answer_chain,
# )
#
#
# def generate_answer(question, results=None, history=None):
#     """Answer a question using the complete conversation history."""
#     chat_history = []
#
#     for message in history or []:
#         role = message.get("role")
#         content = message.get("content", "")
#
#         if role == "user":
#             chat_history.append(HumanMessage(content=content))
#         elif role == "assistant":
#             chat_history.append(AIMessage(content=content))
#
#     response = rag_chain.invoke({
#         "input": question,
#         "chat_history": chat_history,
#     })
#
#     #Debugg code
#     print("\n--- ANSWER CHAIN RESPONSE ---")
#     print(response.get("answer", ""))
#
#     return response["answer"].strip()
























# import os
# from google import genai
#
# client = genai.Client(
#     api_key=os.environ["GEMINI_API_KEY"]
# )
#
#
# def generate_answer(question, results):
#
#     # Check retrieved results
#     if not results or not results.get("documents") or not results["documents"][0]:
#         return "No relevant information found in the PDF."
#
#     # Combine retrieved chunks
#     documents = results["documents"][0]
#     context = "\n\n".join(documents)
#
#     # Prepare the prompt
#     prompt = f"""
# You are a PDF question-answering assistant.
#
# PDF Content:
# {context}
#
# User Question:
# {question}
#
# Instructions:
# - Answer naturally and directly, like a conversational AI assistant.
# - Start immediately with the answer. Do not add an introduction.
# - Never use phrases like:
#   "Based on the provided document"
#   "Based on the provided PDF content"
#   "According to the document"
#   "The document states that"
#   "As mentioned in the PDF"
# - Do not repeat the question.
# - Use clear, simple language.
# - Use bullet points or tables when they make the answer easier to understand.
# - Keep the answer concise but include all relevant information.
# - Use only the retrieved context to answer questions about the PDF.
# - If the context does not contain the answer, clearly say that the information was not found in the provided content.
#
#
# Answer:
# """
#
#     # Generate the answer
#     # gemini-3.8-flash
#     # gemini-3.6-flash
#     # gemini-3.5-flash-lite
#     # gemini-3.1-flash-lite
#     response = client.models.generate_content(
#         model="gemini-3.5-flash-lite",
#         contents=prompt
#     )
#
#     # Check whether Gemini returned text
#     if not response.text:
#         return "Unable to generate an answer. Please try again."
#
#     return response.text.strip()














# import os
# from google import genai
#
# #connect to Gemini using the API key
# client = genai.Client(
#     api_key=os.environ["GEMINI_API_KEY"]
# )
#
#
# # Generate an answer using the retrieved chunks
# def generate_answer(question, results):
#
#     #get the retrieved chunks
#     documents = results["documents"][0]
#
#     #check any chunks were retrieved
#     if not documents:
#         return "No relevant information found in the pdf."
#
#     #combine the retrieved chunks into context
#     context = "\n\n".join(documents)
#
#     #prepare the prompt
#
#     prompt = f"""
#     You are a PDF question-answering assistant.
#
#     PDF Content:
#     {context}
#
#     User Question:
#     {question}
#
#     Instructions:
#     1. Answer using only the provided PDF content.
#     2. Follow the user's requested output format exactly.
#     3. If the user asks for a short answer, give a short answer.
#     4. If the user asks for a table, format the answer as a Markdown table.
#     5. If the user asks for the complete table, include all available rows and columns from the provided content. Do not summarize or skip rows.
#     6. If the table is split across multiple retrieved chunks, combine the relevant parts in the correct order.
#     7. Preserve table headings, column names, values, and units as they appear in the PDF.
#     8. Do not invent missing rows or values.
#     9. If the provided content is insufficient for a complete answer, clearly explain which information is missing.
#
#     Answer:
#     """
#
#     #ask Gemini to generate the answer
#     #gemini-3.8-flash
#     #gemini-3.6-flash
#     #gemini-3.5-flash-lite
#     #gemini-3.1-flash-lite
#     response = client.models.generate_content(
#         model="gemini-3.5-flash-lite",
#         contents=prompt
#     )
#
#     #Return the generated answer
#     return response.text.strip()













