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
            "answer": "I couldn't find relevant information in your uploaded documents.",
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
        f"[{chunk['evidence_id']}]\n"
        f"Source: {chunk['metadata'].get('filename') or chunk['metadata'].get('source') or 'Unknown'}\n"
        f"Page: {chunk['metadata'].get('page_number') or 'Unknown'}\n"
        f"Content type: {chunk['metadata'].get('content_type') or 'Unknown'}\n"
        f"Excerpt:\n{chunk['text']}"
        for chunk in chunks
    )

    prompt = f"""
        Answer the user's question using ONLY the supplied PDF excerpts.

        Instructions:

        1. Provide a clear, readable, and well-structured answer.

        2. Compare information across all relevant PDF excerpts.

        3. If multiple documents contain the same information:
           - Combine the identical information into one answer.
           - Mention all relevant source filenames and page numbers.

        4. If documents contain conflicting information:
           - Present each different claim separately.
           - Clearly identify the filename and page number supporting each claim.
           - Explain that the documents contain conflicting information.
           - Do not arbitrarily select one answer over another.

        5. Do not assume that the newest document, filename,
           or highest version is automatically correct.
           Only identify a document as newer or more recent
           if the supplied excerpts explicitly establish this.

        6. Do not invent facts, dates, document names, or citations.

        7. Do not use information outside the supplied excerpts.

        8. If the excerpts do not contain enough information,
           clearly explain what cannot be verified.

        9. Use numbered steps or bullet points when appropriate.

        10. Do not answer unrelated questions.

        SOURCE ATTRIBUTION:
        - Every factual claim must be supported by relevant evidence.
        - Include source filenames and page numbers in the answer.
        - Use only the source information provided in the excerpts.

        Return valid JSON with exactly these keys:
        - "answer": the complete answer with source references.
        - "evidence_ids": a list of excerpt IDs that support the answer.

        Use only the evidence IDs provided.
        Include all relevant evidence IDs, including sources
        that support identical information.

        If no excerpt supports an answer, return an empty
        evidence_ids list.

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

    # Step 1: Decompose the user's question
    questions = decompose_question(question, history)

    # Step 2: Process each question independently
    sections = []

    for sub_question in questions:
        section = generate_single_answer(
            question=sub_question,
            document_ids=document_ids,
            user_id=user_id,
            n_results=n_results
        )

        sections.append(section)

    # Step 3: Combine answer text
    combined_answer = "\n\n".join(
        section["answer"]
        for section in sections
    )

    # Step 4: Return answer and sources
    return {
        "answer": combined_answer,
        "sections": sections
    }