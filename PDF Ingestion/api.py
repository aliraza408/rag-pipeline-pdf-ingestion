import hashlib
import io
import os
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from google import genai

from ingestion import extract_pdf
from chunking import create_recursive_character_chunks
from embedding import create_embeddings
from chromadb_vector_store import collection, store_embeddings
from retrieval_query_embedding import retrieve_chunks
from generation import generate_answer
from image_processing import extract_images, create_image_chunks


app = FastAPI(title="PDF RAG API", version="1.0.0")

# Keep processed chunk details available to the UI during this API process.
# For a production/multi-user app, replace this in-memory cache with persistent
# document-level storage keyed by document_id.
DOCUMENT_CHUNKS: dict[str, list[dict[str, Any]]] = {}
DOCUMENT_NAMES: dict[str, str] = {}


class QuestionRequest(BaseModel):
    document_id: str
    question: str
    n_results: int = 50


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/process")
async def process_document(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="The uploaded PDF is empty.")

    document_id = hashlib.sha256(pdf_bytes).hexdigest()[:20]
    pdf_file = io.BytesIO(pdf_bytes)
    pdf_file.name = file.filename

    try:
        elements = extract_pdf(pdf_file)
        if not elements:
            raise ValueError("No content could be extracted from the PDF.")

        text_chunks = create_recursive_character_chunks(elements)
        if not text_chunks:
            raise ValueError("No chunks could be created from the PDF.")

        pdf_file.seek(0)
        images = extract_images(pdf_file)
        image_chunks = create_image_chunks(images)
        chunks = text_chunks + image_chunks

        embeddings = create_embeddings(chunks)

        # Preserve the current app's single-active-document behavior.
        existing_ids = collection.get()["ids"]
        if existing_ids:
            collection.delete(ids=existing_ids)

        store_embeddings(chunks, embeddings)

        DOCUMENT_CHUNKS[document_id] = chunks
        DOCUMENT_NAMES[document_id] = file.filename

        return {
            "document_id": document_id,
            "filename": file.filename,
            "chunk_count": len(chunks),
            "chunks": chunks,
            "message": "PDF processed successfully."
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF processing failed: {exc}") from exc


@app.get("/chunks/{document_id}")
def get_chunks(document_id: str):
    chunks = DOCUMENT_CHUNKS.get(document_id)
    if chunks is None:
        raise HTTPException(
            status_code=404,
            detail="Chunk data was not found. Process the PDF again or restart the API."
        )
    return {
        "document_id": document_id,
        "filename": DOCUMENT_NAMES.get(document_id, ""),
        "chunk_count": len(chunks),
        "chunks": chunks
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):
    if request.document_id not in DOCUMENT_CHUNKS:
        raise HTTPException(
            status_code=404,
            detail="This document is not available in the API session. Please process it again."
        )
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        results = retrieve_chunks(
            request.question.strip(),
            n_results=max(1, min(request.n_results, 100))
        )
        answer = generate_answer(request.question.strip(), results)
        return {"answer": answer}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Answer generation failed: {exc}") from exc
