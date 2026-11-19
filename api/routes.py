import io
import uuid
from typing import Any
import traceback
import hashlib

from fastapi import FastAPI, File, HTTPException, UploadFile, Depends
from fastapi.openapi.utils import get_openapi
from pydantic import BaseModel, Field

from rag.ingestion import extract_pdf
from rag.chunking import create_recursive_character_chunks
from rag.embedding import create_embeddings
from rag.chromadb_vector_store import replace_document_embeddings, get_document_chunks
from rag.generation import generate_answer
from rag.image_processing import extract_images, create_image_chunks

from auth.routes import router as auth_router
from auth.dependencies import get_current_user

from database.models import User, Document
from database.connection import get_db
from sqlalchemy.orm import Session

from datetime import datetime, timezone

app = FastAPI(title="PDF RAG API", version="1.0.0")

app.include_router(auth_router)

DOCUMENT_CHUNKS: dict[str, list[dict[str, Any]]] = {}
DOCUMENT_NAMES: dict[str, str] = {}
DOCUMENT_OWNERS: dict[str, int] = {}


class QuestionRequest(BaseModel):
    document_ids: list[str]
    question: str
    history: list[dict[str, str]] = Field(default_factory=list)
    n_results: int = 5


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/process")
async def process_documents(
    files: list[UploadFile] = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    if not files:
        raise HTTPException(status_code=400, detail="Please upload at least one PDF.")

    processed = []

    for file in files:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"{file.filename or 'File'} is not a PDF.",
            )

        pdf_bytes = await file.read()
        if not pdf_bytes:
            raise HTTPException(
                status_code=400,
                detail=f"{file.filename} is empty.",
            )

        document_hash = hashlib.sha256(pdf_bytes).hexdigest()

        document_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"{current_user.id}:{file.filename}:{document_hash}"
            )
        )

        # Check whether the same user uploaded
        # the same filename with identical content

        existing_document = db.query(Document).filter(
            Document.user_id == current_user.id,
            Document.filename == file.filename,
            Document.document_hash == document_hash
        ).first()

        if existing_document:

            # Retrieve previously processed chunks
            existing_chunks = DOCUMENT_CHUNKS.get(
                existing_document.document_id
            )

            DOCUMENT_NAMES[existing_document.document_id] = existing_document.filename
            DOCUMENT_OWNERS[existing_document.document_id] = current_user.id

            if existing_chunks is None:
                existing_chunks = get_document_chunks(
                    document_id=existing_document.document_id,
                    user_id=current_user.id
                )

                DOCUMENT_CHUNKS[existing_document.document_id] = existing_chunks

            processed.append({
                "document_id": existing_document.document_id,
                "filename": existing_document.filename,
                "chunk_count": existing_document.total_chunks,
                "chunks": existing_chunks,
                "message": "This document has already been uploaded."
            })

            continue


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
            images = extract_images(pdf_file, document_id)
            image_chunks = create_image_chunks(images)
            chunks = text_chunks + image_chunks

            # Add document-level metadata and ensure chunk IDs are unique
            # across separate uploads.
            for index, chunk in enumerate(chunks):
                chunk["chunk_id"] = f"{document_id}_{index}"

                metadata = chunk.setdefault("metadata", {})
                metadata["document_id"] = document_id
                metadata["filename"] = file.filename
                metadata["document_hash"] = document_hash
                metadata["user_id"] = str(current_user.id)

            embeddings = create_embeddings(chunks)

            replace_document_embeddings(
                document_id=document_id,
                chunks=chunks,
                embeddings=embeddings
            )

            # Create a new document record in PostgreSQL
            new_document = Document(
                document_id=document_id,
                filename=file.filename,
                user_id=current_user.id,
                total_chunks=len(chunks),
                document_hash=document_hash,
                version=1
            )

            db.add(new_document)
            db.commit()


            # store_embeddings(chunks, embeddings)
            DOCUMENT_CHUNKS[document_id] = chunks
            DOCUMENT_NAMES[document_id] = file.filename
            DOCUMENT_OWNERS[document_id] = current_user.id

            processed.append({
                "document_id": document_id,
                "filename": file.filename,
                "chunk_count": len(chunks),
                "chunks": chunks,
            })

        except Exception as exc:
            db.rollback()

            raise HTTPException(
                status_code=500,
                detail=f"Processing {file.filename} failed: {exc}",
            ) from exc

    return {
        "documents": processed,
        "message": "PDFs processed successfully.",
    }


@app.get("/chunks/{document_id}")
def get_chunks(
    document_id: str,
    current_user: User = Depends(get_current_user)
):
    owner_id = DOCUMENT_OWNERS.get(document_id)

    if owner_id is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    if owner_id != current_user.id:
        raise HTTPException(
            status_code=403,
            detail="You do not have permission to access this document."
        )

    chunks = DOCUMENT_CHUNKS.get(document_id)

    if chunks is None:
        raise HTTPException(
            status_code=404,
            detail="Chunk data is unavailable. Process the PDF again."
        )

    return {
        "document_id": document_id,
        "filename": DOCUMENT_NAMES.get(document_id, ""),
        "chunk_count": len(chunks),
        "chunks": chunks,
    }


@app.post("/ask")
def ask_question(
    request: QuestionRequest,
    current_user: User = Depends(get_current_user)
):
    if not request.document_ids:
        raise HTTPException(
            status_code=400,
            detail="Select at least one PDF."
        )

    for document_id in request.document_ids:

        owner_id = DOCUMENT_OWNERS.get(document_id)

        if owner_id is None:
            raise HTTPException(
                status_code=404,
                detail=f"Document {document_id} not found."
            )

        if owner_id != current_user.id:
            raise HTTPException(
                status_code=403,
                detail="You do not have permission to access one or more selected documents."
            )

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:
        result = generate_answer(
            question=question,
            document_ids=request.document_ids,
            user_id=current_user.id,
            history=request.history,
            n_results=request.n_results,
        )

        return {
            "answer": result["answer"],
            "sections": result["sections"]
        }

    except Exception as exc:
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Answer generation failed: {exc}",
        ) from exc


def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema

    schema = get_openapi(
        title=app.title,
        version=app.version,
        routes=app.routes,
    )

    # Use OpenAPI 3.0.3 for Swagger file upload compatibility
    schema["openapi"] = "3.0.3"

    components = schema.get("components", {}).get("schemas", {})

    for component in components.values():
        properties = component.get("properties", {})

        for prop in properties.values():

            # Handle multiple file uploads
            if prop.get("type") == "array":
                items = prop.get("items", {})

                if items.get("contentMediaType") == "application/octet-stream":
                    items.pop("contentMediaType", None)
                    items["format"] = "binary"

            # Handle single file uploads
            elif prop.get("contentMediaType") == "application/octet-stream":
                prop.pop("contentMediaType", None)
                prop["format"] = "binary"

    app.openapi_schema = schema
    return app.openapi_schema


app.openapi = custom_openapi





















# import hashlib
# import io
# import os
# from typing import Any
# from fastapi import FastAPI, File, HTTPException, UploadFile
# from pydantic import BaseModel, Field
# from google import genai
#
# from ingestion import extract_pdf
# from chunking import create_recursive_character_chunks
# from embedding import create_embeddings
# from chromadb_vector_store import collection, store_embeddings
# from retrieval_query_embedding import retrieve_chunks
# from generation import generate_answer
# from image_processing import extract_images, create_image_chunks
#
#
# app = FastAPI(title="PDF RAG API", version="1.0.0")
#
# # Keep processed chunk details available to the UI during this API process.
# # For a production/multi-user app, replace this in-memory cache with persistent
# # document-level storage keyed by document_id.
# DOCUMENT_CHUNKS: dict[str, list[dict[str, Any]]] = {}
# DOCUMENT_NAMES: dict[str, str] = {}
#
#
# class QuestionRequest(BaseModel):
#     document_id: str
#     question: str
#     history: list[dict[str, str]] = Field(default_factory=list)
#     n_results: int = 50
#
#
# @app.get("/health")
# def health():
#     return {"status": "ok"}
#
# @app.post("/process")
# async def process_document(file: UploadFile = File(...)):
#     if not file.filename or not file.filename.lower().endswith(".pdf"):
#         raise HTTPException(status_code=400, detail="Please upload a PDF file.")
#
#     pdf_bytes = await file.read()
#     if not pdf_bytes:
#         raise HTTPException(status_code=400, detail="The uploaded PDF is empty.")
#
#     document_id = hashlib.sha256(pdf_bytes).hexdigest()[:20]
#     pdf_file = io.BytesIO(pdf_bytes)
#     pdf_file.name = file.filename
#
#     try:
#         elements = extract_pdf(pdf_file)
#
#         # TEMPORARY DEBUG: inspect extracted elements on pages 2 and 3
#         for element in elements:
#             if element.get("page_number") in (2, 3):
#                 print(
#                     "\nType:", element.get("content_type"),
#                     "| Table ID:", element.get("table_id"),
#                     "| Page:", element.get("page_number"),
#                     "| Text:", element.get("text", "")[:250],
#                     "| Rows:", str(element.get("rows", ""))[:500]
#                 )
#
#         if not elements:
#             raise ValueError("No content could be extracted from the PDF.")
#
#         text_chunks = create_recursive_character_chunks(elements)
#
#         #debug code
#         # TEMPORARY DEBUG: inspect chunks created from Table 2
#         for chunk in text_chunks:
#             metadata = chunk.get("metadata", {})
#             content = str(chunk.get("content", ""))
#
#             if metadata.get("table_id") == "table_0003" or "Hepatitis B" in content:
#                 print(
#                     "\nChunk ID:", chunk.get("chunk_id"),
#                     "| Type:", metadata.get("content_type"),
#                     "| Table ID:", metadata.get("table_id"),
#                     "| Page:", metadata.get("page_number"),
#                     "| Content:", content[:1000]
#                 )
#
#
#         if not text_chunks:
#             raise ValueError("No chunks could be created from the PDF.")
#
#         pdf_file.seek(0)
#         images = extract_images(pdf_file)
#         image_chunks = create_image_chunks(images)
#         chunks = text_chunks + image_chunks
#
#         embeddings = create_embeddings(chunks)
#
#         # Preserve the current app's single-active-document behavior.
#         existing_ids = collection.get()["ids"]
#         if existing_ids:
#             collection.delete(ids=existing_ids)
#
#         print("Chunks being stored:", len(chunks))
#         print("Embeddings created:", len(embeddings))
#
#         store_embeddings(chunks, embeddings)
#
#         print("ChromaDB record count:", collection.count())
#
#         DOCUMENT_CHUNKS[document_id] = chunks
#         DOCUMENT_NAMES[document_id] = file.filename
#
#         return {
#             "document_id": document_id,
#             "filename": file.filename,
#             "chunk_count": len(chunks),
#             "chunks": chunks,
#             "message": "PDF processed successfully."
#         }
#     except Exception as exc:
#         raise HTTPException(status_code=500, detail=f"PDF processing failed: {exc}") from exc
#
#
#
# @app.get("/chunks/{document_id}")
# def get_chunks(document_id: str):
#     chunks = DOCUMENT_CHUNKS.get(document_id)
#     if chunks is None:
#         raise HTTPException(
#             status_code=404,
#             detail="Chunk data was not found. Process the PDF again or restart the API."
#         )
#     return {
#         "document_id": document_id,
#         "filename": DOCUMENT_NAMES.get(document_id, ""),
#         "chunk_count": len(chunks),
#         "chunks": chunks
#     }
#
#
# @app.post("/ask")
# def ask_question(request: QuestionRequest):
#     if request.document_id not in DOCUMENT_CHUNKS:
#         raise HTTPException(
#             status_code=404,
#             detail="This document is not available in the API session. Please process it again."
#         )
#
#     question = request.question.strip()
#     if not question:
#         raise HTTPException(status_code=400, detail="Question cannot be empty.")
#
#     try:
#         answer = generate_answer(
#             question=question,
#             history=request.history,
#         )
#         return {"answer": answer}
#
#     except Exception as exc:
#         raise HTTPException(
#             status_code=500,
#             detail=f"Answer generation failed: {exc}"
#         ) from exc


















# @app.post("/process")
# async def process_document(file: UploadFile = File(...)):
#     if not file.filename or not file.filename.lower().endswith(".pdf"):
#         raise HTTPException(status_code=400, detail="Please upload a PDF file.")
#
#     pdf_bytes = await file.read()
#     if not pdf_bytes:
#         raise HTTPException(status_code=400, detail="The uploaded PDF is empty.")
#
#     document_id = hashlib.sha256(pdf_bytes).hexdigest()[:20]
#     pdf_file = io.BytesIO(pdf_bytes)
#     pdf_file.name = file.filename
#
#     try:
#         elements = extract_pdf(pdf_file)
#         if not elements:
#             raise ValueError("No content could be extracted from the PDF.")
#
#         text_chunks = create_recursive_character_chunks(elements)
#         if not text_chunks:
#             raise ValueError("No chunks could be created from the PDF.")
#
#         pdf_file.seek(0)
#         images = extract_images(pdf_file)
#         image_chunks = create_image_chunks(images)
#         chunks = text_chunks + image_chunks
#
#         embeddings = create_embeddings(chunks)
#
#         # Preserve the current app's single-active-document behavior.
#         existing_ids = collection.get()["ids"]
#         if existing_ids:
#             collection.delete(ids=existing_ids)
#
#         store_embeddings(chunks, embeddings)
#
#         DOCUMENT_CHUNKS[document_id] = chunks
#         DOCUMENT_NAMES[document_id] = file.filename
#
#         return {
#             "document_id": document_id,
#             "filename": file.filename,
#             "chunk_count": len(chunks),
#             "chunks": chunks,
#             "message": "PDF processed successfully."
#         }
#     except Exception as exc:
#         raise HTTPException(status_code=500, detail=f"PDF processing failed: {exc}") from exc