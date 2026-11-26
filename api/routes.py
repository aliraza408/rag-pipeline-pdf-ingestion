import io
import uuid
from typing import Any
import traceback
import hashlib
import os

from fastapi import FastAPI, File, HTTPException, UploadFile, Depends
from fastapi.openapi.utils import get_openapi
from pydantic import BaseModel, Field

from rag.ingestion import extract_pdf
from rag.chunking import create_recursive_character_chunks
from rag.embedding import create_embeddings
from rag.chromadb_vector_store import (
    replace_document_embeddings,
    get_document_chunks,
    backup_document_embeddings,
    restore_document_embeddings,
    update_document_metadata,
    delete_document
)
from rag.generation import generate_answer
from rag.image_processing import extract_images, create_image_chunks

from auth.routes import router as auth_router
from auth.dependencies import get_current_user, require_admin

from database.models import User, Document
from database.connection import get_db
from sqlalchemy.orm import Session
from sqlalchemy import func

from datetime import datetime, timezone

app = FastAPI(title="PDF RAG API", version="1.0.0")

app.include_router(auth_router)

DOCUMENT_CHUNKS: dict[str, list[dict[str, Any]]] = {}
DOCUMENT_NAMES: dict[str, str] = {}


class QuestionRequest(BaseModel):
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
                embeddings=embeddings,
                user_id=current_user.id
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
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    # Check document ownership in PostgreSQL
    document = db.query(Document).filter(
        Document.document_id == document_id,
        Document.user_id == current_user.id
    ).first()

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found or you do not have permission to access it."
        )

    # Retrieve chunks from ChromaDB
    chunks = get_document_chunks(
        document_id=document_id,
        user_id=current_user.id
    )

    if not chunks:
        raise HTTPException(
            status_code=404,
            detail="Chunk data is unavailable. Process the PDF again."
        )

    return {
        "document_id": document_id,
        "filename": document.filename,
        "chunk_count": len(chunks),
        "chunks": chunks,
    }


# Admin endpoint: Retrieve chunks from any user's document
@app.get("/admin/documents/{document_id}/chunks")
def get_admin_document_chunks(
    document_id: str,
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    # Find document without restricting ownership
    document = db.query(Document).filter(
        Document.document_id == document_id
    ).first()

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    # Retrieve chunks using the original owner's ID
    chunks = get_document_chunks(
        document_id=document_id,
        user_id=document.user_id
    )

    if not chunks:
        raise HTTPException(
            status_code=404,
            detail="Chunk data is unavailable. Process the PDF again."
        )

    return {
        "document_id": document_id,
        "filename": document.filename,
        "chunk_count": len(chunks),
        "chunks": chunks
    }


#Endpoint that retrieves documents belonging only to the authenticated user
@app.get("/documents/me")
def get_my_documents(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    documents = db.query(Document).filter(
        Document.user_id == current_user.id
    ).order_by(Document.uploaded_at.desc()).all()

    return {
        "total_documents": len(documents),
        "documents": [
            {
                "document_id": document.document_id,
                "filename": document.filename,
                "user_id": document.user_id,
                "total_chunks": document.total_chunks,
                "version": document.version,
                "uploaded_at": document.uploaded_at,
                "updated_at": document.updated_at
            }
            for document in documents
        ]
    }


# Admin endpoint: Retrieve all documents from all users
@app.get("/admin/documents")
def get_all_documents(
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    # Calculate summary metrics
    total_users = db.query(User).filter(
        User.role == "user"
    ).count()

    total_documents = db.query(Document).count()

    total_chunks = db.query(
        func.coalesce(func.sum(Document.total_chunks), 0)
    ).scalar()

    # Retrieve all documents with their owners
    documents = (
        db.query(Document, User)
        .join(User, Document.user_id == User.id)
        .order_by(Document.uploaded_at.desc())
        .all()
    )

    return {
        "total_users": total_users,
        "total_documents": total_documents,
        "total_chunks": total_chunks,
        "documents": [
            {
                "document_id": document.document_id,
                "filename": document.filename,
                "user_id": document.user_id,
                "username": user.username,
                "email": user.email,
                "total_chunks": document.total_chunks,
                "version": document.version,
                "uploaded_at": document.uploaded_at,
                "updated_at": document.updated_at
            }
            for document, user in documents
        ]
    }

@app.post("/ask")
def ask_question(
    request: QuestionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    # Fetch all documents belonging to the logged-in user
    documents = db.query(Document).filter(
        Document.user_id == current_user.id
    ).all()

    # Get document IDs automatically
    document_ids = [
        document.document_id
        for document in documents
    ]

    if not document_ids:
        return {
            "answer": "You haven't uploaded any documents yet.",
            "sections": []
        }

    try:
        result = generate_answer(
            question=question,
            document_ids=document_ids,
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


@app.put("/admin/documents/{document_id}")
async def update_document(
    document_id: str,
    file: UploadFile = File(...),
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    # Find the existing document
    existing_document = db.query(Document).filter(
        Document.document_id == document_id
    ).first()

    if existing_document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    # Validate uploaded file
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    # Read PDF content
    pdf_bytes = await file.read()
    # print("Uploaded filename:", file.filename)
    # print("Uploaded file size:", len(pdf_bytes))
    # print("Uploaded bytes:", repr(pdf_bytes))

    if not pdf_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded PDF is empty."
        )

    # Calculate SHA-256 hash of uploaded PDF
    new_hash = hashlib.sha256(pdf_bytes).hexdigest()
    print("Uploaded PDF hash:", new_hash)

    # Determine document ID and original ownership

    # Always preserve the existing document ID and owner
    target_document_id = existing_document.document_id
    target_user_id = existing_document.user_id

    # Check whether the PDF content has changed
    if new_hash == existing_document.document_hash:
        if file.filename == existing_document.filename:
            return {
                "message": "Document content is unchanged. No update required.",
                "document_id": existing_document.document_id,
                "version": existing_document.version
            }

        # Only the filename has changed
        metadata_backup = None
        chromadb_metadata_updated = False

        try:
            # Backup existing ChromaDB chunks
            metadata_backup = backup_document_embeddings(
                document_id=target_document_id,
                user_id=target_user_id
            )

            if not metadata_backup or not metadata_backup.get("ids"):
                raise HTTPException(
                    status_code=409,
                    detail="Document chunks not found in ChromaDB."
                )

            # Update filename in ChromaDB metadata
            chromadb_metadata_updated = True

            update_document_metadata(
                document_id=target_document_id,
                user_id=target_user_id,
                filename=file.filename
            )

            # Update filename in PostgreSQL
            existing_document.filename = file.filename

            db.commit()
            db.refresh(existing_document)

            return {
                "message": "Document filename updated successfully.",
                "document_id": existing_document.document_id,
                "filename": existing_document.filename,
                "version": existing_document.version
            }

        except Exception as e:
            db.rollback()

            if chromadb_metadata_updated and metadata_backup:
                try:
                    restore_document_embeddings(
                        document_id=target_document_id,
                        user_id=target_user_id,
                        backup=metadata_backup
                    )
                except Exception as restore_error:
                    print("CRITICAL: Filename metadata restoration failed!")
                    print("Original error:", str(e))
                    print("Restore error:", str(restore_error))

            if isinstance(e, HTTPException):
                raise

            raise HTTPException(
                status_code=500,
                detail=f"Filename update failed: {str(e)}"
            )

    print("Existing document update required.")
    print("Target document ID:", target_document_id)
    print("Original document owner:", target_user_id)
    print("New filename:", file.filename)

    # print("Target document ID:", target_document_id)
    # print("Target owner ID:", target_user_id)
    # print("Is new document:", is_new_document)


    # Prepare PDF for ingestion
    pdf_file = io.BytesIO(pdf_bytes)
    pdf_file.name = file.filename

    # Extract PDF content
    try:
        elements = extract_pdf(pdf_file)

        if not elements:
            raise ValueError("No content could be extracted from the PDF.")

        print("PDF elements extracted:", len(elements))


        # Create text chunks
        text_chunks = create_recursive_character_chunks(elements)

        if not text_chunks:
            raise ValueError("No chunks could be created from the PDF.")

        # Extract images
        pdf_file.seek(0)
        images = extract_images(pdf_file, target_document_id)

        # Create image chunks
        image_chunks = create_image_chunks(images)

        # Combine text and image chunks
        chunks = text_chunks + image_chunks


        # Add document-level metadata and unique chunk IDs
        for index, chunk in enumerate(chunks):
            chunk["chunk_id"] = f"{target_document_id}_{index}"

            metadata = chunk.setdefault("metadata", {})
            metadata["document_id"] = target_document_id
            metadata["filename"] = file.filename
            metadata["document_hash"] = new_hash
            metadata["user_id"] = str(target_user_id)

        # Generate embeddings
        embeddings = create_embeddings(chunks)
        print("Total embeddings generated:", len(embeddings))


        print("Text chunks:", len(text_chunks))
        print("Image chunks:", len(image_chunks))
        print("Total chunks:", len(chunks))

        # Step 1: Create a backup of the existing ChromaDB chunks
        backup = backup_document_embeddings(
            document_id=target_document_id,
            user_id=target_user_id
        )

        # Ensure the original document chunks exist before updating
        if not backup or not backup.get("ids"):
            raise HTTPException(
                status_code=409,
                detail="Existing document chunks were not found in ChromaDB. Update cancelled."
            )

        # Step 2: Track whether a ChromaDB replacement has started
        # Set this before calling replace_document_embeddings because
        # that function could fail after partially modifying ChromaDB.
        chromadb_update_started = False

        try:

            # Step 3: Replace the existing ChromaDB embeddings
            chromadb_update_started = True

            replace_document_embeddings(
                document_id=target_document_id,
                chunks=chunks,
                embeddings=embeddings,
                user_id=target_user_id
            )

            # Step 4: Update PostgreSQL document information
            existing_document.filename = file.filename
            existing_document.document_hash = new_hash
            existing_document.total_chunks = len(chunks)
            existing_document.version += 1

            # Step 5: Commit PostgreSQL changes
            db.commit()
            db.refresh(existing_document)

            return {
                "message": "Document updated successfully.",
                "document_id": existing_document.document_id,
                "filename": existing_document.filename,
                "total_chunks": existing_document.total_chunks,
                "version": existing_document.version
            }


        except Exception as e:

            # Step 6: Roll back PostgreSQL changes
            db.rollback()

            # Step 7: Restore original ChromaDB data if replacement started
            if chromadb_update_started:

                try:
                    restore_document_embeddings(
                        document_id=target_document_id,
                        user_id=target_user_id,
                        backup=backup
                    )

                except Exception as restore_error:
                    print("CRITICAL: ChromaDB restoration failed!")
                    print("Original error:", str(e))
                    print("Restore error:", str(restore_error))

            # Step 8: Return the error
            if isinstance(e, HTTPException):
                raise e

            raise HTTPException(
                status_code=500,
                detail="Document update failed. PostgreSQL rollback was attempted and ChromaDB restoration was attempted."
            )

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {exc}"
        ) from exc


@app.delete("/admin/documents/{document_id}")
async def delete_document_endpoint(
    document_id: str,
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    # Find the document in PostgreSQL
    existing_document = db.query(Document).filter(
        Document.document_id == document_id
    ).first()

    if existing_document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )


    # Get the original document owner
    target_user_id = existing_document.user_id

    # Preserve filename before deleting the database record
    target_filename = existing_document.filename

    print("Document ID:", document_id)
    print("Original document owner:", target_user_id)
    print("Admin performing deletion:", current_user.id)


    # Step 3: Back up existing ChromaDB data
    backup = backup_document_embeddings(
        document_id=document_id,
        user_id=target_user_id
    )

    print("ChromaDB backup completed.")
    print("Backed-up chunks:", len(backup.get("ids", [])))


    # Step 4: Delete document chunks from ChromaDB
    chromadb_delete_started = False

    try:
        # Set this before deletion because deletion could partially succeed
        chromadb_delete_started = True

        deleted_chunks = delete_document(
            document_id=document_id,
            user_id=target_user_id
        )

        print("Deleted ChromaDB chunks:", deleted_chunks)

    except Exception as e:
        # Restore original ChromaDB data if deletion fails
        if chromadb_delete_started and backup and backup.get("ids"):
            try:
                restore_document_embeddings(
                    document_id=document_id,
                    user_id=target_user_id,
                    backup=backup
                )
                print("ChromaDB data restored successfully.")

            except Exception as restore_error:
                print("CRITICAL: ChromaDB restoration failed!")
                print("Original error:", str(e))
                print("Restore error:", str(restore_error))

        raise HTTPException(
            status_code=500,
            detail="ChromaDB deletion failed. Restoration was attempted."
        )


    # Step 5: Delete document record from PostgreSQL
    try:
        db.delete(existing_document)
        db.commit()

        print("Document deleted successfully from PostgreSQL.")

    except Exception as e:
        # Roll back PostgreSQL transaction
        db.rollback()

        # Restore ChromaDB data if PostgreSQL deletion fails
        if backup and backup.get("ids"):
            try:
                restore_document_embeddings(
                    document_id=document_id,
                    user_id=target_user_id,
                    backup=backup
                )
                print("ChromaDB data restored successfully.")

            except Exception as restore_error:
                print("CRITICAL: ChromaDB restoration failed!")
                print("Original error:", str(e))
                print("Restore error:", str(restore_error))

        raise HTTPException(
            status_code=500,
            detail="PostgreSQL deletion failed. Rollback and ChromaDB restoration were attempted."
        )


    # Step 6: Clear document data from application caches
    DOCUMENT_CHUNKS.pop(document_id, None)
    DOCUMENT_NAMES.pop(document_id, None)

    print("Document removed from application caches.")


    # Step 7: Return successful deletion response
    return {
        "message": "Document deleted successfully.",
        "document_id": document_id,
        "filename": target_filename,
        "deleted_chunks": deleted_chunks
    }


@app.get("/admin/test")
def admin_test(
    current_user: User = Depends(require_admin)
):
    return {
        "message": "Admin access granted.",
        "username": current_user.username,
        "role": current_user.role
    }


def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema

    openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        routes=app.routes,
    )

    schemas = openapi_schema.get("components", {}).get("schemas", {})

    for schema in schemas.values():
        properties = schema.get("properties", {})

        for prop in properties.values():

            # Handle a single uploaded file
            if prop.get("contentMediaType") == "application/octet-stream":
                prop["format"] = "binary"

            # Handle multiple uploaded files
            items = prop.get("items", {})
            if items.get("contentMediaType") == "application/octet-stream":
                items["format"] = "binary"

    app.openapi_schema = openapi_schema
    return app.openapi_schema


app.openapi = custom_openapi
