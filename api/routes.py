import io
import uuid
from typing import Any, Literal
import traceback
import hashlib
import os

from fastapi import FastAPI, File, HTTPException, UploadFile, Depends
from fastapi.openapi.utils import get_openapi
from pydantic import BaseModel, Field

from rag.ingestion import extract_pdf
from rag.chunking import create_recursive_character_chunks
from rag.embedding import create_embeddings

from rag.weaviate_vector_store import (
    store_embeddings,
    get_document_chunks as get_weaviate_document_chunks,
    backup_document_embeddings as backup_weaviate_document_embeddings,
    restore_document_embeddings as restore_weaviate_document_embeddings,
    update_document_metadata as update_weaviate_document_metadata,
    replace_document_embeddings as replace_weaviate_document_embeddings,
    delete_document as delete_weaviate_document
)
from rag.generation import generate_answer
from rag.image_processing import extract_images, create_image_chunks

from auth.routes import router as auth_router
from auth.dependencies import get_current_user, require_admin

from database.models import User, Document, Organization
from database.connection import get_db
from sqlalchemy.orm import Session
from sqlalchemy import func

from datetime import datetime, timezone

from organization.routes import router as organization_router

app = FastAPI(title="PDF RAG API", version="1.0.0")

app.include_router(auth_router)
app.include_router(organization_router)

DOCUMENT_CHUNKS: dict[str, list[dict[str, Any]]] = {}
DOCUMENT_NAMES: dict[str, str] = {}


class QuestionRequest(BaseModel):
    question: str
    history: list[dict[str, str]] = Field(default_factory=list)
    n_results: int = 5
    search_type: Literal["semantic", "bm25", "hybrid"] = "hybrid"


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
            Document.organization_id == current_user.organization_id,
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

                # First, retrieve chunks from Weaviate
                existing_chunks = get_weaviate_document_chunks(
                    document_id=existing_document.document_id,
                    user_id=current_user.id,
                    organization_id=current_user.organization_id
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

        # Track storage and database transaction status
        weaviate_storage_started = False
        postgres_committed = False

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
                metadata["organization_id"] = str(current_user.organization_id)

            embeddings = create_embeddings(chunks)

            # Store new document chunks in Weaviate
            weaviate_storage_started = True

            store_embeddings(
                chunks=chunks,
                embeddings=embeddings,
                organization_id=current_user.organization_id
            )

            # Create a new document record in PostgreSQL
            new_document = Document(
                document_id=document_id,
                filename=file.filename,
                user_id=current_user.id,
                organization_id=current_user.organization_id,
                total_chunks=len(chunks),
                document_hash=document_hash,
                version=1
            )

            db.add(new_document)
            db.commit()

            # PostgreSQL successfully saved the document
            postgres_committed = True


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

            # Remove Weaviate chunks if PostgreSQL did not commit

            if weaviate_storage_started and not postgres_committed:

                try:

                    deleted_chunks = delete_weaviate_document(

                        document_id=document_id,

                        user_id=current_user.id,

                        organization_id=current_user.organization_id

                    )

                    print(

                        f"Cleanup completed: {deleted_chunks} "

                        f"Weaviate chunks deleted for {document_id}"

                    )


                except Exception as cleanup_error:

                    print("CRITICAL: Weaviate cleanup failed!")

                    print("Original error:", str(exc))

                    print("Cleanup error:", str(cleanup_error))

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
    # Step 1: Verify document ownership and organization in PostgreSQL
    document = db.query(Document).filter(
        Document.document_id == document_id,
        Document.user_id == current_user.id,
        Document.organization_id == current_user.organization_id
    ).first()

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found or you do not have permission to access it."
        )

    # Step 2: Retrieve chunks from the user's Weaviate tenant
    chunks = get_weaviate_document_chunks(
        document_id=document_id,
        user_id=current_user.id,
        organization_id=current_user.organization_id
    )


    # Step 4: Handle unavailable chunk data
    if not chunks:
        raise HTTPException(
            status_code=404,
            detail="Chunk data is unavailable. Process the PDF again."
        )

    # Step 5: Return document chunks
    return {
        "document_id": document_id,
        "filename": document.filename,
        "chunk_count": len(chunks),
        "chunks": chunks
    }



# Admin endpoint: Retrieve chunks from any user's document
# within the Admin's organization

@app.get("/admin/documents/{document_id}/chunks")
def get_admin_document_chunks(
    document_id: str,
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    # Step 1: Find the document within the Admin's organization
    document = db.query(Document).filter(
        Document.document_id == document_id,
        Document.organization_id == current_user.organization_id
    ).first()

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    # Step 2: Retrieve chunks from the Admin's Weaviate tenant
    chunks = get_weaviate_document_chunks(
        document_id=document_id,
        user_id=document.user_id,
        organization_id=current_user.organization_id
    )


    # Step 4: Handle unavailable chunks
    if not chunks:
        raise HTTPException(
            status_code=404,
            detail="Chunk data is unavailable. Process the PDF again."
        )

    # Step 5: Return document information and chunks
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
        Document.user_id == current_user.id,
        Document.organization_id == current_user.organization_id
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



# Admin endpoint: Retrieve documents belonging to the Admin's organization
@app.get("/admin/documents")
def get_all_documents(
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    organization_id = current_user.organization_id

    # Count regular users in the Admin's organization
    total_users = db.query(User).filter(
        User.organization_id == organization_id,
        User.role == "user"
    ).count()

    # Count documents in the Admin's organization
    total_documents = db.query(Document).filter(
        Document.organization_id == organization_id
    ).count()

    # Calculate total chunks for this organization
    total_chunks = db.query(
        func.coalesce(func.sum(Document.total_chunks), 0)
    ).filter(
        Document.organization_id == organization_id
    ).scalar()

    # Retrieve documents belonging only to this organization
    documents = (
        db.query(Document, User)
        .join(User, Document.user_id == User.id)
        .filter(
            Document.organization_id == organization_id
        )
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


# Admin endpoint: Retrieve all users in the Admin's organization
@app.get("/admin/users")
def get_organization_users(
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    organization_id = current_user.organization_id

    users = (
        db.query(
            User.id.label("user_id"),
            User.username,
            User.email,
            User.role,
            func.count(Document.document_id).label("total_documents"),
            func.coalesce(
                func.sum(Document.total_chunks), 0
            ).label("total_chunks")
        )
        .outerjoin(
            Document,
            (Document.user_id == User.id) &
            (Document.organization_id == organization_id)
        )
        .filter(
            User.organization_id == organization_id
        )
        .group_by(
            User.id,
            User.username,
            User.email,
            User.role
        )
        .order_by(User.id.asc())
        .all()
    )

    return {
        "total_users": len(users),
        "users": [
            {
                "user_id": user.user_id,
                "username": user.username,
                "email": user.email,
                "role": user.role,
                "total_documents": user.total_documents,
                "total_chunks": user.total_chunks
            }
            for user in users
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

    # Fetch documents according to the user's role
    if current_user.role.lower() == "admin":
        # Admin can access all documents within their organization
        documents = db.query(Document).filter(
            Document.organization_id == current_user.organization_id
        ).all()

    else:
        # Regular users can access only their own documents within their organization
        documents = db.query(Document).filter(
            Document.user_id == current_user.id,
            Document.organization_id == current_user.organization_id
        ).all()

    # Get authorized document IDs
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
            organization_id=current_user.organization_id,
            user_role=current_user.role,
            history=request.history,
            n_results=request.n_results,
            search_type=request.search_type
        )

        # Get organization name from PostgreSQL
        organization = db.query(Organization).filter(
            Organization.id == current_user.organization_id
        ).first()

        organization_name = (
            organization.name if organization else "N/A"
        )

        # Add organization information to every source
        sections = result["sections"]

        for section in sections:
            sources = section.get("sources", [])

            for source in sources:
                source["organization_id"] = current_user.organization_id
                source["organization_name"] = organization_name

        # Collect user IDs from the retrieved sources
        source_user_ids = {
            int(source["user_id"])
            for section in result["sections"]
            for source in section.get("sources", [])
            if source.get("user_id") is not None
        }

        # Retrieve usernames from PostgreSQL
        users = []

        if source_user_ids:
            users = db.query(User.id, User.username).filter(
                User.id.in_(source_user_ids),
                User.organization_id == current_user.organization_id
            ).all()

        # Create a user ID -> username mapping
        username_map = {
            str(user.id): user.username
            for user in users
        }

        # Add username to each source
        for section in result["sections"]:
            for source in section.get("sources", []):
                user_id = source.get("user_id")

                source["username"] = username_map.get(
                    str(user_id),
                    "Unknown"
                )


        return {
            "answer": result["answer"],
            "sections": sections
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
    # Find the existing document within the Admin's organization
    existing_document = db.query(Document).filter(
        Document.document_id == document_id,
        Document.organization_id == current_user.organization_id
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
        weaviate_metadata_update_started = False

        try:
            # Step 1: Back up existing Weaviate chunks and vectors
            metadata_backup = backup_weaviate_document_embeddings(
                document_id=target_document_id,
                user_id=target_user_id,
                organization_id=existing_document.organization_id
            )

            # Ensure existing chunks were found
            if not metadata_backup:
                raise HTTPException(
                    status_code=409,
                    detail="Document chunks not found in Weaviate."
                )

            # Step 2: Update filename in Weaviate
            weaviate_metadata_update_started = True

            updated_count = update_weaviate_document_metadata(
                document_id=target_document_id,
                user_id=target_user_id,
                organization_id=existing_document.organization_id,
                filename=file.filename
            )

            # Ensure all backed-up chunks were updated
            if updated_count != len(metadata_backup):
                raise RuntimeError(
                    f"Filename update incomplete. "
                    f"Expected {len(metadata_backup)} chunks, "
                    f"but updated {updated_count}."
                )

            # Step 3: Update filename in PostgreSQL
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
            # Step 4: Roll back PostgreSQL changes
            db.rollback()

            # Step 5: Restore original Weaviate data if update started
            if weaviate_metadata_update_started and metadata_backup:
                try:
                    restore_weaviate_document_embeddings(
                        document_id=target_document_id,
                        user_id=target_user_id,
                        organization_id=existing_document.organization_id,
                        backup=metadata_backup
                    )

                    print(
                        "Original Weaviate document data restored successfully."
                    )

                except Exception as restore_error:
                    print("CRITICAL: Weaviate restoration failed!")
                    print("Original error:", str(e))
                    print("Restore error:", str(restore_error))

            if isinstance(e, HTTPException):
                raise

            raise HTTPException(
                status_code=500,
                detail=f"Filename update failed: {str(e)}"
            ) from e


    print("Existing document update required.")
    print("Target document ID:", target_document_id)
    print("Original document owner:", target_user_id)
    print("New filename:", file.filename)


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
            metadata["organization_id"] = str(existing_document.organization_id)

        # Generate embeddings
        embeddings = create_embeddings(chunks)
        print("Total embeddings generated:", len(embeddings))


        print("Text chunks:", len(text_chunks))
        print("Image chunks:", len(image_chunks))
        print("Total chunks:", len(chunks))


        # Step 1: Back up existing Weaviate chunks and vectors
        backup = backup_weaviate_document_embeddings(
            document_id=target_document_id,
            user_id=target_user_id,
            organization_id=existing_document.organization_id
        )

        # Ensure the original document chunks exist
        if not backup:
            raise HTTPException(
                status_code=409,
                detail="Existing document chunks were not found in Weaviate. Update cancelled."
            )

        # Step 2: Track whether Weaviate replacement has started
        weaviate_update_started = False

        try:
            # Step 3: Replace existing Weaviate embeddings
            weaviate_update_started = True

            replace_weaviate_document_embeddings(
                document_id=target_document_id,
                chunks=chunks,
                embeddings=embeddings,
                user_id=target_user_id,
                organization_id=existing_document.organization_id
            )

            # Step 4: Update PostgreSQL document information
            existing_document.filename = file.filename
            existing_document.document_hash = new_hash
            existing_document.total_chunks = len(chunks)
            existing_document.version += 1

            # Step 5: Commit PostgreSQL changes
            db.commit()
            db.refresh(existing_document)

            # Update application caches
            DOCUMENT_CHUNKS.pop(target_document_id, None)
            DOCUMENT_NAMES[target_document_id] = file.filename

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

            # Step 7: Restore original Weaviate data
            if weaviate_update_started:
                try:
                    restore_weaviate_document_embeddings(
                        document_id=target_document_id,
                        user_id=target_user_id,
                        organization_id=existing_document.organization_id,
                        backup=backup
                    )

                    print("Original Weaviate data restored successfully.")

                except Exception as restore_error:
                    print("CRITICAL: Weaviate restoration failed!")
                    print("Original error:", str(e))
                    print("Restore error:", str(restore_error))

            # Step 8: Return the error
            if isinstance(e, HTTPException):
                raise

            raise HTTPException(
                status_code=500,
                detail=(
                    "Document update failed. "
                    "PostgreSQL rollback was attempted and "
                    "Weaviate restoration was attempted."
                )
            ) from e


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
    # Step 1: Find the document within the Admin's organization
    existing_document = db.query(Document).filter(
        Document.document_id == document_id,
        Document.organization_id == current_user.organization_id
    ).first()

    if existing_document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    # Step 2: Get the original document owner and filename
    target_user_id = existing_document.user_id
    target_organization_id = existing_document.organization_id
    target_filename = existing_document.filename

    print("Document ID:", document_id)
    print("Original document owner:", target_user_id)
    print("Admin performing deletion:", current_user.id)

    # Step 3: Back up existing Weaviate data
    backup = backup_weaviate_document_embeddings(
        document_id=document_id,
        user_id=target_user_id,
        organization_id=target_organization_id
    )

    # Ensure the original chunks exist
    if not backup:
        raise HTTPException(
            status_code=409,
            detail="Document chunks were not found in Weaviate. Deletion cancelled."
        )

    print("Weaviate backup completed.")
    print("Backed-up chunks:", len(backup))

    # Step 4: Delete document chunks from Weaviate
    weaviate_delete_started = False

    try:
        # Set this before deletion because deletion could partially succeed
        weaviate_delete_started = True

        deleted_chunks = delete_weaviate_document(
            document_id=document_id,
            user_id=target_user_id,
            organization_id=target_organization_id
        )

        print("Deleted Weaviate chunks:", deleted_chunks)

        # Verify that all backed-up chunks were deleted
        if deleted_chunks != len(backup):
            raise RuntimeError(
                f"Incomplete Weaviate deletion. "
                f"Expected {len(backup)} chunks, "
                f"but deleted {deleted_chunks}."
            )

    except Exception as e:
        # Restore original Weaviate data if deletion fails
        if weaviate_delete_started:
            try:
                restore_weaviate_document_embeddings(
                    document_id=document_id,
                    user_id=target_user_id,
                    organization_id=target_organization_id,
                    backup=backup
                )

                print("Weaviate data restored successfully.")

            except Exception as restore_error:
                print("CRITICAL: Weaviate restoration failed!")
                print("Original error:", str(e))
                print("Restore error:", str(restore_error))

        raise HTTPException(
            status_code=500,
            detail="Weaviate deletion failed. Restoration was attempted."
        ) from e

    # Step 5: Delete document record from PostgreSQL
    try:
        db.delete(existing_document)
        db.commit()

        print("Document deleted successfully from PostgreSQL.")

    except Exception as e:
        # Roll back PostgreSQL transaction
        db.rollback()

        # Restore Weaviate data if PostgreSQL deletion fails
        try:
            restore_weaviate_document_embeddings(
                document_id=document_id,
                user_id=target_user_id,
                organization_id=target_organization_id,
                backup=backup
            )

            print("Weaviate data restored successfully.")

        except Exception as restore_error:
            print("CRITICAL: Weaviate restoration failed!")
            print("Original error:", str(e))
            print("Restore error:", str(restore_error))

        raise HTTPException(
            status_code=500,
            detail=(
                "PostgreSQL deletion failed. "
                "Rollback and Weaviate restoration were attempted."
            )
        ) from e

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
