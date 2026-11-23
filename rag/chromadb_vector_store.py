import chromadb
import os


# client = chromadb.PersistentClient(path="../data/chroma_data")

# Get the directory containing this Python file
RAG_DIR = os.path.dirname(os.path.abspath(__file__))

# Move from rag/ to the project root
PROJECT_ROOT = os.path.dirname(RAG_DIR)

# Build the absolute ChromaDB path
CHROMA_DB_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "chroma_data"
)

print("RAG directory:", RAG_DIR)
print("Project root:", PROJECT_ROOT)
print("Resolved ChromaDB path:", CHROMA_DB_PATH)

client = chromadb.PersistentClient(
    path=CHROMA_DB_PATH
)
#test
print("API working directory:", os.getcwd())
print("API ChromaDB path:", CHROMA_DB_PATH)

collection = client.get_or_create_collection(
    name="pdf_huggingface_embeddings_collection"
)


def backup_document_embeddings(document_id, user_id):

    backup = collection.get(
        where={
            "$and": [
                {"document_id": document_id},
                {"user_id": str(user_id)}
            ]
        },
        include=["documents", "metadatas", "embeddings"]
    )

    print("\n========== DOCUMENT BACKUP ==========")
    print("Document ID:", document_id)
    print("User ID:", user_id)
    print("Backed-up chunks:", len(backup["ids"]))
    print("====================================\n")

    return backup



def restore_document_embeddings(document_id, user_id, backup):

    # Get the current chunks for this document
    current_ids = collection.get(
        where={
            "$and": [
                {"document_id": document_id},
                {"user_id": str(user_id)}
            ]
        }
    )["ids"]

    backup_ids = backup["ids"]

    # Remove newly created chunks that were not in the backup
    extra_ids = [
        chunk_id for chunk_id in current_ids
        if chunk_id not in backup_ids
    ]

    if extra_ids:
        collection.delete(ids=extra_ids)

    # Restore original chunks if a backup exists
    if backup_ids:
        embeddings = backup["embeddings"]

        if hasattr(embeddings, "tolist"):
            embeddings = embeddings.tolist()

        collection.upsert(
            ids=backup_ids,
            documents=backup["documents"],
            metadatas=backup["metadatas"],
            embeddings=embeddings
        )

    print("\n========== DOCUMENT RESTORE ==========")
    print("Document ID:", document_id)
    print("Restored chunks:", len(backup_ids))
    print("Removed extra chunks:", len(extra_ids))
    print("=====================================\n")


def update_document_metadata(document_id, user_id, filename):

    # Find all chunks belonging to this user's document
    results = collection.get(
        where={
            "$and": [
                {"document_id": document_id},
                {"user_id": str(user_id)}
            ]
        },
        include=["metadatas"]
    )

    if not results["ids"]:
        raise ValueError("Document chunks not found in ChromaDB.")

    # Update filename in each chunk's metadata
    updated_metadatas = []

    for metadata in results["metadatas"]:
        metadata["filename"] = filename
        updated_metadatas.append(metadata)

    # Update metadata in ChromaDB
    collection.update(
        ids=results["ids"],
        metadatas=updated_metadatas
    )

    print("\n========== METADATA UPDATE ==========")
    print("Document ID:", document_id)
    print("User ID:", user_id)
    print("Updated filename:", filename)
    print("Updated chunks:", len(results["ids"]))
    print("=====================================\n")

    
#store the new chunks successfully before deleting any old chunks that are no longer needed
def replace_document_embeddings(document_id, chunks, embeddings, user_id):

    print("\n========== CHROMADB DEBUG ==========")
    print("Document ID:", document_id)
    print("User ID:", user_id)
    print("Incoming chunks:", len(chunks))
    print("First chunk metadata:", chunks[0]["metadata"] if chunks else None)
    print("Records before storage:", collection.count())

    existing_ids = collection.get(
        where={
            "$and": [
                {"document_id": document_id},
                {"user_id": str(user_id)}
            ]
        }
    )["ids"]

    store_embeddings(chunks, embeddings)

    print("DEBUG: replace_document_embeddings is executing")

    check_results = collection.get(
        where={"document_id": document_id},
        include=["metadatas"]
    )

    print("\n========== DOCUMENT STORAGE CHECK ==========")
    print("Document ID being checked:", document_id)
    print("Matching records:", len(check_results["ids"]))
    print("Matching IDs:", check_results["ids"])
    print("Matching metadata:", check_results["metadatas"])
    print("============================================\n")


    print("Records after storage:", collection.count())

    user_results = collection.get(
        where={"user_id": str(user_id)},
        include=["metadatas"]
    )

    print("Records for this user:", len(user_results["ids"]))
    print("Stored metadata:", user_results["metadatas"][:3])
    print("====================================\n")

    new_ids = {chunk["chunk_id"] for chunk in chunks}

    stale_ids = [
        chunk_id for chunk_id in existing_ids
        if chunk_id not in new_ids
    ]

    if stale_ids:
        collection.delete(ids=stale_ids)

    print(f"Document replaced successfully: {document_id}")

# def replace_document_embeddings(document_id, chunks, embeddings, user_id):
#     """Replace a user's document chunks without affecting other documents."""
#
#     existing_ids = collection.get(
#         where={
#             "$and": [
#                 {"document_id": document_id},
#                 {"user_id": str(user_id)}
#             ]
#         }
#     )["ids"]
#
#     # Store or update the new chunks
#     store_embeddings(chunks, embeddings)
#
#     new_ids = {chunk["chunk_id"] for chunk in chunks}
#
#     # Delete old chunks that are no longer present
#     stale_ids = [
#         chunk_id for chunk_id in existing_ids
#         if chunk_id not in new_ids
#     ]
#
#     if stale_ids:
#         collection.delete(ids=stale_ids)
#
#     print(f"Document replaced successfully: {document_id}")


def store_embeddings(chunks, embeddings):
    ids = [chunk["chunk_id"] for chunk in chunks]
    documents = [chunk["content"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    print("Total records in database:", collection.count())
    print("Chunks and embeddings stored in ChromaDB successfully!")


def get_document_chunks(document_id, user_id):
    """Retrieve all chunks belonging to a specific user's document."""

    results = collection.get(
        where={
            "$and": [
                {"document_id": document_id},
                {"user_id": str(user_id)}
            ]
        },
        include=["documents", "metadatas"]
    )

    chunks = []

    for i, chunk_id in enumerate(results["ids"]):
        chunks.append({
            "chunk_id": chunk_id,
            "content": results["documents"][i],
            "metadata": results["metadatas"][i]
        })

    return chunks


def delete_document(document_id):
    """Delete all chunks belonging to one document."""

    collection.delete(
        where={"document_id": document_id}
    )

    print(f"Previous records deleted for document: {document_id}")


def clear_collection():
    """Delete all records from the current collection."""

    record_ids = collection.get()["ids"]

    if record_ids:
        collection.delete(ids=record_ids)

    print(f"Cleared collection: {collection.name}")


# print("\n========== COLLECTION DIAGNOSTIC ==========")
#
# print("Module file:", __file__)
# print("Current working directory:", os.getcwd())
# print("Resolved ChromaDB path:", CHROMA_DB_PATH)
#
# print("Collection name:", collection.name)
# print("Total records:", collection.count())
#
# document_results = collection.get(
#     where={"document_id": "55c8b96b-2947-574f-850f-47d705cec413"},
#     include=["metadatas"]
# )
#
# print("Document records:", len(document_results["ids"]))
# print("Document IDs:", document_results["ids"])
#
# print("===========================================\n")
print("\n========== FINAL DATABASE CHECK ==========")

print("Actual database path:", CHROMA_DB_PATH)
print("Collection name:", collection.name)
print("Total records:", collection.count())

document_id = "55c8b96b-2947-574f-850f-47d705cec413"

results = collection.get(
    where={"document_id": document_id},
    include=["metadatas"]
)

print("New PDF records:", len(results["ids"]))
print("New PDF chunk IDs:", results["ids"])

print("==========================================")