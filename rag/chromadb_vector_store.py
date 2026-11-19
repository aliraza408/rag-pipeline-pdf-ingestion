import chromadb

client = chromadb.PersistentClient(path="../data/chroma_data")

collection = client.get_or_create_collection(
    name="pdf_huggingface_embeddings_collection"
)

#store the new chunks successfully before deleting any old chunks that are no longer needed
def replace_document_embeddings(document_id, chunks, embeddings):
    """Replace a document's chunks without affecting other documents."""

    existing_ids = collection.get(
        where={"document_id": document_id}
    )["ids"]

    # Store or update the new chunks first.
    store_embeddings(chunks, embeddings)

    new_ids = {chunk["chunk_id"] for chunk in chunks}

    # Delete only old chunks that are no longer present.
    stale_ids = [
        chunk_id for chunk_id in existing_ids
        if chunk_id not in new_ids
    ]

    if stale_ids:
        collection.delete(ids=stale_ids)

    print(f"Document replaced successfully: {document_id}")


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























# import chromadb
#
# # Create local database client
# client = chromadb.PersistentClient(
#     path="./chroma_data"
# )
#
# # Create or access a collection
# collection = client.get_or_create_collection(
#     name="pdf_huggingface_embeddings_collection"
# )
# #debug
# def clear_collection():
#     """Delete all records from the current collection."""
#     record_ids = collection.get()["ids"]
#
#     if record_ids:
#         collection.delete(ids=record_ids)
#
#     print(f"Cleared collection: {collection.name}")
#
#
# # Store chunks and their embeddings
# def store_embeddings(chunks, embeddings):
#     ids = [chunk["chunk_id"] for chunk in chunks]
#
#     documents = [chunk["content"] for chunk in chunks]
#
#     metadatas = [chunk["metadata"] for chunk in chunks]
#
#     collection.upsert(
#         ids=ids,
#         documents=documents,
#         embeddings=embeddings,
#         metadatas=metadatas
#     )
#
#     print("Total records in database:", collection.count())
#     print("Chunks and embeddings stored in ChromaDB successfully!")






















#
# import chromadb
#
# # Create local database client
# client = chromadb.PersistentClient(
#     path="./chroma_data"
# )
#
# # Create or access a collection
# collection = client.get_or_create_collection(
#     name="pdf_huggingface_embeddings_collection"
# )
#
#
# # Store chunks and their embeddings
# def store_embeddings(chunks, embeddings):
#     ids = [f"chunk_{i}" for i in range(len(chunks))]
#
#     metadatas = [
#         {"chunk_number": i + 1}
#         for i in range(len(chunks))
#     ]
#
#     collection.upsert(
#         ids=ids,
#         documents=chunks,
#         embeddings=embeddings,
#         metadatas=metadatas
#     )
#
#     print("Total records in database:", collection.count())
#     print("Chunks and embeddings stored in ChromaDB successfully!")
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
#
