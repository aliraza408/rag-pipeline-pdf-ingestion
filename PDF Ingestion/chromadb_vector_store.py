import chromadb

client = chromadb.PersistentClient(path="./chroma_data")

collection = client.get_or_create_collection(
    name="pdf_huggingface_embeddings_collection"
)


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
