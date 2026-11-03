from sentence_transformers import SentenceTransformer
from chromadb_vector_store import collection

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def retrieve_chunks(question, n_results=5):
    total_chunks = collection.count()

    if total_chunks == 0:
        return {
            "documents": [[]],
            "metadatas": [[]]
        }

    query_embedding = model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, total_chunks),
        include=["documents", "metadatas"]
    )

    retrieved_chunks = list(zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0]
    ))

    table_ids = {
        metadata.get("table_id")
        for metadata in results["metadatas"][0]
        if metadata
        and metadata.get("content_type") == "table"
        and metadata.get("table_id")
    }

    for table_id in table_ids:
        table_results = collection.get(
            where={"table_id": table_id},
            include=["documents", "metadatas"]
        )

        retrieved_chunks.extend(zip(
            table_results["ids"],
            table_results["documents"],
            table_results["metadatas"]
        ))

    unique_chunks = []
    seen_ids = set()

    for chunk_id, document, metadata in retrieved_chunks:
        if chunk_id not in seen_ids:
            seen_ids.add(chunk_id)
            unique_chunks.append((document, metadata))

    #debugg code
    print("\n".join(document for document, _ in unique_chunks))

    print("\nMetadatas are")
    for document, metadata in unique_chunks:
        print(metadata)

    return {
        "documents": [[document for document, _ in unique_chunks]],
        "metadatas": [[metadata for _, metadata in unique_chunks]]
    }


if __name__ == "__main__":
    retrieve_chunks(
        "Recommended Catch-up Immunization Schedule for Children and Adolescents Who Start Late or Who Are More than 1 Month Behind",
        n_results=20
    )























# from sentence_transformers import SentenceTransformer
# from chromadb_vector_store import collection
#
# model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
#
#
# def retrieve_chunks(question, n_results=5):
#     total_chunks = collection.count()
#
#     if total_chunks == 0:
#         print("No chunks found")
#         return None
#
#     query_embedding = model.encode(question).tolist()
#
#     results = collection.query(
#         query_embeddings=[query_embedding],
#         n_results=min(n_results, total_chunks),
#         include=["documents", "metadatas"]
#     )
#
#     # DEBUG: show the initial semantic search results
#     print("\n--- INITIAL SEARCH RESULTS ---")
#     for chunk_id, metadata, document in zip(
#         results["ids"][0],
#         results["metadatas"][0],
#         results["documents"][0]
#     ):
#         print(
#             "\nID:", chunk_id,
#             "| Type:", metadata.get("content_type"),
#             "| Table ID:", metadata.get("table_id"),
#             "| Page:", metadata.get("page_number"),
#             "\nContent:", document[:500]
#         )
#
#     # Keep the original search results with their actual IDs
#     retrieved_chunks = list(zip(
#         results["ids"][0],
#         results["documents"][0],
#         results["metadatas"][0]
#     ))
#
#     # Collect every table ID found in the initial search
#     table_ids = {
#         metadata.get("table_id")
#         for metadata in results["metadatas"][0]
#         if metadata
#         and metadata.get("content_type") == "table"
#         and metadata.get("table_id")
#     }
#
#     # Add all chunks belonging to each matching table
#     for table_id in table_ids:
#         table_results = collection.get(
#             where={"table_id": table_id},
#             include=["documents", "metadatas"]
#         )
#
#         retrieved_chunks.extend(zip(
#             table_results["ids"],
#             table_results["documents"],
#             table_results["metadatas"]
#         ))
#
#     # Remove duplicate chunks using their ChromaDB IDs
#     unique_chunks = []
#     seen_ids = set()
#
#     for chunk_id, document, metadata in retrieved_chunks:
#         if chunk_id not in seen_ids:
#             seen_ids.add(chunk_id)
#             unique_chunks.append((document, metadata))
#
#     # Debug: show the exact context returned to generation
#     print("\n--- FINAL CONTEXT SENT TO GENERATION ---")
#     for i, (document, metadata) in enumerate(unique_chunks, 1):
#         print(f"\n--- Context {i} | {metadata} ---\n{document}")
#
#     return {
#         "documents": [[document for document, _ in unique_chunks]],
#         "metadatas": [[metadata for _, metadata in unique_chunks]]
#     }
#
#
# if __name__ == "__main__":
#     retrieve_chunks(
#         "Recommended Catch-up Immunization Schedule for Children and Adolescents Who Start Late or Who Are More than 1 Month Behind",
#         n_results=20
#     )
























# from sentence_transformers import SentenceTransformer
# from chromadb_vector_store import collection
#
# model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
#
#
# def retrieve_chunks(question, n_results=1):
#
#     total_chunks = collection.count()
#
#     if total_chunks == 0:
#         print("No chunks found")
#         return None
#
#     query_embedding = model.encode(question).tolist()
#
#     results = collection.query(
#         query_embeddings=[query_embedding],
#         n_results=min(n_results, total_chunks),
#         include=["documents", "metadatas"]
#     )
#
#     return results










# import os
# from huggingface_hub import InferenceClient
# from chromadb_vector_store import collection
#
# client = InferenceClient(
#     provider="hf-inference",
#     api_key=os.environ["HF_TOKEN"]
# )
#
# MODEL_NAME = "BAAI/bge-small-en-v1.5"
#
#
# def retrieve_chunks(question, n_results=1):
#
#     total_chunks = collection.count()
#
#     if total_chunks == 0:
#         print("No chunks found")
#         return None
#
#     result = client.feature_extraction(
#         text=question,
#         model=MODEL_NAME
#     )
#
#     query_embedding = result.tolist()
#
#     if query_embedding and isinstance(query_embedding[0], list):
#         query_embedding = query_embedding[0]
#
#     results = collection.query(
#         query_embeddings=[query_embedding],
#         n_results=min(n_results, total_chunks),
#         include=["documents", "metadatas"]
#     )
#
#     return results







# import os
# from google import genai
# from chromadb_vector_store import collection
#
#
# #connect to gemini using api key
# client = genai.Client(
#     api_key=os.environ["GEMINI_API_KEY"]
# )
#
#
# # Retrieve relevant chunks
# def retrieve_chunks(question, n_results=1):
#
#     total_chunks = collection.count()
#
#     #Checks whether any chunks have been indexed
#     if total_chunks == 0:
#         print("No chunks found")
#         return None
#
#     #convert the user question into embedding
#     result = client.models.embed_content(
#         model="gemini-embedding-001",
#         contents=question
#     )
#
#     query_embedding = result.embeddings[0].values
#
#     #search ChromaDB for similar embedding
#     results = collection.query(
#         query_embeddings=[query_embedding],
#         n_results=min(n_results, total_chunks),
#         include=["documents", "metadatas"]
#     )
#
#     # #display the retrieved chunks
#     # print("\nRelevant chunks:\n")
#     #
#     # for i, document in enumerate(results["documents"][0], start=1):
#     #     print("\nAnswer is ")
#     #     print(document)
#     #     print("-" * 50)
#
#     return results
