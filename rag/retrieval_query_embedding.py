from sentence_transformers import SentenceTransformer
from rag.chromadb_vector_store import collection

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def retrieve_chunks(question, document_ids, n_results=5):
    if not document_ids:
        raise ValueError("At least one document_id is required.")

    question = str(question).strip()
    if not question:
        return {"ids": [[]], "documents": [[]], "metadatas": [[]]}

    if collection.count() == 0:
        return {"ids": [[]], "documents": [[]], "metadatas": [[]]}

    query_embedding = model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        where={"document_id": {"$in": document_ids}},
        n_results=max(1, n_results),
        include=["documents", "metadatas"],
    )

    return {
        "ids": results.get("ids", [[]]),
        "documents": results.get("documents", [[]]),
        "metadatas": results.get("metadatas", [[]]),
    }


















# import re
# from sentence_transformers import SentenceTransformer
# from chromadb_vector_store import collection
#
# model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
#
#
# def words(text):
#     return set(re.findall(r"[a-z0-9]+", str(text).lower()))
#
#
# def retrieve_chunks(question, document_ids, n_results=5):
#     if not document_ids:
#         raise ValueError("At least one document_id is required.")
#
#     where_filter = {"document_id": {"$in": document_ids}}
#
#     total_chunks = collection.count()
#     if total_chunks == 0:
#         return {"ids": [[]], "documents": [[]], "metadatas": [[]]}
#
#     # Search the whole question and separate question parts.
#     queries = [question]
#     queries.extend(
#         part.strip()
#         for part in question.replace("?", ".").split(".")
#         if part.strip() and part.strip() != question.strip()
#     )
#     queries = list(dict.fromkeys(queries))
#
#     candidates = {}
#
#     def add_results(ids, documents, metadatas):
#         for chunk_id, document, metadata in zip(ids, documents, metadatas):
#             if chunk_id not in candidates:
#                 candidates[chunk_id] = {
#                     "id": chunk_id,
#                     "document": document or "",
#                     "metadata": metadata or {},
#                 }
#
#     # Retrieve semantic matches for each query.
#     for query in queries:
#         query_embedding = model.encode(query).tolist()
#
#         results = collection.query(
#             query_embeddings=[query_embedding],
#             where=where_filter,
#             n_results=min(max(n_results * 3, 15), total_chunks),
#             include=["documents", "metadatas"],
#         )
#
#         add_results(
#             results["ids"][0],
#             results["documents"][0],
#             results["metadatas"][0],
#         )
#
#     selected = list(candidates.values())[:n_results]
#
#     return {
#         "ids": [[item["id"] for item in selected]],
#         "documents": [[item["document"] for item in selected]],
#         "metadatas": [[item["metadata"] for item in selected]],
#     }





















# import re
# from sentence_transformers import SentenceTransformer
# from chromadb_vector_store import collection
#
# model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
#
#
# def words(text):
#     return set(re.findall(r"[a-z0-9]+", str(text).lower()))
#
#
# def retrieve_chunks(question, n_results=5):
#     total_chunks = collection.count()
#
#     if total_chunks == 0:
#         return {"ids": [[]], "documents": [[]], "metadatas": [[]]}
#
#     # Semantic candidates
#     query_embedding = model.encode(question).tolist()
#     semantic = collection.query(
#         query_embeddings=[query_embedding],
#         n_results=min(max(n_results * 10, 50), total_chunks),
#         include=["documents", "metadatas"]
#     )
#
#     candidates = {}
#
#     def add_results(ids, documents, metadatas):
#         for chunk_id, document, metadata in zip(ids, documents, metadatas):
#             candidates[chunk_id] = {
#                 "id": chunk_id,
#                 "document": document or "",
#                 "metadata": metadata or {}
#             }
#
#     add_results(
#         semantic["ids"][0],
#         semantic["documents"][0],
#         semantic["metadatas"][0]
#     )
#
#     # Include all table chunks so a missed semantic match can still be found.
#     all_data = collection.get(
#         where={"content_type": "table"},
#         include=["documents", "metadatas"]
#     )
#     add_results(all_data["ids"], all_data["documents"], all_data["metadatas"])
#
#     question_words = words(question)
#
#     def score(item):
#         content_words = words(item["document"])
#         metadata = item["metadata"]
#
#         # Give more weight to matching terms in table content.
#         overlap = len(question_words & content_words)
#
#         # Prefer table chunks when the question is about a table.
#         table_bonus = 2 if metadata.get("content_type") == "table" else 0
#
#         return overlap + table_bonus
#
#     ranked = sorted(candidates.values(), key=score, reverse=True)
#     selected = ranked[:n_results]
#
#     return {
#         "ids": [[item["id"] for item in selected]],
#         "documents": [[item["document"] for item in selected]],
#         "metadatas": [[item["metadata"] for item in selected]]
#     }
#
#
# if __name__ == "__main__":
#     question = (
#         "What are the minimum intervals for Hepatitis B catch-up "
#         "vaccination for children and adolescents aged 7 through 18 years?"
#     )
#
#     results = retrieve_chunks(question, n_results=5)
#
#     for chunk_id, document, metadata in zip(
#         results["ids"][0],
#         results["documents"][0],
#         results["metadatas"][0]
#     ):
#         print(f"\nChunk: {chunk_id} | Metadata: {metadata}")
#         print(document)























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
