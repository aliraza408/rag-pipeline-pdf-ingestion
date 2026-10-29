
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def create_embeddings(chunks):
    texts = [chunk["content"] for chunk in chunks]

    embeddings = model.encode(texts)
    print("Embedding shape:", embeddings.shape)
    print("Vector dimensions:", embeddings.shape[1])
    return embeddings.tolist()
























# from sentence_transformers import SentenceTransformer
#
# model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
#
#
# def create_embeddings(chunks):
#     embeddings = model.encode(chunks)
#     return embeddings.tolist()






# import os
# from huggingface_hub import InferenceClient
#
# client = InferenceClient(
#     provider="hf-inference",
#     api_key=os.environ["HF_TOKEN"]
# )
#
# MODEL_NAME = "BAAI/bge-small-en-v1.5"
#
#
# def create_embeddings(chunks):
#     embeddings = []
#     batch_size = 10
#
#     for start in range(0, len(chunks), batch_size):
#         batch = chunks[start:start + batch_size]
#
#         result = client.feature_extraction(
#             text=batch,
#             model=MODEL_NAME
#         )
#
#         vectors = result.tolist()
#
#         if vectors and isinstance(vectors[0], (int, float)):
#             vectors = [vectors]
#
#         embeddings.extend(vectors)
#
#     return embeddings









# import os
# from google import genai
#
# # Connect to Gemini using the API key
# client = genai.Client(
#     api_key=os.environ["GEMINI_API_KEY"]
# )
#
# # Create embeddings for chunks in batches
# def create_embeddings(chunks):
#     embeddings = []
#
#     batch_size = 100
#
#     for start in range(0, len(chunks), batch_size):
#         batch = chunks[start:start + batch_size]
#
#         result = client.models.embed_content(
#             model="gemini-embedding-001",
#             contents=batch
#         )
#
#         # Save the embedding for each chunk
#         for embedding in result.embeddings:
#             vector = embedding.values
#             embeddings.append(vector)
#
#     return embeddings






# import os
# from google import genai
# from chunking import create_recursive_character_chunks
# # from ingestion import final_text
#
# #connect to gemini using api key
# client = genai.Client(
#     api_key=os.environ["GEMINI_API_KEY"]
# )
#
# # create embeddings for chunks
# def create_embeddings(chunks):
#     embeddings = []
#
#     for chunk_number, chunk in enumerate(chunks, start=1):
#         result = client.models.embed_content(
#             model="gemini-embedding-2",
#             contents=chunk
#         )
#
#         embedding = result.embeddings[0].values
#         embeddings.append(embedding)
#
#         print(f"Chunk {chunk_number}: Embedding generated")
#         print(f"Vector dimensions: {len(embedding)}")
#         print("First 10 embedding values:", embedding[:10])
#         print("\n")
#
#     return embeddings

