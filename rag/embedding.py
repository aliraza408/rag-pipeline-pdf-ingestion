
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def create_embeddings(chunks):
    texts = [chunk["content"] for chunk in chunks]

    embeddings = model.encode(texts)
    print("Embedding shape:", embeddings.shape)
    print("Vector dimensions:", embeddings.shape[1])
    return embeddings.tolist()