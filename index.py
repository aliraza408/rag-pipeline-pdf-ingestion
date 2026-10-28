from ingestion import final_text
from chunking import create_recursive_character_chunks
from embedding import create_embeddings
from chromadb_vector_store import store_embeddings

#chunks = create_fixed_size_chunks(final_text)
#chunks = create_token_based_chunks(final_text)
#chunks = create_parent_child_chunks(final_text)


#create chunks
chunks = create_recursive_character_chunks(final_text)
print("\nTotal chunks generated: ", len(chunks))
print("Chunking Completed")


#generate embeddings
print("\n\n*------------------------------------------ Embedding process start! ------------------------------------------*")
embeddings = create_embeddings(chunks)
print("\nTotal embeddings generated: ", len(embeddings))
print("Embedding process completed!")


#store chunks and embeddings in chromadb
print("\n\n*------------------------------------------ Store chunks and embeddings in chromadb process start! ------------------------------------------*")
store_embeddings(chunks, embeddings)
print("PDF indexing completed!")





