
from chromadb_vector_store import collection

# Check whether the database contains chunks
if collection.count() == 0:
    print("No chunks found. Run main.py first to store your PDF chunks.")

else:
    # Search using query_texts
    results = collection.query(
        query_texts=[
            "Explore pdfplumber "
        ],
        n_results=1,
    )

    # Display retrieved documents
    print("\nRetrieved chunks:\n")

    for i, document in enumerate(results["documents"][0], start=1):
        print(f"Result {i}:")
        print(document)
        print("-" * 50)
