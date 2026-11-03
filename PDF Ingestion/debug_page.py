from ingestion import extract_pdf
from chunking import create_recursive_character_chunks

elements = extract_pdf("USA Vaccination PDF.pdf")

chunks = create_recursive_character_chunks(elements)

for chunk in chunks:
    metadata = chunk.get("metadata", {})
    if metadata.get("table_id") == "table_0003":
        print(chunk)