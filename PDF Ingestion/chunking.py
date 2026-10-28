

from langchain_text_splitters import RecursiveCharacterTextSplitter


# Chunking settings
text_chunk_size = 800
text_chunk_overlap = 80
table_chunk_size = 800


# Convert table rows into readable Markdown
def format_table(rows):
    if not rows:
        return ""

    column_count = max(len(row) for row in rows)
    rows = [row + [""] * (column_count - len(row)) for row in rows]

    def format_row(row):
        cells = []

        for cell in row:
            cell = str(cell).replace("\r\n", "\n").replace("\r", "\n")

            # Separate multiple values in the same cell with commas
            cell = ", ".join(
                value.strip() for value in cell.split("\n") if value.strip()
            )

            # Keep Markdown table structure safe
            cell = cell.replace("|", r"\|")
            cells.append(cell)

        return "| " + " | ".join(cells) + " |"

    header = format_row(rows[0])
    separator = "| " + " | ".join(["---"] * column_count) + " |"
    body = [format_row(row) for row in rows[1:]]

    return "\n".join([header, separator] + body)


# Combine consecutive text elements while keeping tables separate
def combine_text_elements(elements):
    combined = []
    text_group = []

    for element in elements:
        if element["content_type"] == "text":
            text_group.append(element)

        else:
            if text_group:
                combined.append(merge_text_group(text_group))
                text_group = []

            combined.append(element)

    if text_group:
        combined.append(merge_text_group(text_group))

    return combined


# Merge a group of consecutive text elements
def merge_text_group(text_group):
    first = text_group[0]
    last = text_group[-1]

    return {
        "content_type": "text",
        "text": "\n\n".join(
            element.get("text", "").strip()
            for element in text_group
            if element.get("text", "").strip()
        ),
        "element_id": first.get("element_id", ""),
        "element_order": first.get("element_order", 0),
        "page_number": first.get("page_number", 0),
        "last_page": last.get(
            "last_page", last.get("page_number", 0)
        )
    }


# Create chunks from structured PDF elements
def create_recursive_character_chunks(elements):

    # Combine related text before creating chunks
    elements = combine_text_elements(elements)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=text_chunk_size,
        chunk_overlap=text_chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []
    chunk_number = 0

    for element in elements:
        content_type = element["content_type"]

        # Preserve metadata from PDF ingestion
        metadata = {
            "element_id": element.get("element_id", ""),
            "element_order": element.get("element_order", 0),
            "page_number": element.get("page_number", 0),
            "last_page": element.get(
                "last_page", element.get("page_number", 0)
            ),
            "content_type": content_type
        }

        # Text uses recursive character chunking
        if content_type == "text":
            text = element.get("text", "").strip()

            if not text:
                continue

            text_parts = splitter.split_text(text)

            for part_number, text_part in enumerate(text_parts, start=1):
                chunk_number += 1

                chunk_metadata = metadata.copy()
                chunk_metadata["part_number"] = part_number
                chunk_metadata["table_id"] = ""

                chunks.append({
                    "chunk_id": f"chunk_{chunk_number:05d}",
                    "content": text_part,
                    "metadata": chunk_metadata
                })

        # Tables use row-based chunking
        elif content_type == "table":
            rows = element.get("rows", [])

            if not rows:
                continue

            table_id = element.get("table_id", "")
            column_count = max(len(row) for row in rows)

            # Normalize rows to the same number of columns
            rows = [
                row + [""] * (column_count - len(row))
                for row in rows
            ]

            header = rows[0]
            data_rows = rows[1:]

            current_rows = [header]
            current_size = len(format_table(current_rows))
            row_start = 1

            # Keep the header with every table chunk
            for row_index, row in enumerate(data_rows, start=1):
                row_text = format_table([header, row])
                row_size = len(row_text)

                if (
                    len(current_rows) > 1
                    and current_size + row_size > table_chunk_size
                ):
                    chunk_number += 1

                    chunk_metadata = metadata.copy()
                    chunk_metadata["table_id"] = table_id
                    chunk_metadata["row_start"] = row_start
                    chunk_metadata["row_end"] = row_index - 1

                    chunks.append({
                        "chunk_id": f"chunk_{chunk_number:05d}",
                        "content": format_table(current_rows),
                        "metadata": chunk_metadata
                    })

                    current_rows = [header]
                    current_size = len(format_table(current_rows))
                    row_start = row_index

                current_rows.append(row)
                current_size += row_size

            # Save the remaining rows
            if len(current_rows) > 1 or not data_rows:
                chunk_number += 1

                chunk_metadata = metadata.copy()
                chunk_metadata["table_id"] = table_id
                chunk_metadata["row_start"] = row_start
                chunk_metadata["row_end"] = len(rows) - 1

                chunks.append({
                    "chunk_id": f"chunk_{chunk_number:05d}",
                    "content": format_table(current_rows),
                    "metadata": chunk_metadata
                })

    print("Total chunks created:", len(chunks))

    return chunks























# from langchain_text_splitters import CharacterTextSplitter
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_text_splitters import TokenTextSplitter
#
#
# print("\n********************  chunking  ********************\n")
#
#
#
#
# #Recursive Character Chunking
# def create_recursive_character_chunks(final_text):
#
#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=800,
#         chunk_overlap=80,
#         separators=["\n\n", "\n", " ", ""]
#     )
#
#     chunks = splitter.split_text(final_text)
#
#     for chunk_number, chunk in enumerate(chunks, start=1):
#         print(f"\nHere is Recursive Character Chunking No: {chunk_number}\n")
#         print(chunk)
#         print("-" * 50)
#
#     return chunks





#Fixed size chunking
# def create_fixed_size_chunks(final_text):
#     splitter = CharacterTextSplitter(chunk_size=600, chunk_overlap=50)
#     chunks = splitter.split_text(final_text)
#
#     for chunk_number, chunk in enumerate(chunks, start=1):
#         print(f"\nHere is Fixed-Size Chunking No: {chunk_number}\n")
#         print(chunk)
#         print("-" * 50)
#
#     return chunks





#Token-Based Chunking
# def create_token_based_chunks(final_text):
#     splitter = TokenTextSplitter(chunk_size=256, chunk_overlap=32)
#     chunks = splitter.split_text(final_text)
#
#     for chunk_number, chunk in enumerate(chunks, start=1):
#         print(f"\nHere is Token-Based Chunking No: {chunk_number}\n")
#         print(chunk)
#         print("-" * 50)
#
#     return chunks


#Parent-child chunking
# def create_parent_child_chunks(final_text):
#     # Create parent chunks
#     parent_splitter = RecursiveCharacterTextSplitter(
#         chunk_size=1000,
#         chunk_overlap=100
#     )
#
#     # Create child chunks
#     child_splitter = RecursiveCharacterTextSplitter(
#         chunk_size=400,
#         chunk_overlap=50
#     )
#
#     parent_chunks = parent_splitter.split_text(final_text)
#     parent_child_chunks = []
#
#     for parent_number, parent in enumerate(parent_chunks, start=1):
#         child_chunks = child_splitter.split_text(parent)
#
#         for child_number, child in enumerate(child_chunks, start=1):
#             parent_child_chunks.append({
#                 "parent_id": parent_number,
#                 "child_id": child_number,
#                 "parent_text": parent,
#                 "child_text": child
#             })
#
#             print(
#                 f"\nParent {parent_number} - Child {child_number}\n"
#             )
#             print(f"Child Text:\n {child}")
#             print("-" * 50)
#
#     return parent_child_chunks

