from langchain_text_splitters import RecursiveCharacterTextSplitter


# Chunking settings
text_chunk_size = 800
text_chunk_overlap = 80
table_chunk_size = 800


def format_table(rows):
    if not rows:
        return ""

    column_count = max(len(row) for row in rows)
    rows = [row + [""] * (column_count - len(row)) for row in rows]

    def format_row(row):
        cells = []
        for cell in row:
            cell = str(cell).replace("\r\n", "\n").replace("\r", "\n")
            cell = ", ".join(
                value.strip() for value in cell.split("\n") if value.strip()
            )
            cells.append(cell.replace("|", r"\|"))
        return "| " + " | ".join(cells) + " |"

    return "\n".join([
        format_row(rows[0]),
        "| " + " | ".join(["---"] * column_count) + " |",
        *[format_row(row) for row in rows[1:]]
    ])


def combine_text_elements(elements):
    combined, text_group = [], []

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


def merge_text_group(text_group):
    first, last = text_group[0], text_group[-1]

    return {
        "content_type": "text",
        "text": "\n\n".join(
            e.get("text", "").strip()
            for e in text_group if e.get("text", "").strip()
        ),
        "element_id": first.get("element_id", ""),
        "element_order": first.get("element_order", 0),
        "page_number": first.get("page_number", 0),
        "last_page": last.get("last_page", last.get("page_number", 0))
    }


def row_signature(row):
    """Normalize a row so repeated table headers can be compared."""
    return tuple(str(cell).strip().casefold() for cell in row)


def is_single_cell_row(row):
    """True when exactly one cell contains text."""
    return sum(bool(str(cell).strip()) for cell in row) == 1


def find_repeated_header(rows, start=0):
    """
    Find the first repeated row sequence that appears later in the table.
    This supports tables with one or more header rows without naming columns.
    """
    for header_start in range(start, len(rows)):
        if is_single_cell_row(rows[header_start]):
            continue

        for header_length in range(1, min(4, len(rows) - header_start) + 1):
            candidate = rows[header_start:header_start + header_length]
            signature = tuple(row_signature(row) for row in candidate)

            for later_start in range(header_start + header_length, len(rows) - header_length + 1):
                later = rows[later_start:later_start + header_length]
                if tuple(row_signature(row) for row in later) == signature:
                    return header_start, candidate, later_start

    return None, [], None


def create_recursive_character_chunks(elements):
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

        metadata = {
            "element_id": element.get("element_id", ""),
            "element_order": element.get("element_order", 0),
            "page_number": element.get("page_number", 0),
            "last_page": element.get(
                "last_page", element.get("page_number", 0)
            ),
            "content_type": content_type
        }

        if content_type == "text":
            text = element.get("text", "").strip()
            if not text:
                continue

            for part_number, text_part in enumerate(
                splitter.split_text(text), start=1
            ):
                chunk_number += 1
                chunk_metadata = metadata.copy()
                chunk_metadata.update({
                    "part_number": part_number,
                    "table_id": ""
                })
                chunks.append({
                    "chunk_id": f"chunk_{chunk_number:05d}",
                    "content": text_part,
                    "metadata": chunk_metadata
                })


        elif content_type == "table":

            rows = element.get("rows", [])

            if not rows:
                continue

            table_id = element.get("table_id", "")

            column_count = max(len(row) for row in rows)

            rows = [

                row + [""] * (column_count - len(row))

                for row in rows

            ]

            # This table has a two-row column header at rows 1–2.

            headers = rows[1:3]

            section_heading = [rows[0]]

            section_id = 1

            data_rows = []

            for row_index in range(3, len(rows)):

                row = rows[row_index]

                # A one-cell row with text marks the next age-group section.

                if is_single_cell_row(row):

                    heading_text = next(

                        (cell.strip() for cell in row if cell.strip()),

                        ""

                    )

                    if heading_text:
                        section_heading = [row]

                        section_id += 1

                    continue

                data_rows.append((row_index, row, section_id, section_heading))

            current_rows = headers[:]

            current_start = None

            current_section_id = None

            current_heading = []

            for row_index, row, row_section_id, row_heading in data_rows:

                # Start a fresh chunk when the section changes.

                if current_section_id != row_section_id:

                    if current_rows and len(current_rows) > len(headers):
                        chunk_number += 1

                        chunk_metadata = metadata.copy()

                        chunk_metadata.update({

                            "table_id": table_id,

                            "section_id": current_section_id,

                            "row_start": current_start,

                            "row_end": previous_row_index

                        })

                        chunks.append({

                            "chunk_id": f"chunk_{chunk_number:05d}",

                            "content": format_table(

                                current_heading + current_rows

                            ),

                            "metadata": chunk_metadata

                        })

                    current_rows = headers[:]

                    current_start = row_index

                    current_section_id = row_section_id

                    current_heading = row_heading

                candidate_rows = current_rows + [row]

                if (

                        len(current_rows) > len(headers)

                        and len(format_table(candidate_rows)) > table_chunk_size

                ):
                    chunk_number += 1

                    chunk_metadata = metadata.copy()

                    chunk_metadata.update({

                        "table_id": table_id,

                        "section_id": current_section_id,

                        "row_start": current_start,

                        "row_end": previous_row_index

                    })

                    chunks.append({

                        "chunk_id": f"chunk_{chunk_number:05d}",

                        "content": format_table(

                            current_heading + current_rows

                        ),

                        "metadata": chunk_metadata

                    })

                    current_rows = headers[:]

                    current_start = row_index

                current_rows.append(row)

                previous_row_index = row_index

            # Save the final chunk.

            if len(current_rows) > len(headers):
                chunk_number += 1

                chunk_metadata = metadata.copy()

                chunk_metadata.update({

                    "table_id": table_id,

                    "section_id": current_section_id,

                    "row_start": current_start,

                    "row_end": previous_row_index

                })

                chunks.append({

                    "chunk_id": f"chunk_{chunk_number:05d}",

                    "content": format_table(

                        current_heading + current_rows

                    ),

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

