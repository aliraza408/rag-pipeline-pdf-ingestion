
import io
import re
import pdfplumber
import fitz


# Clean text without detecting headings
def clean_text(raw_text):
    if not raw_text:
        return ""

    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    return " ".join(lines)


# Clean table cells
def clean_rows(rows):
    cleaned_rows = []

    for row in rows:
        cleaned_row = [
            re.sub(r"\s+", " ", str(cell or "")).strip()
            for cell in row
        ]

        if any(cleaned_row):
            cleaned_rows.append(cleaned_row)

    return normalize_rows(cleaned_rows)


# Make all rows have the same number of columns
def normalize_rows(rows):
    if not rows:
        return []

    column_count = max(len(row) for row in rows)

    return [
        row + [""] * (column_count - len(row))
        for row in rows
    ]


# Compare table headers
def same_header(row1, row2):
    if not row1 or not row2 or len(row1) != len(row2):
        return False

    return all(
        cell1.strip().casefold() == cell2.strip().casefold()
        for cell1, cell2 in zip(row1, row2)
    )


# Calculate how much two table areas overlap
def tables_overlap(box1, box2):
    x0 = max(box1[0], box2[0])
    y0 = max(box1[1], box2[1])
    x1 = min(box1[2], box2[2])
    y1 = min(box1[3], box2[3])

    if x1 <= x0 or y1 <= y0:
        return False

    overlap = (x1 - x0) * (y1 - y0)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    if min(area1, area2) <= 0:
        return False

    return overlap / min(area1, area2) > 0.5


# Extract text blocks from a specific page region
def extract_text_blocks(page, top, bottom, left=0, right=None):
    if bottom <= top:
        return []

    if right is None:
        right = page.rect.width

    area = fitz.Rect(left, top, right, bottom)
    blocks = page.get_text("blocks", clip=area, sort=False)

    text_blocks = []

    for block in blocks:
        x0, y0, x1, y1, text = block[:5]

        if not text.strip():
            continue

        text_blocks.append({
            "content_type": "text",
            "bbox": [x0, y0, x1, y1],
            "text": clean_text(text)
        })

    # Preserve top-to-bottom order, then left-to-right order
    text_blocks.sort(key=lambda item: (
        item["bbox"][1],
        item["bbox"][0]
    ))

    return text_blocks


# Detect tables and avoid duplicates from the two libraries
def find_page_tables(plumber_page, fitz_page):
    tables = []

    for table in plumber_page.find_tables():
        rows = clean_rows(table.extract() or [])

        if rows:
            tables.append({
                "bbox": list(table.bbox),
                "rows": rows
            })

    # Use PyMuPDF to find additional tables if supported
    if hasattr(fitz_page, "find_tables"):
        try:
            finder = fitz_page.find_tables()

            for table in finder.tables:
                rows = clean_rows(table.extract() or [])
                bbox = list(table.bbox)

                duplicate = any(
                    tables_overlap(bbox, existing["bbox"])
                    for existing in tables
                )

                if rows and not duplicate:
                    tables.append({
                        "bbox": bbox,
                        "rows": rows
                    })

        except Exception as error:
            print("Additional table detection warning:", error)

    tables.sort(key=lambda item: (
        item["bbox"][1],
        item["bbox"][0]
    ))

    return tables


# Extract text and tables while retaining their positions
def extract_page_elements(plumber_page, fitz_page, page_number):
    tables = find_page_tables(plumber_page, fitz_page)
    page_width = fitz_page.rect.width
    page_height = fitz_page.rect.height

    elements = []

    # Extract text blocks from the page regions between tables
    current_top = 0

    for table in tables:
        x0, top, x1, bottom = table["bbox"]

        # Text above the table
        elements.extend(
            extract_text_blocks(
                fitz_page,
                current_top,
                top
            )
        )

        # Text alongside a table, when the table is on the left
        if x1 < page_width * 0.75 and x0 < page_width * 0.5:
            elements.extend(
                extract_text_blocks(
                    fitz_page,
                    top,
                    bottom,
                    left=x1,
                    right=page_width
                )
            )

        elements.append({
            "content_type": "table",
            "bbox": table["bbox"],
            "rows": table["rows"]
        })

        current_top = max(current_top, bottom)

    # Text below the final table, or the entire page if no tables exist
    elements.extend(
        extract_text_blocks(
            fitz_page,
            current_top,
            page_height
        )
    )

    # Sort by vertical and horizontal position
    elements.sort(key=lambda item: (
        item["bbox"][1],
        item["bbox"][0]
    ))

    # Attach page and element metadata
    for order, element in enumerate(elements, start=1):
        element["page_number"] = page_number
        element["element_order"] = order

    return elements


# Decide whether text likely continues from the previous page
def is_paragraph_continuation(previous, current, previous_height, current_height):
    if previous["content_type"] != "text":
        return False

    if current["content_type"] != "text":
        return False

    previous_text = previous["text"].rstrip()
    current_text = current["text"].lstrip()

    if not previous_text or not current_text:
        return False

    # Both blocks should be near the page boundary
    previous_near_bottom = (
        previous["bbox"][3] >= previous_height * 0.75
    )

    current_near_top = (
        current["bbox"][1] <= current_height * 0.25
    )

    # Do not join text that appears to end a sentence
    ends_sentence = bool(
        re.search(r'[.!?]["\')\]]?$', previous_text)
    )

    starts_lowercase = current_text[0].islower()

    return (
        previous_near_bottom
        and current_near_top
        and not ends_sentence
        and starts_lowercase
    )


# Merge likely table continuations across consecutive pages
def merge_table_continuations(elements, page_heights):
    merged = []

    for element in elements:
        if element["content_type"] != "table":
            merged.append(element)
            continue

        # Look for the last table in the preceding page
        previous_table = None

        for existing in reversed(merged):
            if existing["content_type"] == "table":
                previous_table = existing
                break

            # Text between tables means they are not adjacent
            if existing["page_number"] == element["page_number"]:
                break

        if previous_table is None:
            merged.append(element)
            continue

        previous_page = previous_table["page_number"]
        current_page = element["page_number"]

        if current_page != previous_page + 1:
            merged.append(element)
            continue

        previous_height = page_heights[previous_page - 1]
        current_height = page_heights[current_page - 1]

        previous_rows = previous_table["rows"]
        current_rows = element["rows"]

        previous_bottom = previous_table["bbox"][3]
        current_top = element["bbox"][1]

        previous_near_bottom = previous_bottom >= previous_height * 0.65
        current_near_top = current_top <= current_height * 0.35

        same_columns = (
            previous_rows
            and current_rows
            and len(previous_rows[0]) == len(current_rows[0])
        )

        if not (
            previous_near_bottom
            and current_near_top
            and same_columns
        ):
            merged.append(element)
            continue

        # Remove repeated headers only when they match
        rows_to_add = current_rows

        if same_header(previous_rows[0], current_rows[0]):
            rows_to_add = current_rows[1:]

        previous_table["rows"].extend(rows_to_add)
        previous_table["rows"] = normalize_rows(previous_table["rows"])
        previous_table["last_page"] = current_page
        previous_table["continuation_pages"].append(current_page)

        # Preserve all source page references
        previous_table["source_pages"].append(current_page)

        # Expand the table's vertical bounds for reference
        previous_table["bbox_by_page"].append({
            "page_number": current_page,
            "bbox": element["bbox"]
        })

    return merged


# Extract the pdf
def extract_pdf(pdf_file):
    # Read uploaded files, bytes, or a file path
    if hasattr(pdf_file, "getvalue"):
        pdf_bytes = pdf_file.getvalue()

    elif isinstance(pdf_file, (bytes, bytearray)):
        pdf_bytes = bytes(pdf_file)

    else:
        with open(pdf_file, "rb") as file:
            pdf_bytes = file.read()

    all_elements = []
    page_heights = []

    with fitz.open(stream=pdf_bytes, filetype="pdf") as fitz_doc:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as plumber_doc:

            # for page_index, plumber_page in enumerate(plumber_doc.pages[:3]):
            for page_index, plumber_page in enumerate(plumber_doc.pages):
                fitz_page = fitz_doc[page_index]
                page_number = page_index + 1

                page_heights.append(fitz_page.rect.height)

                elements = extract_page_elements(
                    plumber_page,
                    fitz_page,
                    page_number
                )

                all_elements.extend(elements)

    # Assign IDs and initial table metadata
    table_number = 0

    for element in all_elements:
        if element["content_type"] == "table":
            table_number += 1
            element["table_id"] = f"table_{table_number:04d}"
            element["last_page"] = element["page_number"]
            element["continuation_pages"] = []
            element["source_pages"] = [element["page_number"]]
            element["bbox_by_page"] = [{
                "page_number": element["page_number"],
                "bbox": element["bbox"]
            }]

    # Merge table continuations before finalizing elements
    all_elements = merge_table_continuations(
        all_elements,
        page_heights
    )

    # Debug: inspect raw rows for table_0003 before chunking
    for element in all_elements:
        if (
            element.get("content_type") == "table"
            and element.get("table_id") == "table_0003"
        ):
            print(f"\n--- {element['table_id']} | pages: {element.get('source_pages')} ---")
            for row_index, row in enumerate(element.get("rows", [])):
                print(row_index, repr(row))

    # Join likely paragraph continuations across pages
    joined_elements = []

    for element in all_elements:
        if joined_elements:
            previous = joined_elements[-1]

            if (
                previous["page_number"] + 1 == element["page_number"]
                and len(page_heights) >= element["page_number"]
                and is_paragraph_continuation(
                    previous,
                    element,
                    page_heights[previous["page_number"] - 1],
                    page_heights[element["page_number"] - 1]
                )
            ):
                previous["text"] += " " + element["text"]
                previous["last_page"] = element["page_number"]
                previous["continuation_pages"] = (
                    previous.get("continuation_pages", [])
                    + [element["page_number"]]
                )
                continue

        joined_elements.append(element)

    # Assign stable element IDs and final document sequence
    for order, element in enumerate(joined_elements, start=1):
        element["element_order"] = order
        element["element_id"] = f"element_{order:05d}"

    print("Ingestion completed")
    print("Extracted elements:", len(joined_elements))

    return joined_elements































#----------------------------------------------------------old code-------------------------------
# import pdfplumber
# import fitz
# import re
#
#
# def extract_pdf(pdf_file):
#
#     content = []
#
#     previous_table = None
#     previous_table_page = -1
#     previous_page_height = 0
#
#     # Clean text and join wrapped lines into paragraphs.
#     def clean_text(raw_text):
#         lines = [line.strip() for line in raw_text.splitlines()]
#         paragraphs = []
#         paragraph = []
#
#         def save_paragraph():
#             if paragraph:
#                 paragraphs.append(" ".join(paragraph))
#                 paragraph.clear()
#
#         for line in lines:
#             if not line:
#                 save_paragraph()
#                 continue
#
#             is_heading = (
#                 len(line) < 65
#                 and not line.endswith((".", ",", ";", ":", "?", "!"))
#             )
#
#             if is_heading:
#                 save_paragraph()
#                 paragraphs.append(line)
#             else:
#                 paragraph.append(line)
#
#         save_paragraph()
#         return "\n\n".join(paragraphs)
#
#     # Clean table cells.
#     def clean_rows(rows):
#         result = []
#
#         for row in rows:
#             clean_row = []
#
#             for cell in row:
#                 cell = re.sub(r"\s+", " ", str(cell or "")).strip()
#                 clean_row.append(cell)
#
#             if any(clean_row):
#                 result.append(clean_row)
#
#         return result
#
#     # Check whether two table headers are identical.
#     def same_header(row1, row2):
#         if len(row1) != len(row2):
#             return False
#
#         for i in range(len(row1)):
#             if row1[i].lower() != row2[i].lower():
#                 return False
#
#         return True
#
#     # Check whether two detected table areas mostly overlap.
#     def tables_overlap(box1, box2):
#         x0 = max(box1[0], box2[0])
#         y0 = max(box1[1], box2[1])
#         x1 = min(box1[2], box2[2])
#         y1 = min(box1[3], box2[3])
#
#         if x1 <= x0 or y1 <= y0:
#             return False
#
#         overlap = (x1 - x0) * (y1 - y0)
#
#         area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
#         area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
#
#         return overlap / min(area1, area2) > 0.5
#
#     # Extract text from a specific page area using PyMuPDF.
#     # def extract_region_text(page, top, bottom, left=0, right=None):
#     #     if bottom <= top:
#     #         return ""
#     #
#     #     if right is None:
#     #         right = page.rect.width
#     #
#     #     area = fitz.Rect(left, top, right, bottom)
#     #     raw_text = page.get_text("text", clip=area, sort=True)
#     #
#     #     return clean_text(raw_text)
#     # Extract text and detect columns from their actual positions.
#
#     # Extract text from a specific page region.
#     def extract_region_text(page, top, bottom, left=0, right=None):
#         if bottom <= top:
#             return ""
#
#         # Use the full page width when right is not provided.
#         if right is None:
#             right = page.rect.width
#
#         area = fitz.Rect(left, top, right, bottom)
#         blocks = page.get_text("blocks", clip=area, sort=False)
#
#         text_blocks = []
#
#         for block in blocks:
#             x0, y0, x1, y1, text = block[:5]
#
#             if not text.strip():
#                 continue
#
#             text_blocks.append({
#                 "x0": x0,
#                 "y0": y0,
#                 "x1": x1,
#                 "y1": y1,
#                 "text": text.strip()
#             })
#
#         if not text_blocks:
#             return ""
#
#         # Sort text blocks by their horizontal position.
#         text_blocks.sort(key=lambda item: item["x0"])
#
#         # Detect possible gaps between blocks.
#         column_gaps = []
#
#         for i in range(len(text_blocks) - 1):
#             current_right = text_blocks[i]["x1"]
#             next_left = text_blocks[i + 1]["x0"]
#
#             if next_left - current_right > 15:
#                 column_gaps.append((current_right, next_left))
#
#         # Create dynamic column boundaries.
#         boundaries = []
#
#         for gap_start, gap_end in column_gaps:
#             boundary = (gap_start + gap_end) / 2
#
#             # Avoid adding a boundary in an already detected gap.
#             if not boundaries or boundary > boundaries[-1]:
#                 boundaries.append(boundary)
#
#         # Assign each block to a detected column.
#         for block in text_blocks:
#             block["column"] = 0
#
#             for boundary in boundaries:
#                 if block["x0"] >= boundary:
#                     block["column"] += 1
#
#         # Read top to bottom within each column.
#         text_blocks.sort(
#             key=lambda item: (
#                 item["column"],
#                 item["y0"],
#                 item["x0"]
#             )
#         )
#
#         raw_text = "\n\n".join(
#             block["text"] for block in text_blocks
#         )
#
#         return clean_text(raw_text)
#
#     # Detect tables using both PDF libraries.
#     def find_page_tables(plumber_page, fitz_page):
#         tables = []
#
#         # First, use pdfplumber.
#         for table in plumber_page.find_tables():
#             rows = clean_rows(table.extract() or [])
#
#             if rows:
#                 tables.append({
#                     "bbox": table.bbox,
#                     "rows": rows
#                 })
#
#         # Then, try PyMuPDF to find additional tables.
#         try:
#             if hasattr(fitz_page, "find_tables"):
#                 finder = fitz_page.find_tables()
#
#                 for table in finder.tables:
#                     rows = clean_rows(table.extract() or [])
#                     box = tuple(table.bbox)
#
#                     duplicate = False
#
#                     for existing in tables:
#                         if tables_overlap(box, existing["bbox"]):
#                             duplicate = True
#                             break
#
#                     if rows and not duplicate:
#                         tables.append({
#                             "bbox": box,
#                             "rows": rows
#                         })
#
#         except Exception as error:
#             print("PyMuPDF table detection warning:", error)
#
#         tables.sort(key=lambda table: table["bbox"][1])
#         return tables
#
#     # Open the uploaded PDF with both libraries.
#     pdf_file.seek(0)
#
#     with fitz.open(
#         stream=pdf_file.read(),
#         filetype="pdf"
#     ) as fitz_doc:
#
#         pdf_file.seek(0)
#
#         with pdfplumber.open(pdf_file) as pdf:
#
#             #for page_no, plumber_page in enumerate(pdf.pages):
#             for page_no, plumber_page in enumerate(pdf.pages):
#
#                 fitz_page = fitz_doc[page_no]
#                 page_height = fitz_page.rect.height
#
#                 tables = find_page_tables(plumber_page, fitz_page)
#                 page_blocks = []
#                 start_y = 0
#
#                 for table in tables:
#                     top = table["bbox"][1]
#                     bottom = table["bbox"][3]
#                     rows = table["rows"]
#
#                     # Extract text before this table.
#                     text = extract_region_text(
#                         fitz_page, start_y, top
#                     )
#
#                     if text:
#                         page_blocks.append((start_y, "text", text))
#
#                     # Extract text from the right side of a left-side table.
#                     page_width = fitz_page.rect.width
#                     table_left = table["bbox"][0]
#                     table_right = table["bbox"][2]
#
#                     if table_right < page_width * 0.75 and table_left < page_width * 0.5:
#                         right_text = extract_region_text(
#                             fitz_page,
#                             top,
#                             bottom,
#                             left=table_right,
#                             right=page_width
#                         )
#
#                         if right_text:
#                             page_blocks.append((top, "text", right_text))
#
#
#
#                     header = rows[0]
#                     continues = False
#
#                     # Check if this table continues from the previous page.
#                     if (
#                         previous_table is not None
#                         and previous_table_page == page_no - 1
#                     ):
#                         old_rows = previous_table["rows"]
#
#                         same_columns = (
#                             len(rows[0]) == len(old_rows[0])
#                         )
#
#                         previous_near_bottom = (
#                             previous_table["bottom"]
#                             >= previous_page_height * 0.65
#                         )
#
#                         current_near_top = top <= page_height * 0.35
#
#                         repeated_header = same_header(
#                             header, previous_table["header"]
#                         )
#
#                         # Require matching columns and page-boundary
#                         # positions. A repeated header adds confidence.
#                         if (
#                             same_columns
#                             and previous_near_bottom
#                             and current_near_top
#                         ):
#                             continues = True
#
#                     if continues:
#                         # Remove a repeated header only when it matches.
#                         if same_header(
#                             rows[0], previous_table["header"]
#                         ):
#                             rows = rows[1:]
#
#                         # Add this page's rows as a new ordered block.
#                         # This preserves text that appears before the
#                         # continued table on the current page.
#                         page_blocks.append((top, "table", rows))
#
#                         previous_table["rows"].extend(rows)
#                         previous_table["bottom"] = bottom
#
#                     else:
#                         current_table = {
#                             "header": header,
#                             "rows": rows,
#                             "bottom": bottom
#                         }
#
#                         page_blocks.append((top, "table", rows))
#                         previous_table = current_table
#
#                     previous_table_page = page_no
#                     previous_page_height = page_height
#                     start_y = max(start_y, bottom)
#
#                 # Extract text after the final detected table.
#                 text = extract_region_text(
#                     fitz_page, start_y, page_height
#                 )
#
#                 if text:
#                     page_blocks.append((start_y, "text", text))
#
#                 # Sort text and tables by vertical position.
#                 page_blocks.sort(key=lambda block: block[0])
#
#                 for _, block_type, value in page_blocks:
#
#                     if block_type == "text":
#
#                         # Join text blocks if a sentence or heading
#                         # appears to continue from the previous block.
#                         if content and content[-1][0] == "text":
#                             previous_text = content[-1][1].rstrip()
#                             last_line = previous_text.rsplit("\n\n", 1)[-1]
#
#                             heading_like = (
#                                 len(last_line) < 65
#                                 and not last_line.endswith(
#                                     (".", ",", ";", ":")
#                                 )
#                             )
#
#                             continues_sentence = (
#                                 previous_text
#                                 and not re.search(
#                                     r'[.!?:]["\']?$',
#                                     previous_text
#                                 )
#                                 and value[:1].islower()
#                             )
#
#                             if heading_like or continues_sentence:
#                                 content[-1] = (
#                                     "text",
#                                     previous_text + " " + value
#                                 )
#                             else:
#                                 content.append(("text", value))
#
#                         else:
#                             content.append(("text", value))
#
#                     else:
#                         content.append(("table", value))
#
#     # Convert all blocks into one text string.
#     output = []
#
#     for block_type, value in content:
#
#         if block_type == "text":
#             output.append(value)
#
#         else:
#             rows = value
#
#             if not rows:
#                 continue
#
#             column_count = max(len(row) for row in rows)
#             widths = []
#
#             # Calculate a width for each column.
#             for column in range(column_count):
#                 width = 0
#
#                 for row in rows:
#                     if column < len(row):
#                         width = max(width, len(row[column]))
#
#                 widths.append(width)
#
#             # Keep table cells aligned and in their original columns.
#             for row in rows:
#                 cells = []
#
#                 for column in range(column_count):
#                     cell = row[column] if column < len(row) else ""
#                     cells.append(cell.ljust(widths[column]))
#
#                 output.append(" | ".join(cells))
#
#     final_text = "\n\n".join(output)
#
#
#     print("Ingestion completed")
#     return final_text
