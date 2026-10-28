# import pdfplumber
#
# pdf_path = "document.pdf"
#
# tables = {}
#
# with pdfplumber.open(pdf_path) as pdf:
#
#     for page in pdf.pages:
#       # Extract text
#       #   text = page.extract_text()
#       #   print(text)
#
#
#         # Extract tables
#         for table in page.extract_tables():
#
#             if not table:
#                 continue
#
#             # Clean table
#             table = [
#                 [str(cell).strip() if cell else "" for cell in row]
#                 for row in table
#             ]
#
#             for row in table:
#                 # Detect table header
#                 if row[0].startswith("Department"):
#
#                     table_name = row[0]
#
#                     if table_name not in tables:
#                         tables[table_name] = {
#                             "header": row,
#                             "rows": []
#                         }
#
#                 else:
#                     # Add row to current table
#                     if tables:
#                         current_table = list(tables.keys())[-1]
#                         tables[current_table]["rows"].append(row)
#
#
# # Display final tables
#
# for table_name, table in tables.items():
#     print(table["header"])
#     for row in table["rows"]:
#         print(row)















# import pdfplumber
#
# with pdfplumber.open("document.pdf") as pdf:
#
#     all_tables = []
#
#     for page in pdf.pages:
#         tables = page.extract_tables()
#
#         for table in tables:
#             all_tables.append(table)
#
#     # Combine tables from pages
#     for table in all_tables:
#         for row in table:
#             print(row)





















import pdfplumber
with pdfplumber.open("document.pdf") as pdf:

#Print the text
    for page in pdf.pages:
        text = page.extract_text()
        print(text)

#Print the table
with pdfplumber.open("document.pdf") as pdf:
  all_tables = []

  for page in pdf.pages:
      tables = page.extract_tables()

      for table in tables:
        all_tables.append(table)

  # Combine tables from pages
  for table in all_tables:
          for row in table:
              print(row)
