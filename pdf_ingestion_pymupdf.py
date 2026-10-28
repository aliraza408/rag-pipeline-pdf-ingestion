import pymupdf

doc = pymupdf.open("document.pdf")

print("Total pages:", len(doc))

#extract text
# for page in doc:
#     print(page.get_text())

for page_number, page in enumerate(doc, start=1):
    text = page.get_text("rawdict")
    print(f"\n****** Page {page_number} ******")
    print(text)

doc.close()


#extract table
# page = doc[0]
# tables = page.find_tables()
# for table in tables:
#     print(table.to_markdown())