import pdfplumber

with pdfplumber.open("document.pdf") as pdf:

    page = pdf.pages[0]
    words = page.extract_text()
    print(words)

    # page = pdf.pages[1]
    #
    # tables = page.extract_tables()
    #
    # for table in tables:
    #     print(table)
#
# print("Page width:", page.width)
# print("Page height:", page.height)







# import pdfplumber
#
# with pdfplumber.open("document.pdf") as pdf:
#
#     print("Number of pages:", len(pdf.pages))
#
#     for page_number, page in enumerate(pdf.pages, start=1):
#
#         print("\n==============================")
#         print(f"PAGE {page_number}")
#         print("==============================")
#
#         print("Width:", page.width)
#         print("Height:", page.height)
#
#         # Text
#         text = page.extract_text()
#         print("\nTEXT:")
#         print(text)
#
#         # Words
#         words = page.extract_words()
#         print("\nNUMBER OF WORDS:", len(words))
#
#         # Tables
#         tables = page.extract_tables()
#         print("NUMBER OF TABLES:", len(tables))
#
#         # Images
#         print("NUMBER OF IMAGES:", len(page.images))
#
#         # Lines
#         print("NUMBER OF LINES:", len(page.lines))
#
#         # Rectangles
#         print("NUMBER OF RECTANGLES:", len(page.rects))


# import pdfplumber
#
# with pdfplumber.open("document.pdf") as pdf:
#
#     page = pdf.pages[0]
#
#     image = page.to_image()
#
#     image.save("page.png")