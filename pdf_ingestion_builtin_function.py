import pdfplumber

with pdfplumber.open("document.pdf") as pdf:

    # for page in pdf.pages:
    #     text = page.extract_text()
    #     print(text)

    print("\nUse pdfplimber object 'chars'")
    text = pdf.pages[0]
    for char_text in text.chars[:3]:
        print(f"Character: {char_text['text']}  |  Font Size: {char_text['size']}   |  Top: {char_text['top']}  |  Left: {char_text['x0']}")


    print("\n***************  Extracting text  ***************")
    for page_number, page in enumerate(pdf.pages, start=1):
        print(f"\n********** PAGE {page_number} **********")

        print("Width:", page.width)
        print("Height:", page.height)
        print("Total words:", len(page.extract_words()))
        print("Total extract Lines:", len(page.extract_text_lines()))
        print("Search text:", page.search("RAG"))

        char_text_list = []
        print("\nExtracting large text size")
        for char_text in page.chars:
            if char_text["size"] >= 14:
                char_text_list += char_text["text"]
        print(f"{char_text_list} {char_text['size']}")



    print("\n*************** Extracting tables  ***************")

    for page_number, page in enumerate(pdf.pages, start=1):
        print(f"\n********** PAGE {page_number} **********")

        print("Total tables:", len(page.find_tables()))
        print("Extract tables:", page.extract_tables(table_settings={"vertical_strategy": "text"}))
        print("Extract text from largest table:", page.extract_table())

        print("\nUse pdfplimber object 'lines'")
        horizontal = 0
        vertical = 0
        for line in page.lines[:10]:
            print(f"x0: {line['x0']} {line['top']} | x1: {line['x1']} {line['bottom']} | Width: {line['width']} | Height: {line['height']}")

            if line["height"] < 1:
                horizontal += 1
            elif line["width"] < 1:
                vertical += 1
        print(f"Page {page_number}")
        print("Horizontal lines:", horizontal)
        print("Vertical lines:", vertical)




    print("\n***************  Extracting Image  ***************")
    for page_number, page in enumerate(pdf.pages, start=1):
        print(f"\n********** PAGE {page_number} **********")

        print("Total Images:", len(page.images))
        for image in page.images:
            print("Position:", image["x0"], image["top"])
            print("Width:", image["width"])
            print("Height:", image["height"])
            print("Src size:", image["srcsize"])
            print("Color space:", image["colorspace"])