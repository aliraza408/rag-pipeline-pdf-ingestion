import os
import mimetypes

import pymupdf
from google import genai
from google.genai import types

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
import time
from google.genai.errors import ServerError

def call_with_retry(call, attempts=4):
    for attempt in range(attempts):
        try:
            return call()
        except ServerError as e:
            if getattr(e, "code", None) != 503 or attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)


def extract_images(pdf_file, document_id):
    # Store each PDF's extracted images in its own folder.
    image_folder = os.path.join("../data/extracted_images", document_id)
    os.makedirs(image_folder, exist_ok=True)

    doc = pymupdf.open(
        stream=pdf_file.getvalue(),
        filetype="pdf",
    )

    images = []

    for page_number, page in enumerate(doc, start=1):
        for image_number, image in enumerate(page.get_images(), start=1):
            xref = image[0]
            image_data = doc.extract_image(xref)

            image_path = os.path.join(
                image_folder,
                f"page_{page_number}_image_{image_number}.{image_data['ext']}",
            )

            with open(image_path, "wb") as file:
                file.write(image_data["image"])

            images.append({
                "page_number": page_number,
                "image_path": image_path,
                "document_id": document_id,
            })

    doc.close()
    return images


def describe_image(image_path):
    with open(image_path, "rb") as file:
        image_bytes = file.read()

    mime_type = mimetypes.guess_type(image_path)[0] or "application/octet-stream"

    # response = client.models.generate_content(
    response = call_with_retry(lambda: client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[
            types.Part.from_bytes(
                data=image_bytes,
                mime_type=mime_type,
            ),
            """
            Describe this image for a PDF question-answering system.
            Include visible text, labels, objects, and important details.
            If it is a chart, include readable values and trends.
            Do not guess information that is not visible.
            """,
        ],
    )
                               )

    return response.text or ""


def create_image_chunks(images):
    image_chunks = []

    for image_number, image in enumerate(images, start=1):
        description = describe_image(image["image_path"])

        image_chunks.append({
            "chunk_id": (
                f"{image['document_id']}_image_"
                f"{image['page_number']}_{image_number}"
            ),
            "content": description,
            "metadata": {
                "content_type": "image",
                "page_number": image["page_number"],
                "image_path": image["image_path"],
                "document_id": image["document_id"],
            },
        })

    return image_chunks





















# import pymupdf
# import os
# import mimetypes
# from google import genai
# from google.genai import types
#
# client = genai.Client(
#     api_key=os.getenv("GEMINI_API_KEY")
# )
#
#
# def extract_images(pdf_file):
#     image_folder = "extracted_images"
#     os.makedirs(image_folder, exist_ok=True)
#
#     doc = pymupdf.open(
#         stream=pdf_file.getvalue(),
#         filetype="pdf"
#     )
#
#     images = []
#
#     for page_number, page in enumerate(doc, start=1):
#         for image_number, image in enumerate(page.get_images(), start=1):
#             xref = image[0]
#             image_data = doc.extract_image(xref)
#
#             image_path = os.path.join(
#                 image_folder,
#                 f"page_{page_number}_image_{image_number}.{image_data['ext']}"
#             )
#
#             with open(image_path, "wb") as file:
#                 file.write(image_data["image"])
#
#             images.append({
#                 "page_number": page_number,
#                 "image_path": image_path
#             })
#
#     doc.close()
#     return images
#
#
#
# def describe_image(image_path):
#     with open(image_path, "rb") as file:
#         image_bytes = file.read()
#
#     mime_type = mimetypes.guess_type(image_path)[0]
#
#     response = client.models.generate_content(
#         model="gemini-3.5-flash-lite",
#         contents=[
#             types.Part.from_bytes(
#                 data=image_bytes,
#                 mime_type=mime_type
#             ),
#             """
#             Describe this image for a PDF question-answering system.
#             Include visible text, labels, objects, and important details.
#             If it is a chart, include readable values and trends.
#             Do not guess information that is not visible.
#             """
#         ]
#     )
#
#     return response.text
#
#
#
# def create_image_chunks(images):
#     image_chunks = []
#
#     for image_number, image in enumerate(images, start=1):
#         description = describe_image(image["image_path"])
#
#         image_chunks.append({
#             "chunk_id": f"image_{image['page_number']}_{image_number}",
#             "content": description,
#             "metadata": {
#                 "content_type": "image",
#                 "page_number": image["page_number"],
#                 "image_path": image["image_path"]
#             }
#         })
#
#     return image_chunks



