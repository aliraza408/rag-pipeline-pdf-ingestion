
import os
from google import genai

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)


def generate_answer(question, results):

    # Check retrieved results
    if not results or not results.get("documents") or not results["documents"][0]:
        return "No relevant information found in the PDF."

    # Combine retrieved chunks
    documents = results["documents"][0]
    context = "\n\n".join(documents)

    # Prepare the prompt
    prompt = f"""
You are a PDF question-answering assistant.

PDF Content:
{context}

User Question:
{question}

Instructions:
- Answer naturally and directly, like a conversational AI assistant.
- Start immediately with the answer. Do not add an introduction.
- Never use phrases like:
  "Based on the provided document"
  "Based on the provided PDF content"
  "According to the document"
  "The document states that"
  "As mentioned in the PDF"
- Do not repeat the question.
- Use clear, simple language.
- Use bullet points or tables when they make the answer easier to understand.
- Keep the answer concise but include all relevant information.
- Use only the retrieved context to answer questions about the PDF.
- If the context does not contain the answer, clearly say that the information was not found in the provided content.


Answer:
"""

    # Generate the answer
    # gemini-3.8-flash
    # gemini-3.6-flash
    # gemini-3.5-flash-lite
    # gemini-3.1-flash-lite
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    # Check whether Gemini returned text
    if not response.text:
        return "Unable to generate an answer. Please try again."

    return response.text.strip()














# import os
# from google import genai
#
# #connect to Gemini using the API key
# client = genai.Client(
#     api_key=os.environ["GEMINI_API_KEY"]
# )
#
#
# # Generate an answer using the retrieved chunks
# def generate_answer(question, results):
#
#     #get the retrieved chunks
#     documents = results["documents"][0]
#
#     #check any chunks were retrieved
#     if not documents:
#         return "No relevant information found in the pdf."
#
#     #combine the retrieved chunks into context
#     context = "\n\n".join(documents)
#
#     #prepare the prompt
#
#     prompt = f"""
#     You are a PDF question-answering assistant.
#
#     PDF Content:
#     {context}
#
#     User Question:
#     {question}
#
#     Instructions:
#     1. Answer using only the provided PDF content.
#     2. Follow the user's requested output format exactly.
#     3. If the user asks for a short answer, give a short answer.
#     4. If the user asks for a table, format the answer as a Markdown table.
#     5. If the user asks for the complete table, include all available rows and columns from the provided content. Do not summarize or skip rows.
#     6. If the table is split across multiple retrieved chunks, combine the relevant parts in the correct order.
#     7. Preserve table headings, column names, values, and units as they appear in the PDF.
#     8. Do not invent missing rows or values.
#     9. If the provided content is insufficient for a complete answer, clearly explain which information is missing.
#
#     Answer:
#     """
#
#     #ask Gemini to generate the answer
#     #gemini-3.8-flash
#     #gemini-3.6-flash
#     #gemini-3.5-flash-lite
#     #gemini-3.1-flash-lite
#     response = client.models.generate_content(
#         model="gemini-3.5-flash-lite",
#         contents=prompt
#     )
#
#     #Return the generated answer
#     return response.text.strip()













