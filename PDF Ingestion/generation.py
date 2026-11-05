import os
from google import genai
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from retrieval_query_embedding import retrieve_chunks

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.environ["GEMINI_API_KEY"],
)


def content_to_text(content):
    """Convert Gemini response content into plain text."""
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        text_parts = []

        for item in content:
            if isinstance(item, str):
                text_parts.append(item)
            elif isinstance(item, dict):
                text_parts.append(item.get("text", ""))
            else:
                text_parts.append(str(item))

        return "\n".join(part for part in text_parts if part).strip()

    return str(content).strip()


contextualize_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Rewrite the latest question as a standalone search query using "
        "the conversation history when needed. Do not answer it. "
        "Preserve its meaning and relevant details.",
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

answer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a PDF question-answering assistant.

Use only the retrieved PDF context to answer questions about the PDF.
If the context does not contain the answer, clearly say the information
was not found in the provided content.

Answer naturally and directly. Do not repeat the question or add an
introduction. Use clear, simple language. Use bullets or tables when helpful.
Do not say "Based on the document" or similar phrases.

Retrieved PDF context:
{context}""",
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])


def generate_answer(question, document_ids, history=None, n_results=5):
    chat_history = []

    for message in history or []:
        role = message.get("role")
        content = message.get("content", "")

        if role == "user":
            chat_history.append(HumanMessage(content=content))
        elif role == "assistant":
            chat_history.append(AIMessage(content=content))

    rewritten_response = (contextualize_prompt | llm).invoke({
        "input": question,
        "chat_history": chat_history,
    })
    rewritten = content_to_text(rewritten_response.content)

    results = retrieve_chunks(
        question=question,
        document_ids=document_ids,
        n_results=10,
    )

    #debug code
    print("\n--- Retrieved chunks ---")
    for i, document in enumerate(results.get("documents", [[]])[0], start=1):
        print(f"\nChunk {i}:\n{document}")

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    context = "\n\n".join(documents)

    answer_response = (answer_prompt | llm).invoke({
        "input": question,
        "chat_history": chat_history,
        "context": context,
    })
    answer = content_to_text(answer_response.content)

    # Cite only filenames represented in the retrieved chunks.
    sources = []
    seen = set()

    for metadata in metadatas:
        filename = metadata.get("filename")
        source_id = metadata.get("document_id")
        key = (source_id, filename)

        if filename and key not in seen:
            seen.add(key)
            sources.append({
                "filename": filename,
                "document_id": source_id,
            })

    return {
        "answer": answer,
        "sources": sources,
    }



















# import os
# from google import genai
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_core.documents import Document
# from langchain_core.messages import HumanMessage, AIMessage
# from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
# from langchain_core.runnables import RunnableLambda
# from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
#
# from langchain_classic.chains.combine_documents import create_stuff_documents_chain
#
# from retrieval_query_embedding import retrieve_chunks
#
#
# # Keep your existing Gemini SDK client for compatibility if needed elsewhere.
# client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
#
#
# # LangChain Gemini chat model
# llm = ChatGoogleGenerativeAI(
#     model="gemini-3.5-flash-lite",
#     google_api_key=os.environ["GEMINI_API_KEY"],
#     temperature=0,
# )
#
#
# def chroma_retrieve(query: str) -> list[Document]:
#     """Adapt the existing Chroma retrieval result into LangChain Documents."""
#     results = retrieve_chunks(query, n_results=50)
#
#     #debug code
#     print("\nQUESTION:", query)
#     print("\n--- RETRIEVED CHUNKS ---")
#
#     documents = results.get("documents", [[]])[0]
#     metadatas = results.get("metadatas", [[]])[0]
#     ids = results.get("ids", [[]])[0]
#
#     for i, content in enumerate(documents):
#         metadata = metadatas[i] if i < len(metadatas) else {}
#         chunk_id = ids[i] if i < len(ids) else "unknown"
#
#         print(f"\nCHUNK {i + 1}")
#         print("chunk_id:", chunk_id)
#         print("table_id:", metadata.get("table_id"))
#         print("section_id:", metadata.get("section_id"))
#         print("row_start:", metadata.get("row_start"))
#         print("row_end:", metadata.get("row_end"))
#         print("content:\n", content)
#
#     documents = results.get("documents", [[]])[0]
#     metadatas = results.get("metadatas", [[]])[0]
#
#     #debugg code
#     print("\n--- CHUNKS SENT TO ANSWER CHAIN ---")
#     for i, text in enumerate(documents):
#         metadata = metadatas[i] if i < len(metadatas) else {}
#         print(f"\nChunk {i + 1} | Metadata: {metadata}\n{text}")
#
#     return [
#         Document(
#             page_content=text,
#             metadata=metadatas[i] if i < len(metadatas) else {},
#         )
#         for i, text in enumerate(documents)
#     ]
#
#
# # Convert the existing retrieval function into a LangChain retriever.
# retriever = RunnableLambda(chroma_retrieve)
#
# contextualize_prompt = ChatPromptTemplate.from_messages([
#     (
#         "system",
#         "Given the conversation history and the latest question, "
#         "rewrite the latest question as a standalone search query if needed. "
#         "Do not answer it. Preserve its meaning and relevant details."
#     ),
#     MessagesPlaceholder("chat_history"),
#     ("human", "{input}"),
# ])
#
# history_aware_retriever = create_history_aware_retriever(
#     llm,
#     retriever,
#     contextualize_prompt,
# )
#
# answer_prompt = ChatPromptTemplate.from_messages([
#     (
#         "system",
#         """You are a PDF question-answering assistant.
#
# Use only the retrieved PDF context to answer questions about the PDF.
# If the context does not contain the answer, clearly say the information
# was not found in the provided content.
#
# Answer naturally and directly. Do not repeat the question or add an
# introduction. Use clear, simple language. Use bullets or tables when helpful.
# Do not say "Based on the document" or similar phrases.
#
# Retrieved PDF context:
# {context}"""
#     ),
#     MessagesPlaceholder("chat_history"),
#     ("human", "{input}"),
# ])
#
# question_answer_chain = create_stuff_documents_chain(llm, answer_prompt)
#
# rag_chain = create_retrieval_chain(
#     history_aware_retriever,
#     question_answer_chain,
# )
#
#
# def generate_answer(question, results=None, history=None):
#     """Answer a question using the complete conversation history."""
#     chat_history = []
#
#     for message in history or []:
#         role = message.get("role")
#         content = message.get("content", "")
#
#         if role == "user":
#             chat_history.append(HumanMessage(content=content))
#         elif role == "assistant":
#             chat_history.append(AIMessage(content=content))
#
#     response = rag_chain.invoke({
#         "input": question,
#         "chat_history": chat_history,
#     })
#
#     #Debugg code
#     print("\n--- ANSWER CHAIN RESPONSE ---")
#     print(response.get("answer", ""))
#
#     return response["answer"].strip()
























# import os
# from google import genai
#
# client = genai.Client(
#     api_key=os.environ["GEMINI_API_KEY"]
# )
#
#
# def generate_answer(question, results):
#
#     # Check retrieved results
#     if not results or not results.get("documents") or not results["documents"][0]:
#         return "No relevant information found in the PDF."
#
#     # Combine retrieved chunks
#     documents = results["documents"][0]
#     context = "\n\n".join(documents)
#
#     # Prepare the prompt
#     prompt = f"""
# You are a PDF question-answering assistant.
#
# PDF Content:
# {context}
#
# User Question:
# {question}
#
# Instructions:
# - Answer naturally and directly, like a conversational AI assistant.
# - Start immediately with the answer. Do not add an introduction.
# - Never use phrases like:
#   "Based on the provided document"
#   "Based on the provided PDF content"
#   "According to the document"
#   "The document states that"
#   "As mentioned in the PDF"
# - Do not repeat the question.
# - Use clear, simple language.
# - Use bullet points or tables when they make the answer easier to understand.
# - Keep the answer concise but include all relevant information.
# - Use only the retrieved context to answer questions about the PDF.
# - If the context does not contain the answer, clearly say that the information was not found in the provided content.
#
#
# Answer:
# """
#
#     # Generate the answer
#     # gemini-3.8-flash
#     # gemini-3.6-flash
#     # gemini-3.5-flash-lite
#     # gemini-3.1-flash-lite
#     response = client.models.generate_content(
#         model="gemini-3.5-flash-lite",
#         contents=prompt
#     )
#
#     # Check whether Gemini returned text
#     if not response.text:
#         return "Unable to generate an answer. Please try again."
#
#     return response.text.strip()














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













