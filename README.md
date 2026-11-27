# PDF-Based Retrieval-Augmented Generation (RAG) Application

A multi-tenant, AI-powered PDF question-answering application that enables users to upload documents, retrieve relevant information, and generate context-aware answers using Large Language Models (LLMs).

The application combines Retrieval-Augmented Generation (RAG), vector databases, and secure backend authentication to provide document-based question answering with user-level data isolation and role-based access control.

## Project Overview

This project implements an end-to-end RAG pipeline that processes PDF documents, extracts and chunks their content, generates vector embeddings, and stores them in ChromaDB for semantic retrieval.

Users can upload PDFs and ask questions about their documents. The system retrieves relevant document chunks and uses an LLM to generate answers based on the retrieved context.

The application also implements multi-tenancy and authentication to ensure that users can only access their own documents, while administrators have additional document management permissions.

## Key Features

### 1. PDF Document Processing
- PDF text extraction using PyMuPDF and pdfplumber.
- Text cleaning and preprocessing.
- Document chunking with configurable chunk sizes and overlap.
- Embedding generation for semantic search.

### 2. Retrieval-Augmented Generation (RAG)
- Converts document chunks into vector embeddings.
- Stores and manages embeddings using ChromaDB.
- Performs semantic similarity search to retrieve relevant information.
- Generates context-aware answers using LLMs.
- Supports question answering based on uploaded PDF documents.

### 3. User Authentication & Authorization
- User registration and login.
- Secure password hashing.
- JWT-based authentication and token verification.
- Protected backend API endpoints.
- Role-Based Access Control (RBAC).

### 4. Multi-Tenancy & Data Isolation
- User-specific document ownership.
- Associates document chunks with their respective users.
- Restricts document access based on authenticated user identity.
- Prevents unauthorized access to other users' documents and information.

### 5. Admin Document Management
- Admin-only document listing and viewing.
- Admin document update and deletion capabilities.
- User-specific document deletion.
- Role-based endpoint protection.

### 6. Interactive User Interface
- Streamlit-based frontend.
- User registration and login interface.
- PDF upload and processing.
- Interactive document question-answering interface.
- Admin document management interface.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend Framework | FastAPI |
| Frontend Framework | Streamlit |
| AI Architecture | Retrieval-Augmented Generation (RAG) |
| LLM & Embeddings | Google Gemini |
| Vector Database | ChromaDB |
| Relational Database | PostgreSQL |
| ORM | SQLAlchemy |
| Authentication | JWT |
| Authorization | Role-Based Access Control (RBAC) |
| PDF Processing | PyMuPDF, pdfplumber |
| Data Processing | LangChain Text Splitters |
| Developer Tools | VS Code, Git, GitHub |

## System Architecture

The application follows a modular architecture that separates frontend interaction, backend APIs, authentication, document processing, and data storage.

**High-Level Workflow:**

1. User registers or logs into the application.
2. FastAPI authenticates the user and validates the JWT token.
3. User uploads a PDF document through the Streamlit interface.
4. The backend extracts and preprocesses PDF content.
5. Extracted text is divided into smaller chunks.
6. Embedding models convert text chunks into vector representations.
7. Chunks and their associated metadata are stored in ChromaDB.
8. When a user asks a question, the system generates a query embedding.
9. ChromaDB retrieves the most relevant document chunks.
10. The retrieved context is passed to an LLM to generate a response.
11. The application returns the generated answer to the user.

## Role-Based Access Control

The application supports two primary roles:

| Feature | User | Admin |
|---|:---:|:---:|
| Upload Documents | ✓ | ✓ |
| Process Documents | ✓ | ✓ |
| View Own Documents | ✓ | ✓ |
| Ask Questions | ✓ | ✓ |
| Update Documents | — | ✓ |
| Delete Documents | Own Documents | ✓ |
| View All Documents | — | ✓ |

All protected operations are validated through backend authentication and authorization rather than relying solely on frontend restrictions.

## Project Structure

```text
rag-pipeline-pdf-ingestion/
│
├── api/
│   └── Backend API endpoints
│
├── auth/
│   └── Authentication and authorization
│
├── data/
│   └── Application data and document storage
│
├── database/
│   └── Database connection and models
│
├── frontend/
│   └── Streamlit frontend components
│
├── rag/
│   └── RAG pipeline and document processing
│
├── .gitignore
├── create_tables.py
├── index.py
├── Readme.txt
└── requirements.txt
```

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/aliraza408/rag-pipeline-pdf-ingestion.git
```

```bash
cd rag-pipeline-pdf-ingestion
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root and configure the required credentials.

Add your own values for:

- PostgreSQL database connection.
- JWT secret key and authentication settings.
- Google Gemini API key.
- Other application-specific configurations.

**Important:** Never commit your `.env` file, database credentials, or API keys to GitHub.

### 5. Set Up the Database

Configure your PostgreSQL database connection and execute the database table creation script:

```bash
python create_tables.py
```

### 6. Run the Application

Start the FastAPI backend and Streamlit frontend using their respective application entry points.

FastAPI provides interactive API documentation through Swagger UI at:

```text
http://localhost:8000/docs
```

Refer to the application entry points and configuration for the exact startup commands.

## Future Enhancements

- Explore Weaviate as an alternative vector database.
- Explore OpenSearch for structured and unstructured data retrieval.
- Improve document retrieval and ranking strategies.
- Enhance RAG evaluation and response accuracy.
- Expand document processing capabilities.

## Learning Outcomes

Through this project, I have gained practical experience in:

- Building end-to-end RAG applications.
- Developing backend APIs using FastAPI.
- Working with vector databases and semantic search.
- Integrating LLMs and embedding models.
- Implementing JWT authentication and RBAC.
- Designing multi-tenant applications with user-level data isolation.
- Integrating PostgreSQL with SQLAlchemy.
- Developing interactive AI applications using Streamlit.

## Author

**Ali Raza**

AI Engineer Intern | Python Developer | UI/UX Designer

- GitHub: https://github.com/aliraza408
- LinkedIn: https://linkedin.com/in/aliraza408

---

*This project is developed as part of my journey into AI Engineering, Python development, and Generative AI.*
