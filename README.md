# PDF-Based Retrieval-Augmented Generation (RAG) Application

A multi-tenant, AI-powered PDF question-answering application that enables users to upload documents, retrieve relevant information, and generate context-aware answers using Large Language Models (LLMs).

The application combines Retrieval-Augmented Generation (RAG), Weaviate vector database, PostgreSQL, and secure backend authentication to provide document-based question answering with organization-level data isolation and role-based access control.

## Project Overview

This project implements an end-to-end RAG pipeline that processes PDF documents, extracts and chunks their content, generates vector embeddings, and stores them in Weaviate for semantic retrieval.

Users can upload PDFs and ask questions about their documents. The system retrieves relevant document chunks from Weaviate and uses an LLM to generate answers based on the retrieved context.

The application implements JWT-based authentication, organization-level multi-tenancy, and Role-Based Access Control (RBAC) to ensure secure document access. Regular users can access their own documents, while administrators can manage documents belonging to users within their organization.

## Key Features

### 1. PDF Document Processing
- PDF text extraction using PyMuPDF and pdfplumber.
- Text cleaning and preprocessing.
- Document chunking with configurable chunk sizes and overlap.
- Embedding generation using Sentence Transformers.
- PDF image extraction and image chunk processing.

### 2. Retrieval-Augmented Generation (RAG)
- Converts document chunks into vector embeddings.
- Stores and manages embeddings using Weaviate.
- Performs semantic similarity search.
- Supports metadata-based filtering.
- Generates context-aware answers using Google Gemini.
- Supports question answering based on uploaded PDF documents.

### 3. User Authentication & Authorization
- Admin and regular user registration.
- User login and authentication.
- Secure password hashing using Argon2.
- JWT-based authentication and token verification.
- Protected backend API endpoints.
- Role-Based Access Control (RBAC).

### 4. Organization-Level Multi-Tenancy & Data Isolation
- Implements Weaviate native multi-tenancy.
- Maintains a separate Weaviate tenant for each organization.
- Associates each user with one organization.
- Stores document ownership and organization metadata.
- Restricts regular users to their own documents.
- Allows administrators to access documents within their organization.
- Prevents cross-organization document access.

### 5. Admin Document Management
- Admin-only document listing and viewing.
- Document metadata updates.
- Document replacement and version management.
- Admin-authorized document deletion.
- Organization-level access restrictions.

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
| LLM | Google Gemini |
| Embedding Model | Sentence Transformers (all-MiniLM-L6-v2) |
| Vector Database | Weaviate |
| Relational Database | PostgreSQL |
| ORM | SQLAlchemy |
| Authentication | JWT |
| Password Hashing | Argon2 |
| Authorization | Role-Based Access Control (RBAC) |
| Multi-Tenancy | Weaviate Native Multi-Tenancy |
| PDF Processing | PyMuPDF, pdfplumber |
| Data Processing | LangChain Text Splitters |
| Developer Tools | VS Code, Git, GitHub |

## System Architecture

The application follows a modular architecture that separates frontend interaction, backend APIs, authentication, document processing, vector storage, and relational database management.

**High-Level Workflow:**

1. User registers or logs into the application.
2. FastAPI authenticates the user and validates the JWT token.
3. The application identifies the user's organization.
4. User uploads a PDF document through the Streamlit interface.
5. The backend extracts and preprocesses PDF content.
6. Extracted text and images are converted into chunks.
7. Sentence Transformer generates vector embeddings for the chunks.
8. Document chunks, embeddings, and metadata are stored in the corresponding Weaviate organization tenant.
9. PostgreSQL stores document information, ownership, and organization relationships.
10. When a user asks a question, the system generates a query embedding.
11. Weaviate retrieves the most relevant document chunks using semantic search and metadata filters.
12. The retrieved context is passed to Google Gemini to generate an answer.
13. The application returns the generated answer to the user.

## Role-Based Access Control

The application supports two primary roles:

| Feature | User | Admin |
|---|:---:|:---:|
| Upload Documents | ✓ | ✓ |
| Process Documents | ✓ | ✓ |
| View Own Documents | ✓ | ✓ |
| Ask Questions | ✓ | ✓ |
| Update Documents | — | ✓ |
| Delete Documents | — | ✓ |
| View Organization Documents | — | ✓ |

All protected operations are validated through backend authentication and authorization rather than relying solely on frontend restrictions.

## Project Structure

```text
rag-project/
│
├── api/
│   └── Backend API endpoints
│
├── auth/
│   └── Authentication and authorization
│
├── database/
│   └── PostgreSQL connection and models
│
├── frontend/
│   └── Streamlit frontend components
│
├── organization/
│   └── Organization management
│
├── rag/
│   └── RAG pipeline, Weaviate integration,
│       document ingestion and processing
│
├── data/
│   └── Application data and retained backups
│
├── .env
├── .gitignore
├── main.py
├── api.py
└── create_tables.py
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

Install the Python dependencies required by the application in your virtual environment.

### 4. Configure Weaviate

Set up and run your Weaviate instance.

Configure the application to connect to the Weaviate instance using the appropriate connection settings.

### 5. Configure Environment Variables

Create a `.env` file in the project root and configure the required credentials.

Add your own values for:

- PostgreSQL database connection.
- JWT secret key and authentication settings.
- Google Gemini API key.
- Weaviate connection settings.
- Other application-specific configurations.

**Important:** Never commit your `.env` file, database credentials, or API keys to GitHub.

### 6. Set Up PostgreSQL

Configure your PostgreSQL database connection and execute the database table creation script:

```bash
python create_tables.py
```

### 7. Run the Application

Start the FastAPI backend and Streamlit frontend using their respective application entry points.

FastAPI provides interactive API documentation through Swagger UI at:

```text
http://localhost:8000/docs
```

Refer to the application entry points and configuration for the exact startup commands.

## Future Enhancements

- Explore OpenSearch for structured and unstructured data retrieval.
- Compare Weaviate and OpenSearch for RAG applications.
- Improve document retrieval and ranking strategies.
- Enhance RAG evaluation and response accuracy.
- Expand document processing capabilities.
- Optimize performance and scalability for large-scale multi-tenant applications.

## Learning Outcomes

Through this project, I have gained practical experience in:

- Building end-to-end RAG applications.
- Developing backend APIs using FastAPI.
- Working with Weaviate and vector databases.
- Implementing semantic, BM25, and hybrid search.
- Integrating Sentence Transformers and Google Gemini.
- Implementing JWT authentication and RBAC.
- Designing organization-level multi-tenant applications.
- Integrating PostgreSQL with SQLAlchemy.
- Developing interactive AI applications using Streamlit.