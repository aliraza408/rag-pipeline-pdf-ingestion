# PDF-Based Retrieval-Augmented Generation (RAG) Application

A multi-tenant, AI-powered PDF question-answering application that enables users to upload documents, retrieve relevant information, and generate context-aware answers using Large Language Models (LLMs).

The application combines Retrieval-Augmented Generation (RAG), Weaviate vector database, PostgreSQL, and secure backend authentication to provide document-based question answering with organization-level data isolation and role-based access control.
- Supports semantic vector search, BM25 keyword search, and hybrid search.
- Uses hybrid search as the default retrieval strategy.
- Supports metadata-based filtering by document, user, and organization.
- Decomposes complex questions into independent questions.
- Uses conversation history to understand follow-up questions.
- Generates source-grounded answers with document filenames and page references.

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
- Extracts embedded images from PDF documents.
- Uses Google Gemini to generate descriptions of extracted images.
- Converts image descriptions into searchable document chunks.
- Preserves page-level and document-level metadata.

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
- Organization-wide document listing and inspection.
- View organization users and their document statistics.
- Document replacement with version tracking.
- Backup and restoration of Weaviate embeddings during document updates.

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

## Retrieval Strategies

The application supports three retrieval strategies through the question-answering API.

| Strategy | Description |
|---|---|
| Semantic Search | Retrieves document chunks using vector similarity. |
| BM25 Search | Retrieves relevant chunks using keyword-based ranking. |
| Hybrid Search | Combines vector similarity and BM25 keyword retrieval. |

Hybrid search is the default retrieval strategy, with a configurable alpha parameter controlling the balance between vector and keyword search.

The application also applies metadata filters to ensure retrieved documents belong to the authorized organization and user scope.

## Organization Onboarding

The application supports organization-based registration and membership.

1. An administrator registers and creates a new organization.
2. The first administrator is associated with that organization.
3. A corresponding Weaviate tenant is created using the organization ID.
4. Regular users can register by selecting an existing organization.
5. Each user belongs to one organization.

Each organization has an isolated Weaviate tenant, preventing users from accessing another organization's vector data.

Regular users can access their own documents, while administrators can manage documents belonging to users within their organization.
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
rag-pipeline-pdf-ingestion/
│
├── api/
│   ├── __init__.py
│   └── routes.py
│
├── auth/
│   ├── __init__.py
│   ├── auth.py
│   ├── dependencies.py
│   ├── routes.py
│   └── schemas.py
│
├── database/
│   ├── __init__.py
│   ├── connection.py
│   └── models.py
│
├── frontend/
│   ├── __init__.py
│   └── main.py
│
├── organization/
│   ├── __init__.py
│   └── routes.py
│
├── rag/
│   ├── __init__.py
│   ├── chunking.py
│   ├── embedding.py
│   ├── generation.py
│   ├── image_processing.py
│   ├── ingestion.py
│   └── weaviate_vector_store.py
│
├── data/
├── .gitignore
├── README.md
├── requirements.txt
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

Install the required Python packages:


pip install -r requirements.txt


For Weaviate, document the actual local connection:


### 4. Configure Weaviate

The application uses a locally hosted Weaviate instance.

The current application configuration expects:

- REST API: `localhost:8080`
- gRPC API: `localhost:50051`

Start a compatible Weaviate instance using Docker before launching the backend.

Ensure that both ports are accessible from the application.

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

python create_tables.py

### 7. Run the Application

Start the FastAPI backend:

uvicorn api.routes:app --reload

## 8. API Documentation

These entry points match the current published code.

---

### 1. Additional improvements worth planning

I found a few implementation details that are not necessarily README defects, but should be considered before presenting the repository as production-ready.

| Area | Finding | Recommendation |
|---|---|---|
| Database migrations | `create_tables.py` uses SQLAlchemy `create_all()` | Add Alembic for future schema migrations. |
| Weaviate lifecycle | Client connects at module import | Consider managing connection through FastAPI lifespan. |
| Retrieval scalability | Several document operations use a 10,000-object limit | Implement pagination for large documents. |
| Upload validation | API currently validates PDF extensions and empty files | Add size limits and stronger file validation. |
| Image storage | Image paths depend on a relative directory | Use an absolute path based on the project directory. |
| Gemini credentials | Two environment-variable names are used | Standardize on one variable. |
| API validation | `n_results` has no explicit range constraint | Add sensible minimum and maximum values. |

These should go into a future technical-improvement plan, not be described as already implemented.

### 2. My final recommendation

<box border radius="lg" padding={3} gap={3}>
  <title size="lg">README update priorities</title>
  <row align="center" justify="between">
    - Correct project structure**
    <badge color="danger">Required</badge>
  </row>
  <row align="center" justify="between">
    **Exact installation and startup commands**
    <badge color="danger">Required</badge>
  </row>
  <row align="center" justify="between">
    **Semantic, BM25 and hybrid retrieval**
    <badge color="success">Add</badge>
  </row>
  <row align="center" justify="between">
    **Image understanding and source attribution**
    <badge color="success">Add</badge>
  </row>
  <row align="center" justify="between">
    **Organization onboarding**
    <badge color="success">Add</badge>
  </row>
  <row align="center" justify="between">
    **Weaviate architecture details**
    <badge color="success">Add</badge>
  </row>
  <row align="center" justify="between">
    **Environment variable reference**
    <badge color="success">Add</badge>
  </row>
  <row align="center" justify="between">
    **Future technical improvements**
    <badge color="info">Plan separately</badge>
  </row>
</box>

**One important distinction:** The current README is already a reasonable project overview. The biggest improvement is making it a genuine developer setup guide, with an accurate project structure and reproducible installation instructions.

My suggestion is to update the README in one dedicated documentation commit. I have not changed your GitHub repository.

I can prepare the complete revised README as one ready-to-publish document, incorporating these additions and corrections without changing your application code.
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