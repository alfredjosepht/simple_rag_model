# PDF Retrieval-Augmented Generation (RAG) System

A robust, terminal-based Retrieval-Augmented Generation (RAG) pipeline built using Python, LangChain, ChromaDB, and Google Gemini API. This project enables users to ingest PDF documents, perform semantic similarity searches, and converse with the document using Google's Gemini models while preserving conversation memory and referencing source pages.

---

## Table of Contents
1. [System Architecture](#system-architecture)
2. [Project Workflow & Implementation](#project-workflow--implementation)
   - [1. Data Ingestion & Chunking](#1-data-ingestion--chunking)
   - [2. Embedding & Vector Storage](#2-embedding--vector-storage)
   - [3. Semantic Search & Context Retrieval](#3-semantic-search--context-retrieval)
   - [4. Conversational Generation (RAG)](#4-conversational-generation-rag)
3. [Technologies Used](#technologies-used)
4. [File Structure](#file-structure)
5. [Prerequisites & Installation](#prerequisites--installation)
6. [Environment Configuration](#environment-configuration)
7. [Usage Guide](#usage-guide)
8. [Troubleshooting & Common Errors](#troubleshooting--common-errors)
9. [Future Enhancements](#future-enhancements)
10. [Author](#author)

---

## System Architecture

The following diagram illustrates the workflow of the PDF RAG system:

```text
       ┌───────────┐
       │  PDF File │
       └─────┬─────┘
             │ (PyPDFLoader)
             ▼
     ┌──────────────┐
     │ Loaded Pages │
     └──────┬───────┘
             │ (RecursiveCharacterTextSplitter)
             ▼
      ┌────────────┐
      │ Text Chunks│
      └─────┬──────┘
            ├─────────────────────────────────────────┐
            │ (Embeddings: gemini-embedding-001)      │
            ▼                                         │ (Similarity Search)
     ┌─────────────┐                                  ▼
     │  Chroma DB  │ ◄───────────────────────── [User Query]
     └─────────────┘                                  │
                                                      ▼
                                              ┌───────────────┐
                                              │ k=5 Retrieval │
                                              └───────┬───────┘
                                                      │ (Context + Query + History)
                                                      ▼
                                            ┌───────────────────┐
                                            │ Gemini 2.5 Flash  │
                                            └─────────┬─────────┘
                                                      │
                                                      ▼
                                              ┌───────────────┐
                                              │  LLM Response │
                                              └───────────────┘
```

---

## Project Workflow & Implementation

This application implements a modular RAG pipeline. Here is a breakdown of how each step is implemented in the codebase:

### 1. Data Ingestion & Chunking
* **Loading PDFs**: The PDF path is supplied by the user in `main.py`. The PDF is processed using LangChain's `PyPDFLoader` in `src/utils.py` (via [load_pdf](file:///c:/Users/USER/Desktop/internship/rag_project/src/utils.py#L5)), which reads the document page-by-page and extracts text along with metadata (such as page numbers).
* **Text Chunking**: Because LLMs have context limits and to ensure precise semantic matching, the loaded pages are split into manageable chunks using `RecursiveCharacterTextSplitter` in [split_documents](file:///c:/Users/USER/Desktop/internship/rag_project/src/utils.py#L14). The configuration parameters are:
  - `chunk_size = 1000` characters
  - `chunk_overlap = 200` characters (to maintain context between adjacent chunks)
  - `separators = ["\n\n", "\n", ".", " ", ""]` (prioritizes paragraph and sentence boundaries)

### 2. Embedding & Vector Storage
* **Generating Embeddings**: Each text chunk is converted into a dense vector representation using Google's `models/gemini-embedding-001` model via the `GoogleGenerativeAIEmbeddings` class.
* **Vector Store Injection**: The embedding vectors and their corresponding text chunks are saved into a local instance of `ChromaDB` in the directory specified by `CHROMA_DB_DIR` (`chroma_db/`). This is orchestrated in `src/ingest.py` (via [create_vector_db](file:///c:/Users/USER/Desktop/internship/rag_project/src/ingest.py#L16)).

### 3. Semantic Search & Context Retrieval
* **Retrieval Phase**: When a user inputs a query, the query is embedded using the same embedding model. A similarity search is performed against the Chroma database, which retrieves the top `k=5` chunks closest in vector space to the user's question. This is handled in `src/query.py` (via [ask_question](file:///c:/Users/USER/Desktop/internship/rag_project/src/query.py#L18)).
* **Context Assembly**: The page contents from the retrieved document chunks are concatenated to form the `DOCUMENT CONTEXT` sent to the LLM.

### 4. Conversational Generation (RAG)
* **Conversation Memory**: The system maintains a sliding window of the conversation history (stored in the global list `chat_history`). It appends user queries and assistant responses, keeping the most recent 10 messages for context during queries.
* **Prompt Engineering & Inference**: The context, conversation history, and current question are combined into a system-guided template instructing Gemini to rely primarily on the document context, use history for follow-ups, and avoid hallucinations (explicitly stating if the document does not contain the answer).
* **LLM**: The system utilizes the fast and highly capable `gemini-2.5-flash` model (`ChatGoogleGenerativeAI`) with a `temperature` of `0.2` to generate structured, accurate responses.

---

## Technologies Used

* **Python 3.11+**: Core programming language.
* **LangChain & LangChain Community**: Framework for orchestrating the LLM pipeline, loading PDFs, chunking, and handling embeddings.
* **langchain-chroma**: The LangChain vector store integration package for ChromaDB.
* **ChromaDB**: An open-source vector database used for semantic search and chunk indexing.
* **Google Gemini API**: Powers both text embeddings (`gemini-embedding-001`) and conversational inference (`gemini-2.5-flash`).
* **PyPDF**: PDF parsing library.
* **python-dotenv**: For loading environment variables securely from a local file.

---

## File Structure

```text
rag_project/
│
├── chroma_db/               # Local SQLite/Chroma vector database directory
├── data/                    # Directory for sample documents (e.g., sample.pdf)
├── src/                     # Core application modules
│   ├── config.py            # Loads .env variables and defines model constants
│   ├── ingest.py            # Code for loading, chunking, and embedding PDFs
│   ├── query.py             # Similarity search, context retrieval, and Gemini inference
│   └── utils.py             # PyPDFLoader and RecursiveCharacterTextSplitter wrappers
│
├── .env                     # Local environment file containing API keys (ignored by git)
├── .gitignore               # Excludes virtual environments, .env, and db folders from git
├── main.py                  # CLI application entry point and interactive menu loop
├── requirements.txt         # Project dependencies (pinned to working versions)
│
├── list_models.py           # Helper script to list available Gemini API models
├── test_gemini.py           # Test script verifying ChatGoogleGenerativeAI connectivity
├── test_embeddings.py       # Test script verifying LangChain Google embeddings
└── test_embedding_native.py # Test script verifying direct google-genai SDK embeddings
```

---

## Prerequisites & Installation

### 1. Prerequisites
Ensure you have Python 3.11 or higher installed on your computer.

### 2. Clone the Repository
```bash
git clone https://github.com/alfredjosepht/simple_rag_model.git
cd simple_rag_model
```

### 3. Create a Virtual Environment
```bash
python -m venv venv
```

### 4. Activate the Virtual Environment
* **Windows (PowerShell)**:
  ```powershell
  venv\Scripts\Activate.ps1
  ```
* **Windows (Command Prompt)**:
  ```cmd
  venv\Scripts\activate.bat
  ```
* **Linux / macOS**:
  ```bash
  source venv/bin/activate
  ```

### 5. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## Environment Configuration

1. Create a file named `.env` in the root of the project directory.
2. Add your Google Gemini API key:
   ```env
   GOOGLE_API_KEY=your_actual_gemini_api_key_here
   ```

> [!NOTE]
> A valid Gemini API key can be generated at [Google AI Studio](https://aistudio.google.com/). It usually starts with `AIzaSy`.

---

## Usage Guide

Run the main application using the virtual environment python interpreter:
```bash
python main.py
```

Upon launching, the interactive menu displays the following choices:

```text
========== PDF RAG ==========
1. Ingest PDF
2. Ask Questions
3. Show Memory
4. Clear Memory
5. Exit

Choose Option:
```

### Typical Workflow Example:

1. **Option 1: Ingest PDF**
   - Choose `1`.
   - Enter the path to your PDF (e.g., `data/sample.pdf`).
   - The CLI will output logs showing page count, chunk counts, and database storage progress:
     ```text
     Loading PDF...
     Loaded 5 pages
     Chunking PDF...
     Created 12 chunks
     Creating Gemini Embeddings...
     Creating Chroma Database...
     Vector Database Created Successfully
     ```

2. **Option 2: Ask Questions**
   - Choose `2`.
   - Input your question, e.g., `What are the core concepts covered in section 3?`
   - The system retrieves relevant chunks, logs the query memory, sends them to Gemini, and displays the answer along with matching source pages.
   - You can choose to print the exact retrieved text chunks.
   - To return to the main menu, type `exit`.

3. **Option 3: Show Memory**
   - Displays the current sliding chat history memory that Gemini uses as context.

4. **Option 4: Clear Memory**
   - Clears the conversational history so you can start a fresh dialogue.

---

## Troubleshooting & Common Errors

### 1. `401 UNAUTHENTICATED` or Access Token Errors
* **Cause**: Your `GOOGLE_API_KEY` environment variable is either invalid, expired, contains typos, or is not being loaded properly.
* **Fix**:
  - Open your `.env` file and make sure the key starts with `AIzaSy`. Keys starting with `AQ.` or other formats are usually not direct API keys and will be rejected.
  - Make sure there are no trailing spaces or quotes around the key in your `.env` file:
    ```env
    GOOGLE_API_KEY=AIzaSy...
    ```
  - Verify your API key's connectivity by running:
    ```bash
    python test_gemini.py
    ```

### 2. PyPDF Errors / Failed PDF Loading
* **Cause**: The PDF file path is incorrect, or the PDF file is corrupted/scanned (images only).
* **Fix**: Ensure the PDF contains readable text and verify the file path (e.g., `data/sample.pdf`).

---

## Future Enhancements
* **Streamlit Web UI**: Replace the terminal interface with a clean web dashboard.
* **Multi-PDF support**: Support uploading multiple files into the same collection.
* **Hybrid Search**: Combine lexical search (BM25) with vector search for better retrieval performance.
* **Persistent Chat**: Save chat history and vector store connections between program sessions.

---

## Author
* **Alfred Joseph** - [GitHub Profile](https://github.com/alfredjosepht)
