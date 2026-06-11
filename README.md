# PDF RAG System using Gemini, LangChain and ChromaDB

## Overview

This project implements a Retrieval-Augmented Generation (RAG) pipeline that allows users to upload PDF documents, convert them into vector embeddings, store them in a ChromaDB vector database, and perform semantic question answering using Google's Gemini models.

## Features

* PDF document ingestion
* Text chunking using RecursiveCharacterTextSplitter
* Gemini Embeddings (`gemini-embedding-001`)
* ChromaDB vector storage
* Semantic similarity search
* Gemini 2.5 Flash for answer generation
* Conversational memory support
* Source page retrieval
* Terminal-based chat interface

---

## Architecture

PDF
↓
PyPDFLoader
↓
RecursiveCharacterTextSplitter
↓
Gemini Embeddings
↓
ChromaDB
↓
Retriever
↓
Gemini 2.5 Flash
↓
Answer Generation

---

## Project Structure

```text
rag_project/
│
├── data/
│   └── sample.pdf
│
├── chroma_db/
│
├── src/
│   ├── config.py
│   ├── ingest.py
│   ├── query.py
│   └── utils.py
│
├── .env
├── main.py
├── requirements.txt
└── README.md
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/alfredjosepht/simple_rag_model.git
cd simple_rag_model
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Windows:

```bash
venv\Scripts\activate
```

Linux/Mac:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file:

```env
GOOGLE_API_KEY=YOUR_API_KEY
```

---

## Running the Application

```bash
python main.py
```

### Menu Options

1. Ingest PDF
2. Ask Questions
3. Show Memory
4. Clear Memory
5. Exit

---

## Example Workflow

### Step 1

Select:

```text
1
```

Provide:

```text
data/sample.pdf
```

The PDF is processed and stored in ChromaDB.

### Step 2

Select:

```text
2
```

Ask:

```text
What is overfitting?
```

The system retrieves relevant document chunks and generates an answer using Gemini.

---

## Technologies Used

* Python
* LangChain
* ChromaDB
* Google Gemini API
* Gemini Embeddings
* PyPDFLoader

---

## Future Improvements

* Multi-PDF support
* Streamlit UI
* Persistent chat memory
* Metadata filtering
* Source citations
* Hybrid search

---

## Author

Alfred Joseph
