# RAG Chatbot with Local LLM (Ollama)

A Retrieval-Augmented Generation (RAG) chatbot that answers questions based on private PDF documents using a fully local setup (no API required).

---

##  Features

*  Ask questions based on your own PDF files (remember to put your pdf file in paper/ folder).
*  Uses RAG (Retrieval-Augmented Generation)
*  Local vector database with Chroma
*  Runs completely offline with Ollama (no OpenAI API)
*  Simple web interface with Streamlit
*  Supports multiple documents

---

##  Tech Stack

* Python
* LangChain
* ChromaDB
* Sentence Transformers
* Ollama (LLM)
* Streamlit
* Docker

---

##  Project Structure

```
.
├── chatbot.py        # Core RAG pipeline
├── deploy.py         # Streamlit web app
├── papers/           # Input PDF documents
├── db/               # Vector database (auto-generated)
├── requirements.txt
└── README.md
```

---

## Installation

### 1. Clone repository

```bash
git clone https://github.com/trongnhan-sigma/RAG-Chatbot.git
cd RAG-Chatbot
```

---

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 3. Install Ollama

Download and install Ollama from: https://ollama.com/

Run model:

```bash
ollama run llama3
```

---

##  Run the Chatbot

```bash
streamlit run deploy.py
```

## How it works

1. Load PDF documents
2. Split into chunks
3. Convert to embeddings
4. Store in vector database (Chroma)
5. Retrieve relevant chunks
6. Generate answer using LLM

---

## Example

**Question:**

```
What are the effects of sea level rise?
```

**Answer:**

```
Sea level rise can cause flooding in coastal areas, soil salinization, and reduced agricultural productivity...
```

---

## Notes

* The chatbot only answers based on provided documents
* If information is not found → it returns "I don't know"
* No internet or external knowledge is used

---

##  Future Improvements

* Hybrid search (BM25 + vector)
* Upload PDF from UI
* Chat history memory
* Deploy to cloud (Render / AWS)

---

## Author

Nguyễn Trọng Nhân
