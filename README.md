# Chat-PDF

A Retrieval-Augmented Generation (RAG) pipeline for chatting with PDF documents using LangChain, Jina AI embeddings, Google Gemini, and FAISS.

## Features

- ✅ Load and process PDF documents
- ✅ Generate embeddings using Jina AI (high-quality embeddings)
- ✅ Store and retrieve information using FAISS vector search
- ✅ Answer questions based on the PDF content using Google Gemini 1.5 Flash

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Set your API keys:
   ```
   export GOOGLE_API_KEY="your-google-api-key-here"
   export JINA_API_KEY="your-jina-api-key-here"
   ```

## Usage

Run the script with a PDF file path:
```
python chat_pdf.py path/to/your/document.pdf
```

Then, ask questions about the PDF content interactively. Type 'exit' to quit.

## Resume Entry

RAG-based Document Assistant  
* Built a Retrieval-Augmented Generation (RAG) pipeline using LangChain, Jina AI embeddings, and Google Gemini to answer questions from PDF documents.  
* Utilized FAISS for dense vector search to retrieve relevant context with low latency.