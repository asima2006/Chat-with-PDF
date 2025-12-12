import os
import sys
import requests
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.embeddings import Embeddings
from typing import List

class JinaEmbeddings(Embeddings):
    def __init__(self, api_key: str, model: str = "jina-embeddings-v3"):
        self.api_key = api_key
        self.model = model
        self.api_url = "https://api.jina.ai/v1/embeddings"

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents."""
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        data = {
            "model": self.model,
            "task": "text-matching",
            "input": texts
        }
        
        response = requests.post(self.api_url, headers=headers, json=data)
        response.raise_for_status()
        
        result = response.json()
        # Extract embeddings from the response data
        return [item["embedding"] for item in result["data"]]

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query."""
        embeddings = self.embed_documents([text])
        return embeddings[0]

def main(pdf_path):
    # Check if PDF exists
    if not os.path.exists(pdf_path):
        print(f"Error: PDF file '{pdf_path}' not found.")
        return

    # Check for Jina API key
    jina_api_key = os.getenv("JINA_API_KEY")
    if not jina_api_key:
        print("Error: Please set the JINA_API_KEY environment variable.")
        return

    # Check for Google API key
    if not os.getenv("GOOGLE_API_KEY"):
        print("Error: Please set the GOOGLE_API_KEY environment variable.")
        return

    # Load PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    # Split text
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_documents(documents)

    # Create embeddings using Jina AI
    embeddings = JinaEmbeddings(api_key=jina_api_key)

    # Create vector store
    vectorstore = FAISS.from_documents(docs, embeddings)

    # Create LLM
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

    # Create QA chain using LCEL
    template = """Use the following pieces of context to answer the question at the end. If you don't know the answer, just say that you don't know, don't try to make up an answer.

    Context: {context}

    Question: {question}

    Answer:"""
    prompt = PromptTemplate.from_template(template)
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    qa_chain = (
        {"context": vectorstore.as_retriever() | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
    )

    print("Chat with PDF initialized. Type 'exit' to quit.")
    while True:
        query = input("Ask a question about the PDF: ")
        if query.lower() == 'exit':
            break
        answer = qa_chain.invoke(query)
        print(f"Answer: {answer}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python chat_pdf.py <pdf_path>")
        sys.exit(1)
    pdf_path = sys.argv[1]
    main(pdf_path)