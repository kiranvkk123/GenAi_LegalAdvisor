from langchain_community.vectorstores import FAISS
from typing import List
from langchain_core.documents import Document
from chunking.chunking import chunk_documents

def create_vectordb(documents: List[Document], embedding_model):
    chunked_docs = chunk_documents(documents)
    
    # Create the vector database
    db = FAISS.from_documents(chunked_docs, embedding_model)
    db.save_local(folder_path="/Users/hv/GEN-AI_LegalAdviser/src/vector_db")
    return db.as_retriever()