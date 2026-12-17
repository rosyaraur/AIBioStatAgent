''' =============================================================================
 KNOWLEDGEBASE - RAG VECTOR DATABASE BUILDER SCRIPT
 ===============================================================================
 This script automates the ingestion, parsing, chunking, embedding, and local 
 vector storage of reference PDF documents to power RAG-based context retrieval.
=================================================================================='''
# ------------------------------------------
# PACKAGE IMPORTS & DESCRIPTIONS
# ------------------------------------------

# 'os': Standard Python library used for operating system dependent functionality. Used here for directory and path manipulation.
import os

# 'DirectoryLoader': A LangChain document loader that scans a directory and loads all matching files.
# 'PyPDFLoader': A LangChain document loader specifically designed to parse and extract text from PDF files.
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

# 'RecursiveCharacterTextSplitter': A LangChain utility that splits large texts into smaller chunks. 
# It recursively tries to split on natural separators (like paragraphs \n\n, newlines \n, and spaces) 
# to keep related text together without breaking words or sentences abruptly.
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 'Chroma': A LangChain vector store wrapper for ChromaDB. 
# It is used to store text embeddings locally and perform similarity searches during RAG retrieval.
from langchain_chroma import Chroma

# 'HuggingFaceEmbeddings': A LangChain wrapper to use Hugging Face's sentence-transformers models.
# It converts text chunks into numerical vectors (embeddings) capturing semantic meaning.
from langchain_huggingface import HuggingFaceEmbeddings


# ------------------------------------------
# CONFIGURATION VARIABLES
# ------------------------------------------

# Directory containing the raw source PDF documents for knowledge grounding
DOCS_DIR = "agent_tools/RAG_docs"
# Target directory where the local ChromaDB vector index will be persisted
DB_DIR = "vector_db"


def build_local_database():
    """
    Scans the document repository, parses PDF files using PyPDFLoader, 
    splits text into optimized chunks, computes dense vector embeddings, 
    and saves the indexed data into a local Chroma vector database.
    """
    print(f"📚 Loading documents from {DOCS_DIR}...")
    
    # Initialize DirectoryLoader to robustly parse text-based PDF files.
    loader = DirectoryLoader(
        DOCS_DIR, # The directory path to search for files.
        glob="./*.pdf", # The file matching pattern (only load PDF files).
        loader_cls=PyPDFLoader # The specific class to use for parsing each matched file.
    )
    
    # loader.load(): Executes the document loading process and returns a list of LangChain Document objects.
    documents = loader.load()
    print(f"✂️ Chunking {len(documents)} document(s)...")
    
    # Initialize RecursiveCharacterTextSplitter to maximize retrieval precision.                  
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, # The maximum length of each chunk (in characters).
        chunk_overlap=50 # The number of characters to overlap between consecutive chunks. This prevents concepts from being cut in half at chunk boundaries.
    )
    
    # split_documents(documents): Takes the list of loaded Documents and splits them into smaller Document chunk objects.
    chunks = text_splitter.split_documents(documents)
    
    print("🧠 Initializing HuggingFace Embeddings...")
    # Initialize the embedding model. model_name ("all-MiniLM-L6-v2"):
    # A fast, lightweight sentence-transformer model that maps  sentences/paragraphs to a 384-dimensional dense vector space.
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    print("💾 Storing embeddings in ChromaDB...")
    # Generate vector representations for all chunks and persist them locally in ChromaDB.
    vector_store = Chroma.from_documents(
        chunks, # The list of Document chunk objects to embed and store.
        embeddings, # The embedding model instance used to convert text into vectors.
        persist_directory=DB_DIR # The local folder path where ChromaDB will save its SQLite database and vector index files.
    )
    
    print("✅ Vector database successfully built and persisted!")

if __name__ == "__main__":
    build_local_database()

# -------------------------------------------------------------------------
# AI USAGE CITATION
# Tool: Gemini
# Prompt: "Create template to show spliting of documents to create vector database"
# Usage: This works as work bench for AI use in this project  
# -------------------------------------------------------------------------

