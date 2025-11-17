"""
Document Ingestion Pipeline
Loads documents, chunks them, creates embeddings, stores in vector database
"""
import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from sentence_transformers import SentenceTransformer


class LocalEmbeddings:
    """Wrapper to use sentence-transformers with LangChain"""
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
    
    def embed_documents(self, texts):
        """Embed a list of texts"""
        return self.model.encode(texts, show_progress_bar=True).tolist()
    
    def embed_query(self, text: str):
        """Embed a single query"""
        return self.model.encode(text).tolist()


def load_documents(docs_path: str = "docs"):
    """
    Load all text files from the docs directory
    
    Args:
        docs_path: Path to directory containing .txt files
    
    Returns:
        List of Document objects
    """
    print(f"📂 Loading documents from {docs_path}...")
    
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"Directory {docs_path} does not exist. Please create it and add your travel documents.")
    
    loader = DirectoryLoader(
        path=docs_path,
        glob="*.txt",
        loader_cls=TextLoader
    )
    
    documents = loader.load()
    
    if len(documents) == 0:
        raise FileNotFoundError(f"No .txt files found in {docs_path}. Please add your travel documents.")
    
    print(f"✅ Loaded {len(documents)} documents")
    return documents


def split_documents(documents, chunk_size: int = 350, chunk_overlap: int = 60):
    """
    Split documents into smaller chunks with overlap
    
    Args:
        documents: List of Document objects
        chunk_size: Target size of each chunk (default: 350 for speed)
        chunk_overlap: Overlap between chunks (default: 60)
    
    Returns:
        List of chunked Document objects
    """
    print(f"✂️  Splitting documents into chunks (size: {chunk_size}, overlap: {chunk_overlap})...")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"✅ Created {len(chunks)} chunks")
    
    return chunks


def create_vector_store(chunks, persist_directory: str = "db/chroma_db"):
    """
    Create and persist ChromaDB vector store with local embeddings
    
    Args:
        chunks: List of chunked Document objects
        persist_directory: Where to save the vector database
    
    Returns:
        Chroma vector store
    """
    print("🔮 Creating embeddings and vector store...")
    
    # Use local embedding model (small for speed)
    embedding_model = LocalEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    
    # Create ChromaDB vector store
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )
    
    print(f"✅ Vector store created and saved to {persist_directory}")
    print(f"   Total documents: {vectorstore._collection.count()}")
    
    return vectorstore


def load_existing_vector_store(persist_directory: str = "db/chroma_db"):
    """
    Load existing vector store if it exists
    
    Args:
        persist_directory: Path to existing vector database
    
    Returns:
        Chroma vector store or None if doesn't exist
    """
    if not os.path.exists(persist_directory):
        return None
    
    print(f"📂 Loading existing vector store from {persist_directory}...")
    embedding_model = LocalEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    
    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_model,
        collection_metadata={"hnsw:space": "cosine"}
    )
    
    count = vectorstore._collection.count()
    print(f"✅ Loaded vector store with {count} documents")
    
    return vectorstore


def main(docs_path: str = "docs", persist_directory: str = "db/chroma_db"):
    """
    Main ingestion pipeline
    
    Args:
        docs_path: Path to documents directory
        persist_directory: Path to save vector database
    
    Returns:
        Chroma vector store
    """
    print("=" * 60)
    print("🚀 RAG Document Ingestion Pipeline")
    print("=" * 60)
    print()
    
    # Check if vector store already exists
    vectorstore = load_existing_vector_store(persist_directory)
    if vectorstore:
        print("✅ Using existing vector store. To re-process, delete the directory.")
        return vectorstore
    
    # Step 1: Load documents
    documents = load_documents(docs_path)
    
    # Step 2: Split into chunks
    chunks = split_documents(documents, chunk_size=350, chunk_overlap=60)  # Optimized for speed: smaller chunks
    
    # Step 3: Create vector store
    vectorstore = create_vector_store(chunks, persist_directory)
    
    print()
    print("=" * 60)
    print("✅ Ingestion complete! Your documents are ready for RAG queries.")
    print("=" * 60)
    
    return vectorstore


if __name__ == "__main__":
    main()

