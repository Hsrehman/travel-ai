"""
Retrieval System - Fast document retrieval using vector similarity
"""
from langchain_chroma import Chroma
from sentence_transformers import SentenceTransformer


class LocalEmbeddings:
    """Wrapper to use sentence-transformers with LangChain"""
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
    
    def embed_documents(self, texts):
        """Embed a list of texts"""
        return self.model.encode(texts, show_progress_bar=False).tolist()
    
    def embed_query(self, text: str):
        """Embed a single query"""
        return self.model.encode(text).tolist()


class Retriever:
    """Fast document retriever for RAG system"""
    
    def __init__(self, persist_directory: str = "db/chroma_db", k: int = 3, score_threshold: float = 0.3):
        """
        Initialize retriever
        
        Args:
            persist_directory: Path to ChromaDB vector store
            k: Number of documents to retrieve (default: 3 for speed)
            score_threshold: Minimum similarity score (default: 0.3)
        """
        self.persist_directory = persist_directory
        self.k = k
        self.score_threshold = score_threshold
        
        # Load embedding model (small for speed)
        self.embedding_model = LocalEmbeddings(model_name="BAAI/bge-small-en-v1.5")
        
        # Load vector store
        self.db = Chroma(
            persist_directory=persist_directory,
            embedding_function=self.embedding_model,
            collection_metadata={"hnsw:space": "cosine"}
        )
        
        # Create retriever with threshold
        self.retriever = self.db.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "k": k,
                "score_threshold": score_threshold
            }
        )
    
    def retrieve(self, query: str):
        """
        Retrieve relevant documents for a query
        
        Args:
            query: User's question/query
        
        Returns:
            List of Document objects
        """
        docs = self.retriever.invoke(query)
        return docs
    
    def get_context(self, query: str) -> str:
        """
        Get formatted context string from retrieved documents
        
        Args:
            query: User's question/query
        
        Returns:
            Formatted context string
        """
        docs = self.retrieve(query)
        
        if not docs:
            return "No relevant information found."
        
        context_parts = []
        for i, doc in enumerate(docs, 1):
            context_parts.append(f"Document {i}:\n{doc.page_content}")
        
        return "\n\n".join(context_parts)

