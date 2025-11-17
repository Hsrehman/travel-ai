"""
Main RAG System - Run the complete system with streaming
Optimized for low-latency voice agent demo
"""
from ingestion import main as ingest_documents
from rag_system import RAGSystem
from ollama_client import warmup_model
import os
import time
import sys


def main():
    """Main function to run the RAG system with streaming"""
    print("=" * 70)
    print("🤖 Travel Agency RAG System (Low-Latency Voice Agent)")
    print("=" * 70)
    print()
    
    # Configuration - Optimized for speed
    DOCS_PATH = "docs"  
    DB_PATH = "db/chroma_db"  
    MODEL = "llama3.2:3b"  # 3B quantized model for speed
    
    # Step 1: Ingest documents (if needed)
    print("Step 1: Setting up vector database...")
    print("-" * 70)
    
    if not os.path.exists(DB_PATH):
        print("Vector database not found. Starting ingestion...")
        print()
        ingest_documents(docs_path=DOCS_PATH, persist_directory=DB_PATH)
        print()
    else:
        print(f"✅ Vector database found at {DB_PATH}")
        print()
    
    # Step 2: Initialize RAG system
    print("Step 2: Initializing RAG system...")
    print("-" * 70)
    
    rag = RAGSystem(
        persist_directory=DB_PATH,
        k=2,  # Top 2 documents for speed
        score_threshold=0.3, 
        model=MODEL,
        max_tokens=100,  # Reduced for short answers
        temperature=0.2  # Low for factual, fast responses
    )
    
    print(f"✅ RAG system ready (using {MODEL})")
    print()
    
    # Step 3: Warm up the model
    print("Step 3: Warming up model...")
    print("-" * 70)
    warmup_model(MODEL)
    print()
    
    # Step 4: Interactive chat with streaming
    print("Step 4: Interactive chat (with streaming)")
    print("-" * 70)
    print("Ask questions about travel information!")
    print("Commands: 'clear' to clear history, 'quit' to exit")
    print()
    
    while True:
        try:
            query = input("You: ").strip()
            
            if not query:
                continue
            
            if query.lower() == 'quit':
                print("👋 Goodbye!")
                break
            elif query.lower() == 'clear':
                rag.clear_history()
                print("✅ Conversation history cleared")
                print()
                continue
            
            # Stream the response
            print("Agent: ", end="", flush=True)
            
            start_time = time.time()
            first_token_time = None
            full_response = ""
            
            # Stream tokens
            for token in rag.ask_stream(query, use_history=True):
                if first_token_time is None:
                    first_token_time = time.time()
                    ttft = first_token_time - start_time
                    print(f"[TTFT: {ttft:.2f}s] ", end="", flush=True)
                
                print(token, end="", flush=True)
                full_response += token
            
            end_time = time.time()
            total_time = end_time - start_time
            
            print()  # Newline after response
            print(f"[Total: {total_time:.2f}s]")
            print()
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()
            print()


if __name__ == "__main__":
    main()
