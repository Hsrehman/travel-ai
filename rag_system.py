"""
RAG System - Complete Retrieval-Augmented Generation with Streaming
Optimized for low-latency voice agent with clarifying question logic
"""
from retrieval import Retriever
from ollama_client import stream_ollama_chat, generate_single, generate_with_history
from typing import List, Dict, Optional, Generator, Callable


class RAGSystem:
    """Complete RAG system with conversation support and streaming"""
    
    # General system prompt - let LLM reason naturally
    SYSTEM_PROMPT = """You are a travel agent speaking on the phone. Answer customer questions using the provided documents.

Read the customer's question and the documents carefully. 

If the documents contain information that directly answers the question, give a direct answer.

If the documents contain different answers for different situations, and the customer's question doesn't specify which situation applies, ask one short clarifying question to determine which one.

If the information is not in the documents, say: I don't have that information. I can transfer you to someone who does.

Keep responses to 1-2 short sentences. Speak naturally, like a real phone conversation. No greetings, no filler words, no markdown."""
    
    def __init__(
        self,
        persist_directory: str = "db/chroma_db",
        k: int = 2,
        score_threshold: float = 0.3,
        model: str = "llama3.2:3b",
        max_tokens: int = 100,
        temperature: float = 0.2
    ):
        """
        Initialize RAG system
        
        Args:
            persist_directory: Path to vector database
            k: Number of documents to retrieve
            score_threshold: Minimum similarity score
            model: Ollama model name
            max_tokens: Max tokens for LLM response
            temperature: LLM temperature
        """
        self.retriever = Retriever(persist_directory, k, score_threshold)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.conversation_history: List[Dict] = []
        self.max_history_turns = 2  # Last 2 user+assistant pairs (4 messages)
    
    def _format_prompt(self, query: str, context: str) -> str:
        """
        Format query + context into prompt for LLM
        
        Args:
            query: User's question
            context: Retrieved document context
        
        Returns:
            Formatted prompt
        """
        prompt = f"""{self.SYSTEM_PROMPT}

Documents:
{context}

Customer question: {query}

Your response:"""
        return prompt
    
    def _format_messages_with_history(self, query: str, context: str) -> List[Dict]:
        """
        Format messages with conversation history for chat API
        
        Args:
            query: User's question
            context: Retrieved document context
        
        Returns:
            List of message dicts
        """
        messages = []
        
        # Add system message
        messages.append({
            "role": "system",
            "content": self.SYSTEM_PROMPT
        })
        
        # Add conversation history (last 2 turns = 4 messages)
        if self.conversation_history:
            max_messages = self.max_history_turns * 2
            recent_history = self.conversation_history[-max_messages:]
            messages.extend(recent_history)
        
        # Add current query with context
        user_message = f"""Documents:
{context}

Customer question: {query}

Your response:"""
        messages.append({"role": "user", "content": user_message})
        
        return messages
    
    def _update_history(self, user_query: str, assistant_response: str):
        """Update conversation history, keeping only recent turns"""
        self.conversation_history.append({"role": "user", "content": user_query})
        self.conversation_history.append({"role": "assistant", "content": assistant_response})
        
        # Keep only last N turns
        max_messages = self.max_history_turns * 2
        if len(self.conversation_history) > max_messages:
            self.conversation_history = self.conversation_history[-max_messages:]
    
    def ask_stream(
        self,
        query: str,
        use_history: bool = True,
        callback: Optional[Callable[[str], None]] = None
    ) -> Generator[str, None, None]:
        """
        Ask a question and stream tokens as they're generated
        
        Args:
            query: User's question
            use_history: Whether to use conversation history
            callback: Optional callback function called with each token
        
        Yields:
            str: Each token as it's generated
        """
        # Retrieve relevant documents
        context = self.retriever.get_context(query)
        
        # Collect full response for post-processing and history
        full_response = ""
        
        # Format messages
        if use_history:
            messages = self._format_messages_with_history(query, context)
            # Stream with history
            for token in stream_ollama_chat(
                messages=messages,
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                callback=callback
            ):
                full_response += token
                yield token
        else:
            # Stream without history
            prompt = self._format_prompt(query, context)
            for token in stream_ollama_chat(
                messages=[{"role": "user", "content": prompt}],
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                callback=callback
            ):
                full_response += token
                yield token
        
        # Post-process and update history with cleaned version
        cleaned = self._clean_response(full_response, query)
        self._update_history(query, cleaned)
    
    def ask(self, query: str, use_history: bool = True) -> str:
        """
        Ask a question and get complete answer (non-streaming)
        
        Args:
            query: User's question
            use_history: Whether to use conversation history
        
        Returns:
            Assistant's answer
        """
        # Retrieve relevant documents
        context = self.retriever.get_context(query)
        
        # Format prompt
        if use_history and self.conversation_history:
            messages = self._format_messages_with_history(query, context)
            response = generate_with_history(
                messages=messages,
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
        else:
            prompt = self._format_prompt(query, context)
            response = generate_single(
                prompt=prompt,
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
        
        answer = response["content"]
        
        # Post-process: Remove common issues
        answer = self._clean_response(answer, query)
        
        # Update history
        self._update_history(query, answer)
        
        return answer
    
    def _clean_response(self, answer: str, query: str) -> str:
        """
        Clean up common response issues without hardcoding entities
        
        Args:
            answer: Raw LLM response
            query: Original user query
        
        Returns:
            Cleaned response
        """
        answer = answer.strip()
        
        # Remove common greetings at the start
        greetings = ["hello", "hi", "hello?", "hi there", "hey"]
        answer_lower = answer.lower()
        for greeting in greetings:
            if answer_lower.startswith(greeting):
                # Remove greeting and clean up
                answer = answer[len(greeting):].strip()
                # Remove question marks and punctuation after greeting
                if answer.startswith("?") or answer.startswith(","):
                    answer = answer[1:].strip()
                # Capitalize first letter
                if answer:
                    answer = answer[0].upper() + answer[1:] if len(answer) > 1 else answer.upper()
                break
        
        # Fix question repetition (if answer just repeats the question)
        query_words = set(query.lower().split())
        answer_words = set(answer.lower().split())
        # If answer is very similar to query (more than 50% overlap), it's likely a repetition
        if len(query_words) > 0 and len(answer_words) > 0:
            overlap = len(query_words & answer_words) / len(query_words)
            if overlap > 0.5 and len(answer.split()) <= len(query.split()) + 3:
                # Likely a repetition, return empty to trigger regeneration or use context
                pass  # Let it through, context should help
        
        return answer
    
    def clear_history(self):
        """Clear conversation history"""
        self.conversation_history = []
    
    def get_history(self) -> List[Dict]:
        """Get current conversation history"""
        return self.conversation_history.copy()
