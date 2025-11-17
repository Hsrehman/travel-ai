# Travel Agency RAG System - Low-Latency Voice Agent

A real-time, low-latency, offline AI voice agent for a travel agency call center. This system uses RAG (Retrieval-Augmented Generation) to answer travel questions about baggage, visas, airlines, and policies.

## Features

- **Low Latency**: Optimized for <2-3 second response times
- **Streaming Output**: Token-by-token streaming for fast perceived response
- **Clarifying Questions**: Intelligently asks for missing information when needed
- **Conversation History**: Maintains context across turns
- **Fully Local**: Runs completely offline using local models
- **Voice-Optimized**: Responses in short, spoken-style sentences

## Tech Stack

- **Embeddings**: `BAAI/bge-small-en-v1.5` (fast, small model)
- **Vector DB**: ChromaDB (persistent)
- **Chunking**: RecursiveCharacterTextSplitter (350 chars, 60 overlap)
- **Retrieval**: Top-k=2, threshold=0.3
- **LLM**: Ollama with Llama 3.2 3B (quantized)
- **Config**: max_tokens=100, temperature=0.2, history=2 turns

## Setup

### 1. Install Dependencies

```bash
cd Final
source venv/bin/activate  # or your virtual environment
pip install -r requirements.txt
```

### 2. Install Ollama and Pull Model

```bash
# Install Ollama (if not already installed)
# Visit: https://ollama.ai

# Pull the model
ollama pull llama3.2:3b

# Start Ollama server (keep running)
ollama serve
```

### 3. Ingest Documents

```bash
python ingestion.py
```

This will:
- Load all `.txt` files from `docs/` directory
- Chunk them into 350-character pieces
- Create embeddings using BGE-small
- Store in ChromaDB at `db/chroma_db`

### 4. Run the System

```bash
python main.py
```

The system will:
- Load the vector database
- Initialize the RAG system
- Warm up the model (first call loads it into memory)
- Start interactive chat with streaming output

## Usage

### Interactive Chat

```bash
python main.py
```

Commands:
- Type your question and press Enter
- `clear` - Clear conversation history
- `quit` - Exit the system

Example:
```
You: How much baggage is allowed on Emirates economy?
Agent: [TTFT: 0.45s] In economy, you can take one checked bag up to 20 kilos.
[Total: 1.23s]
```

### Run Tests

```bash
python test_rag_system.py
```

This comprehensive test suite verifies:
- Direct question answering
- Clarifying question logic
- Conversation history
- Grounding (handling missing information)
- Spoken style consistency
- Latency performance

## System Behavior

The agent follows these rules:

1. **Short Answers**: Maximum 2-3 sentences, preferably one
2. **Spoken Style**: Natural, conversational, no markdown or lists
3. **Clarifying Questions**: Only asks when information is missing and required
4. **Grounding**: Uses only retrieved documents, admits when information is unavailable
5. **History**: Remembers last 2 conversation turns (4 messages)

## File Structure

```
Final/
├── ingestion.py          # Document ingestion pipeline
├── retrieval.py          # Vector retrieval system
├── rag_system.py         # Main RAG orchestration with streaming
├── ollama_client.py      # Ollama LLM client with streaming
├── main.py               # Interactive demo script
├── test_rag_system.py    # Comprehensive test suite
├── requirements.txt      # Python dependencies
├── docs/                 # Travel documents (45+ files)
└── db/                   # ChromaDB vector store
```

## Performance Optimization

- **Small Model**: 3B quantized model instead of 7B
- **Small Embeddings**: BGE-small instead of BGE-base
- **Small Chunks**: 350 chars instead of 600
- **Fewer Retrievals**: Top-2 instead of Top-3
- **Shorter Outputs**: 100 tokens max instead of 150
- **Lower Temperature**: 0.2 for faster, more deterministic responses
- **Streaming**: Token-by-token output for fast perceived latency
- **Warmup**: Model preloaded before first real query

## Troubleshooting

### Model Not Found
```bash
ollama pull llama3.2:3b
```

### Ollama Not Running
```bash
ollama serve
# Keep this terminal open
```

### Import Errors
```bash
source venv/bin/activate
pip install -r requirements.txt
```

### Slow First Response
This is normal - the model loads on first call. The warmup in `main.py` helps, but the very first call may still be slower.

## Next Steps

For voice integration:
1. Add ASR (Automatic Speech Recognition) for voice input
2. Add TTS (Text-to-Speech) for voice output
3. Implement streaming TTS that starts as soon as first tokens arrive
4. Add interruption handling (barge-in)

## License

This project is for educational/demonstration purposes.
