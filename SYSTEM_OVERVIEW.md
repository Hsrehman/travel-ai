
# System Overview - Low-Latency RAG Voice Agent

## Architecture

```
User Question
    ↓
[Retriever] → Top-2 documents from ChromaDB
    ↓
[Clarifying Question Logic] → Check if info missing
    ↓
[Prompt Builder] → Format with system prompt + context + history
    ↓
[Ollama LLM] → Stream tokens (Llama 3.2 3B)
    ↓
[Response] → Short, spoken-style answer
```

## Key Components

### 1. Ingestion Pipeline (`ingestion.py`)
- Loads `.txt` files from `docs/` directory
- Chunks text into 350-character pieces (60 overlap)
- Creates embeddings using `BAAI/bge-small-en-v1.5`
- Stores in ChromaDB vector database

### 2. Retriever (`retrieval.py`)
- Loads ChromaDB vector store
- Performs similarity search (top-k=2, threshold=0.3)
- Returns formatted context from retrieved documents

### 3. RAG System (`rag_system.py`)
- **Clarifying Question Logic**: Detects missing information (airline, country)
- **Prompt Builder**: Formats system prompt + context + history
- **Streaming Support**: Token-by-token output via `ask_stream()`
- **History Management**: Keeps last 2 turns (4 messages)

### 4. Ollama Client (`ollama_client.py`)
- **Streaming Functions**: `stream_ollama_chat()` for token-by-token output
- **Non-Streaming Functions**: `generate_single()`, `generate_with_history()`
- **Warmup**: `warmup_model()` preloads model into memory

### 5. Main Demo (`main.py`)
- Interactive chat interface
- Streaming output with timing metrics
- Model warmup before first query
- Shows TTFT (Time to First Token) and total time

### 6. Test Suite (`test_rag_system.py`)
- 8 comprehensive test cases
- Validates clarifying questions, history, grounding, latency
- Automated pass/fail reporting

## System Prompt

The agent follows a strict system prompt that enforces:
- Short, spoken-style answers (1-2 sentences)
- No markdown, lists, or formal language
- Clarifying questions ONLY when information is missing
- Direct answers when information is available
- Admits when information is not available

## Clarifying Question Logic

The system detects when:
1. **Baggage questions** need airline information
2. **Visa questions** need country information
3. **Travel questions** need destination information

It checks:
- Current query for missing entities
- Conversation history for previously mentioned entities
- Only asks ONE clarifying question at a time

## Performance Optimizations

| Component | Optimization | Impact |
|-----------|-------------|--------|
| Model | Llama 3.2 3B (vs 7B) | 2-3x faster |
| Embeddings | BGE-small (vs base) | Faster, less RAM |
| Chunks | 350 chars (vs 600) | Fewer tokens |
| Retrieval | Top-2 (vs Top-3) | Less context |
| Output | 100 tokens (vs 150) | Faster generation |
| Temperature | 0.2 (vs 0.7) | Faster, more deterministic |
| History | 2 turns (vs 4) | Less context |
| Streaming | Token-by-token | Fast perceived latency |

## Expected Performance

- **Time to First Token (TTFT)**: < 0.5 seconds
- **Total Response Time**: < 2.5 seconds
- **Answer Length**: 1-2 sentences (50-100 tokens)
- **Retrieval Time**: < 0.1 seconds
- **Embedding Time**: < 0.05 seconds

## File Structure

```
Final/
├── ingestion.py          # Document processing pipeline
├── retrieval.py          # Vector similarity search
├── rag_system.py         # Main RAG orchestration
├── ollama_client.py      # LLM client with streaming
├── main.py               # Interactive demo
├── test_rag_system.py    # Automated tests
├── docs/                 # 45+ travel documents
└── db/chroma_db/         # Vector database
```

## Next Steps for Voice Integration

1. **ASR (Speech-to-Text)**: Convert voice input to text
2. **TTS (Text-to-Speech)**: Convert streaming text to voice
3. **Streaming TTS**: Start speaking as tokens arrive
4. **Interruption Handling**: Stop speaking when user interrupts
5. **Voice Activity Detection**: Detect when user starts/stops speaking

## Testing

Run comprehensive tests:
```bash
python test_rag_system.py
```

Tests verify:
- ✅ Direct question answering
- ✅ Clarifying question logic
- ✅ Conversation history
- ✅ Grounding (missing info handling)
- ✅ Spoken style consistency
- ✅ Latency performance

## Demo Tips

1. **First query is slower** - Model loads into memory
2. **Warmup helps** - `main.py` includes warmup call
3. **Streaming shows progress** - Tokens appear as generated
4. **History matters** - Try multi-turn conversations
5. **Clarifying questions** - Ask incomplete questions to see logic

## Troubleshooting

**Slow responses?**
- Check model is 3B, not 7B
- Verify streaming is enabled
- Ensure warmup completed

**Wrong answers?**
- Check retrieved documents in test output
- Verify documents are in `docs/` directory
- Re-run ingestion if documents changed

**Clarifying questions not working?**
- Check conversation history is being maintained
- Verify entity extraction logic in `rag_system.py`

