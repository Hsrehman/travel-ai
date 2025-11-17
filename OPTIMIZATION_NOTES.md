# Speed Optimizations Applied

Based on expert recommendations for low-latency voice agents.

## Changes Made

### 1. LLM Model
- **Changed:** `mistral:7b` → `llama3.2`
- **Reason:** Llama 3.2 3B is faster and designed for edge/local devices
- **Alternative:** `phi3:3.8b` (also very fast)
- **Action Required:** Run `ollama pull llama3.2`

### 2. Retrieval Count
- **Changed:** `k=3` → `k=2`
- **Reason:** Most answers are in one chunk, fewer chunks = faster processing

### 3. Chunk Size
- **Changed:** `600 chars` → `350 chars` (overlap: 100 → 50)
- **Reason:** Smaller chunks = less irrelevant text = faster LLM processing
- **Note:** You'll need to re-run ingestion to apply new chunk size

### 4. Conversation History
- **Changed:** `4 turns` → `2 turns` (8 messages → 4 messages)
- **Reason:** Travel queries are usually discrete, less history = faster

### 5. Temperature
- **Changed:** `0.7` → `0.2`
- **Reason:** Lower temperature = faster, more deterministic, fewer hallucinations

### 6. System Prompt
- **Changed:** Voice-optimized prompt (no markdown, spoken style)
- **Reason:** TTS-friendly, natural flow, avoids awkward pauses

## Expected Performance

- **Before:** ~600-2200ms total
- **After:** ~400-1200ms total (estimated)
- **Time to First Token:** Should be significantly faster

## Next Steps

1. **Pull the new model:**
   ```bash
   ollama pull llama3.2
   ```

2. **Re-run ingestion** (to apply new chunk size):
   ```bash
   rm -rf db/chroma_db  # Delete old database
   python ingestion.py  # Re-create with new chunk size
   ```

3. **Test the system:**
   ```bash
   python main.py
   ```

## Optional: Further Optimizations

- **Streaming:** Enable token streaming for even faster perceived latency
- **Caching:** Implement semantic cache for common queries
- **Metadata Filtering:** Add category metadata to documents for faster retrieval

