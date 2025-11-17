# Quick Start Guide

## Prerequisites

1. Python 3.8+ with virtual environment
2. Ollama installed and running
3. Llama 3.2 3B model pulled

## Setup (One-Time)

```bash
# 1. Activate virtual environment
cd Final
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Pull the model
ollama pull llama3.2:3b

# 4. Start Ollama (keep this terminal open)
ollama serve

# 5. In another terminal, ingest documents
python ingestion.py
```

## Running the Demo

```bash
# Make sure Ollama is running in another terminal
python main.py
```

## Running Tests

```bash
python test_rag_system.py
```

## Expected Performance

- **Time to First Token (TTFT)**: < 0.5s
- **Total Response Time**: < 2.5s
- **Answer Length**: 1-2 sentences
- **Style**: Short, spoken, direct

## Troubleshooting

**Model not found?**
```bash
ollama pull llama3.2:3b
```

**Ollama not running?**
```bash
ollama serve
```

**Import errors?**
```bash
source venv/bin/activate
pip install -r requirements.txt
```

## Demo Tips

1. **First call is slower** - Model loads into memory (warmup helps)
2. **Streaming shows progress** - You'll see tokens appear as they're generated
3. **Try these questions**:
   - "How much baggage is allowed on Emirates economy?"
   - "Do I need a visa for Turkey?"
   - "What are the cancellation fees for Qatar Airways?"
