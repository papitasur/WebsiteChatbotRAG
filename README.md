# Local Architecture RAG

This project is a local retrieval-augmented chatbot for an architecture and interior design firm.

It uses:

- Ollama `qwen3.5:9b` for generation
- Ollama `nomic-embed-text` for embeddings
- ChromaDB for local vector storage

## Data source

Markdown knowledge files live in `files/`.

## Setup

1. Start Ollama locally.
2. Pull the models:

   ```bash
   ollama pull qwen3.5:9b
   ollama pull nomic-embed-text
   ```

3. Install Python dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

Rebuild the index:

```bash
python local_rag.py index
```

Ask one question:

```bash
python local_rag.py ask "What services does Prithu Homes provide?"
```

Run an interactive chat session:

```bash
python local_rag.py chat
```

If Ollama is slow on your machine, increase the read timeout before running:

```bash
set OLLAMA_READ_TIMEOUT_SECONDS=1200
```

You can also lower `OLLAMA_CHAT_MODEL` to a smaller local model if `qwen3.5:4b` is still too slow for interactive use.

Latency tuning ideas for Ollama / local LLM runtime:

- Keep `OLLAMA_NUM_PREDICT` low for FAQ-style answers. Start with `128` to `192`.
- Keep `OLLAMA_NUM_CTX` modest. `2048` is usually enough for RAG with short retrieved snippets.
- Turn on streaming in the app, which this project already does for interactive chat output.
- If your Ollama build supports flash attention, enable it in the model/runtime configuration because it can reduce attention overhead on supported GPUs.
- If your runtime exposes KV cache controls such as `kv_cache_type` or a similar flash/KV setting, try a lower-precision cache mode that still fits the RTX 4050 memory budget.
- Keep the prompt compact. Shorter system instructions and smaller retrieved context usually matter more than micro-tuning temperature.

For your hardware, the best practical order is: smaller model, streaming, lower `num_predict`, lower `num_ctx`, then flash-attention/KV-cache tuning if Ollama exposes it for your backend.

The index is stored locally in `chroma_db/`.

## Notes

This is structured so it can later be connected to a website chat UI or API layer for live customer support and project-status updates.