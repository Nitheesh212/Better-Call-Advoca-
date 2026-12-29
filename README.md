# Better Call Advoca!

An AI-powered Indian legal assistant built with **Streamlit**, **format-aware hybrid RAG**, and the **Google Gemini API**.

> **Disclaimer:** Advoca is an AI legal information assistant and is not a substitute for qualified legal counsel.

## What Was Upgraded
- **Streamlit Community Cloud Ready (< 1 GB RAM):** Removed heavy PyTorch, `sentence-transformers`, and `faiss-gpu` dependencies (and ~856 MB of stale binary indexes).
- **Format-Aware Legal Ingestion (`src/ingest.py`):**
  - Parses `faq.txt` as complete JSON Q&A records (case name + judgment date + question + answer) instead of broken single lines.
  - Parses `ipc.txt`, `cases.txt`, and `Constitution_Of_India.txt` with proper TSV multi-line field handling.
  - Chunks 14 Indian bare acts (Contract Act, NI Act, RBI Act, Banking Regulation Act, Companies Act, IBC, CPC, IT Act, FEMA, SARFAESI, Hindu Marriage Act, Environment Protection Act, etc.) with overlap and section hints.
  - Moves the 34,717-row IFSC directory into a compressed `data/bank_ifsc.tsv.gz` (1.4 MB) powering an on-demand **Bank IFSC Lookup** tab so it no longer pollutes legal search results.
- **Hybrid Retrieval (`src/retriever.py`):** Zero-dependency inverted-index **BM25** lexical search out of the box (fast, tiny RAM, strong on exact sections like `IPC 140` or `Article 21`) with optional compact **Gemini Embeddings** (`data/embeddings.npz`) fused via Reciprocal Rank Fusion (RRF).
- **Upgraded Gemini Client (`src/gemini_client.py`):** Current model (`gemini-3.8-flash` / `gemini-3.5-flash-lite`), streaming responses, multi-turn conversation memory, system instructions enforcing `[S1]`/`[S2]` inline citations, timeouts, and clean error handling.
- **Safer Repo Hygiene:** Added `.gitignore`, `.env.example`, `.streamlit/config.toml`, and `.streamlit/secrets.toml.example`.

## Local Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env  # add your GEMINI_API_KEY

# Build the compact legal chunk store (no API key needed)
python build_index.py

# Optional: also generate compact float16 Gemini embeddings for hybrid search
# python build_index.py --embeddings

# Run the app
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (make sure `.env`, `.venv/`, and old `*.npy`/`*.bin`/`*.pkl` files remain ignored via `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your GitHub repository, branch (`main`), and main file path: **`app.py`**.
4. Open **Advanced settings → Secrets** and add:
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key-here"
   ```
5. Click **Deploy**.

## Project Structure

```text
├── app.py                      # Main Streamlit Community Cloud entry point
├── build_index.py              # Builds compact data/chunks.jsonl.gz (+ optional Gemini embeddings)
├── src/
│   ├── config.py               # Paths, secret loading, dataset catalog, model defaults
│   ├── ingest.py               # Format-aware parsers (JSON FAQ, TSV IPC/Cases/Constitution, Bare Acts)
│   ├── retriever.py            # BM25 + optional Gemini dense-vector hybrid retriever (RRF)
│   ├── gemini_client.py        # Multi-turn streaming Gemini REST client with citations
│   └── ifsc_lookup.py          # Streaming bank IFSC lookup (zero RAG pollution)
├── LawLLM/law_llm_app.py       # Backwards-compatible wrapper forwarding to app.py
├── data/                       # Compact prebuilt index (chunks.jsonl.gz, bank_ifsc.tsv.gz)
└── .streamlit/                 # Theme config & secrets template
```

⚡ *Powered by Galácticos*
