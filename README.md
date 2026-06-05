# YouTube RAG Summarizer

> A complete **Retrieval-Augmented Generation** (RAG) application that fetches a
> YouTube video's transcript, indexes it, produces a faithful summary, and lets
> you ask questions about the video — all powered by **LangChain**, **Hugging
> Face** models, and **FAISS**. Anti-hallucination techniques and RAGAS-based
> evaluation (faithfulness, answer relevancy, context precision) are baked in.

The project ships with a **FastAPI backend** and a **Chrome / Firefox browser
extension** (MV3) that talks to it.

```
+--------------------+        HTTP         +-----------------------+
|  Browser Extension |  <----------------> |  FastAPI Backend      |
|  (popup + content) |   JSON REST API     |  (LangChain + HF +   |
+--------------------+                     |   FAISS + RAGAS)     |
                                           +-----------------------+
                                                     |
                                                     v
                                           +-----------------------+
                                           |  Hugging Face         |
                                           |  Inference API        |
                                           +-----------------------+
```

---

## Features

- **Transcript fetch** via `youtube-transcript-api` (works for any public video
  with captions) and metadata via the YouTube Data API v3.
- **RAG ingestion pipeline** that records each step with timing so you can
  debug the full chain:
  1. Fetch transcript
  2. Chunk with timestamp preservation
  3. Embed with a Hugging Face sentence-transformer
  4. Store in a per-video FAISS index on disk
- **Two summarisation strategies** (`map_reduce` and `stuff`) implemented with
  LangChain's `MapReduceDocumentsChain` and `StuffDocumentsChain`.
- **RAG question-answering** with explicit `context -> question -> answer`
  grounding and timestamp citations.
- **Anti-hallucination techniques**:
  - Strict system prompt: "Answer only from context; say I don't know otherwise"
  - Low temperature (0.1) for both LLM and judge
  - Refusal-pattern detection
  - Faithfulness evaluation
  - RAGAS metrics (optional) for context precision / recall
  - Per-step latency logging
- **Browser extension** with three tabs:
  - **Summary** – one-click ingest + summarise
  - **Ask** – ask anything, get cited answers + metrics
  - **Pipeline** – live view of the step-by-step output
- **Fully testable** with pytest (URL parsing, text splitting, prompt formatting,
  evaluation heuristics).

---

## Folder Structure

```
YT-Summarizer/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                # FastAPI entry point
│   │   ├── config.py              # Settings (pydantic-settings) from .env
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   └── routes.py          # /ingest, /summarize, /ask, /videos, /health
│   │   ├── core/
│   │   │   ├── __init__.py
│   │   │   ├── youtube.py         # YouTubeFetcher (transcript + metadata)
│   │   │   ├── embeddings.py      # HuggingFaceEmbeddings factory
│   │   │   ├── vectorstore.py     # FAISS manager (per-video indexes)
│   │   │   ├── llm.py             # HF Inference API LLM wrapper
│   │   │   └── prompts.py         # All prompt templates
│   │   ├── pipeline/
│   │   │   ├── __init__.py
│   │   │   ├── ingestion.py       # fetch -> split -> embed -> store
│   │   │   ├── retrieval.py       # embed -> retrieve -> generate -> evaluate
│   │   │   └── summarization.py   # map_reduce / stuff summariser
│   │   ├── evaluation/
│   │   │   ├── __init__.py
│   │   │   └── metrics.py         # RAGAS + custom judge + heuristics
│   │   ├── models/
│   │   │   ├── __init__.py
│   │   │   └── schemas.py         # Pydantic request/response schemas
│   │   └── utils/
│   │       ├── __init__.py
│   │       ├── helpers.py
│   │       └── text_splitter.py
│   ├── tests/                     # pytest suite
│   ├── data/                      # vector store + cache
│   ├── logs/                      # log files
│   └── requirements.txt
├── extension/
│   ├── manifest.json
│   ├── popup.html
│   ├── popup.js
│   ├── content.js
│   ├── content.css
│   ├── background.js
│   ├── styles.css
│   └── icons/
├── scripts/
│   ├── run_backend.py             # uvicorn launcher
│   ├── test_pipeline.py           # end-to-end CLI test
│   └── check_hf.py                # verify HF token + models
├── docs/
│   └── ARCHITECTURE.md
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Get API keys

| Key                       | Where to get it                                                  |
| ------------------------- | ---------------------------------------------------------------- |
| `HUGGINGFACEHUB_API_TOKEN`| <https://huggingface.co/settings/tokens> (free)                 |
| `YOUTUBE_API_KEY`         | <https://console.cloud.google.com/> → enable **YouTube Data API v3** |

### 2. Configure the environment

```bash
cp .env.example .env
# Edit .env and fill in your tokens
```

### 3. Install dependencies

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 4. Verify Hugging Face access

```bash
python scripts/check_hf.py
```

You should see both the LLM and embedding model respond.

### 5. Run the backend

```bash
python scripts/run_backend.py
# or:
# cd backend && uvicorn app.main:app --reload
```

The API is now at <http://127.0.0.1:8000> and the interactive docs at
<http://127.0.0.1:8000/docs>.

### 6. End-to-end CLI test

```bash
python scripts/test_pipeline.py "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
```

This will:
1. Ingest the video
2. Summarize it
3. Ask 3 example questions
4. Print step-by-step timings and metrics

### 7. Load the browser extension

- Chrome: open `chrome://extensions`, enable **Developer mode**, click **Load
  unpacked**, select the `extension/` folder.
- Firefox: open `about:debugging#/runtime/this-firefox`, click **Load
  Temporary Add-on…**, pick `extension/manifest.json`.

Open any YouTube video and click the extension icon → **Index this video** →
**Summarize** / **Ask**.

---

## API Reference

All endpoints are mounted under `/api/v1`.

### `GET /api/v1/health`

Liveness probe + model info.

```json
{
  "status": "ok",
  "version": "1.0.0",
  "indexed_videos": 3,
  "models": {
    "embedding": "sentence-transformers/all-MiniLM-L6-v2",
    "llm": "mistralai/Mistral-7B-Instruct-v0.3",
    "fallback_llm": "HuggingFaceH4/zephyr-7b-beta"
  }
}
```

### `POST /api/v1/ingest`

Fetch transcript → chunk → embed → store.

**Request**
```json
{ "video_url": "https://www.youtube.com/watch?v=...", "force": false }
```

**Response (truncated)**
```json
{
  "video_id": "abc12345678",
  "success": true,
  "steps": [
    { "name": "1_fetch_transcript", "status": "success", "duration_ms": 1823.4, "details": { "num_segments": 312, "transcript_chars": 18420 } },
    { "name": "2_split_chunks",     "status": "success", "duration_ms": 12.7,    "details": { "num_chunks": 26 } },
    { "name": "3_embed_and_store",  "status": "success", "duration_ms": 4302.1,  "details": { "num_vectors": 26 } }
  ],
  "metadata": { "title": "...", "channel": "...", "num_chunks": 26 }
}
```

### `POST /api/v1/summarize`

**Request**
```json
{ "video_url": "https://...", "strategy": "map_reduce", "evaluate": true }
```

**Response**
```json
{
  "video_id": "...",
  "title": "...",
  "channel": "...",
  "summary": "TL;DR ...\n- Key Point 1 [01:23] ...\n...",
  "steps": [...],
  "metrics": {
    "faithfulness": 0.91,
    "answer_relevancy": 0.85,
    "context_precision": 0.78,
    "overall": 0.85,
    "explanations": { "faithfulness": "..." }
  }
}
```

### `POST /api/v1/ask`

**Request**
```json
{ "video_url": "https://...", "question": "What is the main topic?", "evaluate": true }
```

**Response**
```json
{
  "answer": "The video is about ... [02:15]",
  "sources": [
    { "content": "...", "start_ts": "02:00", "end_ts": "02:30", "chunk_id": 5, "score": 0.42 }
  ],
  "metrics": { "faithfulness": 0.93, "answer_relevancy": 0.88, "context_precision": 0.82 }
}
```

### `GET /api/v1/videos`  &  `DELETE /api/v1/videos/{video_id}`

List / delete indexed videos.

---

## Anti-Hallucination Techniques

The system is built ground-up to minimise hallucination:

| Layer              | Technique                                                   |
| ------------------ | ----------------------------------------------------------- |
| **Retrieval**      | Top-k similarity search with FAISS; multi-query retriever   |
| **Prompting**      | Strict "answer only from context" + "say I don't know" rule |
| **Grounding**      | Every claim must be inferable from the retrieved chunks    |
| **Citations**      | LLM is told to include `[mm:ss]` timestamps                 |
| **LLM config**     | `temperature=0.1`, `repetition_penalty=1.05`                |
| **Faithfulness**   | LLM-judge scores the answer against the context (0-1)       |
| **Answer relevancy** | LLM-judge scores whether the answer addresses the question |
| **Context precision** | LLM-judge scores whether the retrieved context is relevant |
| **Refusal detection** | Heuristic regex over the answer text                    |
| **Overlap ratio**  | Token-overlap between answer and retrieved context          |
| **RAGAS** (optional)| Independent open-source library that re-scores the same 3   |
| **Fallback LLM**   | If primary LLM fails, automatically retry with backup model |

If `metrics.faithfulness < 0.5` or `metrics.refused_to_answer == true`,
the extension surfaces a warning to the user.

---

## Evaluation Metrics

Custom LLM-judge metrics (always available, no extra cost beyond the main
LLM call):

- **faithfulness** – 0-1, higher = answer is supported by retrieved context
- **answer_relevancy** – 0-1, higher = answer actually addresses the question
- **context_precision** – 0-1, higher = retrieved chunks are relevant
- **hallucination_score** – 1 - faithfulness
- **overlap_ratio** – lexical overlap between answer and context
- **refused_to_answer** – boolean, did the LLM politely decline?

RAGAS metrics (optional, computed if `ragas` is importable):

- faithfulness, answer_relevancy, context_precision, context_recall

Configure via `ENABLE_EVALUATION=true` in `.env`.

---

## Testing

```bash
cd backend
pytest -v
```

Coverage spans URL parsing, ISO 8601 duration, text splitting with
timestamps, prompt formatting, and evaluation heuristics.

---

## Troubleshooting

| Symptom                                | Fix                                                                              |
| -------------------------------------- | -------------------------------------------------------------------------------- |
| `HUGGINGFACEHUB_API_TOKEN is not set`  | Add it to `.env`                                                                 |
| `No transcript available`              | The video has no captions. Try a different video.                                |
| `Could not init YouTube Data API`      | YouTube API key missing/invalid. The transcript fetch still works without it.    |
| `RAGAS not available`                  | `pip install ragas datasets` (optional)                                          |
| 401 from HF API                        | Token invalid / expired / model gated. Check the model page on huggingface.co    |
| HF Inference "Model is currently loading" | Wait ~30s and retry. The first call of a new model triggers a cold start. |

---

## License

MIT. Use freely; attribution appreciated.
