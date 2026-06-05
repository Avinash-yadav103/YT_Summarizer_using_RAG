# Architecture

```
                 +----------------------------------------+
                 |   Browser Extension (Chrome / Firefox) |
                 |   - popup.html / popup.js              |
                 |   - content.js (injects YT page)      |
                 +-------------------+--------------------+
                                     |
                          HTTP/JSON (fetch)
                                     |
                                     v
                 +----------------------------------------+
                 |           FastAPI backend              |
                 |              app.main:app              |
                 +-------------------+--------------------+
                                     |
       +------------------+----------+-----------+------------------+
       |                  |                      |                  |
       v                  v                      v                  v
+------------+   +----------------+   +-------------------+   +--------------+
| /ingest    |   | /summarize     |   | /ask              |   | /videos,     |
|            |   |                |   |                   |   | /health      |
+-----+------+   +-------+--------+   +---------+---------+   +--------------+
      |                    |                    |
      v                    v                    v
+------------+   +----------------+   +-------------------+
| Ingestion  |   | Summarization  |   | Retrieval         |
| Pipeline   |   | Pipeline       |   | Pipeline          |
|            |   | (map_reduce /  |   | (embed -> search  |
| step 1..3  |   |  stuff)        |   |  -> generate)     |
+-----+------+   +-------+--------+   +---------+---------+
      |                    |                    |
      +--------------------+--------------------+
                           |
                           v
        +----------------------------------------+
        |  Shared Core (app.core.*)               |
        |  - youtube.py     (transcript fetch)   |
        |  - embeddings.py  (HF sentence-tr.)    |
        |  - vectorstore.py (FAISS manager)      |
        |  - llm.py         (HF Inference API)   |
        |  - prompts.py     (grounded prompts)   |
        +-------------------+--------------------+
                            |
                            v
              +-----------------------------+
              |  External services          |
              |  - Hugging Face Inference   |
              |  - YouTube Data API v3      |
              |  - YouTube Transcript API   |
              +-----------------------------+

                 Evaluation layer (always runs after generation):
                 +---------------------------------------+
                 |  RAGEvaluator                          |
                 |  - LLM-judge (faithfulness, relevancy, |
                 |              context precision)        |
                 |  - RAGAS (optional)                    |
                 |  - Heuristics (refusal, overlap)       |
                 +---------------------------------------+
```

## Data flow — Ingestion

1. **YouTubeFetcher.fetch_video**
   - Extract video ID from URL.
   - Call YouTube Data API v3 for metadata (title, channel, stats).
   - Call `youtube-transcript-api` for the transcript.
2. **TranscriptSplitter.split_segments**
   - Tag every transcript line with `[mm:ss]`.
   - Recursively split with overlap so semantic boundaries are kept.
   - Preserve first/last timestamp in chunk metadata.
3. **VectorStoreManager.from_documents**
   - Use `HuggingFaceEmbeddings` to embed each chunk.
   - Persist FAISS index to `data/vector_store/video_<id>/`.
   - Save a small `video_meta.json` next to the index.

## Data flow — Summarization

```
ALL CHUNKS
    |
    |  (map) LLMChain(MAP_PROMPT)
    v
PARTIAL SUMMARIES
    |
    |  (reduce) StuffDocumentsChain(REDUCE_PROMPT)
    v
FINAL SUMMARY (TL;DR + bullets + quotes)
```

For very short videos, the `stuff` strategy is also exposed: it just dumps
all chunks into a single prompt.

## Data flow — Retrieval (RAG QA)

```
USER QUESTION
    |
    |  HuggingFaceEmbeddings.embed_query
    v
QUERY VECTOR --similarity search--->  TOP-K CHUNKS (FAISS)
                                          |
                                          v
                                    CONTEXT (joined with timestamps)
                                          |
                                          v
                                ChatPromptTemplate (system + context + Q)
                                          |
                                          v
                                HuggingFaceEndpoint.invoke(prompt)
                                          |
                                          v
                                       ANSWER
                                          |
                                          v
                                  RAGEvaluator.evaluate(...)
```

## Why this design?

- **Per-video FAISS indexes** — avoids cross-video interference and lets the
  extension cache results across sessions.
- **`map_reduce` for summarization** — scales to long videos; the LLM only
  ever sees small, focused chunks.
- **LLM-judge for evaluation** — keeps the dependency surface small (no
  second model for judging) and gives the user a number they can threshold
  on (e.g. only show answers with `faithfulness > 0.6`).
- **Refusal-first prompting** — for unanswerable questions the LLM is told
  to say "I don't have enough information", which is then detected
  heuristically and surfaced to the user as a refusal.
- **Browser extension ↔ backend over HTTP** — keeps the heavy ML out of the
  browser and lets the same backend power other clients (CLI, Streamlit,
  Discord bot, etc.) without changes.
