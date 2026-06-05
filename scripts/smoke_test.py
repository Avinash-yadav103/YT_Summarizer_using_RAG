"""Quick smoke test of the full system (no LLM calls)."""
import os
os.environ["HUGGINGFACEHUB_API_TOKEN"] = "hf_dummy"

from app.config import get_settings
from app.core.youtube import extract_video_id
from app.utils.text_splitter import TranscriptSplitter
from app.core.youtube import TranscriptSegment
from app.core.prompts import SUMMARIZATION_PROMPT, QA_PROMPT
from app.evaluation.metrics import RAGEvaluator

s = get_settings()
print("=== Configuration loaded ===")
print(f"  Embedding model : {s.embedding_model}")
print(f"  LLM model       : {s.llm_model}")
print(f"  Fallback LLM    : {s.fallback_llm_model}")
print(f"  Chunk size      : {s.chunk_size}")
print(f"  Retriever k     : {s.retriever_k}")
print(f"  Vector store    : {s.vector_store_abs_path}")
print()

ids = [
    "dQw4w9WgXcQ",
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    "https://youtu.be/dQw4w9WgXcQ?t=42",
    "https://www.youtube.com/shorts/dQw4w9WgXcQ",
]
print("=== Video ID extraction ===")
for u in ids:
    print(f"  {u:55s} -> {extract_video_id(u)}")
print()

splitter = TranscriptSplitter(chunk_size=80, chunk_overlap=20)
segs = [
    TranscriptSegment(text="Welcome to my channel today we discuss retrieval augmented generation", start=0, duration=5),
    TranscriptSegment(text="and how it can be used with langchain to answer questions", start=5, duration=4),
    TranscriptSegment(text="about any YouTube video using Hugging Face models", start=9, duration=4),
]
docs = splitter.split_segments(segs)
print(f"=== Text splitter output ===  ({len(docs)} chunks)")
for d in docs:
    ts = d.metadata.get("start_ts", "")
    print(f"  [{ts}] {d.page_content[:60]}...")
print()

s_msg = SUMMARIZATION_PROMPT.format(title="Test", context="ctx", max_words=200)
qa_msgs = QA_PROMPT.format_messages(title="Test", context="ctx", question="What?")
print("=== Prompts ===")
print(f"  SUMMARIZATION_PROMPT chars: {len(s_msg)}")
print(f"  QA_PROMPT messages: {len(qa_msgs)}")
print(f"  QA_PROMPT has anti-hallucination: {('I don' + chr(39) + 't have enough information') in qa_msgs[0].content}")
print()

ev = RAGEvaluator(use_ragas=False)
print("=== Evaluation heuristics ===")
REFUSAL = "I don't have enough information in the video to answer that."
print(f"  refusal detected (refusal text): {ev._is_refusal(REFUSAL)}")
print(f"  refusal detected (real answer) : {ev._is_refusal('The video discusses RAG.')}")
print(f"  overlap high                   : {ev._overlap_ratio('machine learning models', 'machine learning models are great')}")
print(f"  overlap zero                   : {ev._overlap_ratio('banana apple', 'dog cat fish')}")
print(f"  score parsing                  : {ev._parse_score('SCORE: 0.87')}")
print()
print("All modules load and basic operations work.")
