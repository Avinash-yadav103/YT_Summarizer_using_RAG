"""
Retrieval pipeline (RAG QA).

Steps:
  1. Embed the user question.
  2. Retrieve top-k relevant chunks from FAISS.
  3. Build the prompt (system + context + question).
  4. Call the LLM.
  5. Optionally run evaluation metrics on the answer.
  6. Return the answer, sources, and metrics.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from loguru import logger

from app.config import get_settings
from app.core.llm import get_llm
from app.core.prompts import QA_PROMPT
from app.core.vectorstore import VectorStoreManager
from app.core.youtube import extract_video_id
from app.evaluation.metrics import RAGEvaluator
from app.utils.helpers import setup_logging


# --------------------------------------------------------------------- #

@dataclass
class SourceChunk:
    content: str
    start_ts: str
    end_ts: str
    chunk_id: int
    score: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StepResult:
    name: str
    status: str
    duration_ms: float
    details: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalResult:
    video_id: str
    question: str
    answer: str
    success: bool
    steps: List[StepResult] = field(default_factory=list)
    sources: List[SourceChunk] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "video_id": self.video_id,
            "question": self.question,
            "answer": self.answer,
            "success": self.success,
            "steps": [s.to_dict() for s in self.steps],
            "sources": [s.to_dict() for s in self.sources],
            "metrics": self.metrics,
            "error": self.error,
        }


# --------------------------------------------------------------------- #

class RetrievalPipeline:
    """
    Question-answering pipeline over an indexed video.
    """

    def __init__(
        self,
        vectorstore: Optional[VectorStoreManager] = None,
        evaluator: Optional[RAGEvaluator] = None,
        k: Optional[int] = None,
    ):
        setup_logging()
        self.settings = get_settings()
        self.vectorstore = vectorstore or VectorStoreManager()
        self.k = k or self.settings.retriever_k
        self.evaluator = evaluator or (
            RAGEvaluator() if self.settings.enable_evaluation else None
        )

    # ------------------------------------------------------------------ #
    def run(
        self,
        url_or_id: str,
        question: str,
        evaluate: bool = True,
    ) -> RetrievalResult:
        video_id = extract_video_id(url_or_id)
        result = RetrievalResult(
            video_id=video_id, question=question, answer="", success=False
        )

        logger.info(f"=== Retrieval pipeline: video={video_id} question='{question}' ===")

        if not question.strip():
            result.error = "Empty question"
            return result

        # Step 1: embed question
        step1 = self._timed("1_embed_question", self._embed_question, question)
        result.steps.append(step1)
        if step1.status == "failed":
            result.error = step1.error
            return result

        # Step 2: retrieve
        step2 = self._timed("2_retrieve", self._retrieve, video_id, question)
        result.steps.append(step2)
        if step2.status == "failed":
            result.error = step2.error
            return result

        sources = step2.details["sources"]
        context_text = step2.details["context_text"]
        title = step2.details["title"]

        # Step 3: build prompt
        step3 = self._timed("3_build_prompt", self._build_prompt, question, context_text, title)
        result.steps.append(step3)

        # Step 4: generate
        step4 = self._timed("4_generate", self._generate, step3.details["prompt"])
        result.steps.append(step4)
        if step4.status == "failed":
            result.error = step4.error
            return result

        result.answer = step4.details["answer"]
        result.sources = sources

        # Step 5: evaluate (optional)
        if evaluate and self.evaluator is not None:
            step5 = self._timed(
                "5_evaluate", self._evaluate, question, result.answer, context_text, sources
            )
            result.steps.append(step5)
            if step5.status == "success":
                result.metrics = step5.details["metrics"]

        result.success = True
        logger.info(f"=== Retrieval pipeline finished: success={result.success} ===")
        return result

    # ------------------------------------------------------------------ #
    def _embed_question(self, question: str) -> Dict[str, Any]:
        emb = self.vectorstore.embeddings.embed_query(question)
        return {"dim": len(emb), "preview": emb[:4]}

    def _retrieve(self, video_id: str, question: str) -> Dict[str, Any]:
        docs_with_scores = self.vectorstore.similarity_search_with_score(
            video_id, question, k=self.k
        )
        if not docs_with_scores:
            return {"sources": [], "context_text": "", "title": ""}

        sources: List[SourceChunk] = []
        context_blocks: List[str] = []
        for i, (doc, score) in enumerate(docs_with_scores):
            md = doc.metadata or {}
            sources.append(
                SourceChunk(
                    content=doc.page_content,
                    start_ts=md.get("start_ts", ""),
                    end_ts=md.get("end_ts", ""),
                    chunk_id=md.get("chunk_id", i),
                    score=float(score) if score is not None else None,
                )
            )
            context_blocks.append(
                f"[Chunk {i+1} | {md.get('start_ts', '??:??')}-{md.get('end_ts', '??:??')}]\n"
                f"{doc.page_content}"
            )

        context_text = "\n\n---\n\n".join(context_blocks)
        title = sources[0].chunk_id  # placeholder
        # try to recover real title
        try:
            meta = sources[0]
        except Exception:
            meta = None

        # use first source metadata to find video title via stored JSON
        video_meta_path = self.vectorstore._video_path(video_id) / "video_meta.json"
        title = ""
        if video_meta_path.exists():
            import json
            try:
                with open(video_meta_path, "r", encoding="utf-8") as f:
                    title = json.load(f).get("title", "")
            except Exception:
                pass

        return {"sources": sources, "context_text": context_text, "title": title}

    def _build_prompt(self, question: str, context: str, title: str) -> Dict[str, Any]:
        prompt = QA_PROMPT.format_messages(
            title=title or "Unknown video",
            context=context or "(no context found)",
            question=question,
        )
        # Convert ChatPromptTemplate value to a string the LLM can ingest
        prompt_text = "\n\n".join(
            m.content if isinstance(m.content, str) else str(m.content)
            for m in prompt
        )
        return {"prompt": prompt_text}

    def _generate(self, prompt: str) -> Dict[str, Any]:
        llm = get_llm()
        answer = llm.invoke(prompt)
        return {"answer": answer}

    def _evaluate(
        self,
        question: str,
        answer: str,
        context: str,
        sources: List[SourceChunk],
    ) -> Dict[str, Any]:
        metrics = self.evaluator.evaluate(
            question=question,
            answer=answer,
            context=context,
            sources=[s.content for s in sources],
        )
        return {"metrics": metrics.to_dict()}

    # ------------------------------------------------------------------ #
    def _timed(self, name: str, func, *args, **kwargs) -> StepResult:
        start = time.perf_counter()
        try:
            details = func(*args, **kwargs)
            duration = (time.perf_counter() - start) * 1000
            return StepResult(
                name=name,
                status="success",
                duration_ms=round(duration, 2),
                details=details or {},
            )
        except Exception as exc:
            duration = (time.perf_counter() - start) * 1000
            logger.exception(f"Step {name} failed")
            return StepResult(
                name=name,
                status="failed",
                duration_ms=round(duration, 2),
                error=str(exc),
            )
