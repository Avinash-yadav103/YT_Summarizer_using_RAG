"""
Summarization pipeline.

Two strategies are supported:

* "stuff" - dump ALL retrieved chunks into a single prompt. Best for
  short videos. Risk: context overflow.

* "map_reduce" (default) - summarize each chunk independently
  ("map" step) then summarize the partial summaries ("reduce" step).
  Scales to long videos and is what we use by default.

The "map_reduce" approach is implemented with LangChain's
MapReduceDocumentsChain + StuffDocumentsChain, all driven by our
HF LLM.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

try:
    # langchain >= 1.0
    from langchain_classic.chains.combine_documents.reduce import ReduceDocumentsChain
    from langchain_classic.chains.combine_documents.stuff import StuffDocumentsChain
    from langchain_classic.chains.llm import LLMChain
    _HAS_MAPREDUCE_CHAIN = False
except ImportError:  # langchain < 1.0
    try:
        from langchain.chains.combine_documents.reduce import ReduceDocumentsChain
        from langchain.chains.combine_documents.stuff import StuffDocumentsChain
        from langchain.chains.llm import LLMChain
        _HAS_MAPREDUCE_CHAIN = False
    except ImportError:
        from langchain.chains.combine_documents import (
            MapReduceDocumentsChain,
            StuffDocumentsChain,
        )
        from langchain.chains.llm import LLMChain
        _HAS_MAPREDUCE_CHAIN = True
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from loguru import logger

from app.config import get_settings
from app.core.llm import get_llm
from app.core.prompts import SUMMARIZATION_PROMPT
from app.core.vectorstore import VectorStoreManager
from app.core.youtube import extract_video_id
from app.evaluation.metrics import RAGEvaluator
from app.utils.helpers import setup_logging


# --------------------------------------------------------------------- #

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
class SummaryResult:
    video_id: str
    strategy: str
    summary: str
    success: bool
    title: str = ""
    channel: str = ""
    steps: List[StepResult] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "video_id": self.video_id,
            "title": self.title,
            "channel": self.channel,
            "strategy": self.strategy,
            "summary": self.summary,
            "success": self.success,
            "steps": [s.to_dict() for s in self.steps],
            "metrics": self.metrics,
            "error": self.error,
        }


# --------------------------------------------------------------------- #

# Map-step prompt: summarize a single chunk in 2-3 sentences.
MAP_PROMPT = PromptTemplate(
    input_variables=["context"],
    template="""You are summarizing a portion of a YouTube video transcript.

Write a CONCISE summary (2-4 sentences) of the following excerpt.
Stick strictly to what is said; do not add information.
Include [mm:ss] timestamps if you can infer them from markers in the text.

EXCERPT:
\"\"\"
{context}
\"\"\"

PARTIAL SUMMARY:""",
)


# Reduce-step prompt: combine the partial summaries into a final
# structured summary. We reuse the SUMMARIZATION_PROMPT but feed it
# the joined partials as "context".
REDUCE_PROMPT = SUMMARIZATION_PROMPT


# --------------------------------------------------------------------- #

class SummarizationPipeline:
    def __init__(
        self,
        vectorstore: Optional[VectorStoreManager] = None,
        evaluator: Optional[RAGEvaluator] = None,
        max_words: int = 350,
    ):
        setup_logging()
        self.settings = get_settings()
        self.vectorstore = vectorstore or VectorStoreManager()
        self.evaluator = evaluator or (
            RAGEvaluator() if self.settings.enable_evaluation else None
        )
        self.max_words = max_words

    # ------------------------------------------------------------------ #
    def run(
        self,
        url_or_id: str,
        strategy: str = "map_reduce",
        evaluate: bool = True,
    ) -> SummaryResult:
        video_id = extract_video_id(url_or_id)
        result = SummaryResult(
            video_id=video_id, strategy=strategy, summary="", success=False
        )

        logger.info(f"=== Summarization pipeline: video={video_id} strategy={strategy} ===")

        if strategy not in {"map_reduce", "stuff"}:
            result.error = f"Unknown strategy '{strategy}'"
            return result

        # Step 1: load all chunks
        step1 = self._timed("1_load_chunks", self._load_chunks, video_id)
        result.steps.append(step1)
        if step1.status == "failed":
            result.error = step1.error
            return result

        documents = step1.details["documents"]
        title = step1.details.get("title", "")
        channel = step1.details.get("channel", "")
        result.title = title
        result.channel = channel

        # Step 2: build summary
        step2 = self._timed(
            "2_generate_summary", self._generate_summary, strategy, documents, title
        )
        result.steps.append(step2)
        if step2.status == "failed":
            result.error = step2.error
            return result

        result.summary = step2.details["summary"]

        # Step 3: evaluate
        if evaluate and self.evaluator is not None:
            # Build a context string from the chunks we used
            ctx = "\n\n".join(d.page_content for d in documents[: self.settings.retriever_k * 2])
            step3 = self._timed(
                "3_evaluate",
                self._evaluate,
                question="Summarize the video.",
                answer=result.summary,
                context=ctx,
            )
            result.steps.append(step3)
            if step3.status == "success":
                result.metrics = step3.details["metrics"]

        result.success = True
        logger.info(f"=== Summarization pipeline finished: success={result.success} ===")
        return result

    # ------------------------------------------------------------------ #
    def _load_chunks(self, video_id: str) -> Dict[str, Any]:
        store = self.vectorstore.load(video_id)
        if store is None:
            raise FileNotFoundError(
                f"No index for {video_id}. Run ingestion first."
            )
        # Pull all chunks by searching with a dummy query for high k
        # (cheaper than walking the docstore).
        docs = store.similarity_search("summary overview", k=200)
        title = ""
        channel = ""
        try:
            import json
            meta_path = self.vectorstore._video_path(video_id) / "video_meta.json"
            if meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as f:
                    m = json.load(f)
                    title = m.get("title", "")
                    channel = m.get("channel", "")
        except Exception:
            pass
        return {"documents": docs, "title": title, "channel": channel}

    def _generate_summary(
        self, strategy: str, documents: List[Document], title: str
    ) -> Dict[str, Any]:
        llm = get_llm().get_llm()

        if strategy == "stuff":
            summary = self._stuff_summary(llm, documents, title)
        else:
            summary = self._map_reduce_summary(llm, documents, title)
        return {"summary": summary}

    def _stuff_summary(
        self, llm, documents: List[Document], title: str
    ) -> str:
        context = "\n\n---\n\n".join(d.page_content for d in documents)
        prompt = SUMMARIZATION_PROMPT.format(
            title=title or "Unknown video",
            context=context,
            max_words=self.max_words,
        )
        return llm.invoke(prompt).strip()

    def _map_reduce_summary(
        self, llm, documents: List[Document], title: str
    ) -> str:
        # Map chain: summarize each chunk
        map_chain = LLMChain(llm=llm, prompt=MAP_PROMPT)

        # Reduce chain: combine partial summaries into a final summary
        reduce_llm_chain = LLMChain(
            llm=llm,
            prompt=REDUCE_PROMPT.partial(max_words=self.max_words),
        )

        # Combine partial summaries by stuffing them into the reduce prompt
        combine_documents_chain = StuffDocumentsChain(
            llm_chain=reduce_llm_chain,
            document_variable_name="context",
        )

        if _HAS_MAPREDUCE_CHAIN:
            # Older LangChain API
            reduce_chain = MapReduceDocumentsChain(
                llm_chain=map_chain,
                combine_document_chain=combine_documents_chain,
                document_variable_name="context",
                return_intermediate_steps=False,
            )
            out = reduce_chain.invoke(documents)
            if isinstance(out, dict):
                return out.get("output_text", "").strip()
            return str(out).strip()

        # Newer LangChain API: build map-reduce from ReduceDocumentsChain
        # The reduce step itself batches & summarizes the partial outputs
        # iteratively until they fit in the LLM context.
        reduce_documents_chain = ReduceDocumentsChain(
            combine_documents_chain=combine_documents_chain,
            collapse_documents_chain=combine_documents_chain,
            token_max=3000,
        )

        # Manual map -> reduce (newer API doesn't ship a single
        # MapReduceDocumentsChain anymore).
        partial_summaries = []
        for doc in documents:
            out = map_chain.invoke({"context": doc.page_content})
            if isinstance(out, dict):
                partial_summaries.append(
                    Document(
                        page_content=out.get("text", "").strip(),
                        metadata=doc.metadata,
                    )
                )
            else:
                partial_summaries.append(
                    Document(page_content=str(out).strip(), metadata=doc.metadata)
                )

        final = reduce_documents_chain.invoke(partial_summaries)
        if isinstance(final, dict):
            return final.get("output_text", "").strip()
        return str(final).strip()

    def _evaluate(self, question: str, answer: str, context: str) -> Dict[str, Any]:
        metrics = self.evaluator.evaluate(
            question=question, answer=answer, context=context
        )
        return {"metrics": metrics.to_dict()}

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
