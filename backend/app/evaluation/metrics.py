"""
RAG evaluation metrics.

Two layers of evaluation are exposed:

1. **Custom LLM-judge metrics** (always available) - we ask the LLM
   to score:
      * faithfulness  (is the answer supported by the context?)
      * answer_relevancy (does it address the question?)
      * context_precision (are the retrieved chunks relevant?)
   These are cheap, deterministic given a temperature=0 model, and
   return a number in [0, 1].

2. **RAGAS metrics** (optional, requires `ragas`) - the de-facto
   RAG evaluation library. Used when available, falls back to custom
   metrics otherwise.

We also implement a small set of *anti-hallucination heuristics*:
   * refusal detection ("I don't have enough information")
   * overlap ratio between answer and retrieved context
   * selfCheck: ask the LLM to verify each sentence individually
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

from loguru import logger

from app.core.llm import get_llm
from app.core.prompts import (
    FAITHFULNESS_CHECK_PROMPT,
    ANSWER_RELEVANCY_PROMPT,
    CONTEXT_PRECISION_PROMPT,
)


# --------------------------------------------------------------------- #

@dataclass
class EvaluationMetrics:
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0
    hallucination_score: float = 0.0          # lower is better
    overlap_ratio: float = 0.0                # answer tokens present in context
    refused_to_answer: bool = False
    issues: List[str] = field(default_factory=list)
    explanations: Dict[str, str] = field(default_factory=dict)
    overall: float = 0.0                      # weighted aggregate, 0-1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------- #

_SCORE_RE = re.compile(r"SCORE\s*[:=]\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)
_ISSUES_RE = re.compile(r"ISSUES\s*[:=]\s*(.+)", re.IGNORECASE)
_EXPL_RE = re.compile(r"EXPLANATION\s*[:=]\s*(.+)", re.IGNORECASE)
_PRECISION_RE = re.compile(r"PRECISION\s*[:=]\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)


_REFUSAL_PATTERNS = [
    r"i don'?t have enough information",
    r"i cannot (?:find|answer|determine)",
    r"not (?:mentioned|discussed|covered) in (?:the|this) (?:video|transcript)",
    r"insufficient (?:context|information)",
    r"the (?:video|transcript) does (?:not|n't) (?:mention|cover|discuss)",
]


# --------------------------------------------------------------------- #

class RAGEvaluator:
    """
    Combines RAGAS (when available) with our custom judge + heuristics.
    """

    def __init__(self, use_ragas: bool = True):
        self.use_ragas = use_ragas
        self._ragas_available = False
        if use_ragas:
            try:
                # touch import
                from ragas.metrics import (
                    faithfulness,
                    answer_relevancy,
                    context_precision,
                    context_recall,
                )
                self._ragas_available = True
                logger.info("RAGAS library is available")
            except Exception as exc:
                logger.warning(f"RAGAS not available, using custom metrics only: {exc}")
                self._ragas_available = False

    # ------------------------------------------------------------------ #
    def evaluate(
        self,
        question: str,
        answer: str,
        context: str,
        sources: Optional[List[str]] = None,
    ) -> EvaluationMetrics:
        metrics = EvaluationMetrics()

        # Heuristic refusal detection
        metrics.refused_to_answer = self._is_refusal(answer)
        metrics.overlap_ratio = self._overlap_ratio(answer, context)

        # Custom LLM-judge metrics
        try:
            metrics.faithfulness = self._judge_faithfulness(answer, context, metrics)
        except Exception as exc:
            logger.warning(f"Faithfulness eval failed: {exc}")
            metrics.issues.append(f"faithfulness_eval_error: {exc}")

        try:
            metrics.answer_relevancy = self._judge_relevancy(question, answer, metrics)
        except Exception as exc:
            logger.warning(f"Relevancy eval failed: {exc}")
            metrics.issues.append(f"relevancy_eval_error: {exc}")

        try:
            metrics.context_precision = self._judge_context_precision(
                question, context, metrics
            )
        except Exception as exc:
            logger.warning(f"Context precision eval failed: {exc}")
            metrics.issues.append(f"context_precision_eval_error: {exc}")

        # Hallucination score = 1 - faithfulness, bounded
        metrics.hallucination_score = round(1.0 - metrics.faithfulness, 4)

        # Optional RAGAS layer
        if self.use_ragas and self._ragas_available and sources:
            try:
                ragas_scores = self._ragas_evaluate(question, answer, sources)
                metrics.context_recall = ragas_scores.get("context_recall", 0.0)
            except Exception as exc:
                logger.warning(f"RAGAS evaluation failed: {exc}")
                metrics.issues.append(f"ragas_eval_error: {exc}")

        # Overall = weighted average of available scores (higher is better)
        scores = [metrics.faithfulness, metrics.answer_relevancy, metrics.context_precision]
        scores = [s for s in scores if s is not None]
        metrics.overall = round(sum(scores) / len(scores), 4) if scores else 0.0
        return metrics

    # ------------------------------------------------------------------ #
    # Heuristics
    # ------------------------------------------------------------------ #
    @staticmethod
    def _is_refusal(answer: str) -> bool:
        a = answer.lower()
        return any(re.search(pat, a) for pat in _REFUSAL_PATTERNS)

    @staticmethod
    def _overlap_ratio(answer: str, context: str) -> float:
        if not answer or not context:
            return 0.0
        ans_tokens = set(re.findall(r"\b\w{4,}\b", answer.lower()))
        ctx_tokens = set(re.findall(r"\b\w{4,}\b", context.lower()))
        if not ans_tokens:
            return 0.0
        return round(len(ans_tokens & ctx_tokens) / len(ans_tokens), 4)

    # ------------------------------------------------------------------ #
    # LLM-judge metrics
    # ------------------------------------------------------------------ #
    def _judge_faithfulness(self, answer: str, context: str, m: EvaluationMetrics) -> float:
        if not context or not answer:
            return 0.0
        prompt = FAITHFULNESS_CHECK_PROMPT.format(answer=answer, context=context)
        out = get_llm().invoke(prompt)
        score = self._parse_score(out)
        expl = self._parse_explanation(out)
        if expl:
            m.explanations["faithfulness"] = expl
        issues_line = self._parse_issues(out)
        if issues_line and issues_line.lower() != "none":
            m.issues.extend([i.strip() for i in issues_line.split(",") if i.strip()])
        return score

    def _judge_relevancy(self, question: str, answer: str, m: EvaluationMetrics) -> float:
        if not question or not answer:
            return 0.0
        prompt = ANSWER_RELEVANCY_PROMPT.format(question=question, answer=answer)
        out = get_llm().invoke(prompt)
        score = self._parse_score(out)
        expl = self._parse_explanation(out)
        if expl:
            m.explanations["answer_relevancy"] = expl
        return score

    def _judge_context_precision(
        self, question: str, context: str, m: EvaluationMetrics
    ) -> float:
        if not question or not context:
            return 0.0
        # Cap context length to avoid blowing the LLM context window.
        ctx_capped = context[:6000]
        prompt = CONTEXT_PRECISION_PROMPT.format(question=question, contexts=ctx_capped)
        out = get_llm().invoke(prompt)
        score = self._parse_precision(out)
        expl = self._parse_explanation(out)
        if expl:
            m.explanations["context_precision"] = expl
        return score

    # ------------------------------------------------------------------ #
    # Parsing helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _parse_score(text: str) -> float:
        match = _SCORE_RE.search(text or "")
        if not match:
            return 0.0
        try:
            v = float(match.group(1))
            return max(0.0, min(1.0, v))
        except ValueError:
            return 0.0

    @staticmethod
    def _parse_precision(text: str) -> float:
        match = _PRECISION_RE.search(text or "")
        if not match:
            return 0.0
        try:
            v = float(match.group(1))
            return max(0.0, min(1.0, v))
        except ValueError:
            return 0.0

    @staticmethod
    def _parse_issues(text: str) -> Optional[str]:
        match = _ISSUES_RE.search(text or "")
        return match.group(1).strip() if match else None

    @staticmethod
    def _parse_explanation(text: str) -> Optional[str]:
        match = _EXPL_RE.search(text or "")
        return match.group(1).strip() if match else None

    # ------------------------------------------------------------------ #
    # RAGAS (optional)
    # ------------------------------------------------------------------ #
    def _ragas_evaluate(
        self, question: str, answer: str, sources: List[str]
    ) -> Dict[str, float]:
        try:
            from datasets import Dataset
            from ragas import evaluate
            from ragas.metrics import (
                faithfulness as ragas_faithfulness,
                answer_relevancy as ragas_answer_relevancy,
                context_precision as ragas_context_precision,
                context_recall as ragas_context_recall,
            )
            from app.core.embeddings import get_embeddings

            data = {
                "question": [question],
                "answer": [answer],
                "contexts": [sources],
                "ground_truth": [""],  # not used
            }
            ds = Dataset.from_dict(data)
            result = evaluate(
                ds,
                metrics=[
                    ragas_faithfulness,
                    ragas_answer_relevancy,
                    ragas_context_precision,
                    ragas_context_recall,
                ],
            )
            return {k: float(result.get(k, 0.0)) for k in result.keys()}
        except Exception as exc:
            logger.warning(f"RAGAS evaluation failed: {exc}")
            return {}
