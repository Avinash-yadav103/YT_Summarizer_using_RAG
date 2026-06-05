"""
LLM wrapper for Hugging Face Inference API.

Uses langchain-huggingface's HuggingFaceEndpoint under the hood. Adds
robust retry / fallback handling, low default temperature, and the
ability to swap to a different HF model at runtime.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

from langchain_huggingface import HuggingFaceEndpoint
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings


class HFChatLLM:
    """
    Thin wrapper that returns a configured LangChain chat LLM pointing
    at the Hugging Face Inference API.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ):
        self.settings = get_settings()
        self.model = model or self.settings.llm_model
        self.temperature = (
            temperature if temperature is not None else self.settings.temperature
        )
        self.max_tokens = max_tokens or self.settings.max_tokens
        self._llm: Optional[HuggingFaceEndpoint] = None
        self._fallback_llm: Optional[HuggingFaceEndpoint] = None

    # ------------------------------------------------------------------ #
    def _build_kwargs(self, model: str) -> dict:
        return {
            "repo_id": model,
            "task": "text-generation",
            "max_new_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": 0.95,
            "repetition_penalty": 1.05,
            "return_full_text": False,
            "timeout": 120,
        }

    # ------------------------------------------------------------------ #
    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _init_endpoint(self, model: str) -> HuggingFaceEndpoint:
        if not self.settings.huggingfacehub_api_token:
            raise ValueError(
                "HUGGINGFACEHUB_API_TOKEN is not set. "
                "Add it to your .env file."
            )
        os.environ["HUGGINGFACEHUB_API_TOKEN"] = self.settings.huggingfacehub_api_token
        os.environ["HF_TOKEN"] = self.settings.huggingfacehub_api_token

        logger.info(f"Initializing HF Endpoint: {model}")
        return HuggingFaceEndpoint(**self._build_kwargs(model))

    # ------------------------------------------------------------------ #
    def get_llm(self, use_fallback: bool = False) -> HuggingFaceEndpoint:
        if use_fallback:
            if self._fallback_llm is None:
                self._fallback_llm = self._init_endpoint(
                    self.settings.fallback_llm_model
                )
            return self._fallback_llm
        if self._llm is None:
            try:
                self._llm = self._init_endpoint(self.model)
            except Exception as exc:
                logger.warning(
                    f"Primary LLM {self.model} failed to init: {exc}. "
                    f"Falling back to {self.settings.fallback_llm_model}"
                )
                self._llm = self._init_endpoint(self.settings.fallback_llm_model)
        return self._llm

    # ------------------------------------------------------------------ #
    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    def invoke(self, prompt: str, use_fallback: bool = False) -> str:
        llm = self.get_llm(use_fallback=use_fallback)
        try:
            return llm.invoke(prompt).strip()
        except Exception as exc:
            logger.warning(f"LLM invoke failed with {self.model}: {exc}")
            if not use_fallback:
                logger.info("Retrying with fallback model")
                return self.invoke(prompt, use_fallback=True)
            raise


# Cached default LLM
_default_llm: Optional[HFChatLLM] = None


def get_llm(**kwargs) -> HFChatLLM:
    global _default_llm
    if _default_llm is None or kwargs:
        return HFChatLLM(**kwargs)
    return _default_llm


def reset_llm_cache() -> None:
    global _default_llm
    _default_llm = None
