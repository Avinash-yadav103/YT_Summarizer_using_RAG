"""
Central configuration loaded from environment variables.
All tunables (models, chunk sizes, paths, etc.) live here.
"""
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# Project root = parent of backend/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Application settings, loaded from .env / environment."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE) if ENV_FILE.exists() else None,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---------- API Keys ----------
    huggingfacehub_api_token: str = Field(..., alias="HUGGINGFACEHUB_API_TOKEN")
    youtube_api_key: Optional[str] = Field(default=None, alias="YOUTUBE_API_KEY")

    # ---------- Server ----------
    backend_host: str = Field(default="127.0.0.1", alias="BACKEND_HOST")
    backend_port: int = Field(default=8000, alias="BACKEND_PORT")
    backend_reload: bool = Field(default=True, alias="BACKEND_RELOAD")

    # ---------- Models ----------
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", alias="EMBEDDING_MODEL"
    )
    llm_model: str = Field(
        default="mistralai/Mistral-7B-Instruct-v0.3", alias="LLM_MODEL"
    )
    fallback_llm_model: str = Field(
        default="HuggingFaceH4/zephyr-7b-beta", alias="FALLBACK_LLM_MODEL"
    )
    embedding_device: str = Field(default="cpu", alias="EMBEDDING_DEVICE")
    evaluation_model: str = Field(
        default="mistralai/Mistral-7B-Instruct-v0.3", alias="EVALUATION_MODEL"
    )

    # ---------- Storage ----------
    vector_store_path: str = Field(default="./data/vector_store", alias="VECTOR_STORE_PATH")
    cache_dir: str = Field(default="./data/cache", alias="CACHE_DIR")

    # ---------- RAG tuning ----------
    chunk_size: int = Field(default=1000, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=200, alias="CHUNK_OVERLAP")
    retriever_k: int = Field(default=4, alias="RETRIEVER_K")
    max_tokens: int = Field(default=1024, alias="MAX_TOKENS")
    temperature: float = Field(default=0.1, alias="TEMPERATURE")

    # ---------- Evaluation ----------
    enable_evaluation: bool = Field(default=True, alias="ENABLE_EVALUATION")

    # ---------- Derived paths ----------
    @property
    def vector_store_abs_path(self) -> Path:
        path = Path(self.vector_store_path)
        if not path.is_absolute():
            path = BACKEND_ROOT / path
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def cache_abs_path(self) -> Path:
        path = Path(self.cache_dir)
        if not path.is_absolute():
            path = BACKEND_ROOT / path
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def logs_path(self) -> Path:
        path = BACKEND_ROOT / "logs"
        path.mkdir(parents=True, exist_ok=True)
        return path


# Singleton-style accessor; lazy so missing env vars don't crash on import.
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
