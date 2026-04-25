"""Runtime configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with sensible local defaults."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    gemini_chat_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_CHAT_MODEL")
    llm_provider: str = Field(default="none", alias="LLM_PROVIDER")
    policy_docs_path: Path = Field(default=Path("policies"), alias="POLICY_DOCS_PATH")
    hr_dataset_path: Path = Field(default=Path("WA_Fn-UseC_-HR-Employee-Attrition.csv"), alias="HR_DATASET_PATH")
    vector_store_path: Path = Field(default=Path("data/vector_store"), alias="VECTOR_STORE_PATH")
    chunk_size_tokens: int = Field(default=500, alias="CHUNK_SIZE_TOKENS")
    chunk_overlap_tokens: int = Field(default=100, alias="CHUNK_OVERLAP_TOKENS")
    retrieval_top_k: int = Field(default=5, alias="RETRIEVAL_TOP_K")
    similarity_threshold: float = Field(default=0.2, alias="SIMILARITY_THRESHOLD")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")


@lru_cache
def get_settings() -> Settings:

    return Settings()
