"""Central configuration. Everything overridable by env var, nothing hardcoded."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# Load .env before any Settings field default is evaluated. Without this the
# dataclass field factories below read a bare environment and every value
# silently falls back to its default - which looks exactly like "my API key
# does not work".
try:
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True), override=False)
except ImportError:  # python-dotenv is optional; real env vars still work
    pass


def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


def _env_bool(key: str, default: bool = False) -> bool:
    v = _env(key)
    return default if not v else v.lower() in {"1", "true", "yes", "on"}


def _env_float(key: str) -> Optional[float]:
    v = _env(key)
    return float(v) if v else None


@dataclass
class Settings:
    # ---- LLM provider (OpenAI-compatible; works with OpenRouter, OpenAI,
    # Groq, Together, or a local vLLM/Ollama endpoint) -------------------
    api_key: str = field(default_factory=lambda: _env("LLM_API_KEY") or _env("OPENROUTER_API_KEY") or _env("OPENAI_API_KEY"))
    base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL", "https://openrouter.ai/api/v1"))
    model: str = field(default_factory=lambda: _env("LLM_MODEL", "google/gemini-3-flash-preview"))
    strong_model: str = field(default_factory=lambda: _env("LLM_STRONG_MODEL", ""))
    # Comma-separated backup models, tried in order when the primary is
    # rate-limited (429) or its upstream is down (5xx). This is what keeps a
    # free-tier run alive when one provider's quota is exhausted.
    fallback_models: list[str] = field(
        default_factory=lambda: [
            m.strip() for m in _env("LLM_FALLBACK_MODELS").split(",") if m.strip()
        ]
    )
    temperature: float = field(default_factory=lambda: float(_env("LLM_TEMPERATURE", "0.3")))
    max_tokens: int = field(default_factory=lambda: int(_env("LLM_MAX_TOKENS", "16384")))
    request_timeout: int = field(default_factory=lambda: int(_env("LLM_TIMEOUT", "120")))
    max_retries: int = field(default_factory=lambda: int(_env("LLM_MAX_RETRIES", "3")))
    max_concurrency: int = field(default_factory=lambda: int(_env("LLM_MAX_CONCURRENCY", "4")))

    # Price per 1M tokens, for the cost line in the run manifest. No default:
    # a price that does not belong to LLM_MODEL yields an invented USD figure,
    # so unset means "cost not computed".
    price_in_per_m: Optional[float] = field(default_factory=lambda: _env_float("LLM_PRICE_IN"))
    price_out_per_m: Optional[float] = field(default_factory=lambda: _env_float("LLM_PRICE_OUT"))

    # ---- Embeddings ---------------------------------------------------
    # "auto" -> use the API embedding model if reachable, else local TF-IDF.
    embedding_backend: str = field(default_factory=lambda: _env("EMBEDDING_BACKEND", "auto"))
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "text-embedding-3-small"))
    embedding_base_url: str = field(default_factory=lambda: _env("EMBEDDING_BASE_URL", "https://api.openai.com/v1"))
    embedding_api_key: str = field(default_factory=lambda: _env("EMBEDDING_API_KEY") or _env("OPENAI_API_KEY"))

    # ---- RAG ----------------------------------------------------------
    chunk_target_words: int = field(default_factory=lambda: int(_env("CHUNK_TARGET_WORDS", "220")))
    chunk_overlap_words: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP_WORDS", "40")))
    retrieval_top_k: int = field(default_factory=lambda: int(_env("RETRIEVAL_TOP_K", "6")))

    # ---- Validation ----------------------------------------------------
    # FAITHFULNESS_THRESHOLD is the deprecated name; it still works, and the
    # new name wins when both are set.
    topical_grounding_threshold: float = field(default_factory=lambda: float(
        _env("TOPICAL_GROUNDING_THRESHOLD") or _env("FAITHFULNESS_THRESHOLD") or "0.35"))

    # ---- Upload limits (a public demo runs on the owner's key) ----------
    # Keep maxUploadSize in .streamlit/config.toml equal to max_upload_mb.
    max_upload_mb: int = field(default_factory=lambda: int(_env("MAX_UPLOAD_MB", "10")))
    max_document_words: int = field(default_factory=lambda: int(_env("MAX_DOCUMENT_WORDS", "20000")))  # 0 = no cap

    # ---- Runtime -------------------------------------------------------
    offline: bool = field(default_factory=lambda: _env_bool("TKP_OFFLINE", False))
    cache_dir: Path = field(default_factory=lambda: Path(_env("TKP_CACHE_DIR", ".cache/llm")))
    output_dir: Path = field(default_factory=lambda: Path(_env("TKP_OUTPUT_DIR", "outputs")))
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))

    # Curriculum alignment is intentionally a config flag, not an implementation.
    curriculum_board: str = field(default_factory=lambda: _env("CURRICULUM_BOARD", "generic"))

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)

    @property
    def use_mock(self) -> bool:
        """Fall back to the deterministic mock provider when no key is present."""
        return self.offline or not self.has_api_key

    def resolve_model(self, tier: str = "fast") -> str:
        if tier == "strong" and self.strong_model:
            return self.strong_model
        return self.model

    def model_chain(self, tier: str = "fast") -> list[str]:
        """Primary model followed by fallbacks, de-duplicated, order preserved."""
        chain = [self.resolve_model(tier), *self.fallback_models]
        return list(dict.fromkeys(m for m in chain if m))


settings = Settings()


def startup_warnings() -> list[str]:
    """Human-readable configuration problems, surfaced by the API and the UI."""
    warnings: list[str] = []
    if _env("FAITHFULNESS_THRESHOLD"):
        warnings.append(
            "FAITHFULNESS_THRESHOLD is deprecated (the check measures topical "
            "similarity, not faithfulness). It still works; rename it to "
            "TOPICAL_GROUNDING_THRESHOLD."
        )
    if not settings.has_api_key:
        warnings.append(
            "No LLM_API_KEY found - running the deterministic mock provider."
        )
        if Path(".env.example").exists() and not Path(".env").exists():
            warnings.append(
                "Found .env.example but no .env. .env.example is only a template; "
                "the app never reads it. Run: cp .env.example .env"
            )
    elif "generativelanguage.googleapis.com" in settings.base_url and \
            not settings.model.startswith("gemini"):
        warnings.append(
            f"LLM_BASE_URL points at the Gemini endpoint but LLM_MODEL is "
            f"{settings.model!r}. Gemini model ids start with 'gemini-'."
        )
    elif settings.api_key.startswith("AIza") and \
            "generativelanguage.googleapis.com" not in settings.base_url:
        warnings.append(
            "Your key looks like a Google AI Studio key (starts with 'AIza') but "
            "LLM_BASE_URL is not the Gemini endpoint. Set LLM_BASE_URL="
            "https://generativelanguage.googleapis.com/v1beta/openai/"
        )
    return warnings
