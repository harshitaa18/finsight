"""Central settings, read from environment variables or a .env file."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    database_url: str = "postgresql://finsight:finsight@localhost:5432/finsight"
    gemini_api_key: str = "unset"  # the cloud dev proxy injects the real key; locally set it in .env
    embed_model: str = "BAAI/bge-small-en-v1.5"
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    # flash-lite: the free tier allows only ~20 requests/day for gemini-3.5-flash (measured: 429
    # "GenerateRequestsPerDayPerProjectPerModel-FreeTier", limit 20), far too few for 150-question evals.
    llm_model: str = "gemini-3.5-flash-lite"
    judge_model: str = "gemini-3.5-flash-lite"
    # Claude backend (LLM_MODEL=claude-haiku-5-5, JUDGE_MODEL=claude-sonnet-5-6): thinking depth / cost
    claude_effort: str = "low"
    reasoning_effort: str | None = None  # None = provider default; e.g. "none"/"low" for faster, cheaper calls

    data_dir: Path = ROOT / "data"
    fb_dir: Path = ROOT / "data" / "raw" / "financebench"

    # chunking (in words; ~1.3 tokens/word for English financial text)
    chunk_words: int = 250
    chunk_overlap_words: int = 50
    top_k: int = 5


settings = Settings()
