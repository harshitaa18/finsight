"""Thin Gemini wrapper: structured (JSON) output, retries on rate limits, token accounting."""
import time
from dataclasses import dataclass

from google import genai
from google.genai import types
from pydantic import BaseModel

from .config import settings
from .tracing import observe, record_generation


@dataclass
class LLMResult:
    parsed: BaseModel | None
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float


_client: genai.Client | None = None


def client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=settings.gemini_api_key)
    return _client


@observe(name="llm", as_type="generation")
def generate(prompt: str, schema: type[BaseModel], model: str | None = None, temperature: float = 0.0, max_retries: int = 6) -> LLMResult:
    cfg = types.GenerateContentConfig(
        temperature=temperature,
        response_mime_type="application/json",
        response_schema=schema,
    )
    delay = 5.0
    for attempt in range(max_retries):
        t = time.time()
        try:
            r = client().models.generate_content(model=model or settings.llm_model, contents=prompt, config=cfg)
        except genai.errors.APIError as e:
            # 429 = free-tier rate limit, 5xx = transient; back off and retry
            if (e.code == 429 or (e.code or 0) >= 500) and attempt < max_retries - 1:
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            raise
        u = r.usage_metadata
        in_t = (u.prompt_token_count or 0) if u else 0
        out_t = ((u.candidates_token_count or 0) + (u.thoughts_token_count or 0)) if u else 0
        record_generation(model or settings.llm_model, in_t, out_t)
        return LLMResult(
            parsed=r.parsed,
            text=r.text or "",
            input_tokens=in_t,
            output_tokens=out_t,
            latency_s=time.time() - t,
        )
    raise RuntimeError("unreachable")
