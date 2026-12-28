"""LLM client. Two backends behind one generate() call:

- Claude (model names starting with "claude-"): the official Anthropic SDK, with structured
  outputs via messages.parse(output_format=PydanticModel). Needs ANTHROPIC_API_KEY.
- Any OpenAI-compatible chat endpoint otherwise, Gemini by default (free tier).

Gemini exposes an OpenAI-compatible API (base_url below), so one client works for Gemini,
OpenAI, vLLM/Ollama or any compatible server, just by changing LLM_BASE_URL / LLM_MODEL.
Structured outputs: we pass a Pydantic model as response_format, and the server constrains
decoding to that JSON schema, so parsing never fails on free-form text.
"""
import os
import time
from dataclasses import dataclass

import anthropic
import openai
from openai import OpenAI
from pydantic import BaseModel

from .config import settings
from .tracing import observe, record_generation


class DailyQuotaExceeded(RuntimeError):
    """Per-day quota hit: retrying for hours is pointless, so stop the run cleanly (it is resumable)."""


@dataclass
class LLMResult:
    parsed: BaseModel | None
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float


_client: OpenAI | None = None


def client() -> OpenAI:
    global _client
    if _client is None:
        # In the cloud dev environment the network proxy injects the real key; locally set GEMINI_API_KEY.
        _client = OpenAI(api_key=settings.gemini_api_key, base_url=settings.llm_base_url, max_retries=0, timeout=120)
    return _client


def _body(e: openai.APIStatusError) -> str:
    # str(e) is only "Error code: 429"; the quota id lives in the response body
    try:
        return e.response.text
    except Exception:
        return str(e.body or e)


def _is_daily(e: openai.APIStatusError) -> bool:
    b = _body(e)
    return "PerDay" in b or "per day" in b.lower()


_anthropic: anthropic.Anthropic | None = None


def anthropic_client() -> anthropic.Anthropic:
    global _anthropic
    if _anthropic is None:
        # The SDK retries 429/5xx itself with backoff. Key: ANTHROPIC_API_KEY, or FINSIGHT_ANTHROPIC_API_KEY
        # for hosts that reserve the standard name (e.g. cloud dev sessions that hide it from commands).
        key = os.getenv("FINSIGHT_ANTHROPIC_API_KEY") or None
        _anthropic = anthropic.Anthropic(api_key=key, max_retries=6, timeout=300)
    return _anthropic


def _generate_claude(prompt: str, schema: type[BaseModel], model: str) -> LLMResult:
    # No temperature: current Claude models reject non-default sampling parameters.
    # Thinking is adaptive (on by default); effort sets its depth and cost.
    t = time.time()
    for attempt in range(2):
        r = anthropic_client().messages.parse(
            model=model,
            max_tokens=16000,
            output_config={"effort": settings.claude_effort},
            messages=[{"role": "user", "content": prompt}],
            output_format=schema,
        )
        if r.stop_reason == "end_turn":
            break
        # schema_enforcement_failed can succeed on a resend; refusal / max_tokens will not.
        if r.stop_reason != "schema_enforcement_failed" or attempt == 1:
            raise RuntimeError(f"no usable output: stop_reason={r.stop_reason}")
    in_t, out_t = r.usage.input_tokens, r.usage.output_tokens
    record_generation(model, in_t, out_t)
    text = next((b.text for b in reversed(r.content) if b.type == "text"), "")
    return LLMResult(parsed=r.parsed_output, text=text, input_tokens=in_t, output_tokens=out_t, latency_s=time.time() - t)


@observe(name="llm", as_type="generation")
def generate(prompt: str, schema: type[BaseModel], model: str | None = None, temperature: float = 0.0, max_retries: int = 8) -> LLMResult:
    model = model or settings.llm_model
    if model.startswith("claude-"):
        return _generate_claude(prompt, schema, model)
    delay = 5.0
    for attempt in range(max_retries):
        t = time.time()
        try:
            extra = {"reasoning_effort": settings.reasoning_effort} if settings.reasoning_effort else {}
            r = client().chat.completions.parse(
                model=model, messages=[{"role": "user", "content": prompt}], response_format=schema, temperature=temperature, **extra
            )
        except (openai.RateLimitError, openai.InternalServerError, openai.APIConnectionError, openai.APITimeoutError) as e:
            # per-minute limits and transient errors: exponential backoff. Per-day limits: give up now.
            if isinstance(e, openai.RateLimitError) and _is_daily(e):
                raise DailyQuotaExceeded(_body(e)[:300]) from e
            if attempt == max_retries - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 90)
            continue
        msg = r.choices[0].message
        in_t = r.usage.prompt_tokens if r.usage else 0
        out_t = r.usage.completion_tokens if r.usage else 0
        record_generation(model, in_t, out_t)
        return LLMResult(parsed=msg.parsed, text=msg.content or "", input_tokens=in_t, output_tokens=out_t, latency_s=time.time() - t)
    raise RuntimeError("unreachable")
