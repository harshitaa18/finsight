"""Optional Langfuse tracing. Enabled only when LANGFUSE_PUBLIC_KEY/SECRET_KEY are set, so
local runs, tests and CI never depend on it. Each agent node becomes a span and each LLM
call a 'generation' with model + token usage, so a slow or wrong answer can be traced to
the exact step (retrieval vs calculation vs drafting)."""
import os

ENABLED = bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))

if ENABLED:
    from langfuse import get_client, observe

    def record_generation(model: str, input_tokens: int, output_tokens: int) -> None:
        get_client().update_current_generation(model=model, usage_details={"input": input_tokens, "output": output_tokens})

    def flush() -> None:
        get_client().flush()

else:

    def observe(func=None, **_kw):  # no-op decorator with the same call shapes
        return func if func is not None else (lambda f: f)

    def record_generation(*_a, **_kw) -> None:
        pass

    def flush() -> None:
        pass
