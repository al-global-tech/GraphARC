"""MartLLM backend — one key for models from many vendors, priced per call.

`martllm/deepseek/deepseek-v4.1-flash` reaches MartLLM's own OpenAI-compatible
endpoint (`https://api.martllm.com/v1`), not api.openai.com, so this builds on
`OpenAICompatChatModel` the same way `openrouter.py` and `novita.py` do rather
than on `openai.py`: the endpoint is fixed, not an override of OpenAI's own.

Model ids on MartLLM are themselves `vendor/model` — `deepseek/deepseek-v4.1-flash`,
`anthropic/claude-sonnet-4.6` — the same shape OpenRouter uses, so `vendor()` in
`registry.py` already reads the right author off a MartLLM spec with no
backend-specific handling: `BACKEND_VENDOR` stays absent for `martllm`.

**MartLLM prices its own calls.** The chat-completions usage block carries
`cost_usd`, what the call was billed, so like OpenRouter a `cost_ceiling_usd`
on this backend is an enforcement rather than a counter — except on streamed
turns, where the usage block arrives in the final SSE chunk and does not survive
chunk conversion.
"""

from __future__ import annotations

from typing import Any

from grapharc.gateway.config import martllm_api_key
from grapharc.gateway.openai_compat import OpenAICompatChatModel

MARTLLM_BASE_URL = "https://api.martllm.com/v1"


class MartLLMError(Exception):
    """The MartLLM backend could not be constructed or used."""


class MartLLMChatModel(OpenAICompatChatModel):
    """A LangChain chat model over MartLLM's OpenAI-compatible endpoint."""

    def __init__(self, model: str, /, **kwargs: Any) -> None:
        api_key = kwargs.pop("api_key", None) or martllm_api_key()
        if not api_key:
            raise MartLLMError(
                "No MartLLM API key found. Set MARTLLM_API_KEY in the environment, "
                "or add one of MARTLLM_API_KEY / martllm-api-key to a .env file."
            )
        # One retry layer, not two — same reasoning as the OpenRouter backend.
        kwargs.setdefault("max_retries", 0)
        super().__init__(
            model=model,
            api_key=api_key,
            base_url=kwargs.pop("base_url", None) or MARTLLM_BASE_URL,
            **kwargs,
        )

    @property
    def _llm_type(self) -> str:
        return "grapharc-martllm"

    def _provider_cost(self, usage: dict[str, Any]) -> float | None:
        """MartLLM reports what the call was billed in its usage block."""
        return usage.get("cost_usd")


__all__ = ["MARTLLM_BASE_URL", "MartLLMChatModel", "MartLLMError"]
