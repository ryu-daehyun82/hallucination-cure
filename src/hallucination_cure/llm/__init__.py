from typing import Any, Mapping, Protocol, Sequence


class LLMClient(Protocol):
    def complete(self, messages: Sequence[Mapping[str, str]], **opts: Any) -> str: ...


class CallableLLM:
    """Adapt a messages callable; prompt-only callables can use Cure.wrap()."""
    def __init__(self, function):
        self.function = function

    def complete(self, messages, **opts):
        return self.function(messages, **opts)


from .openai_compat import OpenAICompatClient

__all__ = ["LLMClient", "CallableLLM", "OpenAICompatClient"]
