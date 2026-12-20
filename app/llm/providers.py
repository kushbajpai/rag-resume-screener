"""Provider-agnostic LLM client. Raw SDKs on purpose (no LangChain) so the mechanics stay visible.
Default is NullClient -> the app works fully offline."""
import os
from typing import Protocol


class LLMClient(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


class NullClient:
    name = "none"

    def complete(self, system: str, user: str) -> str:
        raise RuntimeError("no LLM configured")


class OpenAIClient:
    name = "openai"

    def __init__(self) -> None:
        from openai import OpenAI
        self.c, self.model = OpenAI(), os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def complete(self, system: str, user: str) -> str:
        r = self.c.chat.completions.create(model=self.model, temperature=0, max_tokens=300,
                                           messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        return r.choices[0].message.content or ""


class AnthropicClient:
    name = "anthropic"

    def __init__(self) -> None:
        import anthropic
        self.c, self.model = anthropic.Anthropic(), os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")

    def complete(self, system: str, user: str) -> str:
        r = self.c.messages.create(model=self.model, max_tokens=300, temperature=0, system=system,
                                   messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in r.content if b.type == "text")


class OllamaClient:
    """Local LLM via Ollama's OpenAI-compatible endpoint (no key, data never leaves the machine)."""
    name = "ollama"

    def __init__(self) -> None:
        from openai import OpenAI
        self.c = OpenAI(base_url=os.getenv("OLLAMA_URL", "http://localhost:11434/v1"), api_key="ollama",
                        timeout=float(os.getenv("OLLAMA_TIMEOUT", "60")))
        self.model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")

    def complete(self, system: str, user: str) -> str:
        r = self.c.chat.completions.create(model=self.model, temperature=0, max_tokens=300,
                                           messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        return r.choices[0].message.content or ""


def get_llm(provider: str | None = None) -> LLMClient:
    provider = (provider or os.getenv("LLM_PROVIDER", "none")).lower()
    try:
        if provider == "openai":
            return OpenAIClient()
        if provider == "anthropic":
            return AnthropicClient()
        if provider == "ollama":
            return OllamaClient()
    except Exception:  # missing SDK / key -> degrade gracefully
        pass
    return NullClient()
