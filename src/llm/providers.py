"""Modular LLM provider abstraction (Ollama, Groq, and Offline Grounded Fallback)."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional

import httpx


@dataclass(frozen=True)
class LLMResponse:
    content: str
    provider: str
    model: str
    is_fallback: bool = False
    error: Optional[str] = None


class BaseLLMProvider(ABC):
    """Abstract interface for pluggable LLM backends."""

    provider_name: str = "base"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the provider appears configured and reachable."""

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        temperature: float = 0.1,
        max_tokens: int = 700,
    ) -> LLMResponse:
        """Generate a completion grounded in supplied prompts."""


class OllamaProvider(BaseLLMProvider):
    """Local Ollama HTTP provider (zero API cost)."""

    provider_name = "ollama"

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 15.0,
    ) -> None:
        self.base_url = (
            base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        ).rstrip("/")
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.2")
        self.timeout = timeout

    def is_available(self) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=2.0)
            return resp.status_code == 200
        except Exception:
            return False

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        temperature: float = 0.1,
        max_tokens: int = 700,
    ) -> LLMResponse:
        messages = [{"role": "system", "content": system_prompt}]
        if history:
            for item in history[-6:]:
                if item.get("role") in ("user", "assistant") and item.get("content"):
                    messages.append(
                        {"role": item["role"], "content": str(item["content"])}
                    )
        messages.append({"role": "user", "content": user_prompt})

        try:
            resp = httpx.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": messages,
                    "stream": False,
                    "options": {"temperature": temperature, "num_predict": max_tokens},
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            text = data.get("message", {}).get("content", "").strip()
            if not text:
                raise ValueError("Empty response returned by Ollama.")
            return LLMResponse(content=text, provider=self.provider_name, model=self.model)
        except Exception as exc:
            return LLMResponse(
                content="",
                provider=self.provider_name,
                model=self.model,
                is_fallback=True,
                error=f"Ollama unavailable: {type(exc).__name__}",
            )


class GroqProvider(BaseLLMProvider):
    """Optional Groq Cloud provider (used only if GROQ_API_KEY is configured)."""

    provider_name = "groq"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 20.0,
    ) -> None:
        self.api_key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
        self.model = model or os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        self.timeout = timeout

    def is_available(self) -> bool:
        return bool(self.api_key)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        temperature: float = 0.1,
        max_tokens: int = 700,
    ) -> LLMResponse:
        if not self.api_key:
            return LLMResponse(
                content="",
                provider=self.provider_name,
                model=self.model,
                is_fallback=True,
                error="GROQ_API_KEY is not configured.",
            )

        try:
            from groq import Groq

            client = Groq(api_key=self.api_key, timeout=self.timeout)
            messages = [{"role": "system", "content": system_prompt}]
            if history:
                for item in history[-6:]:
                    if item.get("role") in ("user", "assistant") and item.get("content"):
                        messages.append(
                            {"role": item["role"], "content": str(item["content"])}
                        )
            messages.append({"role": "user", "content": user_prompt})

            completion = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            text = (completion.choices[0].message.content or "").strip()
            return LLMResponse(content=text, provider=self.provider_name, model=self.model)
        except Exception as exc:
            return LLMResponse(
                content="",
                provider=self.provider_name,
                model=self.model,
                is_fallback=True,
                error=f"Groq request failed: {type(exc).__name__}",
            )


class OfflineGroundedProvider(BaseLLMProvider):
    """Deterministic, zero-hallucination fallback when no external LLM is running."""

    provider_name = "offline_grounded"

    def __init__(self, model: str = "deterministic-bi-summarizer") -> None:
        self.model = model

    def is_available(self) -> bool:
        return True

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        temperature: float = 0.0,
        max_tokens: int = 700,
    ) -> LLMResponse:
        return LLMResponse(
            content=user_prompt,
            provider=self.provider_name,
            model=self.model,
            is_fallback=True,
        )


def resolve_llm_provider(preferred: Optional[str] = None) -> BaseLLMProvider:
    """Select an available LLM provider following local-first priority."""
    choice = (preferred or os.getenv("LLM_PROVIDER", "auto")).strip().lower()

    if choice == "ollama":
        ollama = OllamaProvider()
        return ollama if ollama.is_available() else OfflineGroundedProvider()
    if choice == "groq":
        groq = GroqProvider()
        return groq if groq.is_available() else OfflineGroundedProvider()
    if choice == "offline":
        return OfflineGroundedProvider()

    # Auto mode: Ollama -> Groq -> OfflineGrounded
    ollama = OllamaProvider()
    if ollama.is_available():
        return ollama
    groq = GroqProvider()
    if groq.is_available():
        return groq
    return OfflineGroundedProvider()
