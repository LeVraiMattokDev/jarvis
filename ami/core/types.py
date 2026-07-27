"""Types partagés entre les providers, l'orchestrateur et l'API."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

Role = Literal["system", "user", "assistant"]


class Provider(str, Enum):
    CLAUDE = "claude"
    KIMI = "kimi"

    @property
    def label(self) -> str:
        return {"claude": "Claude", "kimi": "Kimi"}[self.value]


class Intent(str, Enum):
    """Intention détectée par l'orchestrateur."""

    CODE = "code"
    CHAT = "chat"


@dataclass(slots=True)
class Message:
    role: Role
    content: str
    provider: str | None = None
    created_at: float = field(default_factory=time.time)
    id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "role": self.role,
            "content": self.content,
            "provider": self.provider,
            "created_at": self.created_at,
        }


@dataclass(slots=True)
class Chunk:
    """Un morceau de réponse en streaming."""

    text: str = ""
    kind: Literal["text", "usage", "meta"] = "text"
    usage: dict[str, Any] | None = None
    meta: dict[str, Any] | None = None


@dataclass(slots=True)
class RouteDecision:
    provider: Provider
    intent: Intent
    reason: str
    score: float = 0.0
    fallback_from: Provider | None = None
    forced: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider.value,
            "intent": self.intent.value,
            "reason": self.reason,
            "score": round(self.score, 3),
            "fallback_from": self.fallback_from.value if self.fallback_from else None,
            "forced": self.forced,
        }


class ProviderError(RuntimeError):
    """Erreur remontée par un provider (réseau, auth, quota fournisseur…)."""

    def __init__(
        self,
        message: str,
        *,
        provider: Provider | None = None,
        kind: str = "error",
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.kind = kind  # error | auth | quota | timeout | unavailable
        self.retryable = retryable


class QuotaExceeded(ProviderError):
    def __init__(self, provider: Provider, used: int, limit: int) -> None:
        super().__init__(
            f"Quota mensuel épuisé pour {provider.label} ({used}/{limit}).",
            provider=provider,
            kind="quota",
        )
        self.used = used
        self.limit = limit
