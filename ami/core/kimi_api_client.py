"""Client Kimi (Moonshot AI) via la librairie `openai`, compatible OpenAI.

Base URL : https://api.moonshot.cn/v1 — l'API expose le même schéma
`chat/completions` qu'OpenAI, on réutilise donc le SDK officiel.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

from .types import Chunk, Message, Provider, ProviderError

try:  # le serveur doit pouvoir démarrer même si la dépendance manque
    import openai
    from openai import AsyncOpenAI

    _IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - dépend de l'installation
    openai = None  # type: ignore[assignment]
    AsyncOpenAI = None  # type: ignore[assignment]
    _IMPORT_ERROR = exc


class KimiAPIClient:
    """Provider Kimi. Streaming SSE, usage remonté par l'API quand disponible."""

    name = Provider.KIMI

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        config = config or {}
        self.api_key = str(config.get("api_key") or "").strip()
        self.base_url = str(config.get("base_url") or "https://api.moonshot.cn/v1").rstrip("/")
        self.model = str(config.get("model") or "moonshot-v1-32k")
        self.temperature = float(config.get("temperature", 0.6))
        self.max_tokens = int(config.get("max_tokens", 4096))
        self.timeout = float(config.get("timeout_seconds", 180))
        self.streaming = bool(config.get("stream", True))
        self.enabled = bool(config.get("enabled", True))
        self._client: Any = None
        # Certains déploiements Moonshot rejettent stream_options ; on désactive
        # après le premier refus plutôt que de faire échouer la requête.
        self._supports_stream_options = True

    # --------------------------------------------------------------- lifecycle

    @property
    def client(self) -> Any:
        if self._client is None:
            if AsyncOpenAI is None:
                raise ProviderError(
                    f"Librairie `openai` non installée ({_IMPORT_ERROR}). "
                    "Lance : pip install -r requirements.txt",
                    provider=self.name,
                    kind="unavailable",
                )
            if not self.api_key:
                raise ProviderError(
                    "Clé API Kimi absente. Renseigne KIMI_API_KEY dans le fichier .env",
                    provider=self.name,
                    kind="auth",
                )
            self._client = AsyncOpenAI(
                api_key=self.api_key, base_url=self.base_url, timeout=self.timeout, max_retries=1
            )
        return self._client

    def is_available(self) -> bool:
        return self.enabled and bool(self.api_key) and AsyncOpenAI is not None

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.close()
            except Exception:
                pass
            self._client = None

    async def health(self) -> dict[str, Any]:
        if not self.enabled:
            return {"provider": self.name.value, "ok": False, "detail": "désactivé dans settings.yaml"}
        if AsyncOpenAI is None:
            return {"provider": self.name.value, "ok": False, "detail": "librairie `openai` manquante"}
        if not self.api_key:
            return {"provider": self.name.value, "ok": False, "detail": "KIMI_API_KEY non renseignée"}
        try:
            models = await self.client.models.list()
            names = [m.id for m in getattr(models, "data", [])][:10]
            return {
                "provider": self.name.value,
                "ok": True,
                "auth": "api-key",
                "base_url": self.base_url,
                "model": self.model,
                "detail": "prêt",
                "models": names,
            }
        except Exception as exc:
            return {
                "provider": self.name.value,
                "ok": False,
                "base_url": self.base_url,
                "detail": _describe(exc),
            }

    # ----------------------------------------------------------------- payload

    @staticmethod
    def build_messages(
        messages: Sequence[Message], system: str | None = None
    ) -> list[dict[str, str]]:
        payload: list[dict[str, str]] = []
        if system:
            payload.append({"role": "system", "content": system})
        for msg in messages:
            if msg.role == "system":
                payload.append({"role": "system", "content": msg.content})
            elif msg.content.strip():
                payload.append({"role": msg.role, "content": msg.content})
        return payload

    # --------------------------------------------------------------- streaming

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        system: str | None = None,
    ) -> AsyncIterator[Chunk]:
        if not self.enabled:
            raise ProviderError(
                "Provider Kimi désactivé dans settings.yaml",
                provider=self.name,
                kind="unavailable",
            )

        payload = self.build_messages(messages, system)
        if not any(m["role"] == "user" for m in payload):
            raise ProviderError("Prompt vide.", provider=self.name)

        if not self.streaming:
            async for chunk in self._complete_once(payload):
                yield chunk
            return

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": payload,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
        }
        if self._supports_stream_options:
            kwargs["stream_options"] = {"include_usage": True}

        try:
            stream = await self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            if self._supports_stream_options and _is_bad_request(exc):
                self._supports_stream_options = False
                kwargs.pop("stream_options", None)
                try:
                    stream = await self.client.chat.completions.create(**kwargs)
                except Exception as retry_exc:
                    raise _to_provider_error(retry_exc) from retry_exc
            else:
                raise _to_provider_error(exc) from exc

        text_len = 0
        usage: dict[str, Any] | None = None
        try:
            async for event in stream:
                raw_usage = getattr(event, "usage", None)
                if raw_usage is not None:
                    usage = {
                        "input_tokens": int(getattr(raw_usage, "prompt_tokens", 0) or 0),
                        "output_tokens": int(getattr(raw_usage, "completion_tokens", 0) or 0),
                    }
                for choice in getattr(event, "choices", None) or []:
                    delta = getattr(choice, "delta", None)
                    piece = getattr(delta, "content", None) if delta else None
                    if piece:
                        text_len += len(piece)
                        yield Chunk(text=piece)
        except Exception as exc:
            raise _to_provider_error(exc) from exc

        prompt_chars = sum(len(m["content"]) for m in payload)
        yield Chunk(
            kind="usage",
            usage=usage
            or {
                # Moonshot n'a pas renvoyé d'usage : estimation ~3,5 car./token.
                "input_tokens": int(prompt_chars / 3.5),
                "output_tokens": int(text_len / 3.5),
                "estimated": True,
            },
        )

    async def _complete_once(self, payload: list[dict[str, str]]) -> AsyncIterator[Chunk]:
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=payload,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        except Exception as exc:
            raise _to_provider_error(exc) from exc

        choices = getattr(response, "choices", None) or []
        if choices and getattr(choices[0], "message", None):
            yield Chunk(text=choices[0].message.content or "")
        raw_usage = getattr(response, "usage", None)
        yield Chunk(
            kind="usage",
            usage={
                "input_tokens": int(getattr(raw_usage, "prompt_tokens", 0) or 0),
                "output_tokens": int(getattr(raw_usage, "completion_tokens", 0) or 0),
            },
        )


# --------------------------------------------------------------------- errors


def _is_bad_request(exc: Exception) -> bool:
    if openai is not None and isinstance(exc, getattr(openai, "BadRequestError", ())):
        return True
    return getattr(exc, "status_code", None) == 400


def _describe(exc: Exception) -> str:
    message = str(exc).strip() or exc.__class__.__name__
    return message[:400]


def _to_provider_error(exc: Exception) -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc
    detail = _describe(exc)
    kind, retryable = "error", False

    if openai is not None:
        if isinstance(exc, getattr(openai, "AuthenticationError", ())):
            kind = "auth"
            detail = f"Clé API Kimi refusée. {detail}"
        elif isinstance(exc, getattr(openai, "RateLimitError", ())):
            kind, retryable = "quota", True
            detail = f"Limite Moonshot atteinte. {detail}"
        elif isinstance(exc, getattr(openai, "APITimeoutError", ())):
            kind, retryable = "timeout", True
        elif isinstance(exc, getattr(openai, "APIConnectionError", ())):
            kind, retryable = "unavailable", True
            detail = f"Impossible de joindre api.moonshot.cn. {detail}"

    status = getattr(exc, "status_code", None)
    if status == 401:
        kind = "auth"
    elif status == 429:
        kind, retryable = "quota", True
    elif isinstance(status, int) and status >= 500:
        kind, retryable = "unavailable", True

    return ProviderError(detail, provider=Provider.KIMI, kind=kind, retryable=retryable)
