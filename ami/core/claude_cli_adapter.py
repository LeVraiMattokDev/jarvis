"""Adaptateur Claude via le CLI `claude` en mode non-interactif.

Aucune clé API n'est utilisée : on s'appuie sur la session OAuth déjà établie
par `claude login`. Le CLI est lancé en sous-processus avec :

    claude --print --output-format stream-json --verbose --include-partial-messages

Le prompt est passé par **stdin** (jamais en argv) : pas de limite de taille et
aucun risque d'injection shell — on utilise `create_subprocess_exec`, donc pas
de shell du tout.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
from collections.abc import AsyncIterator, Iterable, Sequence
from typing import Any

from .types import Chunk, Message, Provider, ProviderError

# Outils bloqués : A.M.I. utilise Claude comme moteur de texte, pas comme agent
# ayant accès au disque ou au réseau de la machine.
DEFAULT_DISALLOWED = ("Bash", "Edit", "Write", "NotebookEdit", "WebFetch", "WebSearch", "Task")

# Le CLI émet des événements JSON volumineux (liste des skills, résultat complet).
# La limite par défaut d'un StreamReader (64 Ko) les tronquerait.
STREAM_LIMIT = 16 * 1024 * 1024

_AUTH_HINTS = ("login", "authenticat", "oauth", "not logged in", "unauthorized", "401")
_QUOTA_HINTS = ("usage limit", "rate limit", "quota", "429", "too many requests")


class ClaudeCLIAdapter:
    """Provider Claude. Streaming natif, comptage de tokens depuis l'événement `result`."""

    name = Provider.CLAUDE

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        config = config or {}
        self.binary = str(config.get("binary") or "claude")
        self.model = str(config.get("model") or "sonnet")
        self.timeout = float(config.get("timeout_seconds", 240))
        self.enabled = bool(config.get("enabled", True))
        disallowed = config.get("disallowed_tools")
        self.disallowed_tools: tuple[str, ...] = tuple(
            disallowed if isinstance(disallowed, (list, tuple)) else DEFAULT_DISALLOWED
        )
        # "" = n'hériter d'aucun réglage utilisateur/projet (CLAUDE.md, skills,
        # hooks, MCP). L'auth OAuth reste utilisée. None = comportement natif.
        sources = config.get("setting_sources", "")
        self.setting_sources: str | None = None if sources is None else str(sources)
        extra = config.get("extra_args") or []
        self.extra_args: tuple[str, ...] = tuple(str(a) for a in extra)
        # Répertoire de travail neutre : évite que le CLI ramasse un CLAUDE.md
        # ou des settings du projet courant de l'utilisateur.
        self._cwd = tempfile.mkdtemp(prefix="ami-claude-")

    # --------------------------------------------------------------- utilities

    def resolve_binary(self) -> str | None:
        return shutil.which(self.binary) or (
            self.binary if os.path.isfile(self.binary) and os.access(self.binary, os.X_OK) else None
        )

    def is_available(self) -> bool:
        return self.enabled and self.resolve_binary() is not None

    async def health(self) -> dict[str, Any]:
        path = self.resolve_binary()
        if not self.enabled:
            return {"provider": self.name.value, "ok": False, "detail": "désactivé dans settings.yaml"}
        if path is None:
            return {
                "provider": self.name.value,
                "ok": False,
                "detail": f"binaire `{self.binary}` introuvable dans le PATH",
            }
        try:
            proc = await asyncio.create_subprocess_exec(
                path, "--version", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            out, err = await asyncio.wait_for(proc.communicate(), timeout=20)
        except (TimeoutError, OSError) as exc:
            return {"provider": self.name.value, "ok": False, "detail": f"CLI injoignable : {exc}"}
        ok = proc.returncode == 0
        detail = (out or err).decode("utf-8", "replace").strip()
        return {
            "provider": self.name.value,
            "ok": ok,
            "auth": "oauth-cli",
            "binary": path,
            "model": self.model,
            "detail": detail or ("prêt" if ok else "erreur inconnue"),
        }

    # ------------------------------------------------------------ prompt build

    @staticmethod
    def build_prompt(messages: Sequence[Message]) -> str:
        """Aplatit l'historique en un prompt unique.

        Le CLI n'accepte qu'un prompt par invocation ; on reconstruit donc la
        conversation en transcript, ce qui reste correct même quand les tours
        précédents ont été produits par l'autre provider.
        """
        history = [m for m in messages if m.role != "system"]
        if not history:
            return ""
        if len(history) == 1:
            return history[0].content

        lines: list[str] = [
            "Voici la conversation en cours. Réponds uniquement au dernier message "
            "de l'utilisateur, sans préfixe de rôle.",
            "",
            "<conversation>",
        ]
        for msg in history[:-1]:
            speaker = "Utilisateur" if msg.role == "user" else "Assistant"
            lines.append(f"{speaker}: {msg.content}")
        lines += ["</conversation>", "", "Dernier message de l'utilisateur :", history[-1].content]
        return "\n".join(lines)

    def _argv(self, path: str, system: str | None) -> list[str]:
        argv = [
            path,
            "--print",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--model",
            self.model,
        ]
        if self.disallowed_tools:
            argv += ["--disallowedTools", *self.disallowed_tools]
        if self.setting_sources is not None:
            argv += ["--setting-sources", self.setting_sources]
        if system:
            argv += ["--append-system-prompt", system]
        argv += list(self.extra_args)
        return argv

    # ----------------------------------------------------------------- streaming

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        system: str | None = None,
    ) -> AsyncIterator[Chunk]:
        path = self.resolve_binary()
        if not self.enabled:
            raise ProviderError(
                "Provider Claude désactivé dans settings.yaml",
                provider=self.name,
                kind="unavailable",
            )
        if path is None:
            raise ProviderError(
                f"CLI Claude introuvable (`{self.binary}`). Installe-le puis lance `claude login`.",
                provider=self.name,
                kind="unavailable",
            )

        prompt = self.build_prompt(messages)
        if not prompt.strip():
            raise ProviderError("Prompt vide.", provider=self.name)

        # Le CLI hérite de l'env ; on retire toute clé API pour forcer l'OAuth.
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}

        try:
            proc = await asyncio.create_subprocess_exec(
                *self._argv(path, system),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self._cwd,
                env=env,
                limit=STREAM_LIMIT,
            )
        except OSError as exc:
            raise ProviderError(
                f"Impossible de lancer le CLI Claude : {exc}",
                provider=self.name,
                kind="unavailable",
            ) from exc

        stderr_parts: list[str] = []

        async def drain_stderr() -> None:
            assert proc.stderr is not None
            async for raw in proc.stderr:
                stderr_parts.append(raw.decode("utf-8", "replace"))

        stderr_task = asyncio.create_task(drain_stderr())

        async def feed_stdin() -> None:
            assert proc.stdin is not None
            try:
                proc.stdin.write(prompt.encode("utf-8"))
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                try:
                    proc.stdin.close()
                except (BrokenPipeError, ConnectionResetError, RuntimeError):
                    pass

        stdin_task = asyncio.create_task(feed_stdin())

        saw_partial = False
        result_event: dict[str, Any] | None = None
        emitted_any = False

        try:
            assert proc.stdout is not None
            async for chunk in self._read_events(proc, timeout=self.timeout):
                etype = chunk.get("type")

                if etype == "stream_event":
                    event = chunk.get("event") or {}
                    if event.get("type") == "content_block_delta":
                        delta = event.get("delta") or {}
                        if delta.get("type") == "text_delta" and delta.get("text"):
                            saw_partial = True
                            emitted_any = True
                            yield Chunk(text=delta["text"])

                elif etype == "assistant" and not saw_partial:
                    # Repli si --include-partial-messages n'est pas honoré.
                    for block in (chunk.get("message") or {}).get("content", []):
                        if isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
                            emitted_any = True
                            yield Chunk(text=block["text"])

                elif etype == "system" and chunk.get("subtype") == "init":
                    yield Chunk(
                        kind="meta",
                        meta={"session_id": chunk.get("session_id"), "model": chunk.get("model")},
                    )

                elif etype == "result":
                    result_event = chunk

            await asyncio.wait_for(proc.wait(), timeout=15)
        except TimeoutError as exc:
            _kill(proc)
            raise ProviderError(
                f"Claude n'a pas répondu en {self.timeout:.0f}s.",
                provider=self.name,
                kind="timeout",
                retryable=True,
            ) from exc
        except asyncio.CancelledError:
            _kill(proc)
            raise
        finally:
            stdin_task.cancel()
            stderr_task.cancel()
            await asyncio.gather(stdin_task, stderr_task, return_exceptions=True)

        stderr = "".join(stderr_parts).strip()

        if result_event is not None and not result_event.get("is_error"):
            usage = result_event.get("usage") or {}
            if not emitted_any and result_event.get("result"):
                yield Chunk(text=str(result_event["result"]))
            yield Chunk(
                kind="usage",
                usage={
                    "input_tokens": int(usage.get("input_tokens", 0) or 0)
                    + int(usage.get("cache_read_input_tokens", 0) or 0)
                    + int(usage.get("cache_creation_input_tokens", 0) or 0),
                    "output_tokens": int(usage.get("output_tokens", 0) or 0),
                    "cost_usd": float(result_event.get("total_cost_usd", 0.0) or 0.0),
                    "session_id": result_event.get("session_id"),
                    "duration_ms": result_event.get("duration_ms"),
                },
            )
            return

        # --- chemin d'erreur ---
        detail = ""
        if result_event is not None:
            detail = str(result_event.get("result") or result_event.get("subtype") or "")
        detail = (detail or stderr or f"code de sortie {proc.returncode}").strip()
        raise ProviderError(_error_message(detail), provider=self.name, kind=_classify(detail))

    async def _read_events(
        self, proc: asyncio.subprocess.Process, *, timeout: float
    ) -> AsyncIterator[dict[str, Any]]:
        """Lit le flux JSONL du CLI, une ligne = un événement."""
        assert proc.stdout is not None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError
            try:
                raw = await asyncio.wait_for(proc.stdout.readline(), timeout=remaining)
            except ValueError:
                # Ligne plus longue que la limite du StreamReader : on l'ignore.
                continue
            if not raw:
                return
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                yield event


def _kill(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass


def _classify(detail: str) -> str:
    lowered = detail.lower()
    if any(hint in lowered for hint in _AUTH_HINTS):
        return "auth"
    if any(hint in lowered for hint in _QUOTA_HINTS):
        return "quota"
    return "error"


def _error_message(detail: str) -> str:
    kind = _classify(detail)
    if kind == "auth":
        return f"Session Claude non authentifiée — lance `claude login`. ({detail[:200]})"
    if kind == "quota":
        return f"Claude a atteint sa limite d'usage côté abonnement. ({detail[:200]})"
    return f"Échec du CLI Claude : {detail[:400]}"


def flatten(messages: Iterable[Message]) -> str:
    """Helper exposé pour les tests."""
    return ClaudeCLIAdapter.build_prompt(list(messages))
