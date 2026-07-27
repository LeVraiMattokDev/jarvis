"""Orchestrateur : routage intelligent Claude / Kimi, contexte et fallback.

Règles :

* code / technique  → **Claude** (via CLI OAuth) ;
* discussion / analyse → **Kimi** (API Moonshot) ;
* quota épuisé, provider indisponible ou erreur avant le premier token
  → bascule automatique sur l'autre provider ;
* préfixe explicite `@claude` / `@kimi` → l'utilisateur décide, on n'argumente pas.

L'orchestrateur assemble aussi le prompt système : persona + rappels mémoire
(RAG) + contexte Gmail quand la demande le justifie.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncIterator, Sequence
from typing import Any

from .claude_cli_adapter import ClaudeCLIAdapter
from .kimi_api_client import KimiAPIClient
from .memory import Memory
from .quota_tracker import QuotaTracker
from .types import Intent, Message, Provider, ProviderError, QuotaExceeded

log = logging.getLogger("ami.orchestrator")

_FORCE_RE = re.compile(r"^\s*[@/](claude|kimi)\b[:,]?\s*", re.IGNORECASE)

# --- signaux "code / technique" -------------------------------------------------

# (motif, poids, libellé affiché dans l'UI)
_STRONG_CODE = (
    (re.compile(r"```"), 0.65, "bloc de code"),
    (re.compile(r"`[^`\n]+`"), 0.30, "code en ligne"),
    (re.compile(r"\b(traceback|stack ?trace|segfault|nullpointerexception)\b", re.I), 0.55, "trace d'erreur"),
    (
        re.compile(
            r"^\s*(git|npm|pnpm|yarn|pip|poetry|docker|kubectl|make|cargo|sudo|apt|curl|ssh)\s+\w",
            re.I | re.M,
        ),
        0.45,
        "commande shell",
    ),
    (
        re.compile(
            r"\.(py|js|ts|tsx|jsx|rs|go|java|kt|c|cpp|h|hpp|cs|rb|php|sh|sql|ya?ml|json|toml|html|css|scss)\b",
            re.I,
        ),
        0.40,
        "extension de fichier",
    ),
    (re.compile(r"\b(error|erreur)\s*[:#]?\s*\d{3}\b|\b(exception|errno)\b", re.I), 0.35, "code d'erreur"),
    (
        re.compile(r"=>|::|\bdef \w+\(|\bfunction \w+\(|\bclass \w+\b|\bimport \w+\b", re.M),
        0.35,
        "syntaxe de code",
    ),
    (
        re.compile(
            r"\b(écris|ecris|implémente|implemente|corrige|debug|débogue|debogue|refactor\w*|"
            r"optimise|compile|déploie|deploie)\b.{0,40}\b(fonction|function|classe|class|script|"
            r"module|test|requête|requete|query|endpoint|composant|api|algo\w*)\b",
            re.I,
        ),
        0.50,
        "demande d'implémentation",
    ),
)

# Signaux forts : nommer une techno, c'est presque toujours une question de dev.
_TECH_KEYWORDS = (
    "python", "javascript", "typescript", "rust", "golang", "kotlin", "swift",
    "c++", "csharp", "sql", "bash", "shell", "regex", "regexp", "docker", "kubernetes",
    "git", "github", "gitlab", "rebase", "pull request", "merge request",
    "fastapi", "django", "flask", "react", "vue", "svelte", "node.js", "nodejs",
    "npm", "pnpm", "yarn", "pip", "venv", "cargo", "maven", "gradle",
    "postgres", "mysql", "sqlite", "mongodb", "redis", "elasticsearch", "orm",
    "pytest", "unittest", "jest", "vitest", "ci/cd", "jenkins", "terraform",
    "nginx", "apache", "linux", "kernel", "systemd", "ssh", "cron", "kubectl",
    "graphql", "websocket", "grpc", "webhook", "endpoint", "stacktrace",
    "stack overflow", "segmentation fault", "memory leak", "race condition",
    # Termes de programmation sans homonyme courant en français.
    "async", "await", "socket", "typage", "lint", "refacto", "pointeur",
    "itérateur", "iterateur", "récursif", "recursif", "récursivité", "recursivite",
)

# Signaux faibles : vocabulaire technique qui apparaît aussi hors contexte dev.
_WEAK_CODE_KEYWORDS = (
    "api", "json", "yaml", "http", "rest", "backend", "frontend", "serveur",
    "base de données", "database", "requête sql", "query", "schéma de données",
    "fonction", "classe", "méthode", "methode", "variable", "boucle",
    "dictionnaire", "thread", "buffer", "compilation",
    "debug", "bug", "exception", "crash",
    "algorithme", "complexité", "complexite",
    "test unitaire", "déploiement", "deploiement", "pipeline", "terminal",
    "cli", "script", "librairie", "framework", "dépendance", "dependance",
    "commit", "syntaxe", "compiler", "compile",
)


def _keyword_regex(words: tuple[str, ...]) -> re.Pattern[str]:
    """Alternation ancrée sur des frontières de mots.

    Le simple `kw in texte` produirait trop de faux positifs en français
    (« port » dans « important », « classe » dans « déclasser »).
    """
    alternatives = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    return re.compile(rf"(?<!\w)({alternatives})(?!\w)", re.IGNORECASE)


_CHAT_KEYWORDS = (
    "raconte", "poème", "poeme", "histoire", "blague", "recette", "traduis",
    "résume", "resume", "reformule", "qu'en penses-tu", "ton avis", "conseille",
    "brainstorm", "idée de", "idee de", "explique simplement", "vulgarise",
    "motivation", "philosophie", "actualité", "actualite", "voyage", "cuisine",
    "email", "emails", "mail", "mails", "courriel", "planning", "agenda",
)

_TECH_RE = _keyword_regex(_TECH_KEYWORDS)
_WEAK_RE = _keyword_regex(_WEAK_CODE_KEYWORDS)
_CHAT_RE = _keyword_regex(_CHAT_KEYWORDS)


def _unique(matches: list[str]) -> list[str]:
    seen: list[str] = []
    for m in matches:
        lowered = m.lower()
        if lowered not in seen:
            seen.append(lowered)
    return seen


def detect_intent(prompt: str) -> tuple[Intent, float, str]:
    """Retourne (intention, score code ∈ [0,1], explication courte)."""
    text = prompt.strip()
    if not text:
        return Intent.CHAT, 0.0, "prompt vide"

    score = 0.0
    reasons: list[str] = []

    for pattern, weight, label in _STRONG_CODE:
        if pattern.search(text):
            score += weight
            reasons.append(label)

    tech = _unique(_TECH_RE.findall(text))
    if tech:
        # Une seule techno nommée suffit à basculer côté dev.
        score += min(0.60, 0.32 + 0.14 * (len(tech) - 1))
        reasons.append("techno : " + ", ".join(tech[:3]))

    weak = _unique(_WEAK_RE.findall(text))
    if weak:
        score += min(0.30, 0.10 * len(weak))
        reasons.append("vocabulaire technique : " + ", ".join(weak[:3]))

    chat_hits = _unique(_CHAT_RE.findall(text))
    if chat_hits:
        score -= min(0.40, 0.14 * len(chat_hits))
        reasons.append("registre conversationnel : " + ", ".join(chat_hits[:3]))

    score = max(0.0, min(1.0, score))
    intent = Intent.CODE if score >= 0.30 else Intent.CHAT
    reason = " ; ".join(reasons[:3]) or "aucun signal technique"
    return intent, score, reason


class Orchestrator:
    def __init__(
        self,
        *,
        claude: ClaudeCLIAdapter,
        kimi: KimiAPIClient,
        memory: Memory,
        quotas: QuotaTracker,
        config: dict[str, Any] | None = None,
        system_prompt: str = "",
        skills: dict[str, Any] | None = None,
    ) -> None:
        config = config or {}
        self.claude = claude
        self.kimi = kimi
        self.memory = memory
        self.quotas = quotas
        self.system_prompt = system_prompt.strip()
        self.skills = skills or {}

        routes = config.get("routes") or {}
        self.routes = {
            Intent.CODE: Provider(routes.get("code", "claude")),
            Intent.CHAT: Provider(routes.get("chat", "kimi")),
        }
        self.default_provider = Provider(config.get("default_provider", "kimi"))
        self.fallback_enabled = bool(config.get("fallback", True))
        self.code_threshold = float(config.get("code_threshold", 0.30))
        self.history_window = int(config.get("history_window", 12))

    # --------------------------------------------------------------- providers

    def provider_impl(self, provider: Provider) -> ClaudeCLIAdapter | KimiAPIClient:
        return self.claude if provider is Provider.CLAUDE else self.kimi

    @staticmethod
    def other(provider: Provider) -> Provider:
        return Provider.KIMI if provider is Provider.CLAUDE else Provider.CLAUDE

    # ----------------------------------------------------------------- routing

    @staticmethod
    def parse_force(prompt: str) -> tuple[Provider | None, str]:
        match = _FORCE_RE.match(prompt)
        if not match:
            return None, prompt
        return Provider(match.group(1).lower()), prompt[match.end() :]

    async def route(
        self, prompt: str, *, forced: Provider | None = None
    ) -> tuple[Provider, dict[str, Any]]:
        """Choisit le provider et explique pourquoi (dict prêt pour l'UI)."""
        intent, score, reason = detect_intent(prompt)
        intent = Intent.CODE if score >= self.code_threshold else Intent.CHAT

        if forced is not None:
            primary, base_reason = forced, "choix explicite de l'utilisateur"
        else:
            primary = self.routes.get(intent, self.default_provider)
            base_reason = (
                f"technique (score {score:.2f}) → {primary.label}"
                if intent is Intent.CODE
                else f"conversationnel (score {score:.2f}) → {primary.label}"
            )

        chosen, fallback_from, note = primary, None, ""
        blocked = await self._blocked_reason(primary)
        if blocked:
            alternative = self.other(primary)
            blocked_alt = await self._blocked_reason(alternative)
            if blocked_alt is not None:
                raise ProviderError(
                    f"Aucun provider disponible. {primary.label} : {blocked}. "
                    f"{alternative.label} : {blocked_alt}.",
                    kind="unavailable",
                )
            if not self.fallback_enabled:
                raise ProviderError(
                    f"{primary.label} indisponible : {blocked}", provider=primary, kind="unavailable"
                )
            chosen, fallback_from = alternative, primary
            note = f" — bascule sur {alternative.label} ({blocked})"

        decision = {
            "provider": chosen.value,
            "label": chosen.label,
            "intent": intent.value,
            "score": round(score, 3),
            "reason": base_reason + note,
            "signals": reason,
            "forced": forced is not None,
            "fallback_from": fallback_from.value if fallback_from else None,
        }
        return chosen, decision

    async def _blocked_reason(self, provider: Provider) -> str | None:
        impl = self.provider_impl(provider)
        if not impl.is_available():
            if provider is Provider.CLAUDE:
                return "CLI `claude` introuvable ou désactivé"
            return "clé API absente ou provider désactivé"
        state = await self.quotas.state(provider)
        if state.limit > 0 and state.remaining <= 0:
            return f"quota épuisé ({state.used}/{state.limit})"
        return None

    # ----------------------------------------------------------------- context

    async def build_system_prompt(
        self, prompt: str, conversation_id: int
    ) -> tuple[str, dict[str, Any]]:
        parts = [self.system_prompt] if self.system_prompt else []
        info: dict[str, Any] = {"memory": [], "gmail": 0}

        if self.memory.enabled:
            block, recalls = await self.memory.build_context(
                prompt, exclude_conversation=conversation_id
            )
            if block:
                parts.append(block)
                info["memory"] = [r.to_dict() for r in recalls]

        gmail = self.skills.get("gmail")
        if gmail is not None and gmail.matches(prompt):
            block, mails = await gmail.context(prompt)
            if block:
                parts.append(block)
                info["gmail"] = len(mails)

        return "\n\n".join(p for p in parts if p), info

    # ------------------------------------------------------------------- chat

    async def chat(
        self,
        prompt: str,
        *,
        conversation_id: int | None = None,
        provider: Provider | str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Génère la réponse en streaming sous forme d'événements sérialisables."""
        forced: Provider | None = Provider(provider) if provider else None
        inline_force, prompt = self.parse_force(prompt)
        forced = forced or inline_force
        prompt = prompt.strip()

        if not prompt:
            yield {"type": "error", "kind": "empty", "message": "Message vide."}
            return

        conversation_id = await self.memory.ensure_conversation(conversation_id)
        yield {"type": "conversation", "conversation_id": conversation_id}

        await self.memory.add_message(conversation_id, "user", prompt)

        try:
            chosen, decision = await self.route(prompt, forced=forced)
        except ProviderError as exc:
            yield {"type": "error", "kind": exc.kind, "message": str(exc)}
            return

        system, context_info = await self.build_system_prompt(prompt, conversation_id)
        yield {"type": "route", **decision, "context": context_info}

        history = await self.memory.get_messages(conversation_id, limit=self.history_window)

        attempted: list[Provider] = []
        current = chosen
        while True:
            attempted.append(current)
            emitted = False
            text_parts: list[str] = []
            usage: dict[str, Any] = {}
            failure: ProviderError | None = None

            try:
                async for chunk in self._stream(current, history, system):
                    if chunk.kind == "text" and chunk.text:
                        emitted = True
                        text_parts.append(chunk.text)
                        yield {"type": "token", "text": chunk.text, "provider": current.value}
                    elif chunk.kind == "usage" and chunk.usage:
                        usage = chunk.usage
                    elif chunk.kind == "meta" and chunk.meta:
                        yield {"type": "meta", "provider": current.value, **chunk.meta}
            except ProviderError as exc:
                failure = exc
            except Exception as exc:  # pragma: no cover - filet de sécurité
                log.exception("Erreur inattendue du provider %s", current.value)
                failure = ProviderError(str(exc), provider=current)

            if failure is not None:
                if self.quotas.count_failed:
                    await self.quotas.record(current, success=False, label=failure.kind)

                alternative = self.other(current)
                can_fallback = (
                    self.fallback_enabled
                    and not emitted
                    and alternative not in attempted
                    and await self._blocked_reason(alternative) is None
                )
                if can_fallback:
                    yield {
                        "type": "fallback",
                        "from": current.value,
                        "to": alternative.value,
                        "reason": str(failure),
                        "kind": failure.kind,
                    }
                    current = alternative
                    continue

                yield {
                    "type": "error",
                    "kind": failure.kind,
                    "provider": current.value,
                    "message": str(failure),
                    "partial": "".join(text_parts),
                }
                if text_parts:
                    await self.memory.add_message(
                        conversation_id, "assistant", "".join(text_parts), current.value
                    )
                return

            answer = "".join(text_parts).strip()
            if not answer:
                yield {
                    "type": "error",
                    "kind": "empty",
                    "provider": current.value,
                    "message": f"{current.label} a renvoyé une réponse vide.",
                }
                return

            message_id = await self.memory.add_message(
                conversation_id, "assistant", answer, current.value
            )
            quota = await self.quotas.record(
                current,
                tokens_in=int(usage.get("input_tokens", 0) or 0),
                tokens_out=int(usage.get("output_tokens", 0) or 0),
                cost_usd=float(usage.get("cost_usd", 0.0) or 0.0),
                success=True,
                label=decision["intent"],
            )
            yield {
                "type": "done",
                "provider": current.value,
                "label": current.label,
                "conversation_id": conversation_id,
                "message_id": message_id,
                "usage": usage,
                "quota": quota,
            }
            return

    async def _stream(self, provider: Provider, history: Sequence[Message], system: str):
        impl = self.provider_impl(provider)
        await self.quotas.ensure_quota(provider)
        async for chunk in impl.stream(history, system=system or None):
            yield chunk

    # ------------------------------------------------------------------ health

    async def health(self) -> dict[str, Any]:
        # En parallèle : un skill lent (IMAP injoignable) ne doit pas retarder
        # l'affichage de l'état des providers. Le nom est apparié à la coroutine
        # dès la construction — tous les skills n'exposent pas `health()`.
        skill_checks = [
            (name, skill.health())
            for name, skill in self.skills.items()
            if hasattr(skill, "health")
        ]
        results = await asyncio.gather(
            self.claude.health(),
            self.kimi.health(),
            *(coro for _, coro in skill_checks),
            return_exceptions=True,
        )

        def unwrap(item: Any, fallback: dict[str, Any]) -> dict[str, Any]:
            if isinstance(item, BaseException):
                return {**fallback, "ok": False, "detail": str(item)[:200]}
            return item

        providers = [
            unwrap(results[0], {"provider": "claude"}),
            unwrap(results[1], {"provider": "kimi"}),
        ]
        skills = [
            unwrap(item, {"skill": name})
            for (name, _), item in zip(skill_checks, results[2:], strict=True)
        ]
        return {
            "providers": providers,
            "skills": skills,
            "memory": await self.memory.stats(),
            "quotas": await self.quotas.snapshot(),
            "routing": {
                "code": self.routes[Intent.CODE].value,
                "chat": self.routes[Intent.CHAT].value,
                "fallback": self.fallback_enabled,
                "threshold": self.code_threshold,
            },
        }


__all__ = ["Orchestrator", "detect_intent", "QuotaExceeded"]
