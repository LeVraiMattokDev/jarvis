"""Suivi des quotas mensuels par provider, avec alertes 80 % / 95 %.

Claude (abonnement web via CLI OAuth) et Kimi (clé API) sont tous deux plafonnés
à 150 requêtes/mois côté A.M.I. Le compteur est persistant : redémarrer le
serveur ne remet rien à zéro, seul le changement de mois calendaire le fait.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .db import Database
from .types import Provider, QuotaExceeded

AlertLevel = str  # "ok" | "warning" | "critical" | "exhausted"


def current_period(now: float | None = None) -> str:
    """Clé de période : `2026-07` (mois calendaire, heure locale)."""
    moment = datetime.fromtimestamp(now if now is not None else time.time())
    return f"{moment.year:04d}-{moment.month:02d}"


def _period_end(period: str) -> float:
    year, month = (int(p) for p in period.split("-"))
    year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return datetime(year, month, 1).timestamp()


@dataclass(slots=True)
class QuotaState:
    provider: Provider
    used: int
    limit: int
    period: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)

    @property
    def ratio(self) -> float:
        return 0.0 if self.limit <= 0 else min(1.0, self.used / self.limit)

    def level(self, warning: float, critical: float) -> AlertLevel:
        if self.limit <= 0:
            return "ok"
        if self.used >= self.limit:
            return "exhausted"
        if self.ratio >= critical:
            return "critical"
        if self.ratio >= warning:
            return "warning"
        return "ok"

    def to_dict(self, warning: float = 0.8, critical: float = 0.95) -> dict[str, Any]:
        return {
            "provider": self.provider.value,
            "label": self.provider.label,
            "used": self.used,
            "limit": self.limit,
            "remaining": self.remaining,
            "ratio": round(self.ratio, 4),
            "percent": round(self.ratio * 100, 1),
            "level": self.level(warning, critical),
            "period": self.period,
            "resets_at": _period_end(self.period),
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost_usd": round(self.cost_usd, 4),
        }


class QuotaTracker:
    def __init__(self, db: Database, config: dict[str, Any] | None = None) -> None:
        config = config or {}
        self.db = db
        self.limit = int(config.get("monthly_limit", 150))
        alerts = config.get("alerts") or {}
        self.warning = float(alerts.get("warning", 0.80))
        self.critical = float(alerts.get("critical", 0.95))
        self.count_failed = bool(config.get("count_failed_requests", False))
        self.reset_mode = str(config.get("reset", "monthly"))
        self._listeners: list[Callable[[dict[str, Any]], Any]] = []
        self._levels: dict[Provider, AlertLevel] = {}
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ events

    def on_alert(self, callback: Callable[[dict[str, Any]], Any]) -> None:
        """Enregistre un callback appelé quand un provider franchit un palier."""
        self._listeners.append(callback)

    async def _emit(self, payload: dict[str, Any]) -> None:
        for listener in self._listeners:
            try:
                result = listener(payload)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:  # un listener cassé ne doit pas casser une requête
                continue

    # ------------------------------------------------------------------- reads

    def _period(self) -> str:
        return "all-time" if self.reset_mode == "never" else current_period()

    def _state_sync(self, provider: Provider) -> QuotaState:
        period = self._period()
        row = self.db.query_one(
            """
            SELECT COUNT(*) AS n,
                   COALESCE(SUM(tokens_in), 0)  AS ti,
                   COALESCE(SUM(tokens_out), 0) AS to_,
                   COALESCE(SUM(cost_usd), 0.0) AS cost
              FROM quota_events
             WHERE provider = ? AND period = ? AND (success = 1 OR ? = 1)
            """,
            (provider.value, period, 1 if self.count_failed else 0),
        )
        return QuotaState(
            provider=provider,
            used=int(row["n"]) if row else 0,
            limit=self.limit,
            period=period,
            tokens_in=int(row["ti"]) if row else 0,
            tokens_out=int(row["to_"]) if row else 0,
            cost_usd=float(row["cost"]) if row else 0.0,
        )

    async def state(self, provider: Provider) -> QuotaState:
        return await asyncio.to_thread(self._state_sync, provider)

    async def has_quota(self, provider: Provider) -> bool:
        if self.limit <= 0:
            return True
        return (await self.state(provider)).remaining > 0

    async def ensure_quota(self, provider: Provider) -> None:
        state = await self.state(provider)
        if self.limit > 0 and state.remaining <= 0:
            raise QuotaExceeded(provider, state.used, state.limit)

    async def snapshot(self, providers: Iterable[Provider] | None = None) -> dict[str, Any]:
        providers = list(providers or Provider)
        states = [await self.state(p) for p in providers]
        return {
            "period": self._period(),
            "limit": self.limit,
            "thresholds": {"warning": self.warning, "critical": self.critical},
            "providers": [s.to_dict(self.warning, self.critical) for s in states],
            "total_used": sum(s.used for s in states),
            "total_limit": self.limit * len(states),
        }

    # ------------------------------------------------------------------ writes

    def _record_sync(
        self,
        provider: Provider,
        *,
        tokens_in: int,
        tokens_out: int,
        cost_usd: float,
        success: bool,
        label: str | None,
    ) -> None:
        self.db.execute(
            """
            INSERT INTO quota_events
                (provider, period, created_at, tokens_in, tokens_out, cost_usd, success, label)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                provider.value,
                self._period(),
                time.time(),
                max(0, int(tokens_in)),
                max(0, int(tokens_out)),
                max(0.0, float(cost_usd)),
                1 if success else 0,
                label,
            ),
        )

    async def record(
        self,
        provider: Provider,
        *,
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost_usd: float = 0.0,
        success: bool = True,
        label: str | None = None,
    ) -> dict[str, Any]:
        """Enregistre une requête et retourne l'état du quota après écriture."""
        async with self._lock:
            await asyncio.to_thread(
                self._record_sync,
                provider,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_usd=cost_usd,
                success=success,
                label=label,
            )
            state = await self.state(provider)

        level = state.level(self.warning, self.critical)
        previous = self._levels.get(provider, "ok")
        self._levels[provider] = level
        payload = state.to_dict(self.warning, self.critical)

        rank = {"ok": 0, "warning": 1, "critical": 2, "exhausted": 3}
        if rank[level] > rank[previous]:
            await self._emit({"type": "quota_alert", "level": level, **payload})
        return payload

    async def reset(self, provider: Provider | None = None) -> None:
        """Purge les compteurs de la période courante (usage manuel/tests)."""
        period = self._period()
        if provider is None:
            await asyncio.to_thread(
                self.db.execute, "DELETE FROM quota_events WHERE period = ?", (period,)
            )
            self._levels.clear()
        else:
            await asyncio.to_thread(
                self.db.execute,
                "DELETE FROM quota_events WHERE period = ? AND provider = ?",
                (period, provider.value),
            )
            self._levels.pop(provider, None)
