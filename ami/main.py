"""Serveur A.M.I. — FastAPI + WebSocket.

Lancement :
    python -m ami.main
ou :
    uvicorn ami.main:app --reload
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .core.claude_cli_adapter import ClaudeCLIAdapter
from .core.config import Settings
from .core.db import Database
from .core.kimi_api_client import KimiAPIClient
from .core.memory import Memory
from .core.orchestrator import Orchestrator
from .core.quota_tracker import QuotaTracker
from .core.types import Provider, ProviderError
from .skills.gmail import GmailError, GmailSkill

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(name)s  %(message)s"
)
log = logging.getLogger("ami")

STATIC_DIR = Path(__file__).resolve().parent / "static"


class Hub:
    """Diffusion des événements serveur (alertes quota) vers tous les clients."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def add(self, ws: WebSocket) -> None:
        async with self._lock:
            self._clients.add(ws)

    async def remove(self, ws: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(ws)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        async with self._lock:
            clients = list(self._clients)
        for ws in clients:
            try:
                await ws.send_json(payload)
            except Exception:
                await self.remove(ws)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = Settings.load()
    db = Database(settings.db_path())

    quotas = QuotaTracker(db, settings.section("quotas"))
    memory = Memory(db, settings.section("memory"))
    claude = ClaudeCLIAdapter(settings.section("providers.claude"))
    kimi = KimiAPIClient(settings.section("providers.kimi"))
    gmail = GmailSkill(settings.section("skills.gmail"))

    orchestrator = Orchestrator(
        claude=claude,
        kimi=kimi,
        memory=memory,
        quotas=quotas,
        config=settings.section("orchestrator"),
        system_prompt=str(settings.get("app.system_prompt", "")),
        skills={"gmail": gmail},
    )

    hub = Hub()
    quotas.on_alert(hub.broadcast)

    app.state.settings = settings
    app.state.db = db
    app.state.quotas = quotas
    app.state.memory = memory
    app.state.gmail = gmail
    app.state.orchestrator = orchestrator
    app.state.hub = hub

    # Précharge l'index RAG sans bloquer le démarrage du serveur.
    warmup = asyncio.create_task(_warmup(memory))

    log.info("A.M.I. prêt — base %s", settings.db_path())
    try:
        yield
    finally:
        warmup.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await warmup
        await kimi.close()
        db.close()
        log.info("A.M.I. arrêté.")


async def _warmup(memory: Memory) -> None:
    try:
        await memory.load_index()
        if memory.rag_enabled:
            await memory.embed(["initialisation"])
            log.info("RAG : %s", "actif" if memory.rag_ready else "indisponible (repli lexical)")
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # pragma: no cover
        log.warning("Préchauffage mémoire incomplet : %s", exc)


app = FastAPI(title="A.M.I.", version="1.0.0", lifespan=lifespan)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# --------------------------------------------------------------------- pages


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    page = STATIC_DIR / "index.html"
    if not page.is_file():
        raise HTTPException(status_code=500, detail="UI introuvable (ami/static/index.html)")
    return FileResponse(page)


# ----------------------------------------------------------------------- API


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return await app.state.orchestrator.health()


@app.get("/api/config")
async def config() -> dict[str, Any]:
    return app.state.settings.redacted()


@app.get("/api/quotas")
async def quotas() -> dict[str, Any]:
    return await app.state.quotas.snapshot()


@app.post("/api/quotas/reset")
async def quotas_reset(provider: str | None = Query(default=None)) -> dict[str, Any]:
    target = _provider_or_400(provider) if provider else None
    await app.state.quotas.reset(target)
    return await app.state.quotas.snapshot()


@app.get("/api/route")
async def preview_route(prompt: str = Query(min_length=1)) -> dict[str, Any]:
    """Explique le routage sans consommer de quota (utile pour l'UI et le debug)."""
    forced, cleaned = app.state.orchestrator.parse_force(prompt)
    try:
        _, decision = await app.state.orchestrator.route(cleaned, forced=forced)
    except ProviderError as exc:
        return {"available": False, "message": str(exc), "kind": exc.kind}
    return {"available": True, **decision}


@app.get("/api/conversations")
async def list_conversations(limit: int = Query(default=100, ge=1, le=500)) -> list[dict[str, Any]]:
    return await app.state.memory.list_conversations(limit)


@app.post("/api/conversations")
async def create_conversation(payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    title = str(payload.get("title") or "Nouvelle conversation")
    conversation_id = await app.state.memory.create_conversation(title)
    return {"conversation_id": conversation_id, "title": title}


@app.get("/api/conversations/{conversation_id}")
async def get_conversation(conversation_id: int) -> dict[str, Any]:
    messages = await app.state.memory.get_messages(conversation_id)
    if not messages:
        rows = await app.state.memory.list_conversations(500)
        if not any(r["id"] == conversation_id for r in rows):
            raise HTTPException(status_code=404, detail="Conversation introuvable")
    return {
        "conversation_id": conversation_id,
        "messages": [m.to_dict() for m in messages],
    }


@app.delete("/api/conversations/{conversation_id}")
async def delete_conversation(conversation_id: int) -> dict[str, bool]:
    await app.state.memory.delete_conversation(conversation_id)
    return {"deleted": True}


@app.get("/api/memory/search")
async def memory_search(
    q: str = Query(min_length=1), k: int = Query(default=5, ge=1, le=20)
) -> dict[str, Any]:
    hits = await app.state.memory.search(q, top_k=k)
    return {"query": q, "results": [h.to_dict() for h in hits]}


@app.get("/api/memory/stats")
async def memory_stats() -> dict[str, Any]:
    return await app.state.memory.stats()


# ---------------------------------------------------------------- skill gmail


@app.get("/api/mail")
async def mail_list(
    limit: int = Query(default=10, ge=1, le=50),
    unread: bool = Query(default=False),
    q: str | None = Query(default=None),
) -> dict[str, Any]:
    gmail: GmailSkill = app.state.gmail
    try:
        if q:
            mails = await gmail.search(q, limit)
        elif unread:
            mails = await gmail.list_unread(limit, with_body=True)
        else:
            mails = await gmail.list_recent(limit, with_body=True)
    except GmailError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Erreur IMAP : {exc}") from exc
    return {"count": len(mails), "mails": [m.to_dict() for m in mails]}


@app.get("/api/mail/{uid}")
async def mail_read(uid: str) -> dict[str, Any]:
    try:
        mail = await app.state.gmail.read(uid)
    except GmailError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if mail is None:
        raise HTTPException(status_code=404, detail="Message introuvable")
    return mail.to_dict(with_body=True)


@app.post("/api/mail/send")
async def mail_send(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    to = payload.get("to")
    subject = str(payload.get("subject") or "")
    body = str(payload.get("body") or "")
    if not to:
        raise HTTPException(status_code=400, detail="Champ `to` obligatoire")
    try:
        # initiated_by="user" : cet endpoint n'est appelé que depuis l'UI,
        # sur action explicite. Le modèle ne peut pas l'atteindre.
        return await app.state.gmail.send(
            to, subject, body, cc=payload.get("cc"), initiated_by="user"
        )
    except GmailError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Erreur SMTP : {exc}") from exc


# ----------------------------------------------------------------- websocket


@app.websocket("/ws/chat")
async def ws_chat(ws: WebSocket) -> None:
    await ws.accept()
    hub: Hub = app.state.hub
    orchestrator: Orchestrator = app.state.orchestrator
    await hub.add(ws)

    try:
        await ws.send_json({"type": "ready", "quotas": await app.state.quotas.snapshot()})
        while True:
            raw = await ws.receive_text()
            try:
                message = json.loads(raw)
            except json.JSONDecodeError:
                await ws.send_json({"type": "error", "kind": "protocol", "message": "JSON invalide"})
                continue

            kind = message.get("type", "chat")
            if kind == "ping":
                await ws.send_json({"type": "pong"})
                continue
            if kind == "quotas":
                await ws.send_json({"type": "quotas", **(await app.state.quotas.snapshot())})
                continue
            if kind != "chat":
                await ws.send_json(
                    {"type": "error", "kind": "protocol", "message": f"Type inconnu : {kind}"}
                )
                continue

            content = str(message.get("content") or "").strip()
            if not content:
                await ws.send_json({"type": "error", "kind": "empty", "message": "Message vide."})
                continue

            conversation_id = message.get("conversation_id")
            provider = message.get("provider") or None
            if provider not in (None, "claude", "kimi"):
                provider = None

            await ws.send_json({"type": "start"})
            try:
                async for event in orchestrator.chat(
                    content,
                    conversation_id=int(conversation_id) if conversation_id else None,
                    provider=Provider(provider) if provider else None,
                ):
                    await ws.send_json(event)
            except WebSocketDisconnect:
                raise
            except Exception as exc:  # pragma: no cover
                log.exception("Erreur pendant le streaming")
                await ws.send_json({"type": "error", "kind": "internal", "message": str(exc)})
            finally:
                with contextlib.suppress(Exception):
                    await ws.send_json({"type": "end"})
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # pragma: no cover
        log.warning("WebSocket fermé : %s", exc)
    finally:
        await hub.remove(ws)


@app.exception_handler(ProviderError)
async def provider_error_handler(_: Any, exc: ProviderError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc), "kind": exc.kind})


def _provider_or_400(value: str) -> Provider:
    try:
        return Provider(value)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Provider inconnu : {value}") from exc


def run() -> None:
    import uvicorn

    settings = Settings.load()
    uvicorn.run(
        "ami.main:app",
        host=str(settings.get("app.host", "127.0.0.1")),
        port=int(settings.get("app.port", 8000)),
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    run()
