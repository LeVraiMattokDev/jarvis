"""Tests d'A.M.I. — routage, quotas, mémoire, adaptateurs et API.

    pytest -q
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ami.core.claude_cli_adapter import ClaudeCLIAdapter
from ami.core.config import Settings
from ami.core.db import Database
from ami.core.kimi_api_client import KimiAPIClient
from ami.core.memory import Memory
from ami.core.orchestrator import Orchestrator, detect_intent
from ami.core.quota_tracker import QuotaTracker, current_period
from ami.core.types import Chunk, Intent, Message, Provider, ProviderError
from ami.skills.gmail import GmailSkill, _clean_addresses, _parse_mail


@pytest.fixture()
def db(tmp_path: Path) -> Database:
    database = Database(tmp_path / "test.db")
    yield database
    database.close()


# ------------------------------------------------------------------- routing


@pytest.mark.parametrize(
    "prompt",
    [
        "corrige ce bug python dans ma fonction async",
        "```python\ndef f():\n    return 1\n```\npourquoi ça plante ?",
        "Traceback (most recent call last): KeyError",
        "git rebase -i m'affiche un conflit, je fais quoi",
        "écris une fonction qui parse du JSON",
        "à quoi sert le mot-clé `yield` en Python ?",
        "mon conteneur docker ne démarre pas",
        "comment optimiser cette requête SQL lente",
        "explique la différence entre async et await",
        "npm install échoue avec une erreur de peer dependency",
        "c'est quoi la récursivité",
    ],
)
def test_intent_code(prompt: str) -> None:
    intent, score, reason = detect_intent(prompt)
    assert intent is Intent.CODE, f"score={score} ({reason})"


@pytest.mark.parametrize(
    "prompt",
    [
        "raconte-moi une histoire courte",
        "traduis ce paragraphe en anglais",
        "qu'en penses-tu, bonne idée ou pas ?",
        "donne-moi une recette de pâtes",
        "résume mes emails non lus",
        "quelles sont les actualités du voyage en Italie",
        "aide-moi à rédiger un message de motivation",
    ],
)
def test_intent_chat(prompt: str) -> None:
    intent, score, reason = detect_intent(prompt)
    assert intent is Intent.CHAT, f"score={score} ({reason})"


@pytest.mark.parametrize(
    "prompt",
    [
        "c'est important de bien dormir, non ?",       # « port » dans « important »
        "quel est le rapport entre le sport et le moral",
        "j'ai déclassé mon dossier hier",              # « classe » dans « déclassé »
    ],
)
def test_intent_ignores_substring_false_positives(prompt: str) -> None:
    _, score, reason = detect_intent(prompt)
    assert score == 0.0, f"faux positif : {reason}"


def test_parse_force() -> None:
    assert Orchestrator.parse_force("@claude salut") == (Provider.CLAUDE, "salut")
    assert Orchestrator.parse_force("/kimi: bonjour") == (Provider.KIMI, "bonjour")
    assert Orchestrator.parse_force("bonjour") == (None, "bonjour")


# -------------------------------------------------------------------- quotas


@pytest.mark.asyncio
async def test_quota_counting_and_alerts(db: Database) -> None:
    tracker = QuotaTracker(db, {"monthly_limit": 10, "alerts": {"warning": 0.8, "critical": 0.95}})
    alerts: list[dict] = []
    tracker.on_alert(lambda payload: alerts.append(payload))

    for _ in range(7):
        await tracker.record(Provider.KIMI, tokens_in=10, tokens_out=5)
    state = await tracker.state(Provider.KIMI)
    assert (state.used, state.remaining, state.level(0.8, 0.95)) == (7, 3, "ok")
    assert not alerts

    await tracker.record(Provider.KIMI)  # 8/10 → 80 %
    assert alerts and alerts[-1]["level"] == "warning"

    for _ in range(2):
        await tracker.record(Provider.KIMI)  # 10/10
    assert alerts[-1]["level"] == "exhausted"
    assert not await tracker.has_quota(Provider.KIMI)
    # Les providers sont comptés séparément.
    assert await tracker.has_quota(Provider.CLAUDE)


@pytest.mark.asyncio
async def test_quota_ignores_failures_by_default(db: Database) -> None:
    tracker = QuotaTracker(db, {"monthly_limit": 5})
    await tracker.record(Provider.CLAUDE, success=False)
    assert (await tracker.state(Provider.CLAUDE)).used == 0


@pytest.mark.asyncio
async def test_quota_persists_across_instances(tmp_path: Path) -> None:
    path = tmp_path / "persist.db"
    first = Database(path)
    await QuotaTracker(first, {"monthly_limit": 150}).record(Provider.KIMI)
    first.close()

    second = Database(path)
    state = await QuotaTracker(second, {"monthly_limit": 150}).state(Provider.KIMI)
    second.close()
    assert state.used == 1 and state.period == current_period()


# -------------------------------------------------------------------- memory


@pytest.mark.asyncio
async def test_memory_roundtrip_and_lexical_search(db: Database) -> None:
    memory = Memory(db, {"enabled": True, "rag": {"enabled": False, "min_chars": 10}})
    conv = await memory.create_conversation()
    await memory.add_message(conv, "user", "Le déploiement Kubernetes utilise un ingress nginx.")
    await memory.add_message(conv, "assistant", "Compris, je note la configuration nginx.", "kimi")

    messages = await memory.get_messages(conv)
    assert [m.role for m in messages] == ["user", "assistant"]
    assert messages[1].provider == "kimi"

    # Le titre est dérivé du premier message.
    convs = await memory.list_conversations()
    assert convs[0]["title"].startswith("Le déploiement Kubernetes")

    hits = await memory.search("nginx ingress")
    assert hits and "nginx" in hits[0].content.lower()

    await memory.delete_conversation(conv)
    assert await memory.get_messages(conv) == []


@pytest.mark.asyncio
async def test_memory_context_excludes_current_conversation(db: Database) -> None:
    memory = Memory(db, {"enabled": True, "rag": {"enabled": False, "min_chars": 10}})
    old = await memory.create_conversation("Ancienne")
    await memory.add_message(old, "user", "Mon serveur postgres écoute sur le port 5433.")
    new = await memory.create_conversation("Courante")

    block, recalls = await memory.build_context("quel port pour postgres ?", exclude_conversation=new)
    assert "<memoire>" in block and recalls
    assert all(r.conversation_id == old for r in recalls)

    block_self, _ = await memory.build_context("postgres port", exclude_conversation=old)
    assert block_self == ""


@pytest.mark.asyncio
async def test_memory_semantic_recall(db: Database) -> None:
    """Rappel sémantique : la requête n'a aucun mot en commun avec le passage."""
    pytest.importorskip("sentence_transformers", reason="RAG optionnel non installé")

    memory = Memory(db, {"enabled": True, "rag": {"enabled": True, "min_chars": 10,
                                                  "top_k": 3, "min_score": 0.30}})
    conv = await memory.create_conversation("Infra")
    await memory.add_message(
        conv, "user", "Mon serveur de production tourne sur un VPS Hetzner avec 16 Go de RAM."
    )
    if not memory.rag_ready:
        pytest.skip("modèle d'embeddings indisponible (pas de réseau ?)")

    hits = await memory.search("combien de mémoire vive sur ma machine distante ?")
    assert hits and hits[0].method == "semantic"
    assert "16 Go de RAM" in hits[0].content

    # Une question hors sujet ne doit rien rappeler : quand le RAG a tourné, un
    # résultat vide est une réponse — pas un prétexte à retomber sur le lexical.
    assert await memory.search("raconte-moi une blague sur les chats") == []
    assert (await memory.stats())["backend"] == "semantic"


def test_lexical_search_ignores_stopwords(db: Database) -> None:
    memory = Memory(db, {"enabled": True, "rag": {"enabled": False}})
    assert memory._lexical_sync("raconte-moi une blague sur les chats", 5, None) == []
    assert memory._lexical_sync("les the que", 5, None) == []


def test_memory_chunking(db: Database) -> None:
    memory = Memory(db, {"rag": {"chunk_chars": 100, "chunk_overlap": 20}})
    pieces = memory._chunk("a" * 250)
    assert len(pieces) > 1 and all(len(p) <= 100 for p in pieces)


# ------------------------------------------------------------------- claude


def test_claude_prompt_flattening() -> None:
    single = [Message(role="user", content="salut")]
    assert ClaudeCLIAdapter.build_prompt(single) == "salut"

    multi = [
        Message(role="user", content="q1"),
        Message(role="assistant", content="r1"),
        Message(role="user", content="q2"),
    ]
    prompt = ClaudeCLIAdapter.build_prompt(multi)
    assert "<conversation>" in prompt and "Utilisateur: q1" in prompt
    assert prompt.rstrip().endswith("q2")


def test_claude_argv_blocks_tools() -> None:
    adapter = ClaudeCLIAdapter({"model": "sonnet", "disallowed_tools": ["Bash", "Write"]})
    argv = adapter._argv("/usr/bin/claude", "persona")
    assert argv[1:4] == ["--print", "--output-format", "stream-json"]
    assert "--include-partial-messages" in argv
    assert argv[argv.index("--disallowedTools") + 1 : argv.index("--disallowedTools") + 3] == [
        "Bash",
        "Write",
    ]
    assert argv[argv.index("--append-system-prompt") + 1] == "persona"
    # Aucune clé API n'est jamais passée en argument.
    assert not any("api" in a.lower() and "key" in a.lower() for a in argv)


@pytest.mark.asyncio
async def test_claude_stream_parses_jsonl(monkeypatch, tmp_path: Path) -> None:
    """Un faux `claude` en shell script valide le parsing bout en bout."""
    events = [
        {"type": "system", "subtype": "init", "session_id": "abc", "model": "sonnet"},
        {"type": "stream_event", "event": {"type": "content_block_delta",
                                           "delta": {"type": "text_delta", "text": "Hello "}}},
        {"type": "stream_event", "event": {"type": "content_block_delta",
                                           "delta": {"type": "text_delta", "text": "world"}}},
        {"type": "result", "subtype": "success", "is_error": False, "result": "Hello world",
         "usage": {"input_tokens": 12, "output_tokens": 3}, "total_cost_usd": 0.001,
         "session_id": "abc"},
    ]
    fake = tmp_path / "claude"
    body = "\n".join(f"echo '{json.dumps(e)}'" for e in events)
    fake.write_text(f"#!/bin/sh\ncat > /dev/null\n{body}\n")
    fake.chmod(0o755)

    adapter = ClaudeCLIAdapter({"binary": str(fake), "timeout_seconds": 30})
    chunks = [c async for c in adapter.stream([Message(role="user", content="hi")])]

    assert "".join(c.text for c in chunks if c.kind == "text") == "Hello world"
    usage = next(c.usage for c in chunks if c.kind == "usage")
    assert usage["input_tokens"] == 12 and usage["output_tokens"] == 3
    assert next(c.meta for c in chunks if c.kind == "meta")["session_id"] == "abc"


@pytest.mark.asyncio
async def test_claude_reports_auth_failure(tmp_path: Path) -> None:
    fake = tmp_path / "claude"
    fake.write_text("#!/bin/sh\ncat > /dev/null\necho 'Invalid API key · Please run /login' >&2\nexit 1\n")
    fake.chmod(0o755)

    adapter = ClaudeCLIAdapter({"binary": str(fake), "timeout_seconds": 30})
    with pytest.raises(ProviderError) as excinfo:
        async for _ in adapter.stream([Message(role="user", content="hi")]):
            pass
    assert excinfo.value.kind == "auth"


@pytest.mark.asyncio
async def test_claude_missing_binary() -> None:
    adapter = ClaudeCLIAdapter({"binary": "claude-qui-nexiste-pas"})
    assert not adapter.is_available()
    with pytest.raises(ProviderError) as excinfo:
        async for _ in adapter.stream([Message(role="user", content="hi")]):
            pass
    assert excinfo.value.kind == "unavailable"


# --------------------------------------------------------------------- kimi


def test_kimi_defaults_to_moonshot() -> None:
    client = KimiAPIClient({"api_key": "sk-kimi-test"})
    assert client.base_url == "https://api.moonshot.cn/v1"
    assert client.is_available()
    assert not KimiAPIClient({"api_key": ""}).is_available()


def test_kimi_message_payload() -> None:
    payload = KimiAPIClient.build_messages(
        [Message(role="user", content="salut"), Message(role="assistant", content="hey")],
        system="persona",
    )
    assert payload[0] == {"role": "system", "content": "persona"}
    assert [m["role"] for m in payload] == ["system", "user", "assistant"]


# ------------------------------------------------------------- orchestrator


class FakeProvider:
    """Provider factice : émet du texte ou lève une erreur."""

    def __init__(self, name: Provider, text: str = "ok", error: ProviderError | None = None):
        self.name = name
        self.text = text
        self.error = error
        self.calls = 0

    def is_available(self) -> bool:
        return True

    async def health(self):
        return {"provider": self.name.value, "ok": True, "detail": "fake"}

    async def stream(self, messages, *, system=None):
        self.calls += 1
        if self.error:
            raise self.error
        for word in self.text.split():
            yield Chunk(text=word + " ")
        yield Chunk(kind="usage", usage={"input_tokens": 5, "output_tokens": 2})


def build_orchestrator(db: Database, claude: FakeProvider, kimi: FakeProvider, **cfg):
    memory = Memory(db, {"enabled": True, "rag": {"enabled": False}})
    quotas = QuotaTracker(db, {"monthly_limit": cfg.pop("limit", 150)})
    orchestrator = Orchestrator(
        claude=claude, kimi=kimi, memory=memory, quotas=quotas,
        config={"routes": {"code": "claude", "chat": "kimi"}, "fallback": True, **cfg},
        system_prompt="persona",
    )
    return orchestrator, quotas


async def collect(orchestrator, prompt, **kwargs):
    return [event async for event in orchestrator.chat(prompt, **kwargs)]


@pytest.mark.asyncio
async def test_routes_code_to_claude(db: Database) -> None:
    claude, kimi = FakeProvider(Provider.CLAUDE, "réponse code"), FakeProvider(Provider.KIMI)
    orchestrator, quotas = build_orchestrator(db, claude, kimi)

    events = await collect(orchestrator, "corrige ce bug python dans ma fonction async")
    route = next(e for e in events if e["type"] == "route")
    done = next(e for e in events if e["type"] == "done")

    assert route["provider"] == "claude" and route["intent"] == "code"
    assert done["provider"] == "claude" and claude.calls == 1 and kimi.calls == 0
    assert (await quotas.state(Provider.CLAUDE)).used == 1
    assert (await quotas.state(Provider.KIMI)).used == 0


@pytest.mark.asyncio
async def test_routes_chat_to_kimi(db: Database) -> None:
    claude, kimi = FakeProvider(Provider.CLAUDE), FakeProvider(Provider.KIMI, "salut à toi")
    orchestrator, _ = build_orchestrator(db, claude, kimi)

    events = await collect(orchestrator, "raconte-moi une histoire drôle")
    assert next(e for e in events if e["type"] == "route")["provider"] == "kimi"
    assert "".join(e["text"] for e in events if e["type"] == "token").strip() == "salut à toi"


@pytest.mark.asyncio
async def test_explicit_force_wins(db: Database) -> None:
    claude, kimi = FakeProvider(Provider.CLAUDE), FakeProvider(Provider.KIMI)
    orchestrator, _ = build_orchestrator(db, claude, kimi)

    events = await collect(orchestrator, "@kimi corrige ce bug python dans ma fonction")
    route = next(e for e in events if e["type"] == "route")
    assert route["provider"] == "kimi" and route["forced"] is True
    assert kimi.calls == 1 and claude.calls == 0


@pytest.mark.asyncio
async def test_fallback_when_quota_exhausted(db: Database) -> None:
    claude, kimi = FakeProvider(Provider.CLAUDE), FakeProvider(Provider.KIMI, "je prends le relais")
    orchestrator, quotas = build_orchestrator(db, claude, kimi, limit=2)
    for _ in range(2):
        await quotas.record(Provider.CLAUDE)

    events = await collect(orchestrator, "débogue cette fonction python qui plante")
    route = next(e for e in events if e["type"] == "route")
    assert route["provider"] == "kimi" and route["fallback_from"] == "claude"
    assert kimi.calls == 1 and claude.calls == 0


@pytest.mark.asyncio
async def test_fallback_when_provider_errors(db: Database) -> None:
    claude = FakeProvider(
        Provider.CLAUDE, error=ProviderError("CLI cassé", provider=Provider.CLAUDE, kind="unavailable")
    )
    kimi = FakeProvider(Provider.KIMI, "secours")
    orchestrator, quotas = build_orchestrator(db, claude, kimi)

    events = await collect(orchestrator, "refactor cette classe python stp")
    kinds = [e["type"] for e in events]
    assert "fallback" in kinds
    assert next(e for e in events if e["type"] == "done")["provider"] == "kimi"
    # L'échec de Claude ne consomme pas son quota.
    assert (await quotas.state(Provider.CLAUDE)).used == 0
    assert (await quotas.state(Provider.KIMI)).used == 1


@pytest.mark.asyncio
async def test_error_when_both_providers_exhausted(db: Database) -> None:
    claude, kimi = FakeProvider(Provider.CLAUDE), FakeProvider(Provider.KIMI)
    orchestrator, quotas = build_orchestrator(db, claude, kimi, limit=1)
    await quotas.record(Provider.CLAUDE)
    await quotas.record(Provider.KIMI)

    events = await collect(orchestrator, "salut")
    error = next(e for e in events if e["type"] == "error")
    assert error["kind"] == "unavailable" and "Aucun provider" in error["message"]


@pytest.mark.asyncio
async def test_history_is_persisted_and_replayed(db: Database) -> None:
    claude, kimi = FakeProvider(Provider.CLAUDE), FakeProvider(Provider.KIMI, "deux")
    orchestrator, _ = build_orchestrator(db, claude, kimi)

    first = await collect(orchestrator, "bonjour, comment vas-tu ?")
    conv_id = next(e for e in first if e["type"] == "conversation")["conversation_id"]
    await collect(orchestrator, "et ensuite ?", conversation_id=conv_id)

    messages = await orchestrator.memory.get_messages(conv_id)
    assert [m.role for m in messages] == ["user", "assistant", "user", "assistant"]


# -------------------------------------------------------------------- gmail


def test_gmail_intent_detection() -> None:
    skill = GmailSkill({"address": "a@b.c", "app_password": "xxxx"})
    assert skill.matches("montre-moi mes mails non lus")
    assert skill.matches("quoi de neuf dans ma boîte mail ?")
    assert not skill.matches("écris une fonction python")
    assert skill.looks_like_send("envoie un mail à jean pour annuler")


def test_gmail_requires_credentials() -> None:
    assert not GmailSkill({"address": "", "app_password": ""}).configured
    assert GmailSkill({"address": "a@b.c", "app_password": "abcd efgh ijkl mnop"}).password == (
        "abcdefghijklmnop"
    )


def test_gmail_address_cleaning() -> None:
    assert _clean_addresses("a@b.com, Jean <j@d.fr>; bad") == ["a@b.com", "j@d.fr"]
    assert _clean_addresses(["x@y.z", "x@y.z"]) == ["x@y.z"]
    assert _clean_addresses(None) == []


@pytest.mark.asyncio
async def test_gmail_blocks_model_initiated_send() -> None:
    skill = GmailSkill({"address": "a@b.c", "app_password": "x", "allow_model_initiated_send": False})
    with pytest.raises(Exception, match="Envoi bloqué"):
        await skill.send("z@y.x", "objet", "corps", initiated_by="model")


def test_gmail_parses_mime() -> None:
    raw = (
        b"From: Jean Dupont <jean@exemple.fr>\r\n"
        b"To: moi@gmail.com\r\n"
        b"Subject: =?utf-8?B?UsOpdW5pb24gZGVtYWlu?=\r\n"
        b"Date: Mon, 27 Jul 2026 09:30:00 +0200\r\n"
        b"Content-Type: text/plain; charset=utf-8\r\n\r\n"
        b"On se voit demain a 10h.\r\n"
    )
    mail = _parse_mail("42", raw, with_body=True)
    assert mail.subject == "Réunion demain"
    assert mail.sender_email == "jean@exemple.fr" and mail.sender == "Jean Dupont"
    assert "demain a 10h" in mail.body


# ------------------------------------------------------------------- config


def test_settings_expansion(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AMI_TEST_KEY", "sk-secret")
    path = tmp_path / "settings.yaml"
    path.write_text(
        "providers:\n"
        "  kimi:\n"
        '    api_key: "${AMI_TEST_KEY}"\n'
        '    base_url: "${AMI_MISSING:-https://api.moonshot.cn/v1}"\n'
        "app:\n"
        "  port: ${AMI_MISSING_PORT:-8000}\n",
        encoding="utf-8",
    )
    settings = Settings.load(path)
    assert settings.get("providers.kimi.api_key") == "sk-secret"
    assert settings.get("providers.kimi.base_url") == "https://api.moonshot.cn/v1"
    assert settings.get("app.port") == 8000
    assert settings.redacted()["providers"]["kimi"]["api_key"] == "••••••••"


def test_shipped_settings_have_no_secrets() -> None:
    """Garde-fou : le YAML versionné ne doit contenir aucun secret en clair."""
    root = Path(__file__).resolve().parent.parent
    raw = (root / "ami/config/settings.yaml").read_text("utf-8")
    for needle in ("sk-", "@gmail.com"):
        assert needle not in raw, f"secret potentiel dans settings.yaml : {needle}"
    assert "${GMAIL_APP_PASSWORD" in raw and "${KIMI_API_KEY" in raw
    assert ".env" in (root / ".gitignore").read_text("utf-8")


# ---------------------------------------------------------------------- API


@pytest.mark.asyncio
async def test_api_endpoints(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    monkeypatch.setenv("AMI_DB_PATH", str(tmp_path / "api.db"))
    monkeypatch.setenv("KIMI_API_KEY", "")
    from ami.main import app

    with TestClient(app) as client:
        quotas = client.get("/api/quotas").json()
        assert {p["provider"] for p in quotas["providers"]} == {"claude", "kimi"}
        assert quotas["limit"] == 150

        created = client.post("/api/conversations", json={"title": "Test"}).json()
        conv_id = created["conversation_id"]
        assert client.get("/api/conversations").json()[0]["title"] == "Test"
        assert client.get(f"/api/conversations/{conv_id}").json()["messages"] == []
        assert client.delete(f"/api/conversations/{conv_id}").json()["deleted"] is True

        assert client.get("/api/memory/search", params={"q": "rien"}).json()["results"] == []
        assert client.get("/").status_code == 200

        # /api/config expose la configuration mais jamais les secrets.
        exposed = client.get("/api/config").json()
        assert exposed["providers"]["kimi"]["base_url"] == "https://api.moonshot.cn/v1"
        assert "sk-" not in json.dumps(exposed)


@pytest.mark.asyncio
async def test_api_config_masks_secrets(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    monkeypatch.setenv("AMI_DB_PATH", str(tmp_path / "mask.db"))
    monkeypatch.setenv("KIMI_API_KEY", "sk-kimi-super-secret")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "abcd efgh ijkl mnop")
    from ami.main import app

    with TestClient(app) as client:
        exposed = client.get("/api/config").json()
    payload = json.dumps(exposed, ensure_ascii=False)
    assert "sk-kimi-super-secret" not in payload
    assert "abcd" not in payload
    assert exposed["providers"]["kimi"]["api_key"] == "••••••••"
    assert exposed["skills"]["gmail"]["app_password"] == "••••••••"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
