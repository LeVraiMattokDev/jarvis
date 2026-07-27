"""Skill Gmail : lecture IMAP + envoi SMTP via App Password.

Les identifiants viennent exclusivement de l'environnement (`.env`), jamais du
YAML versionné. Toutes les opérations réseau sont bloquantes (imaplib/smtplib)
et donc exécutées via `asyncio.to_thread`.

Garde-fou : `allow_model_initiated_send` est à `false` par défaut. Le modèle
peut rédiger un brouillon, mais seul un appel explicite de l'utilisateur
(bouton UI ou `POST /api/mail/send`) déclenche un envoi réel.
"""

from __future__ import annotations

import asyncio
import email
import email.policy
import imaplib
import logging
import re
import smtplib
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from email.header import decode_header, make_header
from email.message import EmailMessage
from email.utils import parseaddr, parsedate_to_datetime
from typing import Any

log = logging.getLogger("ami.skills.gmail")

NAME = "gmail"

_INTENT_PATTERNS = (
    r"\b(mail|mails|email|emails|e-mails?|courriel|courriels|boîte mail|boite mail|inbox|messagerie)\b",
    r"\bgmail\b",
    r"\bnon\s*lus?\b",
    r"\b(qui m'a écrit|qui m'a envoyé)\b",
)
_SEND_PATTERNS = (
    r"\b(envoie|envoyer|écris|ecris|rédige|redige|répond|repond|répondre|repondre)\b.{0,30}\b(mail|email|e-mail|courriel)\b",
    r"\b(mail|email|e-mail|courriel)\b.{0,30}\b(à|a|pour)\b",
)
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


class GmailError(RuntimeError):
    pass


@dataclass(slots=True)
class Mail:
    uid: str
    subject: str
    sender: str
    sender_email: str
    to: str
    date: str
    timestamp: float
    snippet: str
    body: str = field(default="", repr=False)
    unread: bool = False

    def to_dict(self, *, with_body: bool = False) -> dict[str, Any]:
        data = {
            "uid": self.uid,
            "subject": self.subject,
            "from": self.sender,
            "from_email": self.sender_email,
            "to": self.to,
            "date": self.date,
            "timestamp": self.timestamp,
            "snippet": self.snippet,
            "unread": self.unread,
        }
        if with_body:
            data["body"] = self.body
        return data


class GmailSkill:
    name = NAME
    description = "Lire, chercher et envoyer des emails Gmail (IMAP/SMTP)."

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        config = config or {}
        self.enabled = bool(config.get("enabled", True))
        self.address = str(config.get("address") or "").strip()
        self.password = str(config.get("app_password") or "").replace(" ", "").strip()
        self.imap_host = str(config.get("imap_host") or "imap.gmail.com")
        self.imap_port = int(config.get("imap_port", 993))
        self.smtp_host = str(config.get("smtp_host") or "smtp.gmail.com")
        self.smtp_port = int(config.get("smtp_port", 465))
        self.mailbox = str(config.get("mailbox") or "INBOX")
        self.max_fetch = int(config.get("max_fetch", 15))
        self.allow_model_initiated_send = bool(config.get("allow_model_initiated_send", False))

    # -------------------------------------------------------------- disponibilité

    @property
    def configured(self) -> bool:
        return bool(self.enabled and self.address and self.password)

    def _require(self) -> None:
        if not self.enabled:
            raise GmailError("Skill Gmail désactivé dans settings.yaml.")
        if not self.address or not self.password:
            raise GmailError(
                "Identifiants Gmail manquants : renseigne GMAIL_ADDRESS et "
                "GMAIL_APP_PASSWORD dans le fichier .env"
            )

    async def health(self) -> dict[str, Any]:
        if not self.configured:
            return {
                "skill": NAME,
                "ok": False,
                "detail": "non configuré (GMAIL_ADDRESS / GMAIL_APP_PASSWORD)",
            }
        try:
            # Borne dure : `timeout` d'imaplib s'applique à chaque adresse
            # résolue (IPv6 puis IPv4), ce qui peut doubler l'attente.
            total = await asyncio.wait_for(asyncio.to_thread(self._probe_sync), timeout=12)
        except TimeoutError:
            return {
                "skill": NAME,
                "ok": False,
                "address": self.address,
                "detail": f"{self.imap_host} ne répond pas (vérifie ta connexion réseau)",
            }
        except Exception as exc:
            return {"skill": NAME, "ok": False, "address": self.address, "detail": str(exc)[:300]}
        return {
            "skill": NAME,
            "ok": True,
            "address": self.address,
            "mailbox": self.mailbox,
            "detail": f"{total} message(s) dans {self.mailbox}",
        }

    def _probe_sync(self) -> int:
        # Sonde courte : l'onglet « État » ne doit pas attendre 30 s.
        with self._imap(timeout=5) as imap:
            status, data = imap.select(self.mailbox, readonly=True)
            if status != "OK":
                raise GmailError(f"Boîte `{self.mailbox}` inaccessible.")
            return int(data[0]) if data and data[0] else 0

    # -------------------------------------------------------------------- IMAP

    def _imap(self, timeout: float = 30) -> _IMAPSession:
        self._require()
        return _IMAPSession(self.imap_host, self.imap_port, self.address, self.password, timeout)

    def _fetch_sync(self, criteria: str, limit: int, *, with_body: bool) -> list[Mail]:
        limit = max(1, min(limit, self.max_fetch))
        with self._imap() as imap:
            status, _ = imap.select(self.mailbox, readonly=True)
            if status != "OK":
                raise GmailError(f"Boîte `{self.mailbox}` inaccessible.")

            try:
                status, data = imap.uid("SEARCH", None, criteria)  # type: ignore[arg-type]
            except imaplib.IMAP4.error as exc:
                raise GmailError(f"Recherche IMAP refusée ({criteria}) : {exc}") from exc
            if status != "OK":
                raise GmailError(f"Recherche IMAP en échec : {criteria}")

            uids = (data[0] or b"").split()
            if not uids:
                return []
            selected = uids[-limit:][::-1]  # les plus récents d'abord

            unread = self._unread_uids(imap)
            parts = "(FLAGS BODY.PEEK[])" if with_body else "(FLAGS BODY.PEEK[HEADER])"
            mails: list[Mail] = []
            for uid in selected:
                status, payload = imap.uid("FETCH", uid.decode(), parts)
                if status != "OK" or not payload:
                    continue
                raw = next(
                    (item[1] for item in payload if isinstance(item, tuple) and len(item) > 1), None
                )
                if not raw:
                    continue
                mail = _parse_mail(uid.decode(), raw, with_body=with_body)
                mail.unread = uid in unread
                mails.append(mail)
            return mails

    @staticmethod
    def _unread_uids(imap: imaplib.IMAP4_SSL) -> set[bytes]:
        try:
            status, data = imap.uid("SEARCH", None, "UNSEEN")  # type: ignore[arg-type]
        except imaplib.IMAP4.error:
            return set()
        return set((data[0] or b"").split()) if status == "OK" else set()

    async def list_recent(self, limit: int = 10, *, with_body: bool = False) -> list[Mail]:
        return await asyncio.to_thread(self._fetch_sync, "ALL", limit, with_body=with_body)

    async def list_unread(self, limit: int = 10, *, with_body: bool = False) -> list[Mail]:
        return await asyncio.to_thread(self._fetch_sync, "UNSEEN", limit, with_body=with_body)

    async def since(self, days: int = 3, limit: int = 15) -> list[Mail]:
        date = (datetime.now() - timedelta(days=max(1, days))).strftime("%d-%b-%Y")
        return await asyncio.to_thread(self._fetch_sync, f'SINCE "{date}"', limit, with_body=False)

    async def search(self, term: str, limit: int = 10, *, with_body: bool = False) -> list[Mail]:
        safe = re.sub(r'["\\]', " ", term).strip()
        if not safe:
            return await self.list_recent(limit, with_body=with_body)
        criteria = f'TEXT "{safe}"'
        return await asyncio.to_thread(self._fetch_sync, criteria, limit, with_body=with_body)

    async def read(self, uid: str) -> Mail | None:
        clean = re.sub(r"\D", "", str(uid))
        if not clean:
            return None
        mails = await asyncio.to_thread(self._fetch_sync, f"UID {clean}", 1, with_body=True)
        return mails[0] if mails else None

    # -------------------------------------------------------------------- SMTP

    def _send_sync(self, to: list[str], subject: str, body: str, cc: list[str]) -> dict[str, Any]:
        self._require()
        message = EmailMessage()
        message["From"] = self.address
        message["To"] = ", ".join(to)
        if cc:
            message["Cc"] = ", ".join(cc)
        message["Subject"] = subject
        message.set_content(body)

        try:
            with smtplib.SMTP_SSL(self.smtp_host, self.smtp_port, timeout=30) as smtp:
                smtp.login(self.address, self.password)
                smtp.send_message(message)
        except smtplib.SMTPAuthenticationError as exc:
            raise GmailError(
                "Authentification SMTP refusée. Vérifie l'App Password Gmail "
                f"(la 2FA doit être active). {exc.smtp_code}"
            ) from exc
        except (smtplib.SMTPException, OSError) as exc:
            raise GmailError(f"Envoi SMTP en échec : {exc}") from exc

        return {
            "sent": True,
            "to": to,
            "cc": cc,
            "subject": subject,
            "sent_at": datetime.now().isoformat(timespec="seconds"),
        }

    async def send(
        self,
        to: str | Iterable[str],
        subject: str,
        body: str,
        *,
        cc: str | Iterable[str] | None = None,
        initiated_by: str = "user",
    ) -> dict[str, Any]:
        if initiated_by != "user" and not self.allow_model_initiated_send:
            raise GmailError(
                "Envoi bloqué : seul l'utilisateur peut déclencher un envoi "
                "(allow_model_initiated_send = false)."
            )
        recipients = _clean_addresses(to)
        copies = _clean_addresses(cc) if cc else []
        if not recipients:
            raise GmailError("Aucun destinataire valide.")
        if not subject.strip():
            raise GmailError("Le sujet est obligatoire.")
        return await asyncio.to_thread(self._send_sync, recipients, subject.strip(), body, copies)

    # ----------------------------------------------------------------- routing

    def matches(self, prompt: str) -> bool:
        lowered = prompt.lower()
        return self.configured and any(re.search(p, lowered) for p in _INTENT_PATTERNS)

    @staticmethod
    def looks_like_send(prompt: str) -> bool:
        lowered = prompt.lower()
        return any(re.search(p, lowered) for p in _SEND_PATTERNS)

    async def context(self, prompt: str) -> tuple[str, list[Mail]]:
        """Bloc de contexte email à injecter dans le prompt système."""
        if not self.matches(prompt):
            return "", []
        lowered = prompt.lower()
        try:
            if re.search(r"\bnon\s*lus?\b|\bunread\b", lowered):
                mails = await self.list_unread(self.max_fetch, with_body=True)
                heading = "Emails non lus"
            else:
                mails = await self.list_recent(min(10, self.max_fetch), with_body=True)
                heading = "Emails récents"
        except GmailError as exc:
            return f"<emails>\nSkill Gmail indisponible : {exc}\n</emails>", []
        except Exception as exc:  # imaplib lève des exceptions variées
            log.warning("Contexte Gmail indisponible : %s", exc)
            return f"<emails>\nSkill Gmail indisponible : {exc}\n</emails>", []

        if not mails:
            return f"<emails>\n{heading} : aucun message.\n</emails>", []

        lines = [
            "<emails>",
            f"{heading} de la boîte {self.address} (source de vérité, ne rien inventer) :",
        ]
        for m in mails:
            flag = "NON LU" if m.unread else "lu"
            lines.append(f"- [{flag}] {m.date} — de {m.sender} — « {m.subject} » : {m.snippet}")
        if self.looks_like_send(prompt):
            lines.append(
                "Si l'utilisateur demande un envoi, rédige uniquement un brouillon "
                "(destinataire, objet, corps). L'envoi réel se fait via le bouton dédié."
            )
        lines.append("</emails>")
        return "\n".join(lines), mails


# ---------------------------------------------------------------------- helpers


class _IMAPSession:
    """Context manager : connexion, login, logout garanti."""

    def __init__(self, host: str, port: int, user: str, password: str, timeout: float = 30) -> None:
        self._args = (host, port, user, password)
        self._timeout = timeout
        self._imap: imaplib.IMAP4_SSL | None = None

    def __enter__(self) -> imaplib.IMAP4_SSL:
        host, port, user, password = self._args
        try:
            imap = imaplib.IMAP4_SSL(host, port, timeout=self._timeout)
        except OSError as exc:
            raise GmailError(f"Connexion IMAP impossible ({host}:{port}) : {exc}") from exc
        try:
            imap.login(user, password)
        except imaplib.IMAP4.error as exc:
            try:
                imap.logout()
            except Exception:
                pass
            raise GmailError(
                "Authentification IMAP refusée. Vérifie l'App Password Gmail et "
                f"que IMAP est activé dans les paramètres Gmail. ({exc})"
            ) from exc
        self._imap = imap
        return imap

    def __exit__(self, *exc_info: Any) -> None:
        if self._imap is None:
            return
        try:
            self._imap.close()
        except Exception:
            pass
        try:
            self._imap.logout()
        except Exception:
            pass


def _decode(value: str | None) -> str:
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value))).strip()
    except Exception:
        return value.strip()


def _extract_body(message: email.message.Message) -> str:
    if message.is_multipart():
        plain, html = "", ""
        for part in message.walk():
            if part.get_content_maintype() == "multipart":
                continue
            if part.get_filename():
                continue
            ctype = part.get_content_type()
            if ctype not in ("text/plain", "text/html"):
                continue
            try:
                payload = part.get_payload(decode=True) or b""
                text = payload.decode(part.get_content_charset() or "utf-8", "replace")
            except Exception:
                continue
            if ctype == "text/plain" and not plain:
                plain = text
            elif ctype == "text/html" and not html:
                html = text
        body = plain or _HTML_TAG_RE.sub(" ", html)
    else:
        try:
            payload = message.get_payload(decode=True) or b""
            body = payload.decode(message.get_content_charset() or "utf-8", "replace")
        except Exception:
            body = str(message.get_payload())
        if message.get_content_type() == "text/html":
            body = _HTML_TAG_RE.sub(" ", body)
    return re.sub(r"\n{3,}", "\n\n", body).strip()


def _parse_mail(uid: str, raw: bytes, *, with_body: bool) -> Mail:
    message = email.message_from_bytes(raw, policy=email.policy.default)
    sender_raw = _decode(message.get("From"))
    name, addr = parseaddr(sender_raw)
    try:
        parsed_date = parsedate_to_datetime(message.get("Date"))
        timestamp = parsed_date.timestamp() if parsed_date else 0.0
        date_label = parsed_date.strftime("%d/%m/%Y %H:%M") if parsed_date else ""
    except Exception:
        timestamp, date_label = 0.0, _decode(message.get("Date"))

    body = _extract_body(message) if with_body else ""
    snippet = " ".join((body or _decode(message.get("Subject"))).split())[:220]

    return Mail(
        uid=uid,
        subject=_decode(message.get("Subject")) or "(sans objet)",
        sender=name or addr or sender_raw or "(inconnu)",
        sender_email=addr,
        to=_decode(message.get("To")),
        date=date_label,
        timestamp=timestamp,
        snippet=snippet,
        body=body,
    )


def _clean_addresses(value: str | Iterable[str] | None) -> list[str]:
    if value is None:
        return []
    raw = re.split(r"[,;\s]+", value) if isinstance(value, str) else list(value)
    out: list[str] = []
    for item in raw:
        addr = parseaddr(str(item).strip())[1].strip()
        if addr and _EMAIL_RE.match(addr) and addr not in out:
            out.append(addr)
    return out
