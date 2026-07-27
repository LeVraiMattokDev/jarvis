"""Mémoire persistante d'A.M.I. : conversations SQLite + rappel RAG.

Deux niveaux :

* **court terme** — les N derniers messages de la conversation courante, renvoyés
  tels quels au provider ;
* **long terme** — tous les messages sont découpés puis encodés avec
  sentence-transformers ; à chaque tour, les passages les plus proches de la
  question (toutes conversations confondues) sont réinjectés dans le prompt.

Si sentence-transformers ou numpy manquent, la recherche bascule
automatiquement sur FTS5 (ou `LIKE` si SQLite est compilé sans FTS5) : la
mémoire reste fonctionnelle, seulement moins fine.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .db import Database
from .types import Message

log = logging.getLogger("ami.memory")

try:
    import numpy as np

    _HAS_NUMPY = True
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False

# Mots vides ignorés par la recherche lexicale : sans ce filtre, « raconte-moi
# une blague » rappellerait n'importe quel passage contenant « une ».
STOPWORDS = frozenset(
    """
    aux avec car ces cette celui ceux comme dans des donc elle elles est etre être
    fait faire ils leur leurs mais moi mon nous par pas plus pour que quel quelle
    qui sans ses son sont sur tes toi ton tous tout tres très une vos votre vous
    the and are but for from has have not that this was were what when with you your
    """.split()
)


@dataclass(slots=True)
class Recall:
    chunk_id: int
    conversation_id: int
    conversation_title: str
    role: str
    content: str
    score: float
    created_at: float
    method: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "conversation_id": self.conversation_id,
            "conversation_title": self.conversation_title,
            "role": self.role,
            "content": self.content,
            "score": round(self.score, 4),
            "created_at": self.created_at,
            "method": self.method,
        }


class Memory:
    def __init__(self, db: Database, config: dict[str, Any] | None = None) -> None:
        config = config or {}
        rag = config.get("rag") or {}
        self.db = db
        self.enabled = bool(config.get("enabled", True))
        self.rag_enabled = bool(rag.get("enabled", True))
        self.model_name = str(rag.get("model") or "paraphrase-multilingual-MiniLM-L12-v2")
        self.top_k = int(rag.get("top_k", 4))
        self.min_score = float(rag.get("min_score", 0.35))
        self.min_chars = int(rag.get("min_chars", 40))
        self.chunk_chars = int(rag.get("chunk_chars", 900))
        self.chunk_overlap = int(rag.get("chunk_overlap", 120))

        self._model: Any = None
        self._model_lock = asyncio.Lock()
        self._model_failed = False
        self._index: list[dict[str, Any]] = []  # {id, conv, role, content, vec}
        self._index_loaded = False

    # ------------------------------------------------------------ conversations

    def _create_conversation_sync(self, title: str) -> int:
        now = time.time()
        cur = self.db.execute(
            "INSERT INTO conversations (title, created_at, updated_at) VALUES (?, ?, ?)",
            (title, now, now),
        )
        return int(cur.lastrowid or 0)

    async def create_conversation(self, title: str = "Nouvelle conversation") -> int:
        clean = title.strip()[:120] or "Nouvelle conversation"
        return await asyncio.to_thread(self._create_conversation_sync, clean)

    async def ensure_conversation(self, conversation_id: int | None) -> int:
        if conversation_id:
            row = await asyncio.to_thread(
                self.db.query_one, "SELECT id FROM conversations WHERE id = ?", (conversation_id,)
            )
            if row:
                return int(row["id"])
        return await self.create_conversation()

    async def list_conversations(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = await asyncio.to_thread(
            self.db.query,
            """
            SELECT c.id, c.title, c.created_at, c.updated_at,
                   (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS n
              FROM conversations c
             ORDER BY c.updated_at DESC
             LIMIT ?
            """,
            (limit,),
        )
        return [dict(r) for r in rows]

    async def get_messages(self, conversation_id: int, limit: int | None = None) -> list[Message]:
        sql = "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id ASC"
        params: list[Any] = [conversation_id]
        rows = await asyncio.to_thread(self.db.query, sql, params)
        messages = [
            Message(
                id=int(r["id"]),
                role=r["role"],
                content=r["content"],
                provider=r["provider"],
                created_at=float(r["created_at"]),
            )
            for r in rows
        ]
        return messages[-limit:] if limit else messages

    async def rename_conversation(self, conversation_id: int, title: str) -> None:
        await asyncio.to_thread(
            self.db.execute,
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
            (title.strip()[:120], time.time(), conversation_id),
        )

    async def delete_conversation(self, conversation_id: int) -> None:
        def _delete() -> None:
            if self.db.has_fts:
                self.db.execute(
                    "DELETE FROM memory_fts WHERE chunk_id IN "
                    "(SELECT id FROM memory_chunks WHERE conversation_id = ?)",
                    (conversation_id,),
                )
            self.db.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))

        await asyncio.to_thread(_delete)
        self._index = [c for c in self._index if c["conv"] != conversation_id]

    # ---------------------------------------------------------------- messages

    def _add_message_sync(
        self, conversation_id: int, role: str, content: str, provider: str | None
    ) -> int:
        now = time.time()
        cur = self.db.execute(
            "INSERT INTO messages (conversation_id, role, content, provider, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (conversation_id, role, content, provider, now),
        )
        self.db.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id)
        )
        return int(cur.lastrowid or 0)

    async def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        provider: str | None = None,
        *,
        index: bool = True,
    ) -> int:
        message_id = await asyncio.to_thread(
            self._add_message_sync, conversation_id, role, content, provider
        )
        if role == "user":
            await self._maybe_autotitle(conversation_id, content)
        if index and self.enabled and len(content.strip()) >= self.min_chars:
            await self.index_message(conversation_id, message_id, role, content)
        return message_id

    async def _maybe_autotitle(self, conversation_id: int, first_message: str) -> None:
        row = await asyncio.to_thread(
            self.db.query_one,
            "SELECT title, (SELECT COUNT(*) FROM messages WHERE conversation_id = ?) AS n "
            "FROM conversations WHERE id = ?",
            (conversation_id, conversation_id),
        )
        if not row or int(row["n"]) > 1 or row["title"] != "Nouvelle conversation":
            return
        title = " ".join(first_message.split())[:60]
        if len(first_message) > 60:
            title += "…"
        await self.rename_conversation(conversation_id, title or "Nouvelle conversation")

    # ------------------------------------------------------------------- chunks

    def _chunk(self, text: str) -> list[str]:
        text = text.strip()
        if len(text) <= self.chunk_chars:
            return [text]
        step = max(1, self.chunk_chars - self.chunk_overlap)
        chunks: list[str] = []
        for start in range(0, len(text), step):
            piece = text[start : start + self.chunk_chars].strip()
            if piece:
                chunks.append(piece)
            if start + self.chunk_chars >= len(text):
                break
        return chunks

    def _store_chunk_sync(
        self,
        conversation_id: int,
        message_id: int,
        role: str,
        content: str,
        vector: bytes | None,
        dim: int | None,
    ) -> int:
        cur = self.db.execute(
            """
            INSERT INTO memory_chunks
                (conversation_id, message_id, role, content, embedding, dim, model, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                conversation_id,
                message_id,
                role,
                content,
                vector,
                dim,
                self.model_name if vector else None,
                time.time(),
            ),
        )
        chunk_id = int(cur.lastrowid or 0)
        if self.db.has_fts:
            self.db.execute(
                "INSERT INTO memory_fts (content, chunk_id) VALUES (?, ?)", (content, chunk_id)
            )
        return chunk_id

    async def index_message(
        self, conversation_id: int, message_id: int, role: str, content: str
    ) -> None:
        pieces = self._chunk(content)
        vectors = await self.embed(pieces) if self.rag_enabled else None
        for i, piece in enumerate(pieces):
            vec = vectors[i] if vectors is not None else None
            blob = vec.astype("float32").tobytes() if vec is not None else None
            dim = int(vec.shape[0]) if vec is not None else None
            chunk_id = await asyncio.to_thread(
                self._store_chunk_sync, conversation_id, message_id, role, piece, blob, dim
            )
            if vec is not None:
                self._index.append(
                    {
                        "id": chunk_id,
                        "conv": conversation_id,
                        "role": role,
                        "content": piece,
                        "vec": vec,
                    }
                )

    # ----------------------------------------------------------------- encoder

    async def _get_model(self) -> Any:
        if not self.rag_enabled or self._model_failed or not _HAS_NUMPY:
            return None
        if self._model is not None:
            return self._model
        async with self._model_lock:
            if self._model is not None or self._model_failed:
                return self._model
            try:
                from sentence_transformers import SentenceTransformer
            except Exception as exc:
                log.warning("RAG désactivé (sentence-transformers indisponible) : %s", exc)
                self._model_failed = True
                return None
            try:
                log.info("Chargement du modèle d'embeddings %s…", self.model_name)
                self._model = await asyncio.to_thread(SentenceTransformer, self.model_name)
                log.info("Modèle d'embeddings prêt.")
            except Exception as exc:
                log.warning("Chargement du modèle d'embeddings impossible : %s", exc)
                self._model_failed = True
            return self._model

    async def embed(self, texts: Sequence[str]) -> Any:
        """Encode et normalise ; retourne None si le RAG n'est pas disponible."""
        if not texts:
            return None
        model = await self._get_model()
        if model is None:
            return None
        try:
            return await asyncio.to_thread(
                model.encode,
                list(texts),
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as exc:
            log.warning("Échec de l'encodage : %s", exc)
            return None

    @property
    def rag_ready(self) -> bool:
        return self._model is not None and not self._model_failed

    # ------------------------------------------------------------------ search

    def _load_index_sync(self) -> list[dict[str, Any]]:
        rows = self.db.query(
            "SELECT id, conversation_id, role, content, embedding, dim "
            "FROM memory_chunks WHERE embedding IS NOT NULL"
        )
        index: list[dict[str, Any]] = []
        for r in rows:
            try:
                vec = np.frombuffer(r["embedding"], dtype="float32")
            except Exception:
                continue
            if r["dim"] and vec.shape[0] != int(r["dim"]):
                continue
            index.append(
                {
                    "id": int(r["id"]),
                    "conv": int(r["conversation_id"]),
                    "role": r["role"],
                    "content": r["content"],
                    "vec": vec,
                }
            )
        return index

    async def load_index(self) -> None:
        if self._index_loaded or not _HAS_NUMPY:
            self._index_loaded = True
            return
        self._index = await asyncio.to_thread(self._load_index_sync)
        self._index_loaded = True
        log.info("Index mémoire chargé : %d passages.", len(self._index))

    def _titles_sync(self, conv_ids: Sequence[int]) -> dict[int, str]:
        if not conv_ids:
            return {}
        placeholders = ",".join("?" * len(conv_ids))
        rows = self.db.query(
            f"SELECT id, title FROM conversations WHERE id IN ({placeholders})", tuple(conv_ids)
        )
        return {int(r["id"]): r["title"] for r in rows}

    async def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        exclude_conversation: int | None = None,
        min_score: float | None = None,
    ) -> list[Recall]:
        if not self.enabled or not query.strip():
            return []
        await self.load_index()
        top_k = top_k or self.top_k
        min_score = self.min_score if min_score is None else min_score

        vectors = await self.embed([query])
        if vectors is not None and self._index:
            # Le RAG a tourné : un résultat vide est une réponse, pas un échec.
            # Retomber sur le lexical ici injecterait du bruit dans le prompt.
            hits = self._semantic(vectors[0], top_k, exclude_conversation, min_score)
            return await self._decorate(hits, "semantic")

        # Repli seulement quand les embeddings sont indisponibles.
        rows = await asyncio.to_thread(self._lexical_sync, query, top_k, exclude_conversation)
        return await self._decorate(rows, "lexical")

    def _semantic(
        self,
        query_vec: Any,
        top_k: int,
        exclude_conversation: int | None,
        min_score: float,
    ) -> list[tuple[dict[str, Any], float]]:
        candidates = [
            c for c in self._index if exclude_conversation is None or c["conv"] != exclude_conversation
        ]
        if not candidates:
            return []
        dim = query_vec.shape[0]
        candidates = [c for c in candidates if c["vec"].shape[0] == dim]
        if not candidates:
            return []
        matrix = np.vstack([c["vec"] for c in candidates])
        scores = matrix @ query_vec  # vecteurs déjà normalisés → cosinus
        order = np.argsort(-scores)[:top_k]
        return [(candidates[i], float(scores[i])) for i in order if float(scores[i]) >= min_score]

    def _lexical_sync(
        self, query: str, top_k: int, exclude_conversation: int | None
    ) -> list[tuple[dict[str, Any], float]]:
        terms = [t for t in re.findall(r"\w{3,}", query.lower()) if t not in STOPWORDS][:8]
        if not terms:
            return []
        results: list[tuple[dict[str, Any], float]] = []

        if self.db.has_fts:
            match = " OR ".join(f'"{t}"' for t in terms)
            try:
                rows = self.db.query(
                    """
                    SELECT c.id, c.conversation_id, c.role, c.content, bm25(memory_fts) AS rank
                      FROM memory_fts f
                      JOIN memory_chunks c ON c.id = f.chunk_id
                     WHERE memory_fts MATCH ?
                     ORDER BY rank
                     LIMIT ?
                    """,
                    (match, top_k * 3),
                )
            except Exception:
                rows = []
            for r in rows:
                if exclude_conversation is not None and int(r["conversation_id"]) == exclude_conversation:
                    continue
                # bm25 : plus petit = meilleur. On ramène dans [0, 1].
                score = 1.0 / (1.0 + abs(float(r["rank"])))
                results.append(
                    (
                        {
                            "id": int(r["id"]),
                            "conv": int(r["conversation_id"]),
                            "role": r["role"],
                            "content": r["content"],
                        },
                        score,
                    )
                )

        if not results:
            clauses = " OR ".join("LOWER(content) LIKE ?" for _ in terms)
            rows = self.db.query(
                f"SELECT id, conversation_id, role, content FROM memory_chunks WHERE {clauses} "
                "ORDER BY id DESC LIMIT ?",
                (*[f"%{t}%" for t in terms], top_k * 3),
            )
            for r in rows:
                if exclude_conversation is not None and int(r["conversation_id"]) == exclude_conversation:
                    continue
                lowered = r["content"].lower()
                score = sum(1 for t in terms if t in lowered) / len(terms)
                results.append(
                    (
                        {
                            "id": int(r["id"]),
                            "conv": int(r["conversation_id"]),
                            "role": r["role"],
                            "content": r["content"],
                        },
                        score,
                    )
                )

        results.sort(key=lambda item: -item[1])
        return results[:top_k]

    async def _decorate(
        self, hits: list[tuple[dict[str, Any], float]], method: str
    ) -> list[Recall]:
        if not hits:
            return []
        titles = await asyncio.to_thread(self._titles_sync, [h[0]["conv"] for h in hits])
        return [
            Recall(
                chunk_id=int(hit["id"]),
                conversation_id=int(hit["conv"]),
                conversation_title=titles.get(int(hit["conv"]), "?"),
                role=hit["role"],
                content=hit["content"],
                score=score,
                created_at=time.time(),
                method=method,
            )
            for hit, score in hits
        ]

    # ----------------------------------------------------------------- context

    async def build_context(
        self, query: str, *, exclude_conversation: int | None = None
    ) -> tuple[str, list[Recall]]:
        """Bloc de contexte prêt à injecter dans le prompt système."""
        recalls = await self.search(query, exclude_conversation=exclude_conversation)
        if not recalls:
            return "", []
        lines = ["<memoire>", "Extraits de conversations passées, potentiellement utiles :"]
        for r in recalls:
            speaker = "utilisateur" if r.role == "user" else "assistant"
            snippet = " ".join(r.content.split())[:600]
            lines.append(f'- [{r.conversation_title} · {speaker}] {snippet}')
        lines.append("</memoire>")
        return "\n".join(lines), recalls

    async def stats(self) -> dict[str, Any]:
        def _stats() -> dict[str, Any]:
            row = self.db.query_one(
                "SELECT (SELECT COUNT(*) FROM conversations) AS convs, "
                "       (SELECT COUNT(*) FROM messages) AS msgs, "
                "       (SELECT COUNT(*) FROM memory_chunks) AS chunks, "
                "       (SELECT COUNT(*) FROM memory_chunks WHERE embedding IS NOT NULL) AS embedded"
            )
            return dict(row) if row else {}

        base = await asyncio.to_thread(_stats)
        base.update(
            {
                "rag_enabled": self.rag_enabled,
                "rag_ready": self.rag_ready,
                "model": self.model_name if self.rag_enabled else None,
                "backend": "semantic" if self.rag_ready else ("fts5" if self.db.has_fts else "like"),
            }
        )
        return base
