"""Chargement de config/settings.yaml avec expansion des variables d'environnement.

Les secrets ne vivent jamais dans le YAML : celui-ci ne contient que des
références `${VAR}` / `${VAR:-defaut}` résolues depuis l'environnement (et .env).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PACKAGE_ROOT.parent
DEFAULT_SETTINGS = PACKAGE_ROOT / "config" / "settings.yaml"


def load_dotenv(path: Path | None = None) -> None:
    """Charge un .env minimaliste sans écraser l'environnement existant."""
    path = path or PROJECT_ROOT / ".env"
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def _expand(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if not isinstance(value, str):
        return value

    def repl(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        return os.environ.get(name) or (default if default is not None else "")

    expanded = _VAR_RE.sub(repl, value)
    return _coerce(expanded) if expanded != value else value


def _coerce(text: str) -> Any:
    """Un `${PORT:-8000}` doit ressortir en int, pas en str."""
    stripped = text.strip()
    if not stripped:
        return ""
    lowered = stripped.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"null", "none"}:
        return None
    try:
        return int(stripped)
    except ValueError:
        pass
    try:
        return float(stripped)
    except ValueError:
        return text


class Settings:
    """Accès par chemin pointé : `settings.get("providers.kimi.model")`."""

    def __init__(self, data: dict[str, Any], source: Path | None = None) -> None:
        self._data = data
        self.source = source

    @classmethod
    def load(cls, path: str | Path | None = None) -> Settings:
        load_dotenv()
        resolved = Path(path) if path else DEFAULT_SETTINGS
        if not resolved.is_file():
            raise FileNotFoundError(f"Fichier de configuration introuvable : {resolved}")
        raw = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
        return cls(_expand(raw), resolved)

    def get(self, path: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return default if node is None or node == "" else node

    def section(self, path: str) -> dict[str, Any]:
        value = self.get(path, {})
        return value if isinstance(value, dict) else {}

    @property
    def data(self) -> dict[str, Any]:
        return self._data

    def db_path(self) -> Path:
        raw = Path(str(self.get("database.path", "data/ami.db")))
        return raw if raw.is_absolute() else PROJECT_ROOT / raw

    def redacted(self) -> dict[str, Any]:
        """Copie sûre à exposer via l'API (secrets masqués)."""
        secret_keys = {"api_key", "app_password", "password", "token", "secret"}

        def scrub(node: Any, key: str = "") -> Any:
            if isinstance(node, dict):
                return {k: scrub(v, k) for k, v in node.items()}
            if isinstance(node, list):
                return [scrub(v) for v in node]
            if key.lower() in secret_keys and node:
                return "••••••••"
            return node

        return scrub(self._data)
