"""Configuration: loads .env, creates local secrets on first run, defines paths."""
from __future__ import annotations

import os
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
# VAULT_DATA_DIR / VAULT_RESULTS_DIR let tests use an isolated temporary workspace.
DATA_DIR = Path(os.environ.get("VAULT_DATA_DIR") or (ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("VAULT_RESULTS_DIR") or (ROOT / "results"))
DATASETS_DIR = DATA_DIR / "datasets"

PROJECT_NAME = "SecureDigitalWallet"


def _parse_env(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def _write_env(values: dict) -> None:
    lines = []
    for key, value in values.items():
        lines.append(f"{key}={value}")
    ENV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def ensure_env() -> None:
    """Create .env from .env.example and fill in local secrets if absent."""
    example = {}
    example_path = ROOT / ".env.example"
    if example_path.exists():
        example = _parse_env(example_path.read_text(encoding="utf-8"))

    current = _parse_env(ENV_PATH.read_text(encoding="utf-8")) if ENV_PATH.exists() else {}
    changed = False

    for key, value in example.items():
        if key not in current:
            current[key] = value
            changed = True

    if not current.get("FLASK_SECRET_KEY") or current.get("FLASK_SECRET_KEY") == "change-me":
        current["FLASK_SECRET_KEY"] = secrets.token_hex(32)
        changed = True

    if not current.get("VAULT_FERNET_KEY") or current.get("VAULT_FERNET_KEY") == "change-me":
        from cryptography.fernet import Fernet

        current["VAULT_FERNET_KEY"] = Fernet.generate_key().decode("ascii")
        changed = True

    if changed or not ENV_PATH.exists():
        _write_env(current)


def load_env() -> None:
    ensure_env()
    for key, value in _parse_env(ENV_PATH.read_text(encoding="utf-8")).items():
        os.environ.setdefault(key, value)


def get(key: str, default: str | None = None) -> str | None:
    value = os.environ.get(key)
    if value is None or value == "":
        return default
    return value


def get_int(key: str, default: int) -> int:
    try:
        return int(get(key, str(default)) or default)
    except ValueError:
        return default


def get_float(key: str, default: float) -> float:
    try:
        return float(get(key, str(default)) or default)
    except ValueError:
        return default


def resolve_path(path_str: str) -> Path:
    """Resolve a stored path: absolute stays absolute, relative is relative to ROOT."""
    path = Path(path_str)
    return path if path.is_absolute() else ROOT / path


def ensure_dirs() -> None:
    for path in [
        DATA_DIR,
        DATA_DIR / "encrypted",
        DATA_DIR / "jobs",
        DATA_DIR / "evidence",
        DATA_DIR / "submissions",
        DATA_DIR / "datasets" / "social",
        DATA_DIR / "datasets" / "manual_capture",
        DATA_DIR / "datasets" / "local_corpus",
        DATA_DIR / "datasets" / "dark",
        DATA_DIR / "datasets" / "simulated_onion",
        RESULTS_DIR,
        ROOT / "docs" / "benchmarks",
    ]:
        path.mkdir(parents=True, exist_ok=True)


load_env()
