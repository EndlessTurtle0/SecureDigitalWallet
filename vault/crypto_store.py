"""Encrypted storage of original images (Fernet, key in .env)."""
from __future__ import annotations

from pathlib import Path

from cryptography.fernet import Fernet

from . import config


def _fernet() -> Fernet:
    key = config.get("VAULT_FERNET_KEY")
    if not key:
        raise RuntimeError("VAULT_FERNET_KEY is not configured")
    return Fernet(key.encode("ascii"))


def save_encrypted(data: bytes, enc_name: str) -> Path:
    path = config.DATA_DIR / "encrypted" / enc_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_fernet().encrypt(data))
    return path


def load_decrypted(enc_name: str) -> bytes:
    path = config.DATA_DIR / "encrypted" / enc_name
    return _fernet().decrypt(path.read_bytes())


def delete_encrypted(enc_name: str) -> None:
    path = config.DATA_DIR / "encrypted" / enc_name
    if path.exists():
        path.unlink()
