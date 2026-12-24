"""SHA-256 (exact match) and 64-bit pHash (visual similarity).

Uses only NumPy + Pillow so the same code runs on Windows (Flask app) and in WSL
(MPI workers, which do not have the imagehash package).
"""
from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

HASH_SIZE = 8  # 8x8 low-frequency block = 64 bits
HIGHFREQ_FACTOR = 4  # work on a 32x32 grayscale image

_DCT32 = None


def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    matrix = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    matrix[0, :] *= math.sqrt(1.0 / n)
    matrix[1:, :] *= math.sqrt(2.0 / n)
    return matrix


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def open_rgb(source: str | Path | bytes) -> Image.Image:
    """Open an image from bytes or path, honour EXIF orientation, convert to RGB."""
    if isinstance(source, (bytes, bytearray)):
        image = Image.open(io.BytesIO(source))
    else:
        image = Image.open(source)
    image = ImageOps.exif_transpose(image)
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


def phash64(source: str | Path | bytes) -> str:
    """Return a 64-bit perceptual hash as 16 hex chars (same algorithm as imagehash.phash)."""
    global _DCT32
    if _DCT32 is None:
        _DCT32 = _dct_matrix(HASH_SIZE * HIGHFREQ_FACTOR)

    image = open_rgb(source)
    size = HASH_SIZE * HIGHFREQ_FACTOR
    gray = image.convert("L").resize((size, size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float64)
    dct = _DCT32 @ pixels @ _DCT32.T
    low = dct[:HASH_SIZE, :HASH_SIZE]
    median = np.median(low)
    bits = (low > median).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return f"{value:016x}"


def phash_bytes(data: bytes) -> str:
    return phash64(data)


def hamming_distance(hash_a: str, hash_b: str) -> int:
    return (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()


def similarity(hash_a: str, hash_b: str) -> tuple[int, float]:
    """Return (hamming distance, similarity %) where similarity = 100 * (1 - HD/64)."""
    hd = hamming_distance(hash_a, hash_b)
    sim = round(100.0 * (1.0 - hd / 64.0), 2)
    return hd, sim


def qualify(exact: bool, sim: float, threshold: float) -> bool:
    """An exact SHA-256 match or perceptual similarity >= threshold qualifies."""
    return bool(exact or sim >= threshold)
