"""Seed the running app with a demo account + one real image (HTTP requests, CSRF-aware).

Usage: python scripts/seed_demo.py <username> <password> <image_path>
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import requests

BASE = "http://127.0.0.1:5000"


def csrf(session: requests.Session, path: str) -> str:
    response = session.get(BASE + path, timeout=15)
    match = re.search(r'name="csrf_token" value="([^"]+)"', response.text)
    return match.group(1) if match else ""


def main() -> int:
    if len(sys.argv) < 4:
        print(__doc__)
        return 1
    username, password, image_path = sys.argv[1], sys.argv[2], sys.argv[3]
    session = requests.Session()

    session.post(BASE + "/register", data={"username": username, "password": password, "csrf_token": csrf(session, "/register")}, timeout=15)
    if "Log out" not in session.get(BASE + "/", timeout=15).text:
        session.post(BASE + "/login", data={"username": username, "password": password, "csrf_token": csrf(session, "/login")}, timeout=15)

    token = csrf(session, "/")
    path = Path(image_path)
    with open(path, "rb") as handle:
        response = session.post(BASE + "/upload", data={"csrf_token": token},
                                files={"image": (path.name, handle, "image/jpeg")}, timeout=30)
    match = re.search(r"Image registered\. ID ([0-9a-f]+)", response.text)
    print(f"logged in as {username}; image id: {match.group(1) if match else 'FAILED'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
