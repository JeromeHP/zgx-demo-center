"""
My documents: files a presenter chose to keep on this machine.

Everything else in this demo lives in memory only. This folder is the one
deliberate exception, and it is opt-in per file: a customer's sample set loaded
before a meeting, reused across runs, deleted from the UI (or the folder) when
done. It is the `my-documents/` directory beside docker-compose.yml, mounted
read-write and git-ignored, so nothing saved here can end up in the repo.
"""

from __future__ import annotations

import os
import re
import time
import unicodedata
from pathlib import Path

from backend import documents

_DEFAULT = Path("/app/my-documents")
LIBRARY_DIR = Path(os.getenv("PII_LIBRARY_DIR", str(_DEFAULT if _DEFAULT.exists()
                                                    else Path(__file__).resolve().parents[1] / "my-documents")))
MAX_FILES = 200


class LibraryError(ValueError):
    """Shown to the presenter as-is."""


def available() -> bool:
    return LIBRARY_DIR.is_dir() and os.access(LIBRARY_DIR, os.W_OK)


def safe_name(name: str) -> str:
    """A plain file name for the folder: no path, no control or shell-hostile
    characters, an extension the demo can read."""
    base = unicodedata.normalize("NFKC", os.path.basename((name or "").replace("\\", "/")))
    stem, ext = os.path.splitext(base)
    stem = re.sub(r"[^\w .()-]+", "_", stem).strip(" ._") or "document"
    ext = ext.lower()
    try:
        documents.kind_for(stem + ext)
    except documents.DocumentError as e:
        raise LibraryError(str(e))
    return stem[:100] + ext


def _path(name: str) -> Path:
    p = (LIBRARY_DIR / name).resolve()
    if p.parent != LIBRARY_DIR.resolve() or not p.is_file():
        raise LibraryError("No such document in My documents.")
    return p


def list_files() -> list[dict]:
    if not LIBRARY_DIR.is_dir():
        return []
    out = []
    for p in LIBRARY_DIR.iterdir():
        if not p.is_file() or p.name.startswith("."):
            continue
        try:
            kind = documents.kind_for(p.name)
        except documents.DocumentError:
            continue
        st = p.stat()
        out.append({"name": p.name, "kind": kind, "size": st.st_size,
                    # UTC with a Z: the container's clock is UTC, and a bare
                    # timestamp made the browser show tomorrow's date.
                    "modified": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime))})
    return sorted(out, key=lambda f: f["modified"], reverse=True)


def save(name: str, data: bytes) -> dict:
    if not available():
        raise LibraryError("My documents is not available on this install (the folder is not mounted).")
    if len(data) > documents.MAX_UPLOAD_BYTES:
        raise LibraryError(f"{name}: over the {documents.MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")
    if not data:
        raise LibraryError(f"{name}: the file is empty.")
    if len(list_files()) >= MAX_FILES:
        raise LibraryError(f"My documents is full ({MAX_FILES} files). Remove some first.")
    clean = safe_name(name)
    stem, ext = os.path.splitext(clean)
    target, n = LIBRARY_DIR / clean, 2
    while target.exists():                       # never overwrite: "report (2).pdf"
        target, n = LIBRARY_DIR / f"{stem} ({n}){ext}", n + 1
    tmp = target.with_name(f".{target.name}.part")
    tmp.write_bytes(data)
    tmp.replace(target)
    try:
        os.chmod(target, 0o664)
    except OSError:
        pass
    return next(f for f in list_files() if f["name"] == target.name)


def read(name: str) -> bytes:
    return _path(name).read_bytes()


def delete(name: str) -> None:
    _path(name).unlink()
