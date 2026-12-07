"""Atomic experiment files and checksums."""

import hashlib
import json
import os


def read(path):
    return json.loads(path.read_text())


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    try:
        with tmp.open("wb") as f:
            writer(f)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def record(path, obj):
    atomic(path, lambda f: f.write((json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
