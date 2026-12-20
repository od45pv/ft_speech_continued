"""State store (SQLite) and the file sink.

SQLite instead of JSONL manifests: one file, atomic transactions, plain SQL for status queries.
`ftpipe manifest` exports the raw-file manifest as JSONL."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_files(
  kind TEXT, path TEXT, size INTEGER, source_mtime TEXT, sha256 TEXT,
  fetched_at TEXT, edixistatus TEXT, version INTEGER, extra TEXT,
  PRIMARY KEY(kind, path));
CREATE TABLE IF NOT EXISTS raw_versions(
  kind TEXT, path TEXT, version INTEGER, sha256 TEXT, size INTEGER, source_mtime TEXT,
  fetched_at TEXT, edixistatus TEXT, archived_path TEXT);
CREATE TABLE IF NOT EXISTS artifacts(
  stage TEXT, key TEXT, input_hash TEXT, stage_version TEXT, output TEXT,
  meta TEXT, updated_at TEXT, PRIMARY KEY(stage, key));
CREATE TABLE IF NOT EXISTS speech_cache(
  key TEXT PRIMARY KEY, meeting TEXT, result TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS speakers(
  speaker_id TEXT PRIMARY KEY, name TEXT, first_name TEXT, last_name TEXT,
  oda_id INTEGER, gender TEXT, birth_year INTEGER, parties TEXT, source_note TEXT,
  oda_updated TEXT, fetched_at TEXT);
CREATE TABLE IF NOT EXISTS speaker_splits(
  speaker_id TEXT PRIMARY KEY, split TEXT, reason TEXT, assigned_at TEXT);
CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS runs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT, stage TEXT, summary TEXT);
"""


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hash_obj(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


class State:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # artifact bookkeeping
    def is_fresh(self, stage: str, key: str, input_hash: str, version: str, output: Path | None = None) -> bool:
        row = self.db.execute("SELECT * FROM artifacts WHERE stage=? AND key=?", (stage, key)).fetchone()
        if not row or row["input_hash"] != input_hash or row["stage_version"] != version:
            return False
        return output is None or Path(output).exists()

    def record(self, stage: str, key: str, input_hash: str, version: str, output: Path | str = "", meta: dict | None = None):
        self.db.execute(
            "INSERT OR REPLACE INTO artifacts VALUES(?,?,?,?,?,?,?)",
            (stage, key, input_hash, version, str(output), json.dumps(meta or {}, ensure_ascii=False), now()),
        )
        self.db.commit()

    def artifact(self, stage: str, key: str):
        row = self.db.execute("SELECT * FROM artifacts WHERE stage=? AND key=?", (stage, key)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["meta"] = json.loads(d["meta"] or "{}")
        return d

    def artifacts(self, stage: str) -> list[dict]:
        out = []
        for row in self.db.execute("SELECT * FROM artifacts WHERE stage=? ORDER BY key", (stage,)):
            d = dict(row)
            d["meta"] = json.loads(d["meta"] or "{}")
            out.append(d)
        return out

    def get_kv(self, k: str, default=None):
        row = self.db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return json.loads(row["v"]) if row else default

    def set_kv(self, k: str, v):
        self.db.execute("INSERT OR REPLACE INTO kv VALUES(?,?)", (k, json.dumps(v)))
        self.db.commit()

    def log_run(self, stage: str, summary: dict):
        self.db.execute("INSERT INTO runs(started_at, stage, summary) VALUES(?,?,?)", (now(), stage, json.dumps(summary, ensure_ascii=False)))
        self.db.commit()

    # raw manifest
    def raw(self, kind: str, path: str):
        return self.db.execute("SELECT * FROM raw_files WHERE kind=? AND path=?", (kind, path)).fetchone()

    def raw_all(self, kind: str) -> list[sqlite3.Row]:
        return list(self.db.execute("SELECT * FROM raw_files WHERE kind=? ORDER BY path", (kind,)))

    def put_raw(self, kind, path, size, source_mtime, sha256, edixistatus="", extra=None, archived_path=""):
        old = self.raw(kind, path)
        version = 1
        if old:
            version = old["version"] + (1 if old["sha256"] != sha256 else 0)
            if old["sha256"] != sha256:
                self.db.execute(
                    "INSERT INTO raw_versions VALUES(?,?,?,?,?,?,?,?,?)",
                    (kind, path, old["version"], old["sha256"], old["size"], old["source_mtime"], old["fetched_at"], old["edixistatus"], archived_path),
                )
        self.db.execute(
            "INSERT OR REPLACE INTO raw_files VALUES(?,?,?,?,?,?,?,?,?)",
            (kind, path, size, source_mtime, sha256, now(), edixistatus, version, json.dumps(extra or {}, ensure_ascii=False)),
        )
        self.db.commit()
        return version


class LocalSink:
    """Write-then-rename sink rooted at a directory; a mounted remote store (e.g. SSHFS) works too."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, rel: str) -> Path:
        return self.root / rel

    def exists(self, rel: str) -> bool:
        return self.path(rel).exists()

    def archive(self, rel: str, tag: str) -> str:
        """Move the current file to _versions/ (needed before rename on SSHFS). Returns new rel path."""
        src = self.path(rel)
        p = Path(rel)
        dst_rel = str(Path(p.parts[0]) / "_versions" / Path(*p.parts[1:]).with_name(f"{p.stem}.{tag}{p.suffix}"))
        dst = self.path(dst_rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        return dst_rel

    def write_bytes(self, rel: str, data: bytes):
        dst = self.path(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        part.write_bytes(data)
        os.replace(part, dst)
