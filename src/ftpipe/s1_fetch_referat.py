"""Stage 1: sync transcript XML into raw/referat/, versioning changed files."""
from __future__ import annotations

import ftplib
import io
import re
import time
from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .state import LocalSink, State

KIND = "referat"
FILE_RE = re.compile(r"^(\d{5})_M(\d+)_helemoedet\.xml$")
STATUS_RE = re.compile(rb"<Dokument\b([^>]*)>")
KNOWN_STATUS = {"Foreløbig": "preliminary", "": "final"}


class UnknownStatus(RuntimeError):
    pass


def edixistatus(data: bytes) -> str:
    """Raw root attribute. Final transcripts carry no edixistatus attribute at all (checked on
    20191 and 20241), preliminary ones have edixistatus="Foreløbig"."""
    m = STATUS_RE.search(data[:4096])
    if not m:
        raise UnknownStatus("no <Dokument> root element: schema change?")
    a = re.search(rb'edixistatus="([^"]*)"', m.group(1))
    return a.group(1).decode("utf-8") if a else ""


def status_label(raw: str) -> str:
    if raw not in KNOWN_STATUS:
        raise UnknownStatus(f"unknown Dokument@edixistatus value {raw!r}; refusing to guess preliminary/final")
    return KNOWN_STATUS[raw]


@dataclass
class Item:
    session: str
    name: str
    size: int
    mtime: str

    @property
    def rel(self) -> str:
        return f"referat/{self.session}/{self.name}"

    @property
    def number(self) -> int:
        return int(FILE_RE.match(self.name).group(2))


class FtpSource:
    """Single FTP connection, anonymous login, a pause between files."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.ftp: ftplib.FTP | None = None

    def _conn(self) -> ftplib.FTP:
        if self.ftp is None:
            self.ftp = ftplib.FTP(self.cfg.ftp_host, timeout=60)
            self.ftp.login()
        return self.ftp

    def _retry(self, fn):
        for attempt in range(self.cfg.retries + 1):
            try:
                return fn()
            except (ftplib.error_temp, OSError, EOFError) as e:
                self.ftp = None
                if attempt == self.cfg.retries:
                    raise RuntimeError(f"FTP failed after retries: {e}") from e
                time.sleep(2 ** attempt * 2)

    def list(self, session: str) -> list[Item]:
        lines: list[str] = []
        self._retry(lambda: (lines.clear(), self._conn().retrlines(f"LIST {self.cfg.ftp_root}/{session}", lines.append)))
        items = []
        for line in lines:  # DOS style: "11-11-26  11:09PM   241789 20241_M100_helemoedet.xml"
            parts = line.split(None, 3)
            if len(parts) == 4 and FILE_RE.match(parts[3]) and parts[2].isdigit():
                items.append(Item(session, parts[3], int(parts[2]), f"{parts[0]} {parts[1]}"))
        return items

    def read(self, item: Item) -> bytes:
        def go():
            buf = io.BytesIO()
            self._conn().retrbinary(f"RETR {self.cfg.ftp_root}/{item.session}/{item.name}", buf.write)
            return buf.getvalue()

        data = self._retry(go)
        time.sleep(self.cfg.request_delay)
        return data

    def close(self):
        if self.ftp is not None:
            try:
                self.ftp.quit()
            except Exception:
                pass


class DirSource:
    """Local directory with <session>/<file>.xml. Used by tests and the simulated update."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def list(self, session: str) -> list[Item]:
        d = self.root / session
        if not d.is_dir():
            return []
        return [
            Item(session, p.name, p.stat().st_size, time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(p.stat().st_mtime)))
            for p in sorted(d.iterdir())
            if FILE_RE.match(p.name)
        ]

    def read(self, item: Item) -> bytes:
        return (self.root / item.session / item.name).read_bytes()

    def close(self):
        pass


def make_source(cfg: Config):
    if cfg.referat_source.startswith("dir:"):
        return DirSource(Path(cfg.referat_source[4:]))
    return FtpSource(cfg)


def fetch_referat(cfg: Config, state: State, dry_run: bool = False, log=print) -> dict:
    import hashlib

    sink = LocalSink(cfg.raw)
    src = make_source(cfg)
    summary = {"listed": 0, "new": [], "changed": [], "unchanged": 0, "touched": 0}
    try:
        for session in cfg.sessions:
            items = src.list(session)
            if not items:
                raise RuntimeError(f"no transcript files listed for session {session}: wrong name or source layout changed")
            for item in sorted(items, key=lambda i: i.number):
                if cfg.meetings and item.number not in cfg.meetings:
                    continue
                summary["listed"] += 1
                old = state.raw(KIND, item.rel)
                if old and old["size"] == item.size and old["source_mtime"] == item.mtime and sink.exists(item.rel):
                    summary["unchanged"] += 1
                    continue
                if dry_run:
                    summary["changed" if old else "new"].append(item.rel)
                    log(f"[dry-run] would fetch {item.rel} ({item.size} bytes, {'changed listing' if old else 'new'})")
                    continue
                data = src.read(item)
                sha = hashlib.sha256(data).hexdigest()
                raw_status = edixistatus(data)
                status_label(raw_status)  # fail loudly before writing anything
                if old and old["sha256"] == sha and sink.exists(item.rel):
                    # listing changed (the server re-stamps files) but the content did not
                    state.put_raw(KIND, item.rel, item.size, item.mtime, sha, raw_status)
                    summary["touched"] += 1
                    continue
                archived = ""
                if old and sink.exists(item.rel):
                    archived = sink.archive(item.rel, f"v{old['version']}.{old['sha256'][:8]}")
                sink.write_bytes(item.rel, data)
                version = state.put_raw(KIND, item.rel, len(data), item.mtime, sha, raw_status, archived_path=archived)
                summary["changed" if old else "new"].append(item.rel)
                log(f"fetched {item.rel} v{version} status={status_label(raw_status)}" + (f" (old kept at raw/{archived})" if archived else ""))
    finally:
        src.close()
    if not dry_run:
        state.log_run("fetch_referat", summary)
    return summary
