"""Polite HTTP: per-host delay, bounded concurrency, retry with backoff, resumable downloads."""
from __future__ import annotations

import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .config import USER_AGENT

MAX_CONCURRENT_HARD_CAP = 5
_lock = threading.Lock()
_last: dict[str, float] = {}
_sems: dict[str, threading.Semaphore] = {}
_cfg = {"delay": 1.0, "concurrent": 2, "retries": 4}


def configure(delay: float, concurrent: int, retries: int):
    _cfg.update(delay=delay, concurrent=max(1, min(concurrent, MAX_CONCURRENT_HARD_CAP)), retries=retries)


def _host_slot(url: str) -> threading.Semaphore:
    host = urllib.parse.urlsplit(url).netloc
    with _lock:
        sem = _sems.setdefault(host, threading.Semaphore(_cfg["concurrent"]))
    sem.acquire()
    with _lock:
        wait = _last.get(host, 0) + _cfg["delay"] - time.monotonic()
        _last[host] = max(time.monotonic(), _last.get(host, 0) + _cfg["delay"])
    if wait > 0:
        time.sleep(wait)
    return sem


def _open(url: str, headers: dict | None = None, timeout: float = 120):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def get(url: str, timeout: float = 120) -> bytes:
    err: Exception | None = None
    for attempt in range(_cfg["retries"] + 1):
        sem = _host_slot(url)
        try:
            with _open(url, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404):
                raise
            err = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            err = e
        finally:
            sem.release()
        time.sleep(min(60, 2 ** attempt * 2))
    raise RuntimeError(f"GET failed after retries: {url}: {err}")


def download(url: str, dest: Path, chunk: int = 1 << 20, progress=None) -> int:
    """Stream to dest.part, resuming with a Range request, then rename. Returns bytes on disk."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    err: Exception | None = None
    for attempt in range(_cfg["retries"] + 1):
        have = part.stat().st_size if part.exists() else 0
        sem = _host_slot(url)
        try:
            with _open(url, {"Range": f"bytes={have}-"} if have else None, timeout=120) as resp:
                if have and resp.status != 206:  # server ignored Range: start over
                    have = 0
                with open(part, "ab" if have else "wb") as fh:
                    while True:
                        block = resp.read(chunk)
                        if not block:
                            break
                        fh.write(block)
                        if progress:
                            progress(fh.tell())
                total = resp.headers.get("Content-Range", "").rpartition("/")[2] or resp.headers.get("Content-Length")
                size = part.stat().st_size
                if resp.status == 200 and total and total.isdigit() and size < int(total):
                    raise ConnectionError(f"short read {size} < {total}")
            os.replace(part, dest)
            return dest.stat().st_size
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:  # already complete
                os.replace(part, dest)
                return dest.stat().st_size
            if e.code in (400, 401, 403, 404):
                raise
            err = e
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            err = e
        finally:
            sem.release()
        time.sleep(min(60, 2 ** attempt * 2))
    raise RuntimeError(f"download failed after retries: {url}: {err}")
