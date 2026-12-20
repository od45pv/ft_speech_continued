"""Stage 4: match meetings to audio (podcast RSS), download MP3, convert to 16 kHz mono WAV."""
from __future__ import annotations

import re
import subprocess
import wave
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from . import net
from .config import Config, selected
from .state import State, sha256_file

KIND = "audio"
STAGE_WAV = "wav"
WAV_VERSION = "w1"
ITEM_RE = re.compile(r"<item>(.*?)</item>", re.S)
FILE_RE = re.compile(r"/entryId/([^/]+)/.*?/(\d{2})-(\d{2})-(\d{4})_(\d{2})-(\d{2})_salen\.mp3")


class FeedError(RuntimeError):
    pass


def parse_rss(xml: str) -> list[dict]:
    items = []
    for body in ITEM_RE.findall(xml):
        enc = re.search(r'<enclosure[^>]*url="([^"]+)"', body)
        if not enc:
            continue
        m = FILE_RE.search(enc.group(1))
        if not m:
            continue
        entry, dd, mm, yyyy, hh, mi = m.groups()
        nr = re.search(r"Møde nr\.\s*(\d+)", body)
        dur = re.search(r"<itunes:duration>([\d:]+)<", body)
        items.append({
            "url": enc.group(1).replace("&amp;", "&"), "entry_id": entry, "date": f"{yyyy}-{mm}-{dd}",
            "nominal_start": f"{yyyy}-{mm}-{dd}T{hh}:{mi}:00", "number": int(nr.group(1)) if nr else None,
            "duration": dur.group(1) if dur else "",
        })
    return items


def fetch_feed(cfg: Config) -> list[dict]:
    items = parse_rss(net.get(cfg.rss_url).decode("utf-8", "replace"))
    if not items:
        raise FeedError(f"RSS feed {cfg.rss_url} has no usable items: feed empty or format changed")
    return items


def duration_s(text: str) -> int:
    """itunes:duration ("H:MM:SS", "MM:SS" or plain seconds) in seconds; 0 if missing or malformed."""
    total = 0
    for part in (text or "").split(":"):
        if not part.isdigit():
            return 0
        total = total * 60 + int(part)
    return total


def match_item(items: list[dict], date: str, number: int) -> dict | None:
    same_day = [i for i in items if i["date"] == date]
    exact = [i for i in same_day if i["number"] == number]
    if exact:
        # the feed sometimes lists a meeting twice (re-upload); take the longest recording
        return max(exact, key=lambda i: duration_s(i["duration"]))
    if not exact and len(same_day) == 1 and same_day[0]["number"] is None:
        return same_day[0]  # item without "Møde nr.": accept only if it is the only one that day
    return None


def mp3_rel(mid: str) -> str:
    return f"audio/{mid.split('_')[0]}/{mid}.mp3"


def wav_path(cfg: Config, mid: str) -> Path:
    return cfg.derived / "wav" / f"{mid}.wav"


def to_wav(src: Path, dst: Path):
    """Left channel -> 16 kHz PCM_S16LE mono, as in FT Speech."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(".part.wav")
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src), "-af", "pan=mono|c0=c0",
                    "-ar", "16000", "-c:a", "pcm_s16le", str(part)], check=True)
    part.replace(dst)


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def fetch_audio(cfg: Config, state: State, dry_run: bool = False, log=print) -> dict:
    meetings = [a for a in state.artifacts("parse") if selected(cfg, a["key"])]
    summary = {"meetings": len(meetings), "downloaded": [], "have": 0, "no_audio": [], "converted": []}
    need = [a for a in meetings if not (state.raw(KIND, mp3_rel(a["key"])) and (cfg.raw / mp3_rel(a["key"])).exists())]
    summary["have"] = len(meetings) - len(need)
    jobs = []
    if need:
        items = fetch_feed(cfg)
        for a in need:
            mid = a["key"]
            item = match_item(items, a["meta"]["date"], int(mid.split("_M")[1]))
            if item is None:
                summary["no_audio"].append(mid)
                continue
            if dry_run:
                log(f"[dry-run] would download {mid} <- {item['url']} ({item['duration']})")
                summary["downloaded"].append(mid)
                continue
            jobs.append((mid, item))

    def work(job):
        mid, item = job
        dest = cfg.raw / mp3_rel(mid)
        if not dest.exists():  # a finished file without a manifest row = interrupted run: adopt it
            net.download(item["url"], dest)
        return mid, item, dest.stat().st_size, sha256_file(dest)

    if jobs:
        with ThreadPoolExecutor(max_workers=min(cfg.max_concurrent, net.MAX_CONCURRENT_HARD_CAP)) as pool:
            for mid, item, size, sha in pool.map(work, jobs):
                state.put_raw(KIND, mp3_rel(mid), size, item["nominal_start"], sha, extra=item)
                summary["downloaded"].append(mid)
                log(f"downloaded {mid}: {size / 1e6:.1f} MB")
    if summary["no_audio"]:
        log(f"no RSS audio for {len(summary['no_audio'])} meetings (feed only reaches back ~2 years): {summary['no_audio'][:8]}...")
    if not dry_run:
        for a in meetings:
            mid = a["key"]
            row = state.raw(KIND, mp3_rel(mid))
            if not row:
                continue
            out = wav_path(cfg, mid)
            if state.is_fresh(STAGE_WAV, mid, row["sha256"], WAV_VERSION, out):
                continue
            to_wav(cfg.raw / mp3_rel(mid), out)
            state.record(STAGE_WAV, mid, row["sha256"], WAV_VERSION, out, {"duration_s": wav_duration(out)})
            summary["converted"].append(mid)
        state.log_run("fetch_audio", summary)
    return summary


def nominal_start(state: State, mid: str) -> datetime | None:
    row = state.raw(KIND, mp3_rel(mid))
    return datetime.fromisoformat(row["source_mtime"]) if row and row["source_mtime"] else None
