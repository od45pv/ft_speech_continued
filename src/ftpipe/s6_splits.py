"""Stage 6: persistent, speaker-disjoint train / dev / test assignment.

Speakers are placed once by a salted hash of their id and never move. Speakers listed in the
`ftspeech_heldout` TSV (speaker_id, dev|test) are forced into that split; a conflict with train stops the run.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .config import Config
from .state import State, now

SPLITS = ("train", "dev", "test")


class SplitConflict(RuntimeError):
    pass


def hash_split(speaker_id: str, salt: str, dev_frac: float, test_frac: float) -> str:
    u = int.from_bytes(hashlib.sha256(f"{salt}:{speaker_id}".encode()).digest()[:8], "big") / 2 ** 64
    if u < test_frac:
        return "test"
    if u < test_frac + dev_frac:
        return "dev"
    return "train"


def load_heldout(path: Path | None) -> dict[str, str]:
    if not path or not Path(path).exists():
        return {}
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if len(parts) >= 2 and parts[1] in ("dev", "test"):
            out[parts[0]] = parts[1]
    return out


def assign_splits(cfg: Config, state: State, speaker_ids: list[str] | None = None, log=print) -> dict:
    if speaker_ids is None:
        speaker_ids = [r["speaker_id"] for r in state.db.execute("SELECT speaker_id FROM speakers ORDER BY speaker_id")]
    heldout = load_heldout(cfg.ftspeech_heldout)
    have = {r["speaker_id"]: r["split"] for r in state.db.execute("SELECT * FROM speaker_splits")}
    conflicts = [s for s, sp in heldout.items() if have.get(s) == "train"]
    if conflicts:
        raise SplitConflict(
            f"{len(conflicts)} speakers are FT Speech dev/test speakers but were already assigned to train "
            f"(e.g. {conflicts[:5]}). Speakers never move automatically: resolve by hand.")
    new = 0
    for sid in sorted(set(speaker_ids)):
        if not sid or sid in have:
            continue
        if sid in heldout:
            split, reason = heldout[sid], "ftspeech-heldout"
        else:
            split, reason = hash_split(sid, cfg.split_salt, cfg.dev_frac, cfg.test_frac), f"hash:{cfg.split_salt}"
        state.db.execute("INSERT INTO speaker_splits VALUES(?,?,?,?)", (sid, split, reason, now()))
        have[sid] = split
        new += 1
    state.db.commit()
    counts = {s: sum(1 for v in have.values() if v == s) for s in SPLITS}
    summary = {"new": new, "total": len(have), **counts, "ftspeech_heldout_loaded": len(heldout)}
    if not heldout:
        summary["warning"] = "no FT Speech dev/test speaker list: train may contain FT Speech dev/test speakers"
    if new:
        state.log_run("split", summary)
    return summary


def split_of(state: State) -> dict[str, str]:
    return {r["speaker_id"]: r["split"] for r in state.db.execute("SELECT * FROM speaker_splits")}
