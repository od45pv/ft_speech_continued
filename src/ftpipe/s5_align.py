"""Stage 5: wav2vec2 emissions, audio/XML offset, CTC forced alignment, candidate utterances.

Emissions are stored per meeting (float16 log-probs), so alignment reruns without the model.
ALIGNERS maps a name to f(logp[T, V], token_ids, blank_id) -> [(first_frame, last_frame)] per token.
"""
from __future__ import annotations

import json
import os
import time
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .s4_audio import WAV_VERSION, nominal_start, wav_path
from .config import Config, selected
from .s2_parse import load_meeting
from .state import State, hash_obj, now

EMIT_VERSION = "e1"
OFFSET_VERSION = "o3"  # anchors spread over the whole meeting
ALIGN_VERSION = "a4"  # over-long utterances cut at the widest gap
EMIT_WAV_BASELINE = "w1"  # WAV version of the earliest emissions
FRAME_S = 0.02  # wav2vec2: 320 samples at 16 kHz
SR = 16000


# emissions (5a)
def emis_path(cfg: Config, mid: str) -> Path:
    return cfg.derived / "emissions" / f"{mid}.npy"


def _vocab_path(cfg: Config) -> Path:
    return cfg.derived / "emissions" / "vocab.json"


def load_vocab(cfg: Config) -> dict:
    return json.loads(_vocab_path(cfg).read_text(encoding="utf-8"))


def emit_meeting(cfg: Config, wav: Path, out: Path, model_bundle) -> dict:
    import numpy as np
    import torch

    model, device = model_bundle
    chunk = int(cfg.chunk_s * SR) // 320 * 320
    ctx = SR  # 1 s context per side, dropped after the forward pass
    t0 = time.time()
    parts = []
    with wave.open(str(wav), "rb") as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2, "expected 16 kHz mono s16"
        n = w.getnframes()
        pos = 0
        while pos < n:
            a, b = max(0, pos - ctx), min(n, pos + chunk + ctx)
            w.setpos(a)
            x = np.frombuffer(w.readframes(b - a), dtype="<i2").astype(np.float32) / 32768.0
            if len(x) < 400:
                break
            x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
            with torch.inference_mode():
                logits = model(torch.from_numpy(x)[None].to(device)).logits[0]
                lp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
            skip = (pos - a) // 320
            want = min(chunk, n - pos) // 320
            parts.append(lp[skip: skip + max(want, 1)].astype(np.float16))
            pos += chunk
            if (pos // chunk) % 20 == 0:
                print(f"  emit {wav.stem}: {pos / n:.0%} ({(pos / SR) / (time.time() - t0):.1f}x real time)", flush=True)
    emis = np.concatenate(parts)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.npy")
    np.save(tmp, emis)
    tmp.replace(out)
    dur = n / SR
    secs = time.time() - t0
    return {"frames": int(len(emis)), "audio_s": dur, "seconds": round(secs, 1), "rtf": round(secs / dur, 4)}


def load_model(cfg: Config):
    import torch
    from transformers import AutoTokenizer, Wav2Vec2ForCTC

    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    tok = AutoTokenizer.from_pretrained(cfg.model)
    vocab = {"model": cfg.model, "tokens": tok.get_vocab(), "blank": tok.pad_token_id,
             "delim": tok.convert_tokens_to_ids(getattr(tok, "word_delimiter_token", "|") or "|")}
    _vocab_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    _vocab_path(cfg).write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    model = Wav2Vec2ForCTC.from_pretrained(cfg.model).to(cfg.device).eval()
    if cfg.device == "cuda":
        model = model.half()
    return model, cfg.device


def emit_input_hash(cfg: Config, wav_art: dict) -> str:
    """Hash of the WAV and model; w1 WAVs keep the old hash so existing emissions stay valid."""
    parts = [wav_art["input_hash"], cfg.model, cfg.chunk_s]
    if wav_art["stage_version"] != EMIT_WAV_BASELINE:
        parts.append(wav_art["stage_version"])
    return hash_obj(*parts)


def emit_all(cfg: Config, state: State, log=print) -> dict:
    summary = {"emitted": [], "fresh": 0, "audio_s": 0.0, "seconds": 0.0}
    bundle = None
    for art in state.artifacts("wav"):
        mid = art["key"]
        if not selected(cfg, mid):
            continue
        out = emis_path(cfg, mid)
        ih = emit_input_hash(cfg, art)
        if state.is_fresh("emit", mid, ih, EMIT_VERSION, out) and _vocab_path(cfg).exists():
            summary["fresh"] += 1
            continue
        bundle = bundle or load_model(cfg)
        meta = emit_meeting(cfg, wav_path(cfg, mid), out, bundle)
        meta["device"] = cfg.device
        state.record("emit", mid, ih, EMIT_VERSION, out, meta)
        summary["emitted"].append(mid)
        summary["audio_s"] += meta["audio_s"]
        summary["seconds"] += meta["seconds"]
        log(f"emissions {mid}: {meta['audio_s'] / 3600:.2f} h audio in {meta['seconds']:.0f} s (RTF {meta['rtf']})")
    if summary["emitted"]:
        state.log_run("emit", summary)
    return summary


# CTC tools
def ctc_viterbi(logp, tokens: list[int], blank: int, star: bool = True):
    """CTC Viterbi forced alignment; returns (first_frame, last_frame) per token, relative to logp.

    star=True adds a wildcard token (log-prob 0 everywhere) before and after the text, absorbing
    neighbouring speech inside the margin.
    """
    import numpy as np

    T, V = logp.shape
    seq = ([V] + list(tokens) + [V]) if star else list(tokens)
    ext = np.full(2 * len(seq) + 1, blank, dtype=np.int64)
    ext[1::2] = seq
    S = len(ext)
    if star:
        logp = np.concatenate([logp, np.zeros((T, 1), dtype=logp.dtype)], axis=1)
    can_skip = np.zeros(S, dtype=bool)
    can_skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    NEG = np.float32(-1e30)
    alpha = np.full(S, NEG, dtype=np.float32)
    alpha[0] = logp[0, blank]
    alpha[1] = logp[0, ext[1]]
    bp = np.zeros((T, S), dtype=np.uint8)
    prev1 = np.empty(S, dtype=np.float32)
    prev2 = np.empty(S, dtype=np.float32)
    for t in range(1, T):
        prev1[0] = NEG
        prev1[1:] = alpha[:-1]
        prev2[:2] = NEG
        prev2[2:] = alpha[:-2]
        prev2[~can_skip] = NEG
        best = alpha.copy()
        choice = bp[t]
        m = prev1 > best
        best[m] = prev1[m]
        choice[m] = 1
        m = prev2 > best
        best[m] = prev2[m]
        choice[m] = 2
        alpha = best + logp[t, ext].astype(np.float32)
    s = S - 1 if alpha[S - 1] >= alpha[S - 2] else S - 2
    first = np.full(S, -1, dtype=np.int64)
    last = np.full(S, -1, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        if last[s] < 0:
            last[s] = t
        first[s] = t
        s -= int(bp[t, s])
    idx = range(3, S - 2, 2) if star else range(1, S, 2)
    return [(int(first[i]), int(last[i])) for i in idx]


ALIGNERS = {"ctc": ctc_viterbi}


def greedy(argmax, blank: int):
    """Collapse a frame-wise argmax into [(token, frame_of_first_occurrence)]."""
    import numpy as np

    change = np.ones(len(argmax), dtype=bool)
    change[1:] = argmax[1:] != argmax[:-1]
    keep = change & (argmax != blank)
    frames = np.nonzero(keep)[0]
    return argmax[frames], frames


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    return edit_distance(ref, hyp) / max(1, len(ref))


class Emissions:
    def __init__(self, cfg: Config, mid: str):
        import numpy as np

        self.logp = np.load(emis_path(cfg, mid), mmap_mode="r")
        v = load_vocab(cfg)
        self.blank, self.delim, self.tok = v["blank"], v["delim"], v["tokens"]
        self.inv = {i: t for t, i in self.tok.items()}
        self._g = None

    def tokens(self, words: list[str]) -> tuple[list[int], list[tuple[int, int]]]:
        """Token ids for the words joined by the delimiter, plus the token span of every word."""
        ids, spans = [], []
        for w in words:
            if ids:
                ids.append(self.delim)
            a = len(ids)
            ids.extend(self.tok[c] for c in w if c in self.tok)
            spans.append((a, len(ids)))
        return ids, spans

    def greedy_all(self):
        if self._g is None:
            import numpy as np

            am = np.empty(len(self.logp), dtype=np.int16)
            for a in range(0, len(self.logp), 200000):
                am[a: a + 200000] = np.argmax(self.logp[a: a + 200000], axis=1)
            self._g = greedy(am, self.blank)
        return self._g

    def decode(self, f0: int, f1: int) -> str:
        import numpy as np

        toks, frames = self.greedy_all()
        a, b = np.searchsorted(frames, f0), np.searchsorted(frames, f1)
        text = "".join(" " if t == self.delim else self.inv.get(int(t), "") for t in toks[a:b])
        return " ".join(text.replace("<unk>", "").split())

    def align_words(self, words: list[str], f0: int, f1: int, aligner: str = "ctc"):
        """Word (first_frame, end_frame) in absolute frames, or None if the window is too small."""
        import numpy as np

        f0, f1 = max(0, f0), min(len(self.logp), f1)
        ids, spans = self.tokens(words)
        if not ids or f1 - f0 < len(ids) + 4:
            return None
        tok_frames = ALIGNERS[aligner](np.asarray(self.logp[f0:f1], dtype=np.float32), ids, self.blank)
        out = []
        for a, b in spans:
            if b <= a:  # no in-vocabulary characters: zero-length, after previous word
                out.append((out[-1][1], out[-1][1]) if out else (f0, f0))
            else:
                out.append((f0 + tok_frames[a][0], f0 + tok_frames[b - 1][1] + 1))
        return out


# offset (5b)
def pick_evenly(items: list, k: int) -> list:
    """At most k items at evenly spaced indices, always including the first and the last."""
    n = len(items)
    if n <= k:
        return list(items)
    if k <= 1:
        return items[:max(k, 0)]
    return [items[round(i * (n - 1) / (k - 1))] for i in range(k)]


def estimate_offset(cfg: Config, em: Emissions, meeting: dict, guess: float) -> dict:
    """Offset = audio time minus XML time (s since DateOfSitting), from anchor speeches.

    An anchor is aligned in a wide window and counts only if greedy ASR over the span has CER < 0.25.
    """
    import statistics

    cands = [s for s in meeting["speeches"] if 10 <= s["end_s"] - s["start_s"] <= 400 and len(s["norm_words"]) >= 25]
    cands = pick_evenly(cands, cfg.offset_anchors)
    anchors = []
    centre, search = guess, cfg.offset_search_s
    for i, sp in enumerate(cands):
        words = sp["norm_words"][:40]
        f0 = int((sp["start_s"] + centre - search) / FRAME_S)
        f1 = int((sp["start_s"] + centre + search + 40) / FRAME_S)
        wf = em.align_words(words, f0, f1, cfg.aligner)
        if wf is None:
            continue
        c = cer(" ".join(words), em.decode(wf[0][0], wf[-1][1]))
        anchors.append({"idx": sp["idx"], "xml_s": sp["start_s"], "offset": round(wf[0][0] * FRAME_S - sp["start_s"], 2), "cer": round(c, 3), "ok": c < 0.25})
        good = [a["offset"] for a in anchors if a["ok"]]
        if len(good) >= 3 and search > 90:  # located: narrow the window
            centre, search = statistics.median(good), 90.0
        elif good and search <= 90:
            centre = statistics.median(good[-5:])
    good = [a["offset"] for a in anchors if a["ok"]]
    if len(good) < 3:
        return {"ok": False, "anchors": anchors, "guess": guess}
    med = statistics.median(good)
    return {"ok": True, "offset": round(med, 2), "guess": guess, "n_anchors": len(anchors), "n_ok": len(good),
            "min": min(good), "max": max(good), "anchors": anchors}


def offset_at(off: dict, xml_s: float) -> float:
    """Median offset of the 3 valid anchors nearest in time (follows drift and cuts)."""
    import statistics

    good = sorted((a for a in off["anchors"] if a["ok"]), key=lambda a: abs(a["xml_s"] - xml_s))[:3]
    return round(statistics.median(a["offset"] for a in good), 1)


# utterances (5c)
def segment_words(word_frames, cfg: Config) -> list[tuple[int, int]]:
    """Split words into utterances (word index spans).

    A pause >= silence_split_s ends an utterance once it is >= target_utt_s long. Otherwise it is
    cut past max_utt_s - 5 at the widest gap seen since target_utt_s (latest on ties).
    """
    spans, start, best = [], 0, None  # best = (gap_s, word index to cut before)
    n = len(word_frames)
    i = 0
    while i < n:
        gap = (word_frames[i + 1][0] - word_frames[i][1]) * FRAME_S if i + 1 < n else 1e9
        length = (word_frames[i][1] - word_frames[start][0]) * FRAME_S
        if gap >= cfg.silence_split_s and (length >= cfg.target_utt_s or i + 1 == n):
            spans.append((start, i + 1))
            start, best = i + 1, None
        elif length > cfg.max_utt_s - 5 and best:
            spans.append((start, best[1]))
            start, best = best[1], None
            i = start
            continue
        elif length >= cfg.target_utt_s and (best is None or gap >= best[0]):
            best = (gap, i + 1)
        i += 1
    return spans


def align_speech(cfg: Config, em: Emissions, sp: dict, offset: float) -> dict:
    words = sp["norm_words"]
    pred = sp["start_s"] + offset
    f0 = int((pred - cfg.margin_s) / FRAME_S)
    f1 = int((sp["end_s"] + offset + cfg.margin_s) / FRAME_S)
    wf = em.align_words(words, f0, f1, cfg.aligner) if words else None
    if wf is None:
        return {"n_words": len(words), "utts": [], "residual": None}
    utts = []
    for a, b in segment_words(wf, cfg):
        gap_before = (wf[a][0] - wf[a - 1][1]) * FRAME_S if a else 0.4
        gap_after = (wf[b][0] - wf[b - 1][1]) * FRAME_S if b < len(wf) else 0.4
        start = wf[a][0] * FRAME_S - min(gap_before / 2, 0.2)
        end = wf[b - 1][1] * FRAME_S + min(gap_after / 2, 0.2)
        ref = " ".join(words[a:b])
        hyp = em.decode(int(start / FRAME_S), int(end / FRAME_S) + 1)
        utts.append({"w0": a, "w1": b, "start": round(max(0.0, start), 2), "end": round(end, 2), "cer": round(cer(ref, hyp), 4), "hyp": hyp})
    return {"n_words": len(words), "utts": utts, "residual": round(wf[0][0] * FRAME_S - pred, 2),
            "aligned_s": round((wf[-1][1] - wf[0][0]) * FRAME_S, 2)}


_EM: dict = {}


def _worker(args):
    cfg, mid, sp, offset = args
    if mid not in _EM:
        _EM.clear()
        _EM[mid] = Emissions(cfg, mid)
    return align_speech(cfg, _EM[mid], sp, offset)


def aligned_path(cfg: Config, mid: str) -> Path:
    return cfg.derived / "aligned" / f"{mid}.json"


def _params(cfg: Config) -> list:
    return [cfg.aligner, cfg.margin_s, cfg.silence_split_s, cfg.target_utt_s, cfg.max_utt_s]


def emit_key(emit_art: dict) -> str:
    """Hash of the emissions' input hash and stage version."""
    return hash_obj(emit_art["input_hash"], emit_art["stage_version"])


def offset_key(cfg: Config, emit_art: dict) -> str:
    """Offset depends on the emissions and the anchor search settings."""
    return hash_obj(emit_key(emit_art), cfg.offset_search_s, cfg.offset_anchors, cfg.aligner)


def align_key(cfg: Config, parse_art: dict, emit_art: dict, off: dict) -> str:
    good = [(a["xml_s"], a["offset"]) for a in off["anchors"] if a["ok"]]  # the anchors offset_at() reads
    return hash_obj(parse_art["input_hash"], parse_art["stage_version"], emit_key(emit_art), OFFSET_VERSION,
                    off["offset"], good, _params(cfg))


def speech_key(cfg: Config, emit_art: dict, sp: dict, offset: float) -> str:
    return hash_obj(ALIGN_VERSION, emit_key(emit_art), sp["norm_words"], sp["start_s"], sp["end_s"], offset, _params(cfg))


def align_all(cfg: Config, state: State, log=print) -> dict:
    summary = {"meetings": 0, "fresh": 0, "speeches_aligned": 0, "speeches_cached": 0, "offset_failed": [], "rebuilt": []}
    emits = {a["key"]: a for a in state.artifacts("emit")}
    workers = min(8, os.cpu_count() or 1)
    for part in state.artifacts("parse"):
        mid = part["key"]
        if mid not in emits or not emis_path(cfg, mid).exists() or not selected(cfg, mid):
            continue
        summary["meetings"] += 1
        off_hash = offset_key(cfg, emits[mid])
        t0 = time.time()
        # the offset depends on the audio only
        off_art = state.artifact("offset", mid)
        if off_art and off_art["input_hash"] == off_hash and off_art["stage_version"] == OFFSET_VERSION:
            off = off_art["meta"]
        else:
            meeting = load_meeting(cfg, mid)
            nom = nominal_start(state, mid)
            from datetime import datetime
            guess = (datetime.fromisoformat(meeting["date_of_sitting"]) - nom).total_seconds() if nom else 0.0
            off = estimate_offset(cfg, Emissions(cfg, mid), meeting, guess)
            off["seconds"] = round(time.time() - t0, 1)
            state.record("offset", mid, off_hash, OFFSET_VERSION, "", off)
            log(f"offset {mid}: {off.get('offset')} s ({off.get('n_ok', 0)} anchors ok, range {off.get('min')}..{off.get('max')})")
        if not off.get("ok"):
            summary["offset_failed"].append(mid)
            continue
        ih = align_key(cfg, part, emits[mid], off)
        out = aligned_path(cfg, mid)
        if state.is_fresh("align", mid, ih, ALIGN_VERSION, out):
            summary["fresh"] += 1
            continue
        meeting = load_meeting(cfg, mid)
        results, todo = {}, []
        for sp in meeting["speeches"]:
            o = offset_at(off, sp["start_s"])
            key = speech_key(cfg, emits[mid], sp, o)
            row = state.db.execute("SELECT result FROM speech_cache WHERE key=?", (key,)).fetchone()
            if row:
                results[sp["idx"]] = json.loads(row["result"]) | {"key": key, "cached": True}
            else:
                todo.append((key, sp, o))
        if todo:
            jobs = [(cfg, mid, {k: sp[k] for k in ("norm_words", "start_s", "end_s")}, o) for _, sp, o in todo]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                done = list(pool.map(_worker, jobs, chunksize=4))
            for (key, sp, o), res in zip(todo, done):
                res["offset"] = o
                state.db.execute("INSERT OR REPLACE INTO speech_cache VALUES(?,?,?,?)", (key, mid, json.dumps(res, ensure_ascii=False), now()))
                results[sp["idx"]] = res | {"key": key, "cached": False}
            state.db.commit()
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".part")
        tmp.write_text(json.dumps({"meeting_id": mid, "offset": off["offset"], "speeches": [results[s["idx"]] for s in meeting["speeches"]]}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(out)
        n_utts = sum(len(r["utts"]) for r in results.values())
        state.record("align", mid, ih, ALIGN_VERSION, out, {
            "speeches": len(results), "aligned_now": len(todo), "from_cache": len(results) - len(todo),
            "candidates": n_utts, "seconds": round(time.time() - t0, 1)})
        summary["speeches_aligned"] += len(todo)
        summary["speeches_cached"] += len(results) - len(todo)
        summary["rebuilt"].append(mid)
        log(f"aligned {mid}: {len(todo)} speeches aligned, {len(results) - len(todo)} from cache, {n_utts} candidate utterances, {time.time() - t0:.0f} s")
    state.log_run("align", summary)
    return summary
