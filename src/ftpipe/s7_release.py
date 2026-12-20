"""Stage 7: filter candidates, cut utterance audio, write a versioned snapshot with a changelog."""
from __future__ import annotations

import csv
import json
import os
import shutil
import statistics
import wave
from pathlib import Path

from .s5_align import aligned_path
from .s4_audio import mp3_rel, wav_path
from .config import Config
from .s2_parse import load_meeting
from .s3_speakers import speaker_table
from .s6_splits import SPLITS, split_of
from .state import State, hash_obj, now

COLUMNS = ["file_name", "utterance_id", "speaker_id", "speaker_name", "speaker_gender", "speaker_birth_year",
           "party", "role", "meeting_id", "date", "start_time", "end_time", "duration", "transcript", "raw_text",
           "cer", "transcript_status", "transcript_sha256", "agenda_item", "case_number", "split"]
SOURCE = "Folketinget (the Danish Parliament), ft.dk / oda.ft.dk"


def speech_tag(meeting: dict) -> dict[int, str]:
    """Speech id inside a meeting: P + start second; stable when a revision adds or removes speeches."""
    tags, used = {}, set()
    for sp in meeting["speeches"]:
        tag = f"P{max(0, int(sp['start_s'])):05d}"
        while tag in used:
            tag += "x"
        used.add(tag)
        tags[sp["idx"]] = tag
    return tags


def collect(cfg: Config, state: State) -> tuple[list[dict], dict]:
    """Utterances passing the filters, plus per-meeting counters."""
    speakers = speaker_table(state)
    splits = split_of(state)
    rows, per_meeting = [], {}
    for art in state.artifacts("align"):
        mid = art["key"]
        if not aligned_path(cfg, mid).exists():
            continue
        meeting = load_meeting(cfg, mid)
        aligned = json.loads(aligned_path(cfg, mid).read_text(encoding="utf-8"))
        tags = speech_tag(meeting)
        c = {"candidates": 0, "kept": 0, "kept_s": 0.0, "cand_s": 0.0, "drop_cer": 0, "drop_len": 0, "drop_speaker": 0,
             "cers": [], "residuals": [], "status": meeting["transcript_status"], "date": meeting["date"],
             "transcript_sha256": meeting["transcript_sha256"]}
        for sp, res in zip(meeting["speeches"], aligned["speeches"]):
            if res.get("residual") is not None:
                c["residuals"].append(res["residual"])
            for n, u in enumerate(res["utts"]):
                dur = u["end"] - u["start"]
                c["candidates"] += 1
                c["cand_s"] += dur
                c["cers"].append(u["cer"])
                if not (cfg.min_utt_s <= dur <= cfg.max_utt_s):
                    c["drop_len"] += 1
                    continue
                if u["cer"] > cfg.max_cer:
                    c["drop_cer"] += 1
                    continue
                if not sp["speaker_id"] or sp["speaker_id"] not in splits:
                    c["drop_speaker"] += 1
                    continue
                spk = speakers.get(sp["speaker_id"], {})
                uid = f"{sp['speaker_id']}_{mid}_{tags[sp['idx']]}-{n}"
                idx = sp["norm_raw_index"]
                split = splits[sp["speaker_id"]]
                rows.append({
                    "file_name": f"{mid}/{uid}.wav", "utterance_id": uid, "speaker_id": sp["speaker_id"],
                    "speaker_name": f"{sp['first_name']} {sp['last_name']}".strip(),
                    "speaker_gender": spk.get("gender") or "", "speaker_birth_year": spk.get("birth_year") or "",
                    "party": sp["party"], "role": sp["role"], "meeting_id": mid, "date": meeting["date"],
                    "start_time": u["start"], "end_time": u["end"], "duration": round(dur, 2),
                    "transcript": " ".join(sp["norm_words"][u["w0"]:u["w1"]]),
                    "raw_text": " ".join(sp["raw_tokens"][idx[u["w0"]]: idx[u["w1"] - 1] + 1]),
                    "cer": u["cer"], "transcript_status": meeting["transcript_status"],
                    "transcript_sha256": meeting["transcript_sha256"], "agenda_item": sp["agenda"]["title"],
                    "case_number": sp["agenda"]["case_number"], "split": split,
                })
                c["kept"] += 1
                c["kept_s"] += dur
        per_meeting[mid] = c
    return rows, per_meeting


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 4)


def stats(cfg: Config, state: State) -> dict:
    rows, pm = collect(cfg, state)
    emits = {a["key"]: a["meta"] for a in state.artifacts("emit")}
    aligns = {a["key"]: a["meta"] for a in state.artifacts("align")}
    offs = {a["key"]: a["meta"] for a in state.artifacts("offset")}
    parses = {a["key"]: a["meta"] for a in state.artifacts("parse")}
    cers = [c for m in pm.values() for c in m["cers"]]
    res = [r for m in pm.values() for r in m["residuals"]]
    audio_s = sum(emits[m]["audio_s"] for m in pm if m in emits)
    kept_s = sum(m["kept_s"] for m in pm.values())
    return {
        "meetings": len(pm), "audio_hours_in": round(audio_s / 3600, 2),
        "xml_speech_hours": round(sum(parses[m]["speech_s"] for m in pm) / 3600, 2),
        "candidate_utterances": len(cers), "candidate_hours": round(sum(m["cand_s"] for m in pm.values()) / 3600, 2),
        "kept_utterances": len(rows), "kept_hours": round(kept_s / 3600, 2),
        "yield_of_audio": round(kept_s / audio_s, 3) if audio_s else None,
        "mean_utt_s": round(kept_s / len(rows), 2) if rows else None,
        "speakers": len({r["speaker_id"] for r in rows}),
        "by_split": {s: {"utts": sum(r["split"] == s for r in rows), "hours": round(sum(r["duration"] for r in rows if r["split"] == s) / 3600, 2),
                         "speakers": len({r["speaker_id"] for r in rows if r["split"] == s})} for s in SPLITS},
        "by_status": {s: sum(r["transcript_status"] == s for r in rows) for s in ("preliminary", "final")},
        "max_cer": cfg.max_cer,
        "cer_quantiles": {q: _pct(cers, q) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "cer_share": {f"<={t}": round(sum(c <= t for c in cers) / len(cers), 3) if cers else None for t in (0.0, 0.02, 0.05, 0.1, 0.2, 0.5)},
        "residual_s": {"n": len(res), "median": _pct(res, 0.5), "p05": _pct(res, 0.05), "p95": _pct(res, 0.95),
                       "min": min(res) if res else None, "max": max(res) if res else None,
                       "abs_le_5": round(sum(abs(r) <= 5 for r in res) / len(res), 3) if res else None,
                       "abs_ge_25": round(sum(abs(r) >= 25 for r in res) / len(res), 3) if res else None},
        "offsets_s": {m: offs[m].get("offset") for m in pm if m in offs},
        "offset_anchor_range_s": {m: [offs[m].get("min"), offs[m].get("max")] for m in pm if m in offs},
        "emit_seconds": round(sum(emits[m]["seconds"] for m in pm if m in emits), 1),
        "emit_rtf": round(sum(emits[m]["seconds"] for m in pm if m in emits) / audio_s, 4) if audio_s else None,
        "align_seconds": round(sum(aligns[m]["seconds"] for m in pm if m in aligns), 1),
        "per_meeting": {m: {"date": c["date"], "status": c["status"], "audio_h": round(emits[m]["audio_s"] / 3600, 2) if m in emits else None,
                            "candidates": c["candidates"], "kept": c["kept"], "kept_h": round(c["kept_s"] / 3600, 2),
                            "median_cer": _pct(c["cers"], 0.5)} for m, c in pm.items()},
    }


def cut_wav(src: Path, dst: Path, start: float, end: float):
    with wave.open(str(src), "rb") as w:
        sr = w.getframerate()
        w.setpos(min(w.getnframes(), int(start * sr)))
        frames = w.readframes(int((end - start) * sr))
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    with wave.open(str(tmp), "wb") as o:
        o.setnchannels(1)
        o.setsampwidth(2)
        o.setframerate(sr)
        o.writeframes(frames)
    tmp.replace(dst)


def _link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _fingerprint(r: dict) -> str:
    return hash_obj(r["transcript"], r["start_time"], r["end_time"], r["split"], r["transcript_status"])[:16]


def changelog(prev: dict | None, index: dict) -> dict:
    old_u = prev["utterances"] if prev else {}
    new_u = index["utterances"]
    old_m = prev["meetings"] if prev else {}
    new_m = index["meetings"]
    added = sorted(set(new_u) - set(old_u))
    removed = sorted(set(old_u) - set(new_u))
    changed = sorted(u for u in set(new_u) & set(old_u) if new_u[u] != old_u[u])
    mid_of = lambda u: "_".join(u.split("_")[1:3])
    new_meetings = sorted(set(new_m) - set(old_m))
    revised = sorted(m for m in set(new_m) & set(old_m) if new_m[m]["transcript_sha256"] != old_m[m]["transcript_sha256"])
    status_changed = {m: [old_m[m]["status"], new_m[m]["status"]] for m in revised if new_m[m]["status"] != old_m[m]["status"]}
    return {
        "previous": prev["version"] if prev else None, "version": index["version"],
        "new_meetings": new_meetings, "removed_meetings": sorted(set(old_m) - set(new_m)),
        "revised_transcripts": revised, "status_changes": status_changed,
        "utterances_added": len(added), "utterances_added_in_new_meetings": sum(mid_of(u) in new_meetings for u in added),
        "utterances_removed": len(removed), "utterances_changed": len(changed), "utterances_unchanged": len(set(new_u) & set(old_u)) - len(changed),
        "added_in_existing_meetings": [u for u in added if mid_of(u) not in new_meetings][:200],
        "removed": removed[:200], "changed": changed[:200],
    }


CARD = """---
language: [da]
task_categories: [automatic-speech-recognition]
pretty_name: FT Speech extension (2020+), snapshot {version}
---
# FT Speech extension, snapshot {version}

Built {built} by the `ftpipe` pipeline. Local snapshot; not an official Folketinget product.

## Source and attribution
Audio and transcripts: **{source}**. Transcripts are Folketingets official reports
(referater) from `ftp://oda.ft.dk/ODAXML/Referat/samling`; audio is the public recording of the
sittings (podcast feed "Møder fra salen"). Speaker metadata: Folketingets Åbne Data (oda.ft.dk).
Folketinget is the source of the data but has not reviewed, approved or endorsed this dataset.
See https://www.ft.dk/aktuelt/tv-fra-folketinget/deling-og-rettigheder for the terms.

## Preliminary vs. final transcripts
Every row has `transcript_status`: `preliminary` (the report was still marked "Foreløbig" when
this snapshot was built) or `final`. Preliminary reports are revised for months; later snapshots
rebuild the affected utterances. This snapshot: {n_prelim} utterances from preliminary and
{n_final} from final reports.

## Important properties
* The reports are **not verbatim**: they are edited "talenært skriftsprog". Utterances are kept
  only where a Danish wav2vec2 model (`{model}`) agrees with the report text (character error
  rate <= {max_cer}). That model was trained on FT Speech, so the selection is biased towards
  speech it already recognises.
* `transcript` is normalised (lower case, no punctuation, numbers and abbreviations spelled out,
  parenthetical remarks removed); `raw_text` is the corresponding span of the report.
* Splits are speaker-disjoint and persistent: a speaker never changes split between snapshots.
  {heldout_note}

## Contents
| split | utterances | hours | speakers |
|---|---|---|---|
{table}

Layout: `<split>/metadata.csv` + `<split>/<meeting_id>/<utterance_id>.wav` (16 kHz mono PCM16),
loadable with `datasets.load_dataset("audiofolder", data_dir=...)`; `ftspeech_style/<split>.tsv`
has the five FT Speech columns; `speakers.tsv` the speaker table; `index.json` the machine-readable
manifest; `CHANGELOG.md` what changed since the previous snapshot.

Utterance ids follow FT Speech: `<speaker>_<session>_M<meeting>_P<speech>-<n>`. `<speaker>` is
`FT` + the speaker's id in the reports; `<speech>` is the speech start in seconds after the
scheduled start of the sitting.

## Citation
This dataset extends FT Speech; please cite it:

    @inproceedings{{ftspeech,
      author = {{Kirkedal, Andreas and Stepanović, Marija and Plank, Barbara}},
      title = {{{{FT Speech: Danish Parliament Speech Corpus}}}},
      booktitle = {{Proc. Interspeech 2020}}, year = {{2020}}
    }}
"""


def build_release(cfg: Config, state: State, log=print) -> dict:
    rows, pm = collect(cfg, state)
    if not rows:
        return {"skipped": "no utterances"}
    rows.sort(key=lambda r: r["utterance_id"])
    utt = {r["utterance_id"]: _fingerprint(r) for r in rows}
    meetings = {m: {"transcript_sha256": c["transcript_sha256"], "status": c["status"], "date": c["date"], "kept": c["kept"]}
                for m, c in pm.items()}
    content = hash_obj(utt, meetings)
    prev_arts = state.artifacts("release")
    prev = None
    if prev_arts:
        last = prev_arts[-1]
        if last["input_hash"] == content and Path(last["output"]).exists():
            return {"skipped": f"no change since {last['key']}"}
        idx_file = Path(last["output"]) / "index.json"
        prev = json.loads(idx_file.read_text(encoding="utf-8")) if idx_file.exists() else None
    version = f"v{len(prev_arts) + 1:04d}"
    root = cfg.releases / version
    tmp = cfg.releases / f".{version}.part"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    wav_sha = {m: (state.raw("audio", mp3_rel(m)) or {"sha256": ""})["sha256"] for m in pm}
    cut = 0
    for r in rows:
        store = cfg.derived / "utt_audio" / r["meeting_id"] / f"{r['utterance_id']}.{hash_obj(wav_sha[r['meeting_id']], r['start_time'], r['end_time'])[:10]}.wav"
        if not store.exists():
            cut_wav(wav_path(cfg, r["meeting_id"]), store, r["start_time"], r["end_time"])
            cut += 1
        _link(store, tmp / r["split"] / r["file_name"])
    for split in SPLITS:
        part = [r for r in rows if r["split"] == split]
        if not part:
            continue
        with open(tmp / split / "metadata.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(part)
        (tmp / "ftspeech_style").mkdir(exist_ok=True)
        with open(tmp / "ftspeech_style" / f"{split}.tsv", "w", encoding="utf-8") as fh:
            fh.write("utterance_id\tspeaker_gender\tstart_time\tend_time\ttranscript\n")
            for r in part:
                fh.write(f"{r['utterance_id']}\t{r['speaker_gender']}\t{r['start_time']}\t{r['end_time']}\t{r['transcript']}\n")
    speakers = speaker_table(state)
    splits = split_of(state)
    used = sorted({r["speaker_id"] for r in rows})
    with open(tmp / "speakers.tsv", "w", encoding="utf-8") as fh:
        fh.write("speaker_id\tname\tgender\tbirth_year\tparties\tsplit\toda_actor_id\tsource_note\n")
        for sid in used:
            s = speakers.get(sid, {})
            fh.write("\t".join(str(x if x is not None else "") for x in [
                sid, s.get("name", ""), s.get("gender", ""), s.get("birth_year"), json.dumps(s.get("parties", {}), ensure_ascii=False),
                splits.get(sid, ""), s.get("oda_id"), s.get("source_note", "")]) + "\n")
    index = {"version": version, "built": now(), "max_cer": cfg.max_cer, "model": cfg.model, "source": SOURCE,
             "meetings": meetings, "utterances": utt}
    log_ = changelog(prev, index)
    (tmp / "index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    (tmp / "changelog.json").write_text(json.dumps(log_, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = [f"# Changelog {version} (previous: {log_['previous'] or 'none'})", "",
             f"* new meetings: {len(log_['new_meetings'])} {log_['new_meetings']}",
             f"* revised transcripts: {len(log_['revised_transcripts'])} {log_['revised_transcripts']}",
             f"* preliminary/final status changes: {log_['status_changes']}",
             f"* utterances added: {log_['utterances_added']} ({log_['utterances_added_in_new_meetings']} in new meetings)",
             f"* utterances removed (dropped): {log_['utterances_removed']}",
             f"* utterances changed (text, times, or status): {log_['utterances_changed']}",
             f"* utterances unchanged: {log_['utterances_unchanged']}", ""]
    for name in ("added_in_existing_meetings", "removed", "changed"):
        if log_[name]:
            lines += [f"## {name.replace('_', ' ')}", ""] + [f"* `{u}`" for u in log_[name]] + [""]
    (tmp / "CHANGELOG.md").write_text("\n".join(lines), encoding="utf-8")
    table = "\n".join(
        f"| {s} | {sum(r['split'] == s for r in rows)} | {sum(r['duration'] for r in rows if r['split'] == s) / 3600:.2f} | {len({r['speaker_id'] for r in rows if r['split'] == s})} |"
        for s in SPLITS)
    heldout = any(r["reason"] == "ftspeech-heldout" for r in state.db.execute("SELECT reason FROM speaker_splits"))
    (tmp / "README.md").write_text(CARD.format(
        version=version, built=index["built"], source=SOURCE, model=cfg.model, max_cer=cfg.max_cer, table=table,
        n_prelim=sum(r["transcript_status"] == "preliminary" for r in rows), n_final=sum(r["transcript_status"] == "final" for r in rows),
        heldout_note=("FT Speech dev/test speakers are kept out of train." if heldout else
                      "**Not yet guaranteed:** FT Speech's dev/test speakers have not been mapped, so `train` may contain them.")),
        encoding="utf-8")
    tmp.replace(root)
    state.record("release", version, content, "r1", root, {k: v for k, v in log_.items() if not isinstance(v, list) or len(v) < 30})
    summary = {"version": version, "utterances": len(rows), "hours": round(sum(r["duration"] for r in rows) / 3600, 2), "audio_cut": cut,
               **{k: log_[k] for k in ("new_meetings", "revised_transcripts", "utterances_added", "utterances_removed", "utterances_changed", "utterances_unchanged")}}
    state.log_run("release", summary)
    log(f"release {version}: {summary}")
    return summary
