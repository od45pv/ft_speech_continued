"""Stage 2: transcript XML -> per-speech records with raw and normalised text."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

from .config import Config, meeting_id, selected
from .s1_fetch_referat import KIND, status_label
from .normalize import NORM_VERSION, normalize_tokens
from .state import State

STAGE = "parse"
VERSION = "p3+" + NORM_VERSION
REQUIRED = ["MetaMeeting/ParliamentarySession", "MetaMeeting/MeetingNumber", "MetaMeeting/DateOfSitting"]
SKIP_ROLES = {"MødeSlut"}


class SchemaError(RuntimeError):
    pass


def _text(el) -> str:
    """Text of an element holding Exitus/Linea/Char, one line per Exitus."""
    paras = []
    for ex in el.iter("Exitus"):
        chars = [(c.text or "").strip() for c in ex.iter("Char")]
        line = " ".join(c for c in chars if c)
        if line:
            paras.append(line)
    return "\n".join(paras)


def _plain(el) -> str:
    return " ".join((c.text or "").strip() for c in el.iter("Char")).strip() if el is not None else ""


def parse_meeting(data: bytes) -> dict:
    root = ET.fromstring(data)
    if root.tag != "Dokument":
        raise SchemaError(f"root element is {root.tag!r}, expected 'Dokument'")
    for path in REQUIRED:
        if not (root.findtext(path) or "").strip():
            raise SchemaError(f"missing required element {path}")
    raw_status = root.get("edixistatus", "")
    session = root.findtext("MetaMeeting/ParliamentarySession").strip()
    number = int(root.findtext("MetaMeeting/MeetingNumber"))
    sitting = datetime.fromisoformat(root.findtext("MetaMeeting/DateOfSitting").strip())
    meeting = {
        "meeting_id": meeting_id(session, number), "session": session, "number": number,
        "date": sitting.date().isoformat(), "date_of_sitting": sitting.isoformat(),
        "location": (root.findtext("MetaMeeting/Location") or "").strip(),
        "edixistatus_raw": raw_status, "transcript_status": status_label(raw_status),
    }
    speeches = []
    n_tale = 0
    for punkt in root.iter("DagsordenPunkt"):
        meta = punkt.find("MetaFTAgendaItem")
        agenda = {k: ((meta.findtext(t) or "").strip() if meta is not None else "") for k, t in
                  [("item_no", "ItemNo"), ("case_number", "FTCaseNumber"), ("case_type", "FTCaseType"),
                   ("case_stage", "FTCaseStage"), ("title", "ShortTitle")]}
        for tale in punkt.iter("Tale"):
            n_tale += 1
            mp = tale.find("Taler/MetaSpeakerMP")
            if mp is None:
                raise SchemaError("Tale without Taler/MetaSpeakerMP")
            role = (mp.findtext("OratorRole") or "").strip()
            tid = (mp.get("tingdokID") or "").strip()
            if role in SKIP_ROLES:
                continue
            for seg_i, seg in enumerate(tale.findall("TaleSegment")):
                ms = seg.find("MetaSpeechSegment")
                start = (ms.findtext("StartDateTime") or "").strip() if ms is not None else ""
                if not start:
                    raise SchemaError("TaleSegment without StartDateTime")
                end = (ms.findtext("EndDateTime") or "").strip()
                raw = _text(seg)
                raw_tokens, words, index = normalize_tokens(raw)
                speeches.append({
                    "idx": len(speeches), "tale": n_tale, "segment": seg_i,
                    "speaker_id": f"FT{tid}" if tid else "", "tingdok_id": tid,
                    "first_name": (mp.findtext("OratorFirstName") or "").strip(),
                    "last_name": (mp.findtext("OratorLastName") or "").strip(),
                    "party": (mp.findtext("GroupNameShort") or "").strip(), "role": role,
                    "title": _plain(tale.find("Taler/TalerTitel")), "speech_type": _plain(tale.find("TaleType")),
                    "agenda": agenda,
                    "start": start, "end": end,
                    "start_s": (datetime.fromisoformat(start) - sitting).total_seconds(),
                    "end_s": (datetime.fromisoformat(end) - sitting).total_seconds() if end else None,
                    "segment_status": (ms.findtext("EdixiStatus") or "").strip(),
                    "last_modified": (ms.findtext("LastModified") or "").strip(),
                    "raw_text": raw, "raw_tokens": raw_tokens, "norm_words": words, "norm_raw_index": index,
                })
    if n_tale == 0:
        raise SchemaError("no Tale elements found: schema change?")
    for i, sp in enumerate(speeches):  # a missing end = start of the next segment
        if sp["end_s"] is None:
            sp["end_s"] = speeches[i + 1]["start_s"] if i + 1 < len(speeches) else sp["start_s"] + 30.0
        sp["end_s"] = max(sp["end_s"], sp["start_s"])
    meeting["speeches"] = speeches
    return meeting


def speeches_path(cfg: Config, mid: str) -> Path:
    return cfg.derived / "speeches" / f"{mid}.json"


def load_meeting(cfg: Config, mid: str) -> dict:
    return json.loads(speeches_path(cfg, mid).read_text(encoding="utf-8"))


def parse_all(cfg: Config, state: State, log=print) -> dict:
    summary = {"parsed": [], "fresh": 0}
    for row in state.raw_all(KIND):
        session, name = row["path"].split("/")[1:3]
        number = int(name.split("_M")[1].split("_")[0])
        mid = meeting_id(session, number)
        if not selected(cfg, mid):
            continue
        out = speeches_path(cfg, mid)
        if state.is_fresh(STAGE, mid, row["sha256"], VERSION, out):
            summary["fresh"] += 1
            continue
        meeting = parse_meeting((cfg.raw / row["path"]).read_bytes())
        if meeting["meeting_id"] != mid:
            raise SchemaError(f"{row['path']}: file name says {mid}, content says {meeting['meeting_id']}")
        meeting["transcript_sha256"] = row["sha256"]
        meeting["transcript_version"] = row["version"]
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".part")
        tmp.write_text(json.dumps(meeting, ensure_ascii=False), encoding="utf-8")
        tmp.replace(out)
        sp = meeting["speeches"]
        state.record(STAGE, mid, row["sha256"], VERSION, out, {
            "date": meeting["date"], "status": meeting["transcript_status"], "speeches": len(sp),
            "speakers": len({s["speaker_id"] for s in sp}), "words": sum(len(s["norm_words"]) for s in sp),
            "speech_s": sum(s["end_s"] - s["start_s"] for s in sp),
        })
        summary["parsed"].append(mid)
        log(f"parsed {mid}: {len(sp)} speech segments, status={meeting['transcript_status']}")
    state.log_run(STAGE, summary)
    return summary
