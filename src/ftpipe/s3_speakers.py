"""Stage 3: speaker table from the transcripts plus ODA `Aktør`, matched by name.
`tingdokID` is not the ODA id (tingdokID 102341 = Aktør 238). Gender and birth year come from the
`biografi` XML; a missing or ambiguous match leaves them empty, noted in `source_note`."""
from __future__ import annotations

import json
import re
import urllib.parse

from . import net
from .config import Config
from .s2_parse import load_meeting
from .state import State, now

STAGE = "speakers"
GENDER = {"Mand": "M", "Kvinde": "F"}


def _query(cfg: Config, flt: str) -> list[dict]:
    url = f"{cfg.oda_api}/{urllib.parse.quote('Aktør')}?$format=json&$filter={urllib.parse.quote(flt)}"
    out = []
    while url:
        page = json.loads(net.get(url))
        out.extend(page.get("value", []))
        url = page.get("odata.nextLink")
    return out


def _q(s: str) -> str:
    return s.replace("'", "''")


def parse_bio(bio: str | None) -> tuple[str, int | None]:
    bio = bio or ""
    sex = re.search(r"<sex>([^<]*)</sex>", bio)
    born = re.search(r"<born>\s*(\d{2})-(\d{2})-(\d{4})\s*</born>", bio)
    return GENDER.get(sex.group(1).strip(), "") if sex else "", int(born.group(3)) if born else None


def match_actor(actors: list[dict], party: str = "") -> tuple[dict | None, str]:
    persons = [a for a in actors if a.get("typeid") == 5]
    if not persons:
        return None, "no ODA actor with this name; gender/birth year unknown"
    if len(persons) > 1:
        same = [a for a in persons if f"<partyShortname>{party}</partyShortname>" in (a.get("biografi") or "")]
        if len(same) != 1:
            return None, f"{len(persons)} ODA actors share this name (ids {[a['id'] for a in persons]}); not resolved"
        persons = same
    a = persons[0]
    gender, born = parse_bio(a.get("biografi"))
    missing = [n for n, v in (("gender", gender), ("birth year", born)) if not v]
    note = f"ODA Aktør {a['id']} matched by name"
    if missing:
        note += f"; {' and '.join(missing)} missing from ODA biography"
    return a, note


def collect(cfg: Config, state: State) -> dict[str, dict]:
    """Speakers seen in parsed transcripts, with party history from the transcripts themselves."""
    seen: dict[str, dict] = {}
    for art in state.artifacts("parse"):
        m = load_meeting(cfg, art["key"])
        for sp in m["speeches"]:
            if not sp["speaker_id"]:
                continue
            s = seen.setdefault(sp["speaker_id"], {"first": sp["first_name"], "last": sp["last_name"], "parties": {}})
            if sp["party"]:
                span = s["parties"].setdefault(sp["party"], [m["date"], m["date"]])
                span[0], span[1] = min(span[0], m["date"]), max(span[1], m["date"])
    return seen


def fetch_speakers(cfg: Config, state: State, dry_run: bool = False, offline: bool = False, log=print) -> dict:
    seen = collect(cfg, state)
    known = {r["speaker_id"]: r for r in state.db.execute("SELECT * FROM speakers")}
    summary = {"seen": len(seen), "new": 0, "refreshed": 0, "unmatched": 0, "requeried": 0, "resolved": 0}
    started = now()
    todo = [sid for sid in seen if sid not in known]
    refresh: dict[int, dict] = {}
    last = state.get_kv("oda_last_sync")
    if last and known and not offline and not dry_run:
        for a in _query(cfg, f"typeid eq 5 and opdateringsdato gt datetime'{last}'"):
            refresh[a["id"]] = a
    if dry_run:
        log(f"[dry-run] would query ODA for {len(todo)} new speakers")
        return summary | {"new": len(todo)}
    for sid, s in seen.items():
        row = known.get(sid)
        parties = json.dumps(s["parties"], ensure_ascii=False, sort_keys=True)
        if row is None:
            actor, note = (None, "ODA not queried (offline)")
            if not offline:
                party = max(s["parties"], key=lambda p: s["parties"][p][1], default="")
                actor, note = match_actor(_query(cfg, f"fornavn eq '{_q(s['first'])}' and efternavn eq '{_q(s['last'])}'"), party)
            gender, born = parse_bio(actor.get("biografi")) if actor else ("", None)
            state.db.execute("INSERT INTO speakers VALUES(?,?,?,?,?,?,?,?,?,?,?)", (
                sid, f"{s['first']} {s['last']}".strip(), s["first"], s["last"], actor["id"] if actor else None,
                gender, born, parties, note, actor.get("opdateringsdato") if actor else None, now()))
            summary["new"] += 1
            summary["unmatched"] += actor is None
        else:
            if row["oda_id"] is None and not offline:
                # unmatched, ambiguous or added offline: ask ODA again
                party = max(s["parties"], key=lambda p: s["parties"][p][1], default="")
                actor, note = match_actor(_query(cfg, f"fornavn eq '{_q(s['first'])}' and efternavn eq '{_q(s['last'])}'"), party)
                summary["requeried"] += 1
                if actor:
                    gender, born = parse_bio(actor.get("biografi"))
                    state.db.execute("UPDATE speakers SET oda_id=?, gender=?, birth_year=?, source_note=?, oda_updated=?, fetched_at=? WHERE speaker_id=?",
                                     (actor["id"], gender or row["gender"], born or row["birth_year"], note, actor.get("opdateringsdato"), now(), sid))
                    summary["resolved"] += 1
                elif note != row["source_note"]:
                    state.db.execute("UPDATE speakers SET source_note=?, fetched_at=? WHERE speaker_id=?", (note, now(), sid))
            elif row["oda_id"] in refresh:
                a = refresh[row["oda_id"]]
                gender, born = parse_bio(a.get("biografi"))
                # never erase a known value because a biography was removed (former MPs)
                state.db.execute("UPDATE speakers SET gender=?, birth_year=?, oda_updated=?, fetched_at=? WHERE speaker_id=?",
                                 (gender or row["gender"], born or row["birth_year"], a.get("opdateringsdato"), now(), sid))
                summary["refreshed"] += 1
            if row["parties"] != parties:
                state.db.execute("UPDATE speakers SET parties=? WHERE speaker_id=?", (parties, sid))
        state.db.commit()
    if not offline:
        state.set_kv("oda_last_sync", started)
    state.log_run(STAGE, summary)
    log(f"speakers: {summary}")
    return summary


def speaker_table(state: State) -> dict[str, dict]:
    out = {}
    for r in state.db.execute("SELECT * FROM speakers"):
        d = dict(r)
        d["parties"] = json.loads(d["parties"] or "{}")
        out[d["speaker_id"]] = d
    return out
