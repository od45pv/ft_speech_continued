"""Cache keys, speaker re-querying, anchor spread, utterance cutting and feed durations."""
import json

from ftpipe import s3_speakers, s5_align
from ftpipe.config import Config
from ftpipe.s1_fetch_referat import fetch_referat
from ftpipe.s2_parse import parse_all
from ftpipe.s4_audio import duration_s, match_item
from ftpipe.s5_align import (FRAME_S, align_key, emit_input_hash, emit_key, offset_key, pick_evenly,
                             segment_words, speech_key)

Q = lambda *a, **k: None
MID = "20252_M009"


# cache keys
def test_downstream_keys_follow_upstream_versions_and_offset_parameters():
    cfg = Config()
    emit = {"input_hash": "h", "stage_version": "e1"}
    emit2 = emit | {"stage_version": "e2"}
    assert emit_key(emit) != emit_key(emit2)
    assert offset_key(cfg, emit) != offset_key(cfg, emit2)
    assert offset_key(cfg, emit) != offset_key(Config(offset_search_s=300.0), emit)
    assert offset_key(cfg, emit) != offset_key(Config(offset_anchors=48), emit)
    assert offset_key(cfg, emit) == offset_key(Config(), dict(emit))

    sp = {"norm_words": ["a", "b"], "start_s": 1.0, "end_s": 9.0}
    assert speech_key(cfg, emit, sp, 2.0) != speech_key(cfg, emit2, sp, 2.0)

    part = {"input_hash": "p", "stage_version": "p3"}
    off = {"offset": 2.0, "anchors": [{"xml_s": 10.0, "offset": 2.0, "ok": True}, {"xml_s": 90.0, "offset": 2.2, "ok": True}]}
    moved = {"offset": 2.0, "anchors": [{"xml_s": 10.0, "offset": 2.0, "ok": True}, {"xml_s": 90.0, "offset": 4.4, "ok": True}]}
    assert align_key(cfg, part, emit, off) != align_key(cfg, part, emit2, off)
    assert align_key(cfg, part, emit, off) != align_key(cfg, part, emit, moved)  # same median, other local offsets


def test_emit_key_follows_wav_version_but_keeps_existing_emissions():
    from ftpipe.state import hash_obj

    cfg = Config()
    w1 = {"input_hash": "mp3sha", "stage_version": "w1"}
    assert emit_input_hash(cfg, w1) == hash_obj("mp3sha", cfg.model, cfg.chunk_s)  # hash of existing emissions
    assert emit_input_hash(cfg, w1 | {"stage_version": "w2"}) != emit_input_hash(cfg, w1)


def test_offset_is_recomputed_when_emit_version_or_offset_parameters_change(env, monkeypatch):
    cfg, state, _ = env
    fetch_referat(cfg, state, log=Q)
    parse_all(cfg, state, log=Q)
    out = s5_align.emis_path(cfg, MID)
    out.parent.mkdir(parents=True)
    out.write_bytes(b"")
    state.record("emit", MID, "emit-hash", "e1", out)
    calls = []
    monkeypatch.setattr(s5_align, "Emissions", lambda cfg, mid: None)
    monkeypatch.setattr(s5_align, "estimate_offset", lambda cfg, em, meeting, guess: calls.append(1) or {"ok": False, "anchors": []})

    s5_align.align_all(cfg, state, log=Q)
    s5_align.align_all(cfg, state, log=Q)
    assert len(calls) == 1  # second run reuses the stored offset
    cfg.offset_anchors = 48
    s5_align.align_all(cfg, state, log=Q)
    assert len(calls) == 2
    cfg.offset_search_s = 300.0
    s5_align.align_all(cfg, state, log=Q)
    assert len(calls) == 3
    state.record("emit", MID, "emit-hash", "e2", out)  # same audio, newer emit version
    s5_align.align_all(cfg, state, log=Q)
    assert len(calls) == 4
    s5_align.align_all(cfg, state, log=Q)
    assert len(calls) == 4


# speakers without an ODA id
def _actor(bio):
    return {"id": 238, "typeid": 5, "biografi": bio, "opdateringsdato": "2026-12-01T00:00:00"}


def test_speakers_without_oda_id_are_queried_again(env, monkeypatch):
    cfg, state, _ = env
    fetch_referat(cfg, state, log=Q)
    parse_all(cfg, state, log=Q)
    monkeypatch.setattr(s3_speakers, "_query", lambda cfg, flt: 1 / 0)  # offline: no query
    first = s3_speakers.fetch_speakers(cfg, state, offline=True, log=Q)
    rows = state.db.execute("SELECT * FROM speakers").fetchall()
    assert first["new"] == len(rows) > 0 and all(r["oda_id"] is None for r in rows)

    queries = []
    bio = "<member><sex>Kvinde</sex><born>13-11-1980</born></member>"
    monkeypatch.setattr(s3_speakers, "_query", lambda cfg, flt: queries.append(flt) or [_actor(bio)])
    second = s3_speakers.fetch_speakers(cfg, state, log=Q)
    assert second["new"] == 0 and second["requeried"] == second["resolved"] == len(rows) == len(queries)
    for r in state.db.execute("SELECT * FROM speakers"):
        assert (r["oda_id"], r["gender"], r["birth_year"]) == (238, "F", 1980) and "matched by name" in r["source_note"]

    queries.clear()  # resolved rows: one opdateringsdato query, none by name
    third = s3_speakers.fetch_speakers(cfg, state, log=Q)
    assert third["requeried"] == 0 and len(queries) == 1 and "opdateringsdato" in queries[0]


def test_requery_never_erases_known_gender_or_birth_year(env, monkeypatch):
    cfg, state, _ = env
    fetch_referat(cfg, state, log=Q)
    parse_all(cfg, state, log=Q)
    s3_speakers.fetch_speakers(cfg, state, offline=True, log=Q)
    state.db.execute("UPDATE speakers SET gender='M', birth_year=1970")
    state.db.commit()

    monkeypatch.setattr(s3_speakers, "_query", lambda cfg, flt: [])  # no actor: values stay
    s3_speakers.fetch_speakers(cfg, state, log=Q)
    for r in state.db.execute("SELECT * FROM speakers"):
        assert (r["oda_id"], r["gender"], r["birth_year"]) == (None, "M", 1970) and "no ODA actor" in r["source_note"]

    monkeypatch.setattr(s3_speakers, "_query", lambda cfg, flt: [_actor(None)])  # matched, empty biography
    s3_speakers.fetch_speakers(cfg, state, log=Q)
    for r in state.db.execute("SELECT * FROM speakers"):
        assert (r["oda_id"], r["gender"], r["birth_year"]) == (238, "M", 1970)


# anchor spread
def test_pick_evenly_reaches_the_end():
    assert pick_evenly(list(range(10)), 24) == list(range(10))
    for n in (25, 100, 137, 500):
        got = pick_evenly(list(range(n)), 24)
        assert len(got) == len(set(got)) == 24 and got[0] == 0 and got[-1] == n - 1 and got == sorted(got)
        assert max(b - a for a, b in zip(got, got[1:])) <= n / 23 + 1  # no large hole anywhere
    assert pick_evenly(list(range(5)), 1) == [0]


def test_offset_anchors_cover_the_tail_of_the_meeting():
    class Em:
        tried = []

        def align_words(self, words, f0, f1, aligner):
            self.tried.append(words[0])
            return None

    speeches = [{"idx": i, "start_s": i * 60.0, "end_s": i * 60.0 + 30, "norm_words": [f"w{i}"] * 30} for i in range(169)]
    out = s5_align.estimate_offset(Config(), Em(), {"speeches": speeches}, 0.0)
    assert out["ok"] is False and len(Em.tried) == 24
    assert Em.tried[0] == "w0" and Em.tried[-1] == "w168"  # last anchor is the final candidate


# utterance cutting
def _words(n, gaps=None, word=20, gap=1):
    """n words of `word` frames with `gap` frames between them; gaps = {word index: frames after it}."""
    out, t = [], 0
    for i in range(n):
        out.append((t, t + word))
        t += word + (gaps or {}).get(i, gap)
    return out


def _dur(wf, a, b):
    return (wf[b - 1][1] - wf[a][0]) * FRAME_S


def test_long_stretch_without_pause_is_cut_at_the_widest_gap():
    cfg = Config()
    wf = _words(400, gaps={99: 6})  # 168 s without a 0.3 s pause; one 0.12 s gap after word 99 (42 s)
    spans = segment_words(wf, cfg)
    assert spans[0] == (0, 100)
    assert [a for a, _ in spans] == [0] + [b for _, b in spans[:-1]] and spans[-1][1] == 400  # nothing dropped
    assert all(cfg.target_utt_s <= _dur(wf, a, b) <= cfg.max_utt_s for a, b in spans)


def test_early_pause_no_longer_decides_the_cut():
    cfg = Config()
    wf = _words(200, gaps={5: 20})  # a 0.4 s pause after 2.5 s, then 81 s of continuous speech
    spans = segment_words(wf, cfg)
    assert all(_dur(wf, a, b) <= cfg.max_utt_s for a, b in spans)  # no 79 s piece
    assert spans[0][1] != 6 and spans[-1][1] == 200


def test_pauses_still_split_as_before():
    cfg = Config()
    wf = _words(60, gaps={4: 20, 29: 20, 44: 20})  # 0.4 s pauses after 2.1 s, 12.6 s and 18.9 s
    assert segment_words(wf, cfg) == [(0, 30), (30, 45), (45, 60)]
    assert segment_words([], cfg) == [] and segment_words(_words(1), cfg) == [(0, 1)]


# feed durations
def test_longest_duplicate_is_chosen_by_seconds():
    assert [duration_s(x) for x in ("02:43:36", "9:00", "45", "", "1:xx")] == [9816, 540, 45, 0, 0]
    item = lambda entry, dur: {"entry_id": entry, "date": "2026-11-13", "number": 18, "duration": dur}
    items = [item("short", "9:00"), item("long", "01:30:00"), item("none", "")]
    assert match_item(items, "2026-11-13", 18)["entry_id"] == "long"  # compared as strings, "9:00" would win
    assert match_item(list(reversed(items)), "2026-11-13", 18)["entry_id"] == "long"
    assert json.dumps(match_item(items[:1], "2026-11-13", 18)["duration"]) == '"9:00"'  # stored value untouched
