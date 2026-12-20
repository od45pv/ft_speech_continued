"""No-op second run, versioning of changed files, and cache invalidation."""
import json

from ftpipe.s1_fetch_referat import fetch_referat
from ftpipe.s2_parse import load_meeting, parse_all
from ftpipe.state import hash_obj

Q = lambda *a, **k: None


def test_second_run_is_noop(env):
    cfg, state, _ = env
    first = fetch_referat(cfg, state, log=Q)
    assert len(first["new"]) == 1
    second = fetch_referat(cfg, state, log=Q)
    assert second["new"] == [] and second["changed"] == [] and second["unchanged"] == 1
    assert len(parse_all(cfg, state, log=Q)["parsed"]) == 1
    assert parse_all(cfg, state, log=Q) == {"parsed": [], "fresh": 1}


def test_dry_run_writes_nothing(env):
    cfg, state, _ = env
    out = fetch_referat(cfg, state, dry_run=True, log=Q)
    assert len(out["new"]) == 1 and not cfg.raw.exists() and state.raw_all("referat") == []


def test_changed_file_is_versioned_and_old_kept(env):
    cfg, state, src = env
    fetch_referat(cfg, state, log=Q)
    old_sha = state.raw_all("referat")[0]["sha256"]
    src.write_bytes(src.read_bytes().replace("Mødet er åbnet.".encode(), "Mødet er nu åbnet.".encode(), 1))
    out = fetch_referat(cfg, state, log=Q)
    assert out["changed"] == ["referat/20252/20252_M9_helemoedet.xml"]
    row = state.raw_all("referat")[0]
    assert row["version"] == 2 and row["sha256"] != old_sha
    kept = list((cfg.raw / "referat" / "_versions" / "20252").iterdir())
    assert len(kept) == 1 and old_sha[:8] in kept[0].name
    assert "Mødet er åbnet.".encode() in kept[0].read_bytes()  # the old version is untouched
    v = state.db.execute("SELECT * FROM raw_versions").fetchall()
    assert len(v) == 1 and v[0]["sha256"] == old_sha
    assert parse_all(cfg, state, log=Q)["parsed"] == ["20252_M009"]  # downstream invalidated


def test_restamped_but_identical_file_is_not_a_new_version(env):
    import os

    cfg, state, src = env
    fetch_referat(cfg, state, log=Q)
    parse_all(cfg, state, log=Q)
    os.utime(src, (1, 1))  # listing changes, content does not
    out = fetch_referat(cfg, state, log=Q)
    assert out["touched"] == 1 and out["changed"] == [] and state.raw_all("referat")[0]["version"] == 1
    assert parse_all(cfg, state, log=Q)["parsed"] == []


def test_revision_changes_only_the_edited_speech_key(env):
    """Editing one speech leaves the cache keys of all other speeches unchanged."""
    cfg, state, src = env
    fetch_referat(cfg, state, log=Q)
    parse_all(cfg, state, log=Q)
    key = lambda s: hash_obj(s["norm_words"], s["start_s"], s["end_s"])
    before = [key(s) for s in load_meeting(cfg, "20252_M009")["speeches"]]
    src.write_bytes(src.read_bytes().replace("Vi går direkte til forhandlingen".encode(), "Vi går nu til forhandlingen".encode(), 1))
    fetch_referat(cfg, state, log=Q)
    parse_all(cfg, state, log=Q)
    after = [key(s) for s in load_meeting(cfg, "20252_M009")["speeches"]]
    assert len(before) == len(after)
    assert [i for i, (a, b) in enumerate(zip(before, after)) if a != b] == [1]


def test_artifact_freshness(env):
    cfg, state, _ = env
    assert not state.is_fresh("x", "k", "h1", "v1")
    state.record("x", "k", "h1", "v1", meta={"a": 1})
    assert state.is_fresh("x", "k", "h1", "v1")
    assert not state.is_fresh("x", "k", "h2", "v1")  # input changed
    assert not state.is_fresh("x", "k", "h1", "v2")  # stage code changed
    assert not state.is_fresh("x", "k", "h1", "v1", cfg.data_dir / "missing")  # output deleted
    assert json.dumps(state.artifact("x", "k")["meta"]) == '{"a": 1}'
