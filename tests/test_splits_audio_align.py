import pytest

from ftpipe.s4_audio import match_item, parse_rss
from ftpipe.s7_release import changelog
from ftpipe.s3_speakers import match_actor, parse_bio
from ftpipe.s6_splits import SplitConflict, assign_splits, hash_split, split_of

Q = lambda *a, **k: None
IDS = [f"FT{i}" for i in range(1000, 1400)]


def test_split_is_stable_and_order_independent(env):
    cfg, state, _ = env
    assign_splits(cfg, state, IDS[:100], log=Q)
    first = split_of(state)
    assign_splits(cfg, state, list(reversed(IDS)), log=Q)  # more speakers arrive, other order
    second = split_of(state)
    assert all(second[s] == first[s] for s in first)  # nobody moved
    assert all(second[s] == hash_split(s, cfg.split_salt, cfg.dev_frac, cfg.test_frac) for s in IDS)
    assert assign_splits(cfg, state, IDS, log=Q)["new"] == 0
    counts = {k: list(second.values()).count(k) for k in ("train", "dev", "test")}
    assert counts["dev"] > 5 and counts["test"] > 5 and counts["train"] > 300


def test_assignment_survives_config_change(env):
    cfg, state, _ = env
    assign_splits(cfg, state, IDS, log=Q)
    before = split_of(state)
    cfg.split_salt, cfg.test_frac = "other", 0.5
    assign_splits(cfg, state, IDS, log=Q)
    assert split_of(state) == before  # the stored table wins over the hash


def test_ftspeech_heldout_hook(env, tmp_path):
    cfg, state, _ = env
    train_ids = [s for s in IDS if hash_split(s, cfg.split_salt, cfg.dev_frac, cfg.test_frac) == "train"]
    held = tmp_path / "heldout.tsv"
    held.write_text(f"{train_ids[0]}\ttest\n{train_ids[1]}\tdev\n", encoding="utf-8")
    cfg.ftspeech_heldout = held
    assign_splits(cfg, state, IDS, log=Q)
    s = split_of(state)
    assert s[train_ids[0]] == "test" and s[train_ids[1]] == "dev"


def test_heldout_conflict_stops_instead_of_moving(env, tmp_path):
    cfg, state, _ = env
    assign_splits(cfg, state, IDS, log=Q)
    victim = next(s for s, v in split_of(state).items() if v == "train")
    held = tmp_path / "heldout.tsv"
    held.write_text(f"{victim}\ttest\n", encoding="utf-8")
    cfg.ftspeech_heldout = held
    with pytest.raises(SplitConflict):
        assign_splits(cfg, state, IDS, log=Q)
    assert split_of(state)[victim] == "train"


RSS = """<rss><channel><item><title>Møde i salen: Fredag den 13. november 2026</title>
<description>Møde nr. 18 i salen</description>
<enclosure url="http://cdnapi.kaltura.com/p/2158211/sp/0/playManifest/entryId/1_zvhi31zo/protocol/http/flavorParamIds/0/format/url/13-11-2026_08-00_salen.mp3" length="1" type="audio/mp3" />
<itunes:duration>02:43:36</itunes:duration></item>
<item><title>x</title><description>ingen nummer</description>
<enclosure url="http://cdnapi.kaltura.com/p/2158211/sp/0/playManifest/entryId/1_abc/protocol/http/flavorParamIds/0/format/url/12-11-2026_10-00_salen.mp3" length="1" type="audio/mp3" /></item>
</channel></rss>"""


def test_rss_parse_and_match():
    items = parse_rss(RSS)
    assert len(items) == 2
    assert items[0] == {"url": items[0]["url"], "entry_id": "1_zvhi31zo", "date": "2026-11-13",
                        "nominal_start": "2026-11-13T08:00:00", "number": 18, "duration": "02:43:36"}
    assert match_item(items, "2026-11-13", 18)["entry_id"] == "1_zvhi31zo"
    assert match_item(items, "2026-11-13", 19) is None  # same day, other meeting number
    assert match_item(items, "2026-11-12", 17)["entry_id"] == "1_abc"  # only item that day, no number
    assert match_item(items, "2026-11-11", 16) is None
    assert parse_rss("<rss><channel></channel></rss>") == []


def test_speaker_metadata_is_never_guessed():
    assert parse_bio("<member><sex>Kvinde</sex><born>13-11-1980</born></member>") == ("F", 1980)
    assert parse_bio(None) == ("", None)
    actor, note = match_actor([])
    assert actor is None and "unknown" in note
    actor, note = match_actor([{"id": 1, "typeid": 5, "biografi": ""}, {"id": 2, "typeid": 5, "biografi": ""}])
    assert actor is None and "not resolved" in note
    actor, note = match_actor([{"id": 7, "typeid": 5, "biografi": None}])
    assert actor["id"] == 7 and "gender and birth year missing" in note


def test_changelog_diff():
    prev = {"version": "v0001", "meetings": {"A_M001": {"transcript_sha256": "1", "status": "preliminary"}},
            "utterances": {"S_A_M001_P1-0": "x", "S_A_M001_P2-0": "y", "S_A_M001_P3-0": "z"}}
    new = {"version": "v0002", "meetings": {"A_M001": {"transcript_sha256": "2", "status": "final"}, "A_M002": {"transcript_sha256": "9", "status": "final"}},
           "utterances": {"S_A_M001_P1-0": "x", "S_A_M001_P2-0": "CHANGED", "S_A_M002_P1-0": "n"}}
    c = changelog(prev, new)
    assert c["new_meetings"] == ["A_M002"] and c["revised_transcripts"] == ["A_M001"]
    assert c["status_changes"] == {"A_M001": ["preliminary", "final"]}
    assert (c["utterances_added"], c["utterances_removed"], c["utterances_changed"], c["utterances_unchanged"]) == (1, 1, 1, 1)
    assert c["removed"] == ["S_A_M001_P3-0"] and c["changed"] == ["S_A_M001_P2-0"]


def test_ctc_alignment_with_wildcard():
    np = pytest.importorskip("numpy")
    from ftpipe.s5_align import ctc_viterbi, cer, greedy

    # vocab: 0 blank, 1 a, 2 b, 3 c. Audio says "c c a b c": the text "a b" must land on frames 4 and 6.
    path = [3, 0, 3, 0, 1, 0, 2, 0, 3]
    logp = np.full((len(path), 4), -8.0, dtype=np.float32)
    for t, k in enumerate(path):
        logp[t, k] = -0.01
    assert ctc_viterbi(logp, [1, 2], blank=0) == [(4, 4), (6, 6)]
    toks, frames = greedy(np.array(path), 0)
    assert list(toks) == [3, 3, 1, 2, 3] and list(frames) == [0, 2, 4, 6, 8]
    assert cer("abc", "abc") == 0 and cer("abcd", "abxd") == 0.25
