import pytest

from ftpipe.s1_fetch_referat import UnknownStatus, edixistatus, status_label
from ftpipe.normalize import normalize, normalize_tokens, strip_parentheticals
from ftpipe.s2_parse import SchemaError, parse_meeting


def test_parse_sample(sample_xml):
    m = parse_meeting(sample_xml)
    assert m["meeting_id"] == "20252_M009"
    assert m["date"] == "2026-06-18"
    assert m["transcript_status"] == "preliminary"
    sp = m["speeches"]
    assert len(sp) == 683  # 684 TaleSegment minus the MødeSlut pseudo-speech
    first = sp[0]
    assert first["speaker_id"] == "FT102341" and first["role"] == "formand" and first["party"] == "DF"
    assert first["start_s"] == 2.0 and first["end_s"] == 41.0
    assert first["norm_words"][:3] == ["mødet", "er", "åbnet"]
    assert all(s["role"] != "MødeSlut" for s in sp)
    assert all(s["end_s"] >= s["start_s"] for s in sp)
    assert {s["role"] for s in sp} >= {"formand", "medlem", "minister"}


def test_norm_words_map_back_to_raw(sample_xml):
    sp = parse_meeting(sample_xml)["speeches"][2]
    assert len(sp["norm_words"]) == len(sp["norm_raw_index"])
    assert sp["norm_raw_index"] == sorted(sp["norm_raw_index"])
    assert max(sp["norm_raw_index"]) < len(sp["raw_tokens"])


def test_final_has_no_status_attribute(sample_xml):
    final = sample_xml.replace('edixistatus="Foreløbig" '.encode(), b"")
    assert edixistatus(final) == "" and parse_meeting(final)["transcript_status"] == "final"


def test_unknown_status_fails_loudly(sample_xml):
    odd = sample_xml.replace("Foreløbig".encode(), b"Kladde", 1)
    with pytest.raises(UnknownStatus):
        status_label(edixistatus(odd))
    with pytest.raises(UnknownStatus):
        parse_meeting(odd)


def test_schema_change_fails_loudly(sample_xml):
    with pytest.raises(SchemaError):
        parse_meeting(sample_xml.replace(b"MeetingNumber", b"MeetingNo"))
    with pytest.raises(SchemaError):
        parse_meeting(sample_xml.replace(b"<Tale>", b"<Speech>").replace(b"</Tale>", b"</Speech>"))


@pytest.mark.parametrize("raw,want", [
    ("Mødet er åbnet.", "mødet er åbnet"),
    ("Tak. (Munterhed). Værsgo.", "tak værsgo"),
    ("Det koster 3,5 mia. kr. og 12 pct.", "det koster tre komma fem milliarder kroner og tolv procent"),
    ("Den 18. juni 2026 kl. 10.30", "den attende juni to tusind og seksogtyve klokken ti tredive"),
    ("1. behandling af L 44", "første behandling af l fireogfyrre"),
    ("1.500.000 borgere, bl.a. i EU’s lande, f.eks. 400.", "en million fem hundrede tusind borgere blandt andet i eus lande for eksempel fire hundrede"),
    ("I 1995, jf. § 12, stk. 2", "i nitten hundrede og femoghalvfems jævnfør paragraf tolv stykke to"),
    ("hr. Engel-Schmidt siger m²", "hr engel schmidt siger m"),
])
def test_normalize(raw, want):
    assert normalize(raw) == want


def test_nested_parentheticals():
    assert strip_parentheticals("a (b (c) d) e").split() == ["a", "e"]


def test_only_model_alphabet():
    _, words, _ = normalize_tokens("Çà et là: Über 50 % – »citat« é!")
    assert set("".join(words)) <= set("abcdefghijklmnopqrstuvwxyzæøåé")
