"""Text normalisation in FT Speech style: lowercase, no punctuation, numbers, dates and abbreviations
expanded, parentheticals removed. `normalize_tokens` also returns the raw token index of each
normalised word, so a span of words can be mapped back to the raw text."""
from __future__ import annotations

import re
from functools import lru_cache

NORM_VERSION = "n4"
LETTERS = set("abcdefghijklmnopqrstuvwxyzæøåé")  # the model alphabet
FOLD = str.maketrans({"è": "e", "ê": "e", "ë": "e", "á": "a", "à": "a", "â": "a", "ä": "æ", "ö": "ø",
                      "ü": "y", "ó": "o", "ò": "o", "ô": "o", "í": "i", "ï": "i", "ú": "u", "ç": "c", "ñ": "n",
                      "’": "", "'": "", "´": "", "`": ""})
MONTHS = {"januar", "februar", "marts", "april", "maj", "juni", "juli", "august", "september", "oktober",
          "november", "december"}
ABBREV = {
    "bl.a.": "blandt andet", "f.eks.": "for eksempel", "fx": "for eksempel", "fx.": "for eksempel",
    "dvs.": "det vil sige", "d.v.s.": "det vil sige", "osv.": "og så videre", "o.s.v.": "og så videre",
    "m.v.": "med videre", "m.m.": "med mere", "m.fl.": "med flere", "o.l.": "og lignende", "o.lign.": "og lignende",
    "lign.": "lignende", "pct.": "procent", "pct": "procent", "kr.": "kroner", "kr": "kroner",
    "mio.": "millioner", "mia.": "milliarder", "ca.": "cirka", "nr.": "nummer", "jf.": "jævnfør",
    "evt.": "eventuelt", "kl.": "klokken", "stk.": "stykke", "pr.": "per", "inkl.": "inklusive",
    "ekskl.": "eksklusive", "vedr.": "vedrørende", "hhv.": "henholdsvis", "bl.": "blandt", "tlf.": "telefon",
    "mht.": "med hensyn til", "pga.": "på grund af", "ift.": "i forhold til", "ifm.": "i forbindelse med",
    "ifølge": "ifølge", "f.": "for", "s.": "side", "t.": "til", "st.": "store", "dr.": "doktor",
    "hr.": "hr", "§": "paragraf", "%": "procent", "&": "og", "km": "kilometer", "kg": "kilo", "m.": "med",
    "co2": "co to", "co2-": "co to",
}
PAREN = re.compile(r"\([^()]*\)")
EDGE = ".,;:!?\"“”»«…–—-()[]/"


def strip_parentheticals(text: str) -> str:
    """Drop parenthetical remarks (nested too): they are editorial, not spoken."""
    prev = None
    while prev != text:
        prev = text
        text = PAREN.sub(" ", text)
    return text.replace("(", " ").replace(")", " ")


@lru_cache(maxsize=20000)
def _num(n: int, kind: str = "cardinal") -> str:
    from num2words import num2words

    if kind == "year" and 1100 <= n <= 1999:
        hundreds, rest = divmod(n, 100)
        out = num2words(hundreds, lang="da") + " hundrede"
        return out + (" og " + _fix_num(num2words(rest, lang="da")) if rest else "")
    try:
        out = num2words(n, lang="da", to="ordinal" if kind == "ordinal" else "cardinal")
    except Exception:
        out = num2words(n, lang="da")
    return _fix_num(out)


def _fix_num(s: str) -> str:
    """num2words(da) glues 'firehundrede' / 'totusinde' and says 'en millioner'; write them as spoken."""
    if s.endswith("ende") and "tusind" in s:  # large ordinals: leave alone
        return s
    s = re.sub(r"(hundrede|tusinde|tusind)", r" \1 ", s)
    s = re.sub(r"\btusinde\b", "tusind", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.replace("en millioner", "en million").replace("en milliarder", "en milliard").replace("tredivete", "tredivte")


def _clean_word(w: str) -> list[str]:
    w = "".join(c for c in w.lower().translate(FOLD) if c.isascii() or not c.isdigit())
    out, cur = [], []
    for ch in w:
        if ch in LETTERS:
            cur.append(ch)
        elif ch.isdigit():
            if cur and not cur[-1].isdigit():
                out.append("".join(cur)); cur = []
            cur.append(ch)
        else:
            if cur:
                out.append("".join(cur)); cur = []
        if len(cur) > 1 and cur[-1] in LETTERS and cur[-2].isdigit():
            out.append("".join(cur[:-1])); cur = [cur[-1]]
    if cur:
        out.append("".join(cur))
    words = []
    for piece in out:
        words.extend(_num(int(piece)).split() if piece.isdigit() else [piece])
    return words


def _expand(tok: str, prev: str, nxt: str) -> list[str]:
    low = tok.lower().strip("\"“”»«")
    core = low.rstrip(",;:!?")
    if core in ABBREV:
        return ABBREV[core].split()
    if core.rstrip(".") + "." in ABBREV and core.endswith("."):
        return ABBREV[core.rstrip(".") + "."].split()
    bare = core.strip(EDGE)
    # clock time after "kl."
    m = re.fullmatch(r"(\d{1,2})[.:](\d{2})", bare)
    if m and prev.lower().rstrip(".") in ("kl", "klokken"):
        h, mi = int(m.group(1)), int(m.group(2))
        return _num(h).split() + (_num(mi).split() if mi else [])
    # thousands separators: 1.000.000
    if re.fullmatch(r"\d{1,3}(\.\d{3})+", bare):
        return _num(int(bare.replace(".", ""))).split()
    m = re.fullmatch(r"(\d{1,3}(?:\.\d{3})*|\d+),(\d+)", bare)
    if m:
        return _num(int(m.group(1).replace(".", ""))).split() + ["komma"] + _num(int(m.group(2))).split()
    m = re.fullmatch(r"(\d+)\.?", core.lstrip(EDGE))
    if m:
        n = int(m.group(1))
        nxt_core = nxt.strip(EDGE)
        # "18. juni", "1. behandling": a digit+dot followed by a lower-case word is an ordinal
        if core.endswith(".") and nxt_core[:1].islower() and n <= 1000:
            return _num(n, "ordinal").split()
        if 1100 <= n <= 1999 and len(m.group(1)) == 4:
            return _num(n, "year").split()
        return _num(n).split()
    m = re.fullmatch(r"(\d+)(-årige?|-årig|-års|-tallet|erne)", bare)
    if m:
        return _num(int(m.group(1))).split() + _clean_word(m.group(2))
    return _clean_word(bare)


def normalize_tokens(raw: str) -> tuple[list[str], list[str], list[int]]:
    """Return (raw_tokens, norm_words, raw_index_per_norm_word)."""
    raw_tokens = strip_parentheticals(raw).split()
    words, index = [], []
    for i, tok in enumerate(raw_tokens):
        prev = raw_tokens[i - 1] if i else ""
        nxt = raw_tokens[i + 1] if i + 1 < len(raw_tokens) else ""
        for w in _expand(tok, prev, nxt):
            if w:
                words.append(w)
                index.append(i)
    return raw_tokens, words, index


def normalize(raw: str) -> str:
    return " ".join(normalize_tokens(raw)[1])
