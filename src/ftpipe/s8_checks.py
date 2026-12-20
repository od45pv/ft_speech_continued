"""Stage 8: checks on a finished run; any problem makes `ftpipe update` exit non-zero."""
from __future__ import annotations

import statistics

from .config import Config
from .state import State


def run_checks(cfg: Config, state: State) -> list[str]:
    problems = []
    speech_s = {a["key"]: a["meta"].get("speech_s", 0) for a in state.artifacts("parse")}
    for art in state.artifacts("offset"):
        # meetings under 10 min of speech are procedural; no anchor matches, so skip them
        if not art["meta"].get("ok") and speech_s.get(art["key"], 0) > 600:
            problems.append(f"{art['key']}: audio/XML offset could not be estimated (wrong audio matched, or audio damaged?)")
    try:
        from .s7_release import collect

        _, pm = collect(cfg, state)
    except Exception as e:  # nothing aligned yet
        pm = {}
        if state.artifacts("align"):
            problems.append(f"could not collect utterances: {e}")
    ratios = {m: c["kept_s"] / c["cand_s"] for m, c in pm.items() if c["cand_s"] > 600}
    if len(ratios) >= 4:
        med = statistics.median(ratios.values())
        for m, r in ratios.items():
            if r < cfg.min_yield_ratio * med:
                problems.append(f"{m}: alignment yield {r:.2f} is below {cfg.min_yield_ratio:.0%} of the median {med:.2f}")
    return problems
