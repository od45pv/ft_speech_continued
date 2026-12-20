"""Configuration: defaults, optional TOML file, CLI overrides. No machine-specific paths."""
from __future__ import annotations

import dataclasses
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

USER_AGENT = "ftspeech-ext-pipeline/0.1 (academic research; python-urllib)"


@dataclass
class Config:
    data_dir: Path = Path("data")
    sessions: list[str] = field(default_factory=lambda: ["20261"])
    meetings: list[int] | None = None  # None = all meetings in the sessions
    # sources
    ftp_host: str = "oda.ft.dk"
    ftp_root: str = "/ODAXML/Referat/samling"
    referat_source: str = "ftp"  # "ftp" or "dir:/path/with/<session>/<file>.xml"
    rss_url: str = "https://mobiltv.ft.dk/feed/Salen"
    oda_api: str = "https://oda.ft.dk/api"
    # politeness
    request_delay: float = 1.0
    max_concurrent: int = 2  # hard-capped at 5 in net.py
    retries: int = 4
    # segmentation / alignment
    device: str = "cpu"
    model: str = "saattrupdan/wav2vec2-xls-r-300m-ftspeech"
    aligner: str = "ctc"
    margin_s: float = 30.0
    offset_search_s: float = 600.0
    offset_anchors: int = 24
    silence_split_s: float = 0.3
    target_utt_s: float = 5.0
    min_utt_s: float = 2.0
    max_utt_s: float = 60.0
    max_cer: float = 0.10
    chunk_s: float = 30.0
    threads: int = 0  # 0 = torch default
    # splits
    dev_frac: float = 0.05
    test_frac: float = 0.05
    split_salt: str = "ftspeech-ext-v1"
    ftspeech_heldout: Path | None = None  # TSV: speaker_id<TAB>dev|test
    # monitoring
    min_yield_ratio: float = 0.5

    # derived paths
    @property
    def raw(self) -> Path:
        return self.data_dir / "raw"

    @property
    def derived(self) -> Path:
        return self.data_dir / "derived"

    @property
    def releases(self) -> Path:
        return self.data_dir / "releases"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "state.sqlite"


def selected(cfg: "Config", mid: str) -> bool:
    """Is this meeting inside the --sessions / --meetings selection of the current run?"""
    session, _, nr = mid.partition("_M")
    return session in cfg.sessions and (not cfg.meetings or int(nr) in cfg.meetings)


def load_config(path: str | None = None, **overrides) -> Config:
    cfg = Config()
    path = path or os.environ.get("FTPIPE_CONFIG")
    if path is None and Path("ftpipe.toml").exists():
        path = "ftpipe.toml"
    values: dict = {}
    if path:
        with open(path, "rb") as fh:
            values.update(tomllib.load(fh))
    if os.environ.get("FTPIPE_DATA_DIR"):
        values["data_dir"] = os.environ["FTPIPE_DATA_DIR"]
    values.update({k: v for k, v in overrides.items() if v is not None})
    names = {f.name: f for f in dataclasses.fields(Config)}
    for key, val in values.items():
        if key not in names:
            raise KeyError(f"unknown config key: {key}")
        if key in ("data_dir", "ftspeech_heldout") and val is not None:
            val = Path(val)
        setattr(cfg, key, val)
    return cfg


def meeting_id(session: str, number: int) -> str:
    """FT Speech naming: <year><collection>_M<nnn>."""
    return f"{session}_M{int(number):03d}"
