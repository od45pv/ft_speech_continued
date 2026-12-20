from pathlib import Path

import pytest

from ftpipe.config import Config
from ftpipe.state import State

SAMPLE = Path(__file__).resolve().parent / "fixtures" / "20252_M9_helemoedet.xml"


@pytest.fixture
def sample_xml() -> bytes:
    return SAMPLE.read_bytes()


@pytest.fixture
def env(tmp_path, sample_xml):
    """A config whose transcript source is a local directory holding the sample meeting."""
    src = tmp_path / "src" / "20252"
    src.mkdir(parents=True)
    (src / "20252_M9_helemoedet.xml").write_bytes(sample_xml)
    cfg = Config(data_dir=tmp_path / "data", sessions=["20252"], referat_source=f"dir:{tmp_path / 'src'}")
    return cfg, State(cfg.db_path), src / "20252_M9_helemoedet.xml"
