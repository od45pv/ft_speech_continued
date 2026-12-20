# ft_speech_continued

`ftpipe` continues the FT Speech corpus (Kirkedal et al., 2020) with newer meetings of the Danish
parliament, the Folketing. It fetches transcripts, speaker records and audio, aligns each speech
to the audio, and writes versioned releases of 2–60 s utterances with speaker metadata and
speaker-disjoint train, dev and test sets. Running it again only processes what is new or changed.

## Requirements

- Python 3.12 (uv fetches it if needed) and [uv](https://docs.astral.sh/uv/)
- `ffmpeg` on PATH, for converting the audio
- The alignment model runs on CPU, but a GPU is much faster for a first build of a whole session.

## Install and run

Install with the CPU or the CUDA build of PyTorch (`uv sync` alone installs only fetch and parse):

```bash
uv sync --extra cpu     # or: uv sync --extra cuda
```

See what would be downloaded for one session, then run all stages for a few meetings or the whole session:

```bash
uv run ftpipe --sessions 20251 update --dry-run
uv run ftpipe --sessions 20251 --meetings 2,14,18 update
uv run ftpipe --sessions 20251 update
```

Use a local folder of transcript XML (`<folder>/<session>/<file>.xml`) instead of FTP, and make no
requests to the ODA API or the podcast feed (the audio stage is then skipped):

```bash
uv run ftpipe --referat-source dir:/path/to/xml --sessions 20251 update --offline
```

Run the checks, show the state, and run the tests (the tests need no network):

```bash
uv run ftpipe check     # exit code 2 if a check fails
uv run ftpipe status
uv run pytest
```

Other options are listed by `uv run ftpipe --help` and `uv run ftpipe update --help`. Defaults are
in `src/ftpipe/config.py` and can be overridden by a TOML file (`--config`, `FTPIPE_CONFIG` or
`./ftpipe.toml`) or by `FTPIPE_DATA_DIR`.

## Stages

| Stage | What it does |
|---|---|
| s1 Fetch | Downloads transcript XML from `oda.ft.dk` over FTP and keeps old versions of changed files. |
| s2 Parse | Splits each transcript into speeches with speaker, times, raw and normalised text. |
| s3 Speakers | Builds the speaker table from the transcripts and the ODA actor API. |
| s4 Audio | Finds each meeting in the podcast RSS feed, downloads the MP3, converts it to 16 kHz mono WAV. |
| s5 Align | Emit: runs `saattrupdan/wav2vec2-xls-r-300m-ftspeech` once per meeting. Offset: finds the shift between audio and transcript times. Align: forced alignment per speech, cut into candidate utterances. |
| s6 Splits | Assigns each new speaker to train, dev or test. An assignment never changes. |
| s7 Release | Keeps utterances under the CER limit (default 0.10), cuts the audio and writes a release. |
| s8 Checks | Sanity checks run at the end of `update`. |

## Output

Everything is written under `data/` (or `--data-dir`): raw downloads in `raw/`, intermediate
files in `derived/`, and the state in `state.sqlite`. A new release is written to
`releases/vNNNN/` only when its content differs from the previous one. It holds `train/`, `dev/`
and `test/`, each with a `metadata.csv` and one WAV file per utterance, plus a `CHANGELOG.md` and a `README.md`.

## Status and limits

- Tested on a pilot of four meetings from session 20251.
- The podcast feed only has audio back to November 2024.
- Splits are assigned per speaker ID from the transcripts.
- See the accompanying report, "FT Speech Continued: An Incremental, Speaker-Annotated Pipeline for
  Folketing Meetings", for method, results and limitations.

## Data and licence

The code is released under the MIT licence (see `LICENSE`). Transcripts, speaker records and audio
belong to the Folketing. Credit the Folketing as the source when you use the data.

FT Speech: Andreas Kirkedal, Marija Stepanović and Barbara Plank. "FT Speech: Danish Parliament
Speech Corpus". Interspeech 2020.
