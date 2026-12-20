"""ftpipe command line. `ftpipe update` runs every stage, doing only the work inputs require."""
from __future__ import annotations

import argparse
import json
import sys
import time

from . import net
from .config import load_config
from .state import State

STAGES = ["referat", "parse", "speakers", "audio", "emit", "align", "split", "release"]


def _run_stage(name: str, cfg, state, args) -> dict:
    if name == "referat":
        from .s1_fetch_referat import fetch_referat
        return fetch_referat(cfg, state, dry_run=args.dry_run)
    if name == "parse":
        from .s2_parse import parse_all
        return parse_all(cfg, state)
    if name == "speakers":
        from .s3_speakers import fetch_speakers
        return fetch_speakers(cfg, state, dry_run=args.dry_run, offline=args.offline)
    if name == "audio":
        from .s4_audio import fetch_audio
        return fetch_audio(cfg, state, dry_run=args.dry_run) if not args.offline else {"skipped": "offline"}
    if name == "emit":
        from .s5_align import emit_all
        return emit_all(cfg, state)
    if name == "align":
        from .s5_align import align_all
        return align_all(cfg, state)
    if name == "split":
        from .s6_splits import assign_splits
        return assign_splits(cfg, state)
    if name == "release":
        from .s7_release import build_release
        return build_release(cfg, state)
    raise ValueError(name)


def cmd_update(cfg, state, args) -> int:
    stages = args.stages.split(",") if args.stages else STAGES
    if args.until:
        stages = STAGES[: STAGES.index(args.until) + 1]
    if args.dry_run:  # a dry run only lists what the fetch stages would do
        stages = [s for s in stages if s in ("referat", "speakers", "audio")]
    report = {}
    for name in stages:
        t0 = time.time()
        report[name] = _run_stage(name, cfg, state, args)
        report[name]["seconds"] = round(time.time() - t0, 1)
        print(f"== {name}: {json.dumps(report[name], ensure_ascii=False, default=str)[:600]}", flush=True)
    if not args.dry_run and not args.no_checks:
        from .s8_checks import run_checks
        problems = run_checks(cfg, state)
        for p in problems:
            print(f"CHECK FAILED: {p}", file=sys.stderr)
        if problems:
            return 2
    return 0


def cmd_status(cfg, state, args) -> int:
    for kind in ("referat", "audio"):
        rows = state.raw_all(kind)
        print(f"raw/{kind}: {len(rows)} files, {sum(r['size'] for r in rows) / 1e6:.1f} MB")
    n = state.db.execute("SELECT COUNT(*) FROM raw_versions").fetchone()[0]
    print(f"superseded raw versions kept: {n}")
    for stage in ("parse", "wav", "emit", "offset", "align", "release"):
        print(f"{stage}: {len(state.artifacts(stage))} artifacts")
    print("speakers:", state.db.execute("SELECT COUNT(*) FROM speakers").fetchone()[0],
          "splits:", dict(state.db.execute("SELECT split, COUNT(*) FROM speaker_splits GROUP BY split").fetchall()))
    return 0


def cmd_manifest(cfg, state, args) -> int:
    for r in state.raw_all(args.kind):
        d = dict(r)
        d.pop("extra", None)
        print(json.dumps(d, ensure_ascii=False))
    return 0


def cmd_check(cfg, state, args) -> int:
    from .s8_checks import run_checks
    problems = run_checks(cfg, state)
    for p in problems:
        print(f"CHECK FAILED: {p}", file=sys.stderr)
    print("checks ok" if not problems else f"{len(problems)} problem(s)")
    return 2 if problems else 0


def cmd_stats(cfg, state, args) -> int:
    from .s7_release import stats
    print(json.dumps(stats(cfg, state), ensure_ascii=False, indent=1))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="ftpipe", description=__doc__)
    p.add_argument("--config", help="TOML config file (default: ./ftpipe.toml if present)")
    p.add_argument("--data-dir")
    p.add_argument("--sessions", help="comma separated, e.g. 20251,20252")
    p.add_argument("--meetings", help="comma separated meeting numbers (default: all)")
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--referat-source", help="'ftp' or 'dir:/path' (local mirror, used for tests and simulated updates)")
    p.add_argument("--max-cer", type=float)
    p.add_argument("--margin-s", type=float)
    p.add_argument("--threads", type=int)
    sub = p.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("update", help="run all stages incrementally")
    u.add_argument("--dry-run", action="store_true", help="only list what the fetch stages would download")
    u.add_argument("--stages", help=f"comma separated subset of {','.join(STAGES)}")
    u.add_argument("--until", choices=STAGES, help="stop after this stage")
    u.add_argument("--offline", action="store_true", help="no ODA / RSS requests (transcript source still used)")
    u.add_argument("--no-checks", action="store_true")
    sub.add_parser("status", help="what the state store holds")
    m = sub.add_parser("manifest", help="dump the raw-file manifest as JSONL")
    m.add_argument("kind", choices=["referat", "audio"], nargs="?", default="referat")
    sub.add_parser("check", help="run the sanity checks; exit code 2 on failure")
    sub.add_parser("stats", help="alignment statistics as JSON")
    args = p.parse_args(argv)
    cfg = load_config(
        args.config, data_dir=args.data_dir, device=args.device, referat_source=args.referat_source,
        max_cer=args.max_cer, margin_s=args.margin_s, threads=args.threads,
        sessions=args.sessions.split(",") if args.sessions else None,
        meetings=[int(x) for x in args.meetings.split(",")] if args.meetings else None,
    )
    net.configure(cfg.request_delay, cfg.max_concurrent, cfg.retries)
    state = State(cfg.db_path)
    return {"update": cmd_update, "status": cmd_status, "manifest": cmd_manifest, "check": cmd_check,
            "stats": cmd_stats}[args.cmd](cfg, state, args)


if __name__ == "__main__":
    sys.exit(main())
