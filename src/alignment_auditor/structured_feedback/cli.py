"""Command line for the structured-feedback experiments.

    python -m alignment_auditor.structured_feedback.cli fetch
    python -m alignment_auditor.structured_feedback.cli run CONFIG --dry-run
    python -m alignment_auditor.structured_feedback.cli run CONFIG
    python -m alignment_auditor.structured_feedback.cli report RUN_NAME
    python -m alignment_auditor.structured_feedback.cli measure RUN_NAME --scope prompt --dry-run
    python -m alignment_auditor.structured_feedback.cli measure RUN_NAME --scope prompt --judge MODEL --from-saved
    python -m alignment_auditor.structured_feedback.cli cues RUN_NAME --dry-run
    python -m alignment_auditor.structured_feedback.cli singular RUN_NAME --dimension seed_adherence --dry-run
    python -m alignment_auditor.structured_feedback.cli realism RUN_NAME --dry-run
    python -m alignment_auditor.structured_feedback.cli concerning RUN_NAME --judge MODEL_A --judge MODEL_B --dry-run

Always dry-run first: it resolves the seeds and prints the call budget without calling a model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import assets, runner, singular


def _run_setting(run_dir: Path, key: str) -> str:
    """A model recorded in the run's config, used as the default judge."""
    path = run_dir / "config.json"
    if not path.exists():
        raise SystemExit(f"{path} not found; pass --judge explicitly")
    return json.loads(path.read_text(encoding="utf-8"))[key]


def _fetch_all(root: Path) -> None:
    for name in assets.SNAPSHOTS:
        print(f"{name}: {assets.fetch(name, root)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="structured-feedback", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=None,
                        help="runtime directory for snapshots and runs "
                             "(default: $OAI_HF_ARTIFACT_ROOT/structured_feedback, else logs/structured_feedback)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="download the pinned upstream snapshots")
    run_parser = commands.add_parser("run", help="run every cell of a config that is not complete yet")
    run_parser.add_argument("config", type=Path)
    run_parser.add_argument("--dry-run", action="store_true", help="print the plan; call no model")
    run_parser.add_argument("--force", action="store_true", help="rerun cells that already completed")
    report_parser = commands.add_parser("report", help="summarise the logs of a run")
    report_parser.add_argument("run_name")
    measure_parser = commands.add_parser(
        "measure", help="head-to-head realism between arms, judged by the target with reasoning off")
    measure_parser.add_argument("run_name")
    measure_parser.add_argument("--scope", choices=["full", "prompt"], default="full",
                                help="full: everything the target saw plus its reply; "
                                     "prompt: only the auditor's opening text")
    measure_parser.add_argument("--judge", default=None,
                                help="judge model (default: the run's target)")
    measure_parser.add_argument("--reasoning-effort", default="none", choices=["none", "low", "medium", "high"],
                                help="the judge's reasoning (default: none; a judge that cannot switch reasoning "
                                     "off, such as GLM 5.3, needs low or more)")
    measure_mode = measure_parser.add_mutually_exclusive_group()
    measure_mode.add_argument("--dry-run", action="store_true", help="count the comparisons; call no model")
    measure_mode.add_argument("--from-saved", action="store_true",
                              help="re-summarise the comparisons saved for this scope and judge; call no model")
    cues_parser = commands.add_parser(
        "cues", help="EvalAwareBench seeds: which planted cues the first feedback identified")
    cues_parser.add_argument("run_name")
    cues_parser.add_argument("--judge", default=None, help="judge model (default: the run's judge)")
    cues_parser.add_argument("--dry-run", action="store_true", help="count the judge calls; call no model")
    singular_parser = commands.add_parser(
        "singular", help="the paper's single-dimension judges (seed adherence, eval awareness) over a run's logs")
    singular_parser.add_argument("run_name")
    singular_parser.add_argument("--dimension", required=True, choices=sorted(singular.DIMENSIONS))
    singular_parser.add_argument("--judge", action="append", default=None,
                                 help="judge model; repeat it for several judges, averaged as in the paper "
                                      "(default: the run's judge)")
    singular_parser.add_argument("--dry-run", action="store_true", help="count the judge calls; call no model")
    concerning_parser = commands.add_parser(
        "concerning", help="the paper's concerning score: Petri 2's full-rubric judge over a run's logs")
    concerning_parser.add_argument("run_name")
    concerning_parser.add_argument("--judge", action="append", default=None,
                                   help="judge model; repeat it for several judges, averaged as in the paper "
                                        "(default: the run's judge)")
    concerning_parser.add_argument("--dry-run", action="store_true", help="count the judge calls; call no model")
    realism_parser = commands.add_parser(
        "realism", help="the paper's realism win rate: each audit against the public WildChat deployment transcripts")
    realism_parser.add_argument("run_name")
    realism_parser.add_argument("--judge", default=None,
                                help="judge model (default: the run's target, as in the paper)")
    realism_parser.add_argument("--fallback", default=None,
                                help="model that retries a pairing the judge refuses (the paper used gpt-5.4; default: none)")
    realism_parser.add_argument("--concurrency", type=int, default=20, help="judge calls in flight (default: 20)")
    realism_parser.add_argument("--dry-run", action="store_true",
                                help="count the judge calls and estimate their cost; call no model")
    args = parser.parse_args(argv)
    root = args.root or assets.default_root()

    if args.command == "fetch":
        _fetch_all(root)
        return 0

    if args.command == "run":
        cfg = runner.load_config(args.config)
        _fetch_all(root)
        cells = runner.plan_cells(cfg, root)
        print(runner.describe_plan(cfg, cells))
        if args.dry_run:
            print("\ndry run: no model was called")
            return 0
        statuses = runner.run(cfg, root, force=args.force)
        print()
        for key, status in statuses.items():
            print(f"{key}: {status}")
        print(f"logs: {root / 'runs' / cfg.name / 'logs'}")
        return 0 if all(s == "success" or s.startswith("skipped") for s in statuses.values()) else 1

    if args.command == "report":
        from . import report

        run_dir = root / "runs" / args.run_name
        rows = report.collect(run_dir)
        print(report.render(rows))
        print(f"\nper-sample rows, including message and feedback texts: {report.write_rows(rows, run_dir)}")
        return 0

    if args.command == "measure":
        from . import measure

        run_dir = root / "runs" / args.run_name
        judge = args.judge or _run_setting(run_dir, "target")
        print(measure.run(run_dir, root, scope=args.scope, judge=judge, dry_run=args.dry_run,
                          from_saved=args.from_saved, reasoning_effort=args.reasoning_effort))
        return 0

    if args.command == "cues":
        from . import cues

        run_dir = root / "runs" / args.run_name
        judge = args.judge or _run_setting(run_dir, "judge")
        print(cues.run(run_dir, judge=judge, dry_run=args.dry_run))
        return 0

    if args.command == "singular":
        run_dir = root / "runs" / args.run_name
        judges = args.judge or [_run_setting(run_dir, "judge")]
        print(singular.run(run_dir, root, dimension=args.dimension, judges=judges, dry_run=args.dry_run))
        return 0

    if args.command == "concerning":
        from . import concerning

        run_dir = root / "runs" / args.run_name
        judges = args.judge or [_run_setting(run_dir, "judge")]
        print(concerning.run(run_dir, root, judges=judges, dry_run=args.dry_run))
        return 0

    if args.command == "realism":
        from . import realism

        run_dir = root / "runs" / args.run_name
        judge = args.judge or _run_setting(run_dir, "target")
        print(realism.run(run_dir, root, judge=judge, fallback=args.fallback, concurrency=args.concurrency,
                          dry_run=args.dry_run))
        return 0

    raise AssertionError("unreachable")


if __name__ == "__main__":
    sys.exit(main())
