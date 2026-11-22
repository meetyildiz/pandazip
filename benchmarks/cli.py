"""Command-line interface for the pandazip benchmark harness."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from .datasets import list_datasets, select_datasets
from .report import build_meta, write_reports
from .runner import CONFIG_PRESETS, RunConfig, run_all


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks",
        description=(
            "Evaluate pandazip on scikit-learn, synthetic, and popular "
            "real-world toy datasets."
        ),
    )
    parser.add_argument(
        "--datasets",
        default="all",
        help="Comma-separated dataset names, or 'all' (default: all).",
    )
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="Exclude real-world datasets and use only built-in/synthetic data.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Do not download datasets; use only built-in or cached data.",
    )
    parser.add_argument(
        "--list-datasets",
        action="store_true",
        help="List available datasets and exit.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/results"),
        help="Directory for report.md, results.json, results.csv, and plots.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of measured timing repetitions (default: 3).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Number of warmup timing repetitions (default: 1).",
    )
    parser.add_argument(
        "--cv",
        type=int,
        default=3,
        help="Cross-validation folds for downstream evaluation (default: 3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling and model evaluation (default: 42).",
    )
    parser.add_argument(
        "--no-parallel",
        action="store_true",
        help="Run pandazip serially instead of using joblib.",
    )
    parser.add_argument(
        "--compare-execution",
        action="store_true",
        help="Run both parallel and serial modes for timing comparison.",
    )
    parser.add_argument(
        "--no-downstream",
        action="store_true",
        help="Skip downstream model evaluation.",
    )
    parser.add_argument(
        "--no-transform-check",
        action="store_true",
        help="Skip the held-out transform and unseen-category checks.",
    )
    parser.add_argument(
        "--configs",
        default="default",
        help=(
            "Comma-separated config presets: default, pandas_int, "
            "no_category (default: default)."
        ),
    )
    parser.add_argument(
        "--plots",
        action="store_true",
        help="Generate PNG charts (requires matplotlib).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero when an unexpected dataset failure occurs.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-dataset progress output.",
    )
    return parser


def _print_datasets() -> None:
    print(
        f"{'Name':<22} {'Tier':<11} {'Task':<15} {'Target':<16} Notes"
    )
    print("-" * 110)
    for item in list_datasets():
        notes = item.get("notes") or ""
        if item.get("known_issue"):
            notes = f"{notes} [known issue]".strip()
        print(
            f"{item['name']:<22} {item['tier']:<11} {item['task']:<15} "
            f"{str(item.get('target') or '—'):<16} {notes}"
        )


def _parse_csv_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_datasets:
        _print_datasets()
        return 0

    dataset_names = _parse_csv_list(args.datasets)
    if not dataset_names:
        parser.error("--datasets must contain at least one dataset name")

    config_names = _parse_csv_list(args.configs)
    if not config_names:
        parser.error("--configs must contain at least one preset name")
    unknown_configs = [
        name for name in config_names if name not in CONFIG_PRESETS
    ]
    if unknown_configs:
        parser.error(
            "unknown config preset(s): "
            + ", ".join(unknown_configs)
            + f"; available: {', '.join(CONFIG_PRESETS)}"
        )

    try:
        selected = select_datasets(
            dataset_names,
            core_only=args.core_only,
        )
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))

    try:
        config = RunConfig(
            repeats=args.repeats,
            warmup=args.warmup,
            cv=args.cv,
            seed=args.seed,
            parallel=not args.no_parallel,
            compare_execution=args.compare_execution,
            downstream=not args.no_downstream,
            transform_check=not args.no_transform_check,
            offline=args.offline,
            configs=tuple(config_names),
            quiet=args.quiet,
        )
    except ValueError as exc:
        parser.error(str(exc))

    results = run_all(selected, config)
    meta = build_meta(
        config,
        dataset_count=len(selected),
        dataset_names=[spec.name for spec in selected],
    )
    paths = write_reports(
        results,
        meta,
        args.output_dir,
        plots=args.plots,
    )

    counts = Counter(result.get("status") for result in results)
    print()
    print(f"Results written to {args.output_dir}:")
    for name in ("markdown", "json", "csv"):
        print(f"  {name}: {paths[name]}")
    for plot_path in paths.get("plots", []) or []:
        print(f"  plot: {plot_path}")
    print(
        "Summary: "
        f"{len(results)} result(s) | "
        f"ok: {counts.get('ok', 0)} | "
        f"known issues: {counts.get('known_issue', 0)} | "
        f"failed: {counts.get('failed', 0)} | "
        f"skipped: {counts.get('skipped', 0)}"
    )

    if args.strict and counts.get("failed", 0):
        return 1
    return 0
