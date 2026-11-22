"""Report generation for the pandazip benchmark harness."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import math
import os
import platform
import statistics
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .runner import RunConfig


CSV_FIELDS = [
    "dataset",
    "tier",
    "task",
    "target",
    "rows",
    "cols",
    "config",
    "mode",
    "before_deep_bytes",
    "after_deep_bytes",
    "before_shallow_bytes",
    "after_shallow_bytes",
    "ratio_deep",
    "reduction_pct",
    "fit_median_s",
    "transform_median_s",
    "exact_columns",
    "lossy_columns",
    "semantic_change_columns",
    "error_columns",
    "max_abs_error",
    "max_rel_error",
    "changed_values",
    "roundtrip_equal",
    "nan_preserved",
    "transform_status",
    "unseen_category_checked",
    "unseen_becomes_nan",
    "ml_status",
    "ml_metric",
    "ml_original",
    "ml_compressed",
    "ml_delta",
    "status",
    "error_type",
    "error_message",
    "notes",
]


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"
    except Exception:
        return "unknown"


def _git_commit() -> str:
    repository = Path(__file__).resolve().parent.parent
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repository,
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return "unknown"
    return completed.stdout.strip() or "unknown"


def build_meta(
    config: RunConfig,
    *,
    dataset_count: int,
    dataset_names: Sequence[str] | None = None,
) -> dict:
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "benchmark_version": _package_version("pandazip"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "git_commit": _git_commit(),
        "versions": {
            "pandazip": _package_version("pandazip"),
            "pandas": _package_version("pandas"),
            "numpy": _package_version("numpy"),
            "scikit-learn": _package_version("scikit-learn"),
            "joblib": _package_version("joblib"),
            "seaborn": _package_version("seaborn"),
            "matplotlib": _package_version("matplotlib"),
        },
        "run_config": asdict(config),
        "dataset_count": dataset_count,
        "dataset_names": list(dataset_names) if dataset_names is not None else [],
    }


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


def _sanitize_for_json(value):
    if isinstance(value, dict):
        return {str(key): _sanitize_for_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_sanitize_for_json(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _sanitize_for_json(value.tolist())
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    if value is pd.NA:
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def write_json(results: Sequence[dict], meta: dict, path: Path) -> None:
    payload = _sanitize_for_json({"meta": meta, "results": list(results)})
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


def _flatten_result(result: dict) -> dict:
    memory = result.get("memory") or {}
    timing = result.get("timing") or {}
    fit = timing.get("fit") or {}
    transform = timing.get("transform") or {}
    fidelity = result.get("fidelity") or {}
    transform_check = result.get("transform") or {}
    downstream = result.get("downstream") or {}
    notes = result.get("notes") or []

    return {
        "dataset": result.get("dataset"),
        "tier": result.get("tier"),
        "task": result.get("task"),
        "target": result.get("target"),
        "rows": result.get("rows"),
        "cols": result.get("cols"),
        "config": result.get("config"),
        "mode": result.get("mode"),
        "before_deep_bytes": memory.get("before_deep"),
        "after_deep_bytes": memory.get("after_deep"),
        "before_shallow_bytes": memory.get("before_shallow"),
        "after_shallow_bytes": memory.get("after_shallow"),
        "ratio_deep": memory.get("ratio_deep"),
        "reduction_pct": memory.get("reduction_pct"),
        "fit_median_s": fit.get("median"),
        "transform_median_s": transform.get("median"),
        "exact_columns": len(fidelity.get("exact_columns") or []),
        "lossy_columns": len(fidelity.get("lossy_columns") or []),
        "semantic_change_columns": len(
            fidelity.get("semantic_change_columns") or []
        ),
        "error_columns": len(fidelity.get("error_columns") or []),
        "max_abs_error": fidelity.get("max_abs_error"),
        "max_rel_error": fidelity.get("max_rel_error"),
        "changed_values": fidelity.get("changed_values"),
        "roundtrip_equal": fidelity.get("roundtrip_equal"),
        "nan_preserved": fidelity.get("nan_preserved"),
        "transform_status": transform_check.get("status"),
        "unseen_category_checked": transform_check.get(
            "unseen_category_checked"
        ),
        "unseen_becomes_nan": transform_check.get("unseen_becomes_nan"),
        "ml_status": downstream.get("status"),
        "ml_metric": downstream.get("metric"),
        "ml_original": downstream.get("original"),
        "ml_compressed": downstream.get("compressed"),
        "ml_delta": downstream.get("delta"),
        "status": result.get("status"),
        "error_type": result.get("error_type"),
        "error_message": result.get("error_message"),
        "notes": "; ".join(str(note) for note in notes),
    }


def write_csv(results: Sequence[dict], path: Path) -> None:
    rows = [_flatten_result(result) for result in results]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=CSV_FIELDS, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Markdown formatting helpers
# ---------------------------------------------------------------------------


def _fmt_bytes(value) -> str:
    if value is None:
        return "—"
    value = float(value)
    units = ["B", "KB", "MB", "GB", "TB"]
    for unit in units:
        if abs(value) < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{value:.0f} B"
            return f"{value:.2f} {unit}"
        value /= 1024
    return "—"


def _fmt_ratio(value) -> str:
    if value is None:
        return "—"
    return f"{float(value):.2f}×"


def _fmt_pct(value) -> str:
    if value is None:
        return "—"
    return f"{float(value):.1f}%"


def _fmt_seconds(value) -> str:
    if value is None:
        return "—"
    value = float(value)
    if value < 1:
        return f"{value * 1000:.1f} ms"
    return f"{value:.2f} s"


def _fmt_delta(value) -> str:
    if value is None:
        return "—"
    return f"{float(value):+.4f}"


def _fmt_metric(value) -> str:
    if value is None:
        return "—"
    return f"{float(value):.4f}"


def _md_escape(value) -> str:
    if value is None:
        return "—"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _status_label(status) -> str:
    return {
        "ok": "ok",
        "known_issue": "known issue",
        "failed": "failed",
        "skipped": "skipped",
    }.get(status, str(status))


def _primary_results(results: Sequence[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for result in results:
        grouped.setdefault(result["dataset"], []).append(result)

    primary = []
    for rows in grouped.values():
        selected = None
        for result in rows:
            if (
                result.get("config") == "default"
                and result.get("mode") == "parallel"
            ):
                selected = result
                break
        if selected is None:
            for result in rows:
                if result.get("config") == "default":
                    selected = result
                    break
        if selected is None:
            selected = rows[0]
        primary.append(selected)
    return primary


def _dtype_changes(result: dict) -> list[tuple[tuple[str, str], int]]:
    fidelity = result.get("fidelity") or {}
    groups: dict[tuple[str, str], int] = {}
    for column in fidelity.get("columns") or []:
        before = column.get("dtype_before")
        after = column.get("dtype_after")
        if before is None or after is None or before == after:
            continue
        groups[(before, after)] = groups.get((before, after), 0) + 1
    return sorted(groups.items(), key=lambda item: (-item[1], item[0]))


def _list_columns(names: Sequence[str], limit: int = 6) -> str:
    if not names:
        return "none"
    shown = ", ".join(f"`{_md_escape(name)}`" for name in names[:limit])
    if len(names) > limit:
        shown += f", … (+{len(names) - limit} more)"
    return shown


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def _summary_table(results: Sequence[dict]) -> list[str]:
    lines = [
        "| Dataset | Config | Mode | Tier | Rows × Cols | Deep before | Deep after | Ratio | Reduction | Fit | ML Δ | Status |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for result in results:
        memory = result.get("memory") or {}
        timing = result.get("timing") or {}
        fit = timing.get("fit") or {}
        downstream = result.get("downstream") or {}
        rows_cols = (
            f"{result['rows']} × {result['cols']}"
            if result.get("rows") is not None
            else "—"
        )
        ml_delta = (
            _fmt_delta(downstream.get("delta"))
            if downstream.get("status") == "ok"
            else "—"
        )
        lines.append(
            "| {dataset} | {config} | {mode} | {tier} | {rows_cols} | "
            "{before} | {after} | {ratio} | {reduction} | {fit} | "
            "{ml_delta} | {status} |".format(
                dataset=_md_escape(result.get("dataset")),
                config=_md_escape(result.get("config") or "—"),
                mode=_md_escape(result.get("mode") or "—"),
                tier=_md_escape(result.get("tier")),
                rows_cols=rows_cols,
                before=_fmt_bytes(memory.get("before_deep")),
                after=_fmt_bytes(memory.get("after_deep")),
                ratio=_fmt_ratio(memory.get("ratio_deep")),
                reduction=_fmt_pct(memory.get("reduction_pct")),
                fit=_fmt_seconds(fit.get("median")),
                ml_delta=ml_delta,
                status=_status_label(result.get("status")),
            )
        )
    return lines


def _key_findings(results: Sequence[dict]) -> list[str]:
    lines = []
    successful = [result for result in results if result.get("status") == "ok"]
    primary = _primary_results(successful)

    ratio_rows = [
        result
        for result in primary
        if (result.get("memory") or {}).get("ratio_deep") is not None
    ]
    if ratio_rows:
        ratios = [
            result["memory"]["ratio_deep"] for result in ratio_rows
        ]
        median_ratio = statistics.median(ratios)
        best = max(ratio_rows, key=lambda result: result["memory"]["ratio_deep"])
        worst = min(ratio_rows, key=lambda result: result["memory"]["ratio_deep"])
        lines.append(
            f"- Median deep-memory compression across {len(ratio_rows)} "
            f"datasets: **{_fmt_ratio(median_ratio)}**."
        )
        lines.append(
            f"- Best compression: **{best['dataset']}** "
            f"({_fmt_ratio(best['memory']['ratio_deep'])}); "
            f"weakest: **{worst['dataset']}** "
            f"({_fmt_ratio(worst['memory']['ratio_deep'])})."
        )
    else:
        lines.append("- No successful memory measurements.")

    ml_rows = [
        result
        for result in primary
        if (result.get("downstream") or {}).get("status") == "ok"
    ]
    if ml_rows:
        worst_ml = min(ml_rows, key=lambda result: result["downstream"]["delta"])
        best_ml = max(ml_rows, key=lambda result: result["downstream"]["delta"])
        lines.append(
            f"- Largest downstream metric drop: **{worst_ml['dataset']}** "
            f"({_fmt_delta(worst_ml['downstream']['delta'])} "
            f"{worst_ml['downstream']['metric']})."
        )
        lines.append(
            f"- Best downstream change: **{best_ml['dataset']}** "
            f"({_fmt_delta(best_ml['downstream']['delta'])} "
            f"{best_ml['downstream']['metric']})."
        )
    else:
        lines.append("- No downstream model results.")

    lossy = sum(
        len((result.get("fidelity") or {}).get("lossy_columns") or [])
        for result in primary
    )
    semantic = sum(
        len(
            (result.get("fidelity") or {}).get("semantic_change_columns")
            or []
        )
        for result in primary
    )
    lines.append(
        f"- Columns with value loss: **{lossy}**; columns with semantic "
        f"changes: **{semantic}** (across primary results)."
    )

    semantic_details = []
    for result in primary:
        names = (result.get("fidelity") or {}).get(
            "semantic_change_columns"
        ) or []
        if names:
            semantic_details.append(
                f"{result['dataset']}: {_list_columns(names)}"
            )
    if semantic_details:
        lines.append(
            "- Semantic changes: " + "; ".join(semantic_details) + "."
        )

    known = [result for result in results if result.get("status") == "known_issue"]
    failed = [result for result in results if result.get("status") == "failed"]
    skipped = [result for result in results if result.get("status") == "skipped"]
    lines.append(
        f"- Results: {len(successful)} ok, {len(known)} known issue(s), "
        f"{len(failed)} failed, {len(skipped)} skipped."
    )
    for result in known:
        lines.append(
            f"  - Known issue: **{result['dataset']}** — "
            f"{_md_escape(result.get('error_message'))}"
        )
    for result in failed:
        lines.append(
            f"  - Failed: **{result['dataset']}** — "
            f"{_md_escape(result.get('error_message'))}"
        )
    for result in skipped:
        lines.append(
            f"  - Skipped: **{result['dataset']}** — "
            f"{_md_escape(result.get('error_message'))}"
        )

    return lines


def _result_details(result: dict) -> list[str]:
    lines = []
    status = _status_label(result.get("status"))
    config = result.get("config") or "—"
    mode = result.get("mode") or "—"
    lines.append(f"#### `{config}` / {mode} — {status}")
    lines.append("")

    if result.get("error_message"):
        lines.append(
            f"- Error: `{_md_escape(result.get('error_type'))}` — "
            f"{_md_escape(result.get('error_message'))}"
        )
        lines.append("")

    memory = result.get("memory") or {}
    if memory:
        lines.append(
            "- Memory: deep "
            f"{_fmt_bytes(memory.get('before_deep'))} → "
            f"{_fmt_bytes(memory.get('after_deep'))} "
            f"({_fmt_ratio(memory.get('ratio_deep'))}, "
            f"{_fmt_pct(memory.get('reduction_pct'))} reduction); "
            "shallow "
            f"{_fmt_bytes(memory.get('before_shallow'))} → "
            f"{_fmt_bytes(memory.get('after_shallow'))}."
        )

    timing = result.get("timing") or {}
    fit = timing.get("fit") or {}
    transform_timing = timing.get("transform") or {}
    if fit or transform_timing:
        lines.append(
            f"- Timing: fit {_fmt_seconds(fit.get('median'))} median; "
            f"transform {_fmt_seconds(transform_timing.get('median'))} median."
        )

    changes = _dtype_changes(result)
    if changes:
        formatted = ", ".join(
            f"`{_md_escape(before)}` → `{_md_escape(after)}` ({count})"
            for (before, after), count in changes
        )
        lines.append(f"- Dtype changes: {formatted}.")
    elif result.get("status") == "ok":
        lines.append("- Dtype changes: none.")

    fidelity = result.get("fidelity") or {}
    if fidelity:
        lines.append(
            "- Fidelity: "
            f"roundtrip equal: {'yes' if fidelity.get('roundtrip_equal') else 'no'}; "
            f"NaN preserved: {'yes' if fidelity.get('nan_preserved') else 'no'}; "
            f"exact columns: {len(fidelity.get('exact_columns') or [])}; "
            f"lossy columns: {len(fidelity.get('lossy_columns') or [])}; "
            f"semantic changes: "
            f"{len(fidelity.get('semantic_change_columns') or [])}; "
            f"max abs error: {_fmt_metric(fidelity.get('max_abs_error'))}; "
            f"max rel error: {_fmt_metric(fidelity.get('max_rel_error'))}."
        )
        if fidelity.get("lossy_columns"):
            lines.append(
                "- Lossy columns: "
                + _list_columns(fidelity["lossy_columns"])
                + "."
            )
        if fidelity.get("semantic_change_columns"):
            lines.append(
                "- Semantic-change columns: "
                + _list_columns(fidelity["semantic_change_columns"])
                + "."
            )
        if fidelity.get("roundtrip_error"):
            lines.append(
                "- Roundtrip note: "
                + _md_escape(fidelity["roundtrip_error"])
                + "."
            )

    transform_check = result.get("transform") or {}
    if transform_check:
        details = [
            f"status: {_status_label(transform_check.get('status'))}",
            f"sample rows: {transform_check.get('sample_rows', '—')}",
            f"dtype mismatches: {len(transform_check.get('dtype_mismatches') or [])}",
        ]
        if transform_check.get("unseen_category_checked"):
            details.append(
                "unseen category → NaN: "
                f"{'yes' if transform_check.get('unseen_becomes_nan') else 'no'} "
                f"(`{_md_escape(transform_check.get('unseen_category_column'))}`)"
            )
        lines.append("- Transform check: " + "; ".join(details) + ".")
        for mismatch in transform_check.get("dtype_mismatches") or []:
            lines.append(
                f"  - `{_md_escape(mismatch.get('column'))}`: expected "
                f"`{_md_escape(mismatch.get('expected'))}`, got "
                f"`{_md_escape(mismatch.get('actual'))}`."
            )

    downstream = result.get("downstream") or {}
    if downstream.get("status") == "ok":
        lines.append(
            "- Downstream: "
            f"{downstream.get('metric')} "
            f"{_fmt_metric(downstream.get('original'))} → "
            f"{_fmt_metric(downstream.get('compressed'))} "
            f"(Δ {_fmt_delta(downstream.get('delta'))}); "
            f"{downstream.get('secondary_metric')} "
            f"{_fmt_metric(downstream.get('secondary_original'))} → "
            f"{_fmt_metric(downstream.get('secondary_compressed'))} "
            f"(Δ {_fmt_delta(downstream.get('secondary_delta'))}); "
            f"{downstream.get('cv')}-fold CV, "
            f"{downstream.get('n_samples')} rows."
        )
    elif downstream:
        lines.append(
            "- Downstream: "
            f"{_status_label(downstream.get('status'))}"
            + (
                f" — {_md_escape(downstream.get('reason'))}"
                if downstream.get("reason")
                else ""
            )
            + "."
        )

    for note in result.get("notes") or []:
        lines.append(f"- Note: {_md_escape(note)}")
    lines.append("")
    return lines


def _dataset_details(results: Sequence[dict]) -> list[str]:
    grouped: dict[str, list[dict]] = {}
    for result in results:
        grouped.setdefault(result["dataset"], []).append(result)

    lines = []
    for dataset, rows in grouped.items():
        first = rows[0]
        lines.append(f"### {dataset}")
        lines.append("")
        lines.append(
            f"- Tier: `{_md_escape(first.get('tier'))}`; "
            f"task: `{_md_escape(first.get('task'))}`; "
            f"target: `{_md_escape(first.get('target'))}`; "
            f"rows × cols: "
            f"{first.get('rows') if first.get('rows') is not None else '—'} × "
            f"{first.get('cols') if first.get('cols') is not None else '—'}."
        )
        if first.get("known_issue"):
            lines.append(
                f"- Known issue: {_md_escape(first['known_issue'])}."
            )
        lines.append("")
        for result in rows:
            lines.extend(_result_details(result))
    return lines


def write_markdown(results: Sequence[dict], meta: dict, path: Path) -> None:
    lines = [
        "# Pandazip benchmark report",
        "",
        f"Generated: {meta.get('timestamp')}  ",
        f"Git commit: `{meta.get('git_commit')}`  ",
        f"Datasets: {meta.get('dataset_count')}",
        "",
        "## Environment",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Python | `{meta.get('python')}` |",
        f"| Platform | `{meta.get('platform')}` |",
        f"| CPU count | {meta.get('cpu_count')} |",
    ]
    versions = meta.get("versions") or {}
    for name in (
        "pandazip",
        "pandas",
        "numpy",
        "scikit-learn",
        "joblib",
        "seaborn",
        "matplotlib",
    ):
        lines.append(f"| {name} | `{versions.get(name)}` |")
    run_config = meta.get("run_config") or {}
    lines.extend(
        [
            f"| Seed | {run_config.get('seed')} |",
            f"| Repeats / warmup | {run_config.get('repeats')} / {run_config.get('warmup')} |",
            f"| CV folds | {run_config.get('cv')} |",
            f"| Parallel | {run_config.get('parallel')} |",
            f"| Offline | {run_config.get('offline')} |",
            f"| Configs | `{', '.join(run_config.get('configs') or [])}` |",
            "",
            "## Summary",
            "",
        ]
    )
    if results:
        lines.extend(_summary_table(results))
    else:
        lines.append("No results.")
    lines.extend(["", "## Key findings", ""])
    lines.extend(_key_findings(results))
    lines.extend(["", "## Dataset details", ""])
    lines.extend(_dataset_details(results))
    lines.extend(
        [
            "## Methodology",
            "",
            "- **Memory**: deep memory includes the actual contents of object and "
            "category columns; shallow memory is what `pandas` reports without "
            "inspecting those contents. Compression ratio is `before_deep / "
            "after_deep`; reduction is `(1 - after_deep / before_deep) * 100`.",
            "- **Timing**: median of repeated `fit_transform` and `transform` "
            "calls after a warmup. Copies are made outside the timed region.",
            "- **Fidelity**: values are compared column by column. Integer and "
            "category columns are checked exactly; floating-point columns report "
            "maximum absolute and relative error; datetime columns are flagged "
            "when their dtype semantics change.",
            "- **Transform check**: a sample is transformed with the fitted "
            "dtypes, and a synthetic unseen category is injected to verify that "
            "it becomes `NaN`.",
            "- **Downstream model**: a pipeline with median imputation, "
            "standardization, one-hot encoding, and logistic regression or ridge "
            "is cross-validated on original and compressed features. The target "
            "is kept in its original form and excluded from the features.",
            "- Compression is fitted once on the full frame before cross-validation. "
            "The model deltas are indicative rather than a strict estimate of "
            "generalization performance.",
            "",
            "## Caveats",
            "",
            "- Pandazip's own log reports shallow memory, so it can understate the "
            "savings from string-to-category conversion. This report includes both.",
            "- Float columns are downcast by range only. `float16` can lose "
            "precision, and very small values can underflow to zero.",
            "- `pandas_int=True` preserves whole-number precision but can use more "
            "memory than `float16`, because `Int64` is eight bytes per value.",
            "- Pandas extension dtypes (`Int64`, `Float64`, `boolean`) are not "
            "supported by pandazip 0.1.0 and are reported as a known issue.",
            "- Datetime columns are converted to integer nanoseconds. Values can "
            "be preserved while the dtype semantics change.",
            "- Values not seen during fitting become `NaN` when transforming "
            "categorical columns.",
            "- Timings for very small datasets are dominated by process startup "
            "and are not meaningful measures of throughput.",
            "- Real-world datasets are downloaded once and cached under "
            "`benchmarks/.cache/`; use `--offline` to prohibit downloads.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def plot_results(results: Sequence[dict], output_dir: Path) -> list[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(
            "matplotlib is not installed; skipping plots. "
            "Install requirements-benchmark.txt to enable them."
        )
        return []

    successful = [
        result for result in results if result.get("status") == "ok"
    ]
    primary = _primary_results(successful)
    primary = [
        result
        for result in primary
        if (result.get("memory") or {}).get("ratio_deep") is not None
    ]
    if not primary:
        return []

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    ratio_rows = sorted(
        primary,
        key=lambda result: result["memory"]["ratio_deep"],
    )
    names = [result["dataset"] for result in ratio_rows]
    ratios = [result["memory"]["ratio_deep"] for result in ratio_rows]
    figure, axis = plt.subplots(
        figsize=(10, max(4, 0.35 * len(names) + 1))
    )
    axis.barh(names, ratios, color="#457b9d")
    axis.set_xlabel("Compression ratio (deep memory before / after)")
    axis.set_title("Pandazip compression ratio")
    for index, value in enumerate(ratios):
        axis.text(value, index, f" {value:.2f}×", va="center")
    figure.tight_layout()
    ratio_path = plot_dir / "compression_ratio.png"
    figure.savefig(ratio_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    paths.append(ratio_path)

    memory_rows = sorted(
        primary,
        key=lambda result: result["memory"]["before_deep"],
    )
    names = [result["dataset"] for result in memory_rows]
    before = [
        result["memory"]["before_deep"] / (1024 * 1024)
        for result in memory_rows
    ]
    after = [
        result["memory"]["after_deep"] / (1024 * 1024)
        for result in memory_rows
    ]
    if all(value > 0 for value in before + after):
        positions = np.arange(len(names))
        height = 0.38
        figure, axis = plt.subplots(
            figsize=(10, max(4, 0.4 * len(names) + 1))
        )
        axis.barh(
            positions - height / 2,
            before,
            height,
            label="Before",
            color="#e76f51",
        )
        axis.barh(
            positions + height / 2,
            after,
            height,
            label="After",
            color="#2a9d8f",
        )
        axis.set_yticks(positions)
        axis.set_yticklabels(names)
        axis.set_xscale("log")
        axis.set_xlabel("Deep memory (MB, log scale)")
        axis.set_title("Memory before and after pandazip")
        axis.legend()
        figure.tight_layout()
        memory_path = plot_dir / "memory.png"
        figure.savefig(memory_path, dpi=150, bbox_inches="tight")
        plt.close(figure)
        paths.append(memory_path)

    ml_rows = [
        result
        for result in primary
        if (result.get("downstream") or {}).get("status") == "ok"
    ]
    if ml_rows:
        ml_rows = sorted(
            ml_rows,
            key=lambda result: result["downstream"]["delta"],
        )
        names = [result["dataset"] for result in ml_rows]
        deltas = [result["downstream"]["delta"] for result in ml_rows]
        colors = ["#2a9d8f" if value >= 0 else "#e76f51" for value in deltas]
        figure, axis = plt.subplots(
            figsize=(10, max(3, 0.4 * len(names) + 1))
        )
        axis.barh(names, deltas, color=colors)
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_xlabel("Metric delta (compressed − original)")
        axis.set_title("Downstream model performance change")
        figure.tight_layout()
        ml_path = plot_dir / "ml_delta.png"
        figure.savefig(ml_path, dpi=150, bbox_inches="tight")
        plt.close(figure)
        paths.append(ml_path)

    return paths


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def write_reports(
    results: Sequence[dict],
    meta: dict,
    output_dir: Path,
    *,
    plots: bool = False,
) -> dict[str, Path | list[Path]]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path | list[Path]] = {
        "markdown": output_dir / "report.md",
        "json": output_dir / "results.json",
        "csv": output_dir / "results.csv",
    }
    write_markdown(results, meta, paths["markdown"])
    write_json(results, meta, paths["json"])
    write_csv(results, paths["csv"])

    if plots:
        plot_paths = plot_results(results, output_dir)
        if plot_paths:
            paths["plots"] = plot_paths

    return paths
