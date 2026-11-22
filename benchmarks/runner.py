"""Orchestration for the pandazip benchmark harness."""

from __future__ import annotations

import traceback
from dataclasses import dataclass
from typing import Sequence

import pandas as pd

from .datasets import DatasetSpec, DatasetUnavailable
from .metrics import (
    evaluate_downstream,
    measure_fidelity,
    measure_fit_transform,
    measure_memory,
    measure_transform,
    measure_transform_check,
)

CONFIG_PRESETS: dict[str, dict] = {
    "default": {},
    "pandas_int": {"pandas_int": True},
    "no_category": {"pandas_category": False},
}


@dataclass
class RunConfig:
    repeats: int = 3
    warmup: int = 1
    cv: int = 3
    seed: int = 42
    parallel: bool = True
    compare_execution: bool = False
    downstream: bool = True
    transform_check: bool = True
    offline: bool = False
    configs: tuple[str, ...] = ("default",)
    quiet: bool = False

    def __post_init__(self) -> None:
        if self.repeats < 1:
            raise ValueError("repeats must be at least 1")
        if self.warmup < 0:
            raise ValueError("warmup must be non-negative")
        if self.cv < 2:
            raise ValueError("cv must be at least 2")
        if not self.configs:
            raise ValueError("at least one config preset is required")
        unknown = [name for name in self.configs if name not in CONFIG_PRESETS]
        if unknown:
            raise ValueError(f"Unknown config preset(s): {', '.join(unknown)}")


def _error_payload(exc: BaseException) -> dict:
    return {
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "traceback": traceback.format_exc(limit=8),
    }


def _modes(config: RunConfig) -> list[bool]:
    modes = [config.parallel]
    if config.compare_execution:
        modes.append(not config.parallel)
    # Preserve order while removing duplicates.
    return list(dict.fromkeys(modes))


def _run_single(
    frame: pd.DataFrame,
    spec: DatasetSpec,
    base: dict,
    preset_name: str,
    parallel: bool,
    config: RunConfig,
) -> dict:
    pandazip_config = {
        **CONFIG_PRESETS[preset_name],
        "parallel": parallel,
    }
    result = {
        **base,
        "notes": list(base.get("notes") or []),
        "config": preset_name,
        "mode": "parallel" if parallel else "serial",
        "pandazip_config": pandazip_config,
        "status": "ok",
    }

    try:
        timing, zipper, compressed = measure_fit_transform(
            frame,
            pandazip_config,
            repeats=config.repeats,
            warmup=config.warmup,
        )
        result["timing"] = timing
        result["memory"] = measure_memory(frame, compressed)
        result["fidelity"] = measure_fidelity(frame, compressed)

        if config.transform_check:
            try:
                result["transform"] = measure_transform_check(
                    zipper,
                    frame,
                    compressed,
                    seed=config.seed,
                )
            except Exception as exc:
                result["transform"] = {
                    "status": "error",
                    **_error_payload(exc),
                }
        else:
            result["transform"] = {
                "status": "skipped",
                "reason": "transform check disabled",
            }

        result["timing"]["transform"] = measure_transform(
            zipper,
            frame,
            repeats=config.repeats,
            warmup=config.warmup,
        )

        if config.downstream and spec.task in {"classification", "regression"}:
            if spec.target is None:
                result["downstream"] = {
                    "status": "skipped",
                    "reason": "no target column",
                }
            else:
                try:
                    result["downstream"] = evaluate_downstream(
                        frame,
                        compressed,
                        target=spec.target,
                        task=spec.task,
                        features=spec.feature_columns(frame),
                        cv=config.cv,
                        seed=config.seed,
                    )
                except Exception as exc:
                    result["downstream"] = {
                        "status": "skipped",
                        **_error_payload(exc),
                    }
        else:
            result["downstream"] = {
                "status": "skipped",
                "reason": "downstream evaluation disabled or no target",
            }
    except Exception as exc:
        result["status"] = (
            "known_issue" if spec.known_issue is not None else "failed"
        )
        result.update(_error_payload(exc))
        if spec.known_issue:
            result["notes"].append(f"Known issue: {spec.known_issue}")
    else:
        if spec.known_issue:
            result["notes"].append(
                "Known issue did not reproduce on this run."
            )

    return result


def run_dataset(spec: DatasetSpec, config: RunConfig) -> list[dict]:
    """Run one dataset across the configured presets and execution modes."""
    base = {
        "dataset": spec.name,
        "tier": spec.tier,
        "task": spec.task,
        "target": spec.target,
        "known_issue": spec.known_issue,
        "notes": [spec.notes] if spec.notes else [],
        "rows": None,
        "cols": None,
    }

    try:
        frame = spec.load(offline=config.offline)
    except DatasetUnavailable as exc:
        return [
            {
                **base,
                "config": None,
                "mode": None,
                "status": "skipped",
                **_error_payload(exc),
            }
        ]
    except Exception as exc:
        return [
            {
                **base,
                "config": None,
                "mode": None,
                "status": "failed",
                **_error_payload(exc),
            }
        ]

    if frame.empty:
        return [
            {
                **base,
                "config": None,
                "mode": None,
                "status": "skipped",
                "error_type": None,
                "error_message": "dataset is empty",
                "traceback": None,
            }
        ]

    base["rows"] = int(len(frame))
    base["cols"] = int(frame.shape[1])

    if spec.target is not None and spec.target not in frame.columns:
        return [
            {
                **base,
                "config": None,
                "mode": None,
                "status": "failed",
                "error_type": "KeyError",
                "error_message": f"target column {spec.target!r} not found",
                "traceback": None,
            }
        ]

    results = []
    for preset_name in config.configs:
        for parallel in _modes(config):
            results.append(
                _run_single(
                    frame,
                    spec,
                    base,
                    preset_name,
                    parallel,
                    config,
                )
            )
    return results


def run_all(
    specs: Sequence[DatasetSpec],
    config: RunConfig,
) -> list[dict]:
    """Run every selected dataset and collect result dictionaries."""
    results: list[dict] = []
    total = len(specs)
    for index, spec in enumerate(specs, start=1):
        if not config.quiet:
            print(f"[{index}/{total}] {spec.name} ...", flush=True)
        dataset_results = run_dataset(spec, config)
        results.extend(dataset_results)
        if not config.quiet:
            for result in dataset_results:
                label = result.get("config") or "-"
                mode = result.get("mode") or "-"
                print(
                    f"    {label}/{mode}: {result['status']}",
                    flush=True,
                )
    return results
