"""Tests for the standalone benchmark harness.

The tests deliberately avoid the network and seaborn: they use the built-in
scikit-learn and synthetic datasets, and inject tiny custom loaders for the
failure-path cases.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from benchmarks import datasets
from benchmarks.cli import main as cli_main
from benchmarks.datasets import (
    DATASETS,
    DatasetSpec,
    DatasetUnavailable,
    list_datasets,
    select_datasets,
)
from benchmarks.metrics import (
    evaluate_downstream,
    measure_fidelity,
    measure_fit_transform,
    measure_memory,
    measure_transform,
    measure_transform_check,
)
from benchmarks.report import build_meta, write_reports
from benchmarks.runner import RunConfig, run_dataset


def fast_config(**overrides) -> RunConfig:
    defaults = dict(
        repeats=1,
        warmup=0,
        cv=2,
        parallel=False,
        downstream=False,
        transform_check=False,
        quiet=True,
        configs=("default",),
    )
    defaults.update(overrides)
    return RunConfig(**defaults)


def minimal_result() -> dict:
    return {
        "dataset": "demo",
        "tier": "synthetic",
        "task": "none",
        "target": None,
        "known_issue": None,
        "notes": [],
        "rows": 3,
        "cols": 2,
        "config": "default",
        "mode": "serial",
        "pandazip_config": {"parallel": False},
        "status": "ok",
        "timing": {
            "fit": {"median": 0.001, "times": [0.001]},
            "transform": {"median": 0.0005, "times": [0.0005]},
        },
        "memory": {
            "before_deep": 1000,
            "after_deep": 500,
            "before_shallow": 1000,
            "after_shallow": 500,
            "ratio_deep": 2.0,
            "reduction_pct": 50.0,
            "columns": [
                {
                    "column": "a",
                    "dtype_before": "int64",
                    "dtype_after": "int8",
                    "before_bytes": 800,
                    "after_bytes": 100,
                    "ratio": 8.0,
                    "reduction_pct": 87.5,
                }
            ],
        },
        "fidelity": {
            "roundtrip_equal": True,
            "roundtrip_error": None,
            "nan_preserved": True,
            "max_abs_error": 0.0,
            "max_rel_error": 0.0,
            "changed_values": 0,
            "columns": [
                {
                    "column": "a",
                    "dtype_before": "int64",
                    "dtype_after": "int8",
                    "before_na": 0,
                    "after_na": 0,
                    "nan_preserved": True,
                    "values_preserved": True,
                    "status": "exact",
                    "max_abs_error": None,
                    "max_rel_error": None,
                    "changed_values": None,
                    "category_count_before": None,
                    "category_count_after": None,
                    "category_order_changed": None,
                }
            ],
            "exact_columns": ["a"],
            "lossy_columns": [],
            "semantic_change_columns": [],
            "error_columns": [],
        },
        "transform": {
            "status": "ok",
            "sample_rows": 1,
            "dtype_mismatches": [],
            "exact_values_preserved": True,
            "lossy_columns": [],
            "semantic_change_columns": [],
            "unseen_category_checked": True,
            "unseen_category_column": "b",
            "unseen_becomes_nan": True,
        },
        "downstream": {
            "status": "ok",
            "task": "classification",
            "metric": "accuracy",
            "original": 0.9,
            "compressed": 0.89,
            "delta": -0.01,
            "original_std": 0.01,
            "compressed_std": 0.01,
            "secondary_metric": "f1_macro",
            "secondary_original": 0.9,
            "secondary_compressed": 0.89,
            "secondary_delta": -0.01,
            "cv": 3,
            "n_samples": 3,
            "features": ["a"],
        },
    }


# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------


def test_registry_is_consistent():
    assert len(DATASETS) == len(set(DATASETS))
    for name, spec in DATASETS.items():
        assert spec.name == name
        assert spec.tier in {"sklearn", "synthetic", "real-world"}
        assert spec.task in {"classification", "regression", "none"}
        if spec.task != "none":
            assert spec.target is not None
            assert spec.features is None or spec.target not in spec.features
        assert isinstance(spec.notes, str)


def test_list_datasets_marks_known_issue():
    entries = {entry["name"]: entry for entry in list_datasets()}
    assert "nullable_dtypes" in entries
    assert entries["nullable_dtypes"]["known_issue"]
    assert "iris" in entries


def test_select_datasets_all_and_single():
    all_specs = select_datasets("all")
    assert {spec.name for spec in all_specs} == set(DATASETS)

    single = select_datasets("iris")
    assert [spec.name for spec in single] == ["iris"]

    multiple = select_datasets(["iris", "wine"])
    assert [spec.name for spec in multiple] == ["iris", "wine"]


def test_select_datasets_core_only_excludes_real_world():
    selected = select_datasets("all", core_only=True)
    assert selected
    assert all(spec.tier != "real-world" for spec in selected)

    with pytest.raises(ValueError):
        select_datasets("titanic", core_only=True)


def test_select_datasets_unknown_name():
    with pytest.raises(KeyError):
        select_datasets("does-not-exist")


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------


def test_synthetic_loaders_are_deterministic():
    for name in (
        "mixed_tabular",
        "synthetic_classification",
        "wide_numeric",
        "precision_stress",
        "large_ids",
        "nullable_dtypes",
    ):
        spec = DATASETS[name]
        first = spec.load(offline=True)
        second = spec.load(offline=True)
        pd.testing.assert_frame_equal(first, second)


def test_synthetic_loaders_cover_expected_dtypes():
    mixed = DATASETS["mixed_tabular"].load(offline=True)
    assert pd.api.types.is_datetime64_any_dtype(mixed["date"].dtype)
    assert mixed["float_low"].isna().any()

    nullable = DATASETS["nullable_dtypes"].load(offline=True)
    assert str(nullable["nullable_int"].dtype) == "Int64"
    assert str(nullable["nullable_float"].dtype) == "Float64"
    assert str(nullable["nullable_bool"].dtype) == "boolean"

    large = DATASETS["large_ids"].load(offline=True)
    assert str(large["id_uint64_max"].dtype) == "uint64"


def test_offline_seaborn_loader_raises_without_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "CACHE_DIR", tmp_path)
    loader = datasets._seaborn_loader("titanic")
    with pytest.raises(DatasetUnavailable):
        loader(offline=True)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def test_measure_memory_reports_deep_and_shallow_sizes():
    original = pd.DataFrame(
        {
            "small": np.arange(1_000, dtype=np.int64),
            "text": ["x"] * 1_000,
        }
    )
    compressed = original.astype({"small": np.int8})
    result = measure_memory(original, compressed)

    assert result["before_deep"] > result["after_deep"]
    assert result["before_shallow"] > result["after_shallow"]
    assert result["ratio_deep"] > 1
    assert result["reduction_pct"] > 0
    assert len(result["columns"]) == 2
    assert result["columns"][0]["ratio"] is not None


def test_measure_fidelity_exact_columns():
    original = pd.DataFrame(
        {
            "integer": [1, 2, 3],
            "floating": [1.0, 2.0, np.nan],
            "text": ["a", "b", "a"],
        }
    )
    compressed = original.astype(
        {"integer": np.int8, "floating": np.float32, "text": "category"}
    )
    fidelity = measure_fidelity(original, compressed)

    assert fidelity["roundtrip_equal"] is True
    assert fidelity["roundtrip_error"] is None
    assert fidelity["nan_preserved"] is True
    assert fidelity["lossy_columns"] == []
    assert fidelity["error_columns"] == []
    assert set(fidelity["exact_columns"]) == {"integer", "floating", "text"}


def test_measure_fidelity_detects_float_loss():
    original = pd.DataFrame({"value": [1.234567890123]})
    compressed = original.astype(np.float16)
    fidelity = measure_fidelity(original, compressed)

    assert "value" in fidelity["lossy_columns"]
    assert fidelity["max_abs_error"] is not None
    assert fidelity["max_abs_error"] > 0
    assert fidelity["changed_values"] >= 1


def test_measure_fidelity_flags_datetime_semantic_change():
    original = pd.DataFrame(
        {"when": pd.date_range("2020-01-01", periods=3)}
    )
    compressed = pd.DataFrame(
        {"when": pd.to_numeric(original["when"]).astype(np.uint64)}
    )
    fidelity = measure_fidelity(original, compressed)

    assert "when" in fidelity["semantic_change_columns"]
    assert fidelity["roundtrip_equal"] is False
    assert fidelity["roundtrip_error"]


def test_measure_fidelity_marks_missing_columns_as_errors():
    original = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    compressed = original.drop(columns=["b"])
    fidelity = measure_fidelity(original, compressed)

    assert "b" in fidelity["error_columns"]
    assert fidelity["nan_preserved"] is False


def test_fit_transform_and_transform_timing_preserve_input():
    frame = pd.DataFrame({"small": [1, 2, 3], "text": ["a", "b", "a"]})
    before = frame.copy()

    timing, zipper, compressed = measure_fit_transform(
        frame, {"parallel": False}, repeats=2, warmup=0
    )
    assert timing["fit"]["median"] is not None
    assert compressed["text"].dtype == "category"
    pd.testing.assert_frame_equal(frame, before)

    transform_timing = measure_transform(
        zipper, frame, repeats=2, warmup=0
    )
    assert transform_timing["median"] is not None
    pd.testing.assert_frame_equal(frame, before)


def test_transform_check_detects_unseen_categories():
    frame = pd.DataFrame(
        {"value": np.arange(20), "kind": ["a", "b"] * 10}
    )
    _, zipper, compressed = measure_fit_transform(
        frame, {"parallel": False}, repeats=1, warmup=0
    )
    check = measure_transform_check(zipper, frame, compressed, seed=0)

    assert check["status"] in {"ok", "warning"}
    assert check["unseen_category_checked"] is True
    assert check["unseen_becomes_nan"] is True
    assert check["dtype_mismatches"] == []


def test_downstream_classification_and_regression():
    rng = np.random.default_rng(0)
    n = 60
    frame = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "category": rng.choice(["a", "b"], n),
            "target": rng.integers(0, 2, n),
        }
    )
    compressed = frame.astype({"x": np.float32})

    classification = evaluate_downstream(
        frame,
        compressed,
        target="target",
        task="classification",
        features=["x", "category"],
        cv=3,
        seed=0,
    )
    assert classification["status"] == "ok"
    assert classification["metric"] == "accuracy"
    assert classification["n_samples"] == n

    frame["target"] = frame["x"] * 2 + rng.normal(size=n)
    compressed = frame.astype({"x": np.float32})
    regression = evaluate_downstream(
        frame,
        compressed,
        target="target",
        task="regression",
        features=["x", "category"],
        cv=3,
        seed=0,
    )
    assert regression["status"] == "ok"
    assert regression["metric"] == "r2"


def test_downstream_skips_invalid_requests():
    frame = pd.DataFrame({"x": [1.0, 2.0], "target": [0, 1]})
    assert (
        evaluate_downstream(
            frame, frame, target="missing", task="classification"
        )["status"]
        == "skipped"
    )
    assert (
        evaluate_downstream(
            frame, frame, target="target", task="none"
        )["status"]
        == "skipped"
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _extension_frame_loader(offline: bool = False) -> pd.DataFrame:
    return pd.DataFrame({"value": pd.array([1, 2, 3], dtype="Int64")})


def test_runner_marks_known_issues_and_unexpected_failures():
    known_spec = DatasetSpec(
        name="extension_known",
        tier="synthetic",
        task="none",
        loader=_extension_frame_loader,
        known_issue="extension dtypes are unsupported",
    )
    known_results = run_dataset(known_spec, fast_config())
    assert len(known_results) == 1
    assert known_results[0]["status"] == "known_issue"
    assert "TypeError" in (known_results[0].get("error_type") or "")
    assert any(
        "Known issue" in note for note in known_results[0]["notes"]
    )

    failing_spec = DatasetSpec(
        name="extension_failing",
        tier="synthetic",
        task="none",
        loader=_extension_frame_loader,
    )
    failing_results = run_dataset(failing_spec, fast_config())
    assert failing_results[0]["status"] == "failed"


def test_runner_handles_unavailable_and_broken_loaders():
    def unavailable(offline: bool = False) -> pd.DataFrame:
        raise DatasetUnavailable("not cached")

    def broken(offline: bool = False) -> pd.DataFrame:
        raise RuntimeError("boom")

    unavailable_spec = DatasetSpec(
        name="unavailable",
        tier="real-world",
        task="none",
        loader=unavailable,
    )
    assert run_dataset(unavailable_spec, fast_config())[0]["status"] == "skipped"

    broken_spec = DatasetSpec(
        name="broken",
        tier="synthetic",
        task="none",
        loader=broken,
    )
    assert run_dataset(broken_spec, fast_config())[0]["status"] == "failed"


def test_runner_does_not_share_notes_between_configs():
    def loader(offline: bool = False) -> pd.DataFrame:
        return pd.DataFrame({"value": [1, 2, 3], "kind": ["a", "b", "a"]})

    spec = DatasetSpec(
        name="notes",
        tier="synthetic",
        task="none",
        loader=loader,
        notes="demo note",
    )
    results = run_dataset(
        spec, fast_config(configs=("default", "no_category"))
    )

    assert len(results) == 2
    for result in results:
        assert result["notes"] == ["demo note"]


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def test_write_reports_creates_markdown_json_and_csv(tmp_path):
    result = minimal_result()
    meta = build_meta(
        fast_config(),
        dataset_count=1,
        dataset_names=["demo"],
    )
    paths = write_reports([result], meta, tmp_path)

    for name in ("markdown", "json", "csv"):
        assert paths[name].exists()

    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["results"][0]["dataset"] == "demo"
    assert payload["results"][0]["memory"]["ratio_deep"] == 2.0
    assert payload["meta"]["dataset_count"] == 1

    markdown = paths["markdown"].read_text(encoding="utf-8")
    assert "Pandazip benchmark report" in markdown
    assert "demo" in markdown
    assert "Methodology" in markdown

    csv_frame = pd.read_csv(paths["csv"])
    assert csv_frame.loc[0, "dataset"] == "demo"
    assert csv_frame.loc[0, "ml_status"] == "ok"
    assert csv_frame.loc[0, "ml_metric"] == "accuracy"


def test_write_json_replaces_non_finite_values(tmp_path):
    result = minimal_result()
    result["fidelity"]["max_abs_error"] = float("nan")
    result["fidelity"]["max_rel_error"] = float("inf")
    meta = build_meta(fast_config(), dataset_count=1)

    path = tmp_path / "results.json"
    from benchmarks.report import write_json

    write_json([result], meta, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["results"][0]["fidelity"]["max_abs_error"] is None
    assert payload["results"][0]["fidelity"]["max_rel_error"] is None


def test_plot_results_when_matplotlib_is_available(tmp_path):
    pytest.importorskip("matplotlib")
    result = minimal_result()
    meta = build_meta(fast_config(), dataset_count=1)

    paths = write_reports([result], meta, tmp_path, plots=True)
    assert "plots" in paths
    assert paths["plots"]
    assert all(path.exists() for path in paths["plots"])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_lists_datasets(capsys):
    assert cli_main(["--list-datasets"]) == 0
    output = capsys.readouterr().out
    assert "iris" in output
    assert "titanic" in output
    assert "nullable_dtypes" in output


def test_cli_runs_small_dataset(tmp_path, capsys):
    exit_code = cli_main(
        [
            "--datasets",
            "iris",
            "--no-parallel",
            "--no-downstream",
            "--no-transform-check",
            "--repeats",
            "1",
            "--warmup",
            "0",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert exit_code == 0
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "results.json").exists()
    assert (tmp_path / "results.csv").exists()
    assert "Summary:" in capsys.readouterr().out


def test_cli_rejects_invalid_selections():
    with pytest.raises(SystemExit):
        cli_main(["--datasets", "does-not-exist"])
    with pytest.raises(SystemExit):
        cli_main(["--datasets", "titanic", "--core-only"])
    with pytest.raises(SystemExit):
        cli_main(["--datasets", "iris", "--configs", "nope"])


def test_cli_strict_fails_on_unexpected_failure(tmp_path, monkeypatch):
    import benchmarks.cli as cli

    failed = minimal_result()
    failed["status"] = "failed"
    failed["error_type"] = "RuntimeError"
    failed["error_message"] = "boom"
    monkeypatch.setattr(
        cli, "run_all", lambda selected, config: [failed]
    )

    args = [
        "--datasets",
        "iris",
        "--quiet",
        "--output-dir",
        str(tmp_path),
    ]
    assert cli.main([*args, "--strict"]) == 1
    assert cli.main(args) == 0
