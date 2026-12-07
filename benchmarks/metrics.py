"""Measurement helpers for the pandazip benchmark harness."""

from __future__ import annotations

import contextlib
import io
import statistics
import time
from typing import Sequence

import numpy as np
import pandas as pd

from pandazip import Pandazip


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------


def _safe_ratio(numerator: int | float, denominator: int | float) -> float | None:
    if not denominator:
        return None
    return float(numerator) / float(denominator)


def _safe_reduction(before: int | float, after: int | float) -> float | None:
    if not before:
        return None
    return (1.0 - float(after) / float(before)) * 100.0


def measure_memory(original: pd.DataFrame, compressed: pd.DataFrame) -> dict:
    """Measure deep and shallow memory before and after compression."""
    before_deep_series = original.memory_usage(deep=True)
    after_deep_series = compressed.memory_usage(deep=True)
    before_columns_series = original.memory_usage(index=False, deep=True)
    after_columns_series = compressed.memory_usage(index=False, deep=True)

    before_deep = int(before_deep_series.sum())
    after_deep = int(after_deep_series.sum())
    before_shallow = int(original.memory_usage(deep=False).sum())
    after_shallow = int(compressed.memory_usage(deep=False).sum())
    before_columns = int(before_columns_series.sum())
    after_columns = int(after_columns_series.sum())

    columns = []
    for column in original.columns:
        before_bytes = int(before_columns_series.get(column, 0))
        after_bytes = int(after_columns_series.get(column, 0))
        columns.append(
            {
                "column": str(column),
                "dtype_before": str(original[column].dtype),
                "dtype_after": str(compressed[column].dtype)
                if column in compressed.columns
                else None,
                "before_bytes": before_bytes,
                "after_bytes": after_bytes,
                "ratio": _safe_ratio(before_bytes, after_bytes),
                "reduction_pct": _safe_reduction(before_bytes, after_bytes),
            }
        )

    return {
        "before_deep": before_deep,
        "after_deep": after_deep,
        "before_shallow": before_shallow,
        "after_shallow": after_shallow,
        "before_columns": before_columns,
        "after_columns": after_columns,
        "ratio_deep": _safe_ratio(before_deep, after_deep),
        "ratio_shallow": _safe_ratio(before_shallow, after_shallow),
        "reduction_pct": _safe_reduction(before_deep, after_deep),
        "columns": columns,
    }


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


def _time_stats(times: Sequence[float]) -> dict:
    if not times:
        return {
            "times": [],
            "median": None,
            "min": None,
            "max": None,
            "mean": None,
            "stdev": None,
        }
    return {
        "times": [round(float(value), 6) for value in times],
        "median": round(float(statistics.median(times)), 6),
        "min": round(float(min(times)), 6),
        "max": round(float(max(times)), 6),
        "mean": round(float(statistics.mean(times)), 6),
        "stdev": round(float(statistics.pstdev(times)), 6),
    }


def measure_fit_transform(
    frame: pd.DataFrame,
    config: dict,
    *,
    repeats: int = 3,
    warmup: int = 1,
) -> tuple[dict, Pandazip, pd.DataFrame]:
    """Run ``fit_transform`` repeatedly and return timing plus the last result."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if warmup < 0:
        raise ValueError("warmup must be non-negative")

    fit_times: list[float] = []
    zipper: Pandazip | None = None
    compressed: pd.DataFrame | None = None

    for index in range(warmup + repeats):
        data = frame.copy()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            zipper = Pandazip(verbose=False, **config)
            start = time.perf_counter()
            compressed = zipper.fit_transform(data)
            elapsed = time.perf_counter() - start
        if index >= warmup:
            fit_times.append(elapsed)

    if zipper is None or compressed is None:
        raise RuntimeError("fit_transform did not produce a result")

    return (
        {"fit": _time_stats(fit_times), "repeats": repeats, "warmup": warmup},
        zipper,
        compressed,
    )


def measure_transform(
    zipper: Pandazip,
    frame: pd.DataFrame,
    *,
    repeats: int = 3,
    warmup: int = 1,
) -> dict:
    """Run ``transform`` repeatedly and return timing statistics."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if warmup < 0:
        raise ValueError("warmup must be non-negative")

    transform_times: list[float] = []
    for index in range(warmup + repeats):
        data = frame.copy()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            start = time.perf_counter()
            zipper.transform(data)
            elapsed = time.perf_counter() - start
        if index >= warmup:
            transform_times.append(elapsed)

    return _time_stats(transform_times)


# ---------------------------------------------------------------------------
# Fidelity
# ---------------------------------------------------------------------------


def _series_eq_object(left: pd.Series, right: pd.Series) -> bool:
    left = left.reset_index(drop=True)
    right = right.reset_index(drop=True)
    both_na = left.isna() & right.isna()
    equal = left.astype(object).eq(right.astype(object)).fillna(False)
    return bool((equal | both_na).all())


def _series_eq_string(left: pd.Series, right: pd.Series) -> bool:
    left = left.reset_index(drop=True).astype("string")
    right = right.reset_index(drop=True).astype("string")
    both_na = left.isna() & right.isna()
    equal = left.eq(right).fillna(False)
    return bool((equal | both_na).all())


def _numeric_errors(
    left: pd.Series,
    right: pd.Series,
) -> tuple[bool, float, float, int]:
    left = pd.to_numeric(left.reset_index(drop=True), errors="coerce").astype(
        "float64"
    )
    right = pd.to_numeric(right.reset_index(drop=True), errors="coerce").astype(
        "float64"
    )
    both_present = left.notna() & right.notna()
    finite = both_present & np.isfinite(left) & np.isfinite(right)

    if not finite.any():
        equal = (left.eq(right) | (left.isna() & right.isna())).fillna(False)
        changed = int((~equal).sum())
        return changed == 0, 0.0, 0.0, changed

    difference = (left - right).abs()
    max_abs = float(difference[finite].max())
    denominator = left.abs().clip(lower=np.finfo(np.float64).tiny)
    relative = difference / denominator
    max_rel = float(relative[finite].max())
    changed = int((difference[finite] > 0).sum())

    non_finite = both_present & ~finite
    if non_finite.any():
        mismatched = ~(left[non_finite] == right[non_finite])
        changed += int(mismatched.sum())

    return changed == 0, max_abs, max_rel, changed


def _column_fidelity(original: pd.Series, compressed: pd.Series) -> dict:
    before_dtype = original.dtype
    after_dtype = compressed.dtype
    before_na = int(original.isna().sum())
    after_na = int(compressed.isna().sum())
    nan_preserved = before_na == after_na

    status = "exact"
    values_preserved = True
    max_abs_error: float | None = None
    max_rel_error: float | None = None
    changed_values: int | None = None
    category_count_before: int | None = None
    category_count_after: int | None = None
    category_order_changed: bool | None = None

    before_is_datetime = pd.api.types.is_datetime64_any_dtype(
        before_dtype
    ) or pd.api.types.is_timedelta64_dtype(before_dtype)
    after_is_datetime = pd.api.types.is_datetime64_any_dtype(
        after_dtype
    ) or pd.api.types.is_timedelta64_dtype(after_dtype)

    try:
        if before_is_datetime:
            if after_is_datetime:
                values_preserved = _series_eq_object(original, compressed)
                status = "exact" if values_preserved else "lossy"
            else:
                (
                    values_preserved,
                    max_abs_error,
                    max_rel_error,
                    changed_values,
                ) = _numeric_errors(
                    pd.to_numeric(original, errors="coerce"),
                    pd.to_numeric(compressed, errors="coerce"),
                )
                status = "semantic_change"
        elif pd.api.types.is_bool_dtype(before_dtype):
            values_preserved = _series_eq_object(original, compressed)
            status = "exact" if values_preserved else "lossy"
        elif pd.api.types.is_integer_dtype(before_dtype):
            if pd.api.types.is_integer_dtype(
                after_dtype
            ) or pd.api.types.is_bool_dtype(after_dtype):
                values_preserved = _series_eq_object(original, compressed)
                status = "exact" if values_preserved else "lossy"
            elif pd.api.types.is_float_dtype(after_dtype):
                (
                    values_preserved,
                    max_abs_error,
                    max_rel_error,
                    changed_values,
                ) = _numeric_errors(original, compressed)
                status = "exact" if values_preserved else "lossy"
            else:
                values_preserved = _series_eq_string(original, compressed)
                status = "exact" if values_preserved else "lossy"
        elif pd.api.types.is_float_dtype(before_dtype):
            (
                values_preserved,
                max_abs_error,
                max_rel_error,
                changed_values,
            ) = _numeric_errors(original, compressed)
            status = "exact" if values_preserved else "lossy"
        else:
            values_preserved = _series_eq_string(original, compressed)
            status = "exact" if values_preserved else "lossy"
            if isinstance(before_dtype, pd.CategoricalDtype):
                category_count_before = len(original.cat.categories)
            if isinstance(after_dtype, pd.CategoricalDtype):
                category_count_after = len(compressed.cat.categories)
                if isinstance(before_dtype, pd.CategoricalDtype):
                    category_order_changed = (
                        list(original.cat.categories)
                        != list(compressed.cat.categories)
                        or bool(original.cat.ordered) != bool(compressed.cat.ordered)
                    )
    except Exception as exc:
        status = "error"
        values_preserved = False
        max_abs_error = None
        max_rel_error = None
        changed_values = None

    return {
        "column": str(original.name),
        "dtype_before": str(before_dtype),
        "dtype_after": str(after_dtype),
        "before_na": before_na,
        "after_na": after_na,
        "nan_preserved": bool(nan_preserved),
        "values_preserved": bool(values_preserved),
        "status": status,
        "max_abs_error": max_abs_error,
        "max_rel_error": max_rel_error,
        "changed_values": changed_values,
        "category_count_before": category_count_before,
        "category_count_after": category_count_after,
        "category_order_changed": category_order_changed,
    }


def measure_fidelity(original: pd.DataFrame, compressed: pd.DataFrame) -> dict:
    """Compare original and compressed values column by column."""
    columns = []
    for column in original.columns:
        if column not in compressed.columns:
            columns.append(
                {
                    "column": str(column),
                    "dtype_before": str(original[column].dtype),
                    "dtype_after": None,
                    "before_na": int(original[column].isna().sum()),
                    "after_na": None,
                    "nan_preserved": False,
                    "values_preserved": False,
                    "status": "error",
                    "max_abs_error": None,
                    "max_rel_error": None,
                    "changed_values": None,
                    "category_count_before": None,
                    "category_count_after": None,
                    "category_order_changed": None,
                }
            )
            continue
        columns.append(_column_fidelity(original[column], compressed[column]))

    try:
        expected = original.astype(compressed.dtypes)
        pd.testing.assert_frame_equal(expected, compressed)
        roundtrip_equal = True
        roundtrip_error = None
    except Exception as exc:
        roundtrip_equal = False
        roundtrip_error = f"{type(exc).__name__}: {exc}"

    exact_columns = [c["column"] for c in columns if c["status"] == "exact"]
    lossy_columns = [c["column"] for c in columns if c["status"] == "lossy"]
    semantic_change_columns = [
        c["column"] for c in columns if c["status"] == "semantic_change"
    ]
    error_columns = [c["column"] for c in columns if c["status"] == "error"]

    abs_errors = [
        c["max_abs_error"]
        for c in columns
        if c["max_abs_error"] is not None
    ]
    rel_errors = [
        c["max_rel_error"]
        for c in columns
        if c["max_rel_error"] is not None
    ]
    changed_values = sum(
        c["changed_values"]
        for c in columns
        if c["changed_values"] is not None
    )

    return {
        "roundtrip_equal": bool(roundtrip_equal),
        "roundtrip_error": roundtrip_error,
        "nan_preserved": all(c["nan_preserved"] for c in columns),
        "max_abs_error": float(max(abs_errors)) if abs_errors else None,
        "max_rel_error": float(max(rel_errors)) if rel_errors else None,
        "changed_values": int(changed_values),
        "columns": columns,
        "exact_columns": exact_columns,
        "lossy_columns": lossy_columns,
        "semantic_change_columns": semantic_change_columns,
        "error_columns": error_columns,
    }


# ---------------------------------------------------------------------------
# Transform check
# ---------------------------------------------------------------------------


def measure_transform_check(
    zipper: Pandazip,
    original: pd.DataFrame,
    compressed: pd.DataFrame,
    *,
    seed: int = 42,
) -> dict:
    """Check ``transform`` on a sample and exercise unseen categories."""
    if not hasattr(zipper, "dtypes"):
        return {
            "status": "error",
            "error_type": "AttributeError",
            "error_message": "zipper has no learned dtypes",
        }

    sample = original.sample(frac=0.2, random_state=seed)
    if sample.empty:
        sample = original.head(1)

    try:
        transformed = zipper.transform(sample.copy())
    except Exception as exc:
        return {
            "status": "error",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }

    fidelity = measure_fidelity(sample, transformed)

    dtype_mismatches = []
    for column in sample.columns:
        if column not in compressed.columns:
            continue
        expected = compressed[column].dtype
        actual = transformed[column].dtype
        if actual != expected:
            allowed_nullable_int = (
                pd.api.types.is_integer_dtype(expected)
                and str(actual) == "Int64"
                and bool(sample[column].isna().any())
            )
            if not allowed_nullable_int:
                dtype_mismatches.append(
                    {
                        "column": str(column),
                        "expected": str(expected),
                        "actual": str(actual),
                    }
                )

    unseen_checked = False
    unseen_column = None
    unseen_becomes_nan = None
    for column in sample.columns:
        dtype = zipper.dtypes.get(column)
        if isinstance(dtype, pd.CategoricalDtype):
            categories = set(dtype.categories)
            sentinel = "__pandazip_unseen__"
            while sentinel in categories:
                sentinel += "_"
            row = sample.head(1).copy()
            if row.empty:
                break
            row[column] = row[column].astype(object)
            row.loc[row.index[0], column] = sentinel
            try:
                result = zipper.transform(row)
                unseen_checked = True
                unseen_column = str(column)
                unseen_becomes_nan = bool(pd.isna(result[column].iloc[0]))
            except Exception as exc:
                return {
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "dtype_mismatches": dtype_mismatches,
                }
            break

    if dtype_mismatches or fidelity["error_columns"]:
        status = "warning"
    elif unseen_checked and not unseen_becomes_nan:
        status = "warning"
    else:
        status = "ok"

    return {
        "status": status,
        "sample_rows": int(len(sample)),
        "dtype_mismatches": dtype_mismatches,
        "exact_values_preserved": not (
            fidelity["lossy_columns"] or fidelity["error_columns"]
        ),
        "lossy_columns": fidelity["lossy_columns"],
        "semantic_change_columns": fidelity["semantic_change_columns"],
        "unseen_category_checked": unseen_checked,
        "unseen_category_column": unseen_column,
        "unseen_becomes_nan": unseen_becomes_nan,
    }


# ---------------------------------------------------------------------------
# Downstream model evaluation
# ---------------------------------------------------------------------------


def _prepare_model_frame(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    for column in prepared.columns:
        dtype = prepared[column].dtype
        if pd.api.types.is_bool_dtype(dtype):
            prepared[column] = prepared[column].astype("float64")
        elif pd.api.types.is_datetime64_any_dtype(
            dtype
        ) or pd.api.types.is_timedelta64_dtype(dtype):
            prepared[column] = pd.to_numeric(
                prepared[column], errors="coerce"
            )
        elif pd.api.types.is_extension_array_dtype(
            dtype
        ) and pd.api.types.is_numeric_dtype(dtype):
            prepared[column] = prepared[column].astype("float64")
        elif isinstance(dtype, pd.CategoricalDtype):
            continue
        elif pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(
            dtype
        ):
            prepared[column] = prepared[column].astype(object).where(
                prepared[column].notna(), np.nan
            )
    return prepared


def _build_pipeline(frame: pd.DataFrame, task: str, seed: int):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric_columns = [
        column
        for column in frame.columns
        if pd.api.types.is_numeric_dtype(frame[column].dtype)
    ]
    categorical_columns = [
        column for column in frame.columns if column not in numeric_columns
    ]

    transformers = []
    if numeric_columns:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="median", keep_empty_features=True
                            ),
                        ),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            )
        )
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns,
            )
        )

    if not transformers:
        raise ValueError("no usable feature columns")

    preprocessor = ColumnTransformer(transformers, remainder="drop")
    if task == "classification":
        model = LogisticRegression(max_iter=2_000, random_state=seed)
    else:
        model = Ridge()
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def evaluate_downstream(
    original: pd.DataFrame,
    compressed: pd.DataFrame,
    *,
    target: str,
    task: str,
    features: Sequence[str] | None = None,
    cv: int = 3,
    seed: int = 42,
) -> dict:
    """Cross-validate a simple model on original vs compressed features."""
    if task not in {"classification", "regression"}:
        return {"status": "skipped", "reason": f"unsupported task {task!r}"}
    if target not in original.columns or target not in compressed.columns:
        return {"status": "skipped", "reason": "target column is missing"}
    if cv < 2:
        return {"status": "skipped", "reason": "cv must be at least 2"}

    if features is None:
        features = [column for column in original.columns if column != target]
    feature_columns = [
        column
        for column in features
        if column in original.columns
        and column in compressed.columns
        and column != target
    ]
    if not feature_columns:
        return {"status": "skipped", "reason": "no feature columns"}

    mask = original[target].notna()
    original = original.loc[mask]
    compressed = compressed.loc[mask]
    if len(original) < 2:
        return {"status": "skipped", "reason": "not enough rows"}

    compressed = compressed.loc[original.index]
    target_values = original[target]

    from sklearn.model_selection import (
        KFold,
        StratifiedKFold,
        cross_validate,
    )
    from sklearn.preprocessing import LabelEncoder

    if task == "classification":
        labels = LabelEncoder().fit_transform(target_values.astype(str))
        counts = np.bincount(labels)
        positive_counts = counts[counts > 0]
        if len(positive_counts) < 2:
            return {
                "status": "skipped",
                "reason": "classification target has fewer than two classes",
            }
        effective_cv = min(cv, int(positive_counts.min()))
        if effective_cv < 2:
            return {
                "status": "skipped",
                "reason": "not enough samples per class for cross-validation",
            }
        splitter = StratifiedKFold(
            n_splits=effective_cv, shuffle=True, random_state=seed
        )
        scoring = {"accuracy": "accuracy", "f1_macro": "f1_macro"}
        metric = "accuracy"
        secondary_metric = "f1_macro"
        y = labels
    else:
        y = pd.to_numeric(target_values, errors="coerce").astype("float64")
        finite = y.notna()
        if not finite.all():
            original = original.loc[finite]
            compressed = compressed.loc[finite]
            y = y.loc[finite]
        effective_cv = min(cv, len(y))
        if effective_cv < 2:
            return {
                "status": "skipped",
                "reason": "not enough rows for cross-validation",
            }
        splitter = KFold(
            n_splits=effective_cv, shuffle=True, random_state=seed
        )
        scoring = {
            "r2": "r2",
            "rmse": "neg_root_mean_squared_error",
        }
        metric = "r2"
        secondary_metric = "rmse"

    x_original = _prepare_model_frame(original[feature_columns])
    x_compressed = _prepare_model_frame(compressed[feature_columns])

    try:
        original_scores = cross_validate(
            _build_pipeline(x_original, task, seed),
            x_original,
            y,
            cv=splitter,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        compressed_scores = cross_validate(
            _build_pipeline(x_compressed, task, seed),
            x_compressed,
            y,
            cv=splitter,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
    except Exception as exc:
        return {
            "status": "skipped",
            "reason": f"{type(exc).__name__}: {exc}",
        }

    if task == "classification":
        original_metric = float(np.mean(original_scores["test_accuracy"]))
        compressed_metric = float(np.mean(compressed_scores["test_accuracy"]))
        original_std = float(np.std(original_scores["test_accuracy"]))
        compressed_std = float(np.std(compressed_scores["test_accuracy"]))
        secondary_original = float(np.mean(original_scores["test_f1_macro"]))
        secondary_compressed = float(np.mean(compressed_scores["test_f1_macro"]))
    else:
        original_metric = float(np.mean(original_scores["test_r2"]))
        compressed_metric = float(np.mean(compressed_scores["test_r2"]))
        original_std = float(np.std(original_scores["test_r2"]))
        compressed_std = float(np.std(compressed_scores["test_r2"]))
        secondary_original = float(-np.mean(original_scores["test_rmse"]))
        secondary_compressed = float(-np.mean(compressed_scores["test_rmse"]))

    return {
        "status": "ok",
        "task": task,
        "metric": metric,
        "original": original_metric,
        "compressed": compressed_metric,
        "delta": compressed_metric - original_metric,
        "original_std": original_std,
        "compressed_std": compressed_std,
        "secondary_metric": secondary_metric,
        "secondary_original": secondary_original,
        "secondary_compressed": secondary_compressed,
        "secondary_delta": secondary_compressed - secondary_original,
        "cv": effective_cv,
        "n_samples": int(len(y)),
        "features": list(feature_columns),
    }
