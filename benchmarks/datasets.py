"""Dataset registry for the pandazip benchmark harness.

Datasets are grouped into three tiers:

* ``sklearn``: small, built-in scikit-learn datasets. They are numeric and
  fast, which makes them good baselines.
* ``synthetic``: deterministic frames that exercise code paths the sklearn
  datasets do not, such as strings, missing values, datetime columns, large
  integers, float precision limits, and pandas extension dtypes.
* ``real-world``: popular toy datasets loaded through seaborn or scikit-learn.
  They add categorical columns and missing values, and are cached locally so
  repeated benchmark runs do not download them again.

All loaders accept an ``offline`` flag.  When ``offline`` is true, a loader
must not touch the network; if the data is not already cached it raises
:class:`DatasetUnavailable`.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

BENCHMARK_DIR = Path(__file__).resolve().parent
CACHE_DIR = BENCHMARK_DIR / ".cache"

Loader = Callable[[bool], pd.DataFrame]

_SYNTHETIC_SEED = 42


class DatasetUnavailable(RuntimeError):
    """Raised when a dataset cannot be loaded in the current environment."""


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata and loader for one benchmark dataset."""

    name: str
    tier: str
    task: str
    loader: Loader
    target: str | None = None
    features: tuple[str, ...] | None = None
    notes: str = ""
    known_issue: str | None = None

    def __post_init__(self) -> None:
        if self.tier not in {"sklearn", "synthetic", "real-world"}:
            raise ValueError(f"Unknown dataset tier: {self.tier!r}")
        if self.task not in {"classification", "regression", "none"}:
            raise ValueError(f"Unknown dataset task: {self.task!r}")
        if self.task != "none" and self.target is None:
            raise ValueError(f"Dataset {self.name!r} has a task but no target")
        if self.features is not None and self.target is not None:
            if self.target in self.features:
                raise ValueError(f"Target {self.target!r} appears in features")

    def load(self, offline: bool = False) -> pd.DataFrame:
        frame = self.loader(offline)
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(
                f"Loader for {self.name!r} returned {type(frame).__name__}, "
                "expected a pandas DataFrame"
            )
        return frame

    def feature_columns(self, frame: pd.DataFrame) -> list[str]:
        """Return the feature columns used for downstream model evaluation."""
        if self.target is None:
            return list(frame.columns)
        if self.features is not None:
            return [c for c in self.features if c in frame.columns]
        return [c for c in frame.columns if c != self.target]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_cached_pickle(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        frame = pd.read_pickle(path)
    except Exception:
        # A truncated or stale cache should not break the benchmark.
        path.unlink(missing_ok=True)
        return None
    if not isinstance(frame, pd.DataFrame):
        path.unlink(missing_ok=True)
        return None
    return frame


def _write_cached_pickle(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(path)


def _sklearn_loader(loader_name: str, *, target: str = "target") -> Loader:
    """Load a scikit-learn built-in dataset as a DataFrame."""

    def _load(offline: bool = False) -> pd.DataFrame:
        datasets = importlib.import_module("sklearn.datasets")
        loader = getattr(datasets, loader_name)
        bunch = loader(as_frame=True)
        frame = bunch.frame.copy()
        if target not in frame.columns:
            raise ValueError(
                f"scikit-learn dataset {loader_name!r} has no {target!r} column"
            )
        return frame

    return _load


def _seaborn_loader(name: str) -> Loader:
    """Load a seaborn toy dataset, caching the exact dtypes as a pickle."""

    def _load(offline: bool = False) -> pd.DataFrame:
        cache_path = CACHE_DIR / "seaborn" / f"{name}.pkl"
        cached = _read_cached_pickle(cache_path)
        if cached is not None:
            return cached
        if offline:
            raise DatasetUnavailable(
                f"seaborn dataset {name!r} is not cached; run without --offline"
            )
        try:
            sns = importlib.import_module("seaborn")
        except ImportError as exc:
            raise DatasetUnavailable(
                "seaborn is required for real-world datasets; "
                "install requirements-benchmark.txt"
            ) from exc
        try:
            frame = sns.load_dataset(
                name,
                cache=True,
                data_home=str(CACHE_DIR / "seaborn"),
            )
        except Exception as exc:  # network errors, HTTP errors, bad names
            raise DatasetUnavailable(
                f"Could not download seaborn dataset {name!r}: {exc}"
            ) from exc
        if frame is None or frame.empty:
            raise DatasetUnavailable(f"seaborn returned no data for {name!r}")
        _write_cached_pickle(frame, cache_path)
        return frame

    return _load


def _load_california_housing(offline: bool = False) -> pd.DataFrame:
    cache_path = CACHE_DIR / "sklearn" / "california_housing.pkl"
    cached = _read_cached_pickle(cache_path)
    if cached is not None:
        return cached
    if offline:
        raise DatasetUnavailable(
            "california_housing is not cached; run without --offline"
        )
    datasets = importlib.import_module("sklearn.datasets")
    try:
        bunch = datasets.fetch_california_housing(
            as_frame=True,
            data_home=str(CACHE_DIR / "sklearn"),
        )
    except (OSError, ValueError, ConnectionError) as exc:
        raise DatasetUnavailable(
            f"Could not download california_housing: {exc}"
        ) from exc
    frame = bunch.frame.copy()
    _write_cached_pickle(frame, cache_path)
    return frame


# ---------------------------------------------------------------------------
# Synthetic datasets
# ---------------------------------------------------------------------------


def _load_mixed_tabular(offline: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(_SYNTHETIC_SEED)
    n = 5_000
    frame = pd.DataFrame(
        {
            "id": np.arange(n, dtype=np.int64) + 10**12,
            "small_uint": rng.integers(0, 255, n, dtype=np.uint16),
            "small_int": rng.integers(-100, 100, n, dtype=np.int16),
            "float_low": np.round(rng.random(n) * 100, 2),
            "float_high": rng.normal(size=n) * 1e-6,
            "whole_float": rng.integers(0, 1_000, n).astype(np.float64),
            "flag": rng.choice([True, False], n),
            "cat_low": rng.choice(["a", "b", "c", "d", "e"], n),
            "cat_high": rng.choice([f"cat{i}" for i in range(200)], n),
            "text_unique": [f"user-{i}" for i in range(n)],
            "numeric_string": rng.integers(0, 1_000, n).astype(str),
            "date": pd.Timestamp("2020-01-01")
            + pd.to_timedelta(rng.integers(0, 1_000, n), unit="D"),
        }
    )
    frame.loc[::97, "float_low"] = np.nan
    return frame


def _load_synthetic_classification(offline: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(_SYNTHETIC_SEED + 1)
    n = 3_000
    age = np.round(rng.normal(40, 12, n), 1)
    income = np.round(rng.lognormal(mean=10, sigma=0.5, size=n), 2)
    score = rng.integers(0, 1_000, n)
    city = rng.choice(["NY", "LA", "SF", "Chicago", "Houston"], n)
    segment = rng.choice(["A", "B", "C"], n)
    flag = rng.choice([True, False], n)
    age_for_target = np.where(np.isnan(age), 40.0, age)
    logits = (
        -1.0
        + 0.03 * (age_for_target - 40)
        - 0.00002 * income
        + 0.002 * score
        + 0.5 * (city == "SF")
        - 0.3 * (segment == "C")
        + 0.2 * flag
    )
    probability = 1.0 / (1.0 + np.exp(-logits))
    churn = rng.binomial(1, probability).astype(np.int8)
    frame = pd.DataFrame(
        {
            "age": age,
            "income": income,
            "score": score,
            "city": city,
            "segment": segment,
            "flag": flag,
            "churn": churn,
        }
    )
    frame.loc[::101, "age"] = np.nan
    return frame


def _load_wide_numeric(offline: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(_SYNTHETIC_SEED + 2)
    n = 10_000
    data: dict[str, np.ndarray] = {}
    for i in range(100):
        column = f"col_{i:03d}"
        if i % 4 == 0:
            data[column] = rng.integers(0, 100, n, dtype=np.int16)
        elif i % 4 == 1:
            data[column] = rng.integers(-1_000, 1_000, n, dtype=np.int32)
        elif i % 4 == 2:
            data[column] = np.round(rng.random(n) * 1_000, 2)
        else:
            data[column] = rng.normal(size=n)
    data["large_int"] = rng.integers(0, 2**40, n, dtype=np.int64)
    data["large_float"] = rng.random(n) * 1e9
    return pd.DataFrame(data)


def _load_precision_stress(offline: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(_SYNTHETIC_SEED + 3)
    n = 5_000
    return pd.DataFrame(
        {
            # Within float16's range, but above the 2048 integer-precision limit.
            "large_whole": rng.integers(0, 60_000, n).astype(np.float64),
            # Below float16's smallest subnormal, so it underflows to zero.
            "tiny": rng.random(n) * 1e-8,
            "negative_tiny": -rng.random(n) * 1e-8,
            "high_precision": rng.normal(size=n),
            "large_magnitude": rng.random(n) * 1e5,
            "very_large": rng.random(n) * 1e10,
            "mixed_scale": rng.normal(size=n) * 1e-3,
        }
    )


def _load_large_ids(offline: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(_SYNTHETIC_SEED + 4)
    n = 2_000
    return pd.DataFrame(
        {
            "id_near_2_53": np.arange(n, dtype=np.int64) + 2**53,
            "id_near_int64_max": np.arange(n, dtype=np.int64) + (2**63 - 1 - n),
            "id_negative": -np.arange(n, dtype=np.int64) - 10**12,
            "id_small": rng.integers(0, 100, n, dtype=np.int64),
            "id_uint64_max": np.arange(n, dtype=np.uint64) + (2**64 - 1 - n),
        }
    )


def _load_nullable_dtypes(offline: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(_SYNTHETIC_SEED + 5)
    n = 1_000
    nullable_int = pd.array(rng.integers(0, 100, n), dtype="Int64")
    nullable_float = pd.array(rng.random(n) * 100, dtype="Float64")
    nullable_bool = pd.array(rng.choice([True, False], n), dtype="boolean")
    nullable_int[::97] = pd.NA
    nullable_float[::89] = pd.NA
    nullable_bool[::83] = pd.NA
    return pd.DataFrame(
        {
            "nullable_int": nullable_int,
            "nullable_float": nullable_float,
            "nullable_bool": nullable_bool,
            "regular_int": rng.integers(0, 100, n, dtype=np.int16),
        }
    )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


DATASETS: dict[str, DatasetSpec] = {}


def _register(spec: DatasetSpec) -> None:
    if spec.name in DATASETS:
        raise ValueError(f"Duplicate dataset name: {spec.name!r}")
    DATASETS[spec.name] = spec


_register(
    DatasetSpec(
        name="iris",
        tier="sklearn",
        task="classification",
        loader=_sklearn_loader("load_iris"),
        target="target",
        notes="Classic 150-row, 4-feature classification baseline.",
    )
)
_register(
    DatasetSpec(
        name="wine",
        tier="sklearn",
        task="classification",
        loader=_sklearn_loader("load_wine"),
        target="target",
        notes="178-row chemical analysis dataset.",
    )
)
_register(
    DatasetSpec(
        name="breast_cancer",
        tier="sklearn",
        task="classification",
        loader=_sklearn_loader("load_breast_cancer"),
        target="target",
        notes="569-row binary classification baseline.",
    )
)
_register(
    DatasetSpec(
        name="digits",
        tier="sklearn",
        task="classification",
        loader=_sklearn_loader("load_digits"),
        target="target",
        notes="1,797-row, 64-pixel-feature classification dataset.",
    )
)
_register(
    DatasetSpec(
        name="diabetes",
        tier="sklearn",
        task="regression",
        loader=_sklearn_loader("load_diabetes"),
        target="target",
        notes="442-row regression baseline.",
    )
)

_register(
    DatasetSpec(
        name="mixed_tabular",
        tier="synthetic",
        task="none",
        loader=_load_mixed_tabular,
        notes=(
            "Ints, floats, bools, low/high-cardinality strings, numeric strings, "
            "missing values, and a datetime column."
        ),
    )
)
_register(
    DatasetSpec(
        name="synthetic_classification",
        tier="synthetic",
        task="classification",
        loader=_load_synthetic_classification,
        target="churn",
        notes="Mixed-type synthetic classification dataset with missing values.",
    )
)
_register(
    DatasetSpec(
        name="wide_numeric",
        tier="synthetic",
        task="none",
        loader=_load_wide_numeric,
        notes="10,000 rows and 102 numeric columns; used for parallel timing.",
    )
)
_register(
    DatasetSpec(
        name="precision_stress",
        tier="synthetic",
        task="none",
        loader=_load_precision_stress,
        notes=(
            "Large whole floats, tiny underflowing floats, and values that "
            "require float32/float64."
        ),
    )
)
_register(
    DatasetSpec(
        name="large_ids",
        tier="synthetic",
        task="none",
        loader=_load_large_ids,
        notes="Int64/UInt64 values near precision and type limits.",
    )
)
_register(
    DatasetSpec(
        name="nullable_dtypes",
        tier="synthetic",
        task="none",
        loader=_load_nullable_dtypes,
        notes="Pandas extension dtypes with missing values.",
        known_issue=(
            "pandazip 0.1.0 raises TypeError on pandas extension dtypes "
            "(Int64, Float64, boolean) because _reduce uses np.issubdtype on "
            "an ExtensionDtype."
        ),
    )
)

_register(
    DatasetSpec(
        name="titanic",
        tier="real-world",
        task="classification",
        loader=_seaborn_loader("titanic"),
        target="survived",
        features=(
            "pclass",
            "sex",
            "age",
            "sibsp",
            "parch",
            "fare",
            "embarked",
            "deck",
            "alone",
        ),
        notes=(
            "Mixed types and missing values. Derived columns (class, who, "
            "adult_male, embark_town, alive) are excluded from ML to avoid "
            "leakage and redundancy."
        ),
    )
)
_register(
    DatasetSpec(
        name="tips",
        tier="real-world",
        task="regression",
        loader=_seaborn_loader("tips"),
        target="tip",
        features=("total_bill", "sex", "smoker", "day", "time", "size"),
        notes="Small restaurant dataset with categorical columns.",
    )
)
_register(
    DatasetSpec(
        name="penguins",
        tier="real-world",
        task="classification",
        loader=_seaborn_loader("penguins"),
        target="species",
        features=(
            "island",
            "bill_length_mm",
            "bill_depth_mm",
            "flipper_length_mm",
            "body_mass_g",
            "sex",
        ),
        notes="Categorical and numeric columns with missing values.",
    )
)
_register(
    DatasetSpec(
        name="flights",
        tier="real-world",
        task="none",
        loader=_seaborn_loader("flights"),
        notes="Small time-series table; memory and fidelity only.",
    )
)
_register(
    DatasetSpec(
        name="diamonds",
        tier="real-world",
        task="regression",
        loader=_seaborn_loader("diamonds"),
        target="price",
        features=("carat", "cut", "color", "clarity", "depth", "table", "x", "y", "z"),
        notes="53,940 rows with ordered categorical and numeric columns.",
    )
)
_register(
    DatasetSpec(
        name="california_housing",
        tier="real-world",
        task="regression",
        loader=_load_california_housing,
        target="MedHouseVal",
        notes="20,640-row regression dataset downloaded through scikit-learn.",
    )
)


def dataset_names() -> list[str]:
    return list(DATASETS)


def get_dataset(name: str) -> DatasetSpec:
    try:
        return DATASETS[name]
    except KeyError as exc:
        available = ", ".join(DATASETS)
        raise KeyError(f"Unknown dataset {name!r}. Available: {available}") from exc


def select_datasets(
    names: Sequence[str] | str | None,
    *,
    core_only: bool = False,
) -> list[DatasetSpec]:
    """Resolve a dataset selection.

    ``names`` may be a single name, ``"all"``, or a sequence of names.
    """
    if names is None:
        requested: list[str] = ["all"]
    elif isinstance(names, str):
        requested = [names]
    else:
        requested = list(names)

    if not requested or requested == ["all"]:
        selected = list(DATASETS.values())
    else:
        selected = []
        for name in requested:
            if name not in DATASETS:
                available = ", ".join(DATASETS)
                raise KeyError(f"Unknown dataset {name!r}. Available: {available}")
            selected.append(DATASETS[name])

    if core_only:
        real_world = [spec.name for spec in selected if spec.tier == "real-world"]
        if requested != ["all"] and real_world:
            raise ValueError(
                "--core-only cannot be combined with explicitly selected "
                f"real-world datasets: {', '.join(real_world)}"
            )
        selected = [spec for spec in selected if spec.tier != "real-world"]

    return selected


def list_datasets() -> list[dict[str, str | None]]:
    return [
        {
            "name": spec.name,
            "tier": spec.tier,
            "task": spec.task,
            "target": spec.target,
            "notes": spec.notes,
            "known_issue": spec.known_issue,
        }
        for spec in DATASETS.values()
    ]
