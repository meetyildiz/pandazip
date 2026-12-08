# pandazip

[![GitHub license](https://img.shields.io/github/license/meetyildiz/pandazip.svg)](https://github.com/meetyildiz/pandazip/blob/master/LICENSE)
[![Maintenance](https://img.shields.io/badge/Maintained%3F-yes-green.svg)](https://github.com/meetyildiz/pandazip/graphs/commit-activity)
[![made-with-python](https://img.shields.io/badge/Made%20with-Python-1f425f.svg)](https://www.python.org/)

<p align="center">
  <img src="https://github.com/meetyildiz/pandazip/blob/master/logo.png?raw=true" width="400" />
</p>

**Go minimal, go green, go pandazip.**

Cut memory footprint significantly in just 2 lines of code. Pandazip compresses
Pandas DataFrames by downcasting numeric columns to the smallest types that can
hold their values, and by turning low-cardinality string columns into
categoricals. Swift parallel execution makes pandazip very fast.

> "A 2018 blog post from OpenAI revealed that the amount of compute required for the largest AI training runs has increased by 300,000 times since 2012. And while that post didn’t calculate the carbon emissions of such training runs, others have done so. According to a paper by Emma Strubel and colleagues, an average American is responsible for about 36,000 tons of CO2 emissions per year; **training and developing one machine translation model** that uses a technique called neural architecture search was responsible for an estimated **626,000 tons of CO2**."

> "According to the American Council for an Energy-Efficient Economy it takes 5.12 kWh of electricity per gigabyte of transferred data. And according to the Department of Energy the average US power plant expends 600 grams of carbon dioxide for every kWh generated. That means that **transferring 1GB of data produces 3kg of CO2**."

plus storage and processing = huge impact on the environment without even noticing.

**Take action now!**

## Install

pandazip can be installed from [PyPI](https://pypi.org/project/pandazip/):

<pre>
pip install pandazip
</pre>

Requires `pandas` and `joblib`. Tested on Python 3.11–3.13 with pandas 3.x.

## Quick start

```python
from pandazip import Pandazip

zipper = Pandazip()
x_train = zipper.fit_transform(x_train)
x_test = zipper.transform(x_test)
```

`fit_transform` learns the compressed dtypes from the training frame and
returns the compressed frame. `transform` applies those learned dtypes to new
data.

## Benchmarks

Measured with the bundled [benchmark harness](#benchmark-harness) across 16
datasets — sklearn classics, real-world tables (Titanic, diamonds, California
housing), and synthetic stress tests: **median ~4× memory reduction, up to
17×**, with virtually no impact on downstream model quality.

<p align="center">
  <img src="https://github.com/meetyildiz/pandazip/blob/master/docs/images/compression-ratio.png?raw=true" alt="Pandazip compression ratio across benchmark datasets" width="720" />
</p>

| Dataset | Rows × Cols | Memory (deep) | Compression | Downstream ML Δ |
|---|---|---|---:|---:|
| titanic | 891 × 15 | 279 KB → 16 KB | **17.3×** | +0.0000 acc |
| penguins | 344 × 7 | 66 KB → 4.3 KB | **15.5×** | +0.0000 acc |
| synthetic_classification | 3,000 × 7 | 378 KB → 36 KB | 10.6× | +0.0000 acc |
| breast_cancer | 569 × 31 | 138 KB → 34 KB | 4.1× | +0.0000 acc |
| california_housing | 20,640 × 9 | 1.4 MB → 363 KB | 4.0× | +0.0000 r² |
| diamonds | 53,940 × 10 | 3.0 MB → 897 KB | 3.5× | −0.0000 r² |

- **Fast**: `fit_transform` finishes in tens of milliseconds on these frames;
  applying the learned dtypes with `transform` takes ~1–8 ms.
- **Faithful**: integer downcasts are lossless, and the largest downstream
  metric change across the whole suite was −0.001 accuracy (3-fold CV).

Reproduce everything with:

```bash
python -m benchmarks   # full suite → results/report.md, .json, .csv
```

*Measured on Apple silicon (10 cores), Python 3.13, pandas 3.1.2, pandazip 0.2.0.*

## What it does

| Column kind | Result |
|---|---|
| Signed integers | Smallest signed type that fits (`int8` … `int64`) |
| Unsigned integers | Smallest unsigned type that fits (`uint8` … `uint64`) |
| Floats | `float16`, `float32` or `float64`, depending on range |
| Object / string | `category` when `pandas_category=True` |

Integer downcasts are lossless. Float downcasts preserve the value range but
may lose precision (for example, `1.1` does not survive a cast to `float16`).
With `pandas_int=True`, float columns whose values are all whole numbers are
converted to nullable `Int64` instead; columns with fractional values stay
floating-point.

## API

### `Pandazip(pandas_category=True, pandas_int=False, parallel=True, verbose=True)`

| Parameter | Default | Description |
|---|---|---|
| `pandas_category` | `True` | Convert object and string columns to `category`. When `False`, those columns are coerced to numeric and non-numeric values become `NaN`. |
| `pandas_int` | `False` | Convert float columns that contain only whole numbers to pandas' nullable `Int64`. Columns with fractional values stay floating-point. |
| `parallel` | `True` | Process columns in parallel with `joblib` (`n_jobs=-1`). Set to `False` for serial execution. |
| `verbose` | `True` | Print each column as it is processed. Summary lines are always printed. |

### `fit_transform(data)`

Learns the smallest suitable dtype for every column, stores them on the
instance, and returns the compressed DataFrame.

> **Note:** numeric columns of the input frame are converted in place. Pass
> `data.copy()` if you need the original frame to stay unchanged.

### `transform(data)`

Applies the dtypes learned by `fit_transform` to `data` and returns it.

- Columns that were not present during fitting are left untouched; fitted
  columns missing from `data` are skipped.
- Non-numeric values in numeric columns are coerced to `NaN`. If the learned
  dtype is a NumPy integer and `NaN`s are present, the column becomes nullable
  `Int64` instead.
- Category columns are cast to the learned categories. Values not seen during
  fitting become `NaN`.

## Development

```bash
pip install -r requirements-dev.txt
python -m pytest test/
```

## Benchmark harness

A standalone benchmark package for evaluating `pandazip` on toy datasets and
measuring memory reduction, speed, fidelity, and downstream ML impact. The
latest results are summarized in the [Benchmarks](#benchmarks) section above.

See the ``benchmarks/`` directory for:

- ``benchmarks/cli.py`` — CLI entry point (`python -m benchmarks`)
- ``benchmarks/datasets.py`` — Dataset registry with sklearn, synthetic,
  and real-world toy dataset loaders (cached under ``benchmarks/.cache/``).
- ``benchmarks/metrics.py`` — Memory, timing, fidelity, and downstream model
  evaluation helpers.
- ``benchmarks/runner.py`` — Orchestration engine that isolates per-dataset
  failures and handles known issues (e.g. pandas extension dtypes).
- ``benchmarks/report.py`` — Markdown/JSON/CSV reports and optional matplotlib
  plots.
- ``benchmarks/__init__.py`` / ``benchmarks/__main__.py`` — Package scaffolding.

### Quick smoke test

```bash
python -m benchmarks --datasets iris,wine --no-parallel --no-downstream \
    --no-transform-check --output-dir ./results
```

This produces ``results/report.md``, ``results/results.json``, and
``results/results.csv``.

### CLI flags

| Flag | Default | Description |
|---|---|---|
| `--datasets` | ``all`` | Comma-separated dataset names. |
| `--core-only` | `False` | Exclude real-world datasets. |
| `--offline` | `False` | Do not download datasets. |
| `--list-datasets` | — | List available datasets and exit. |
| `--configs` | ``default`` | Comma-separated config presets. |
| `--repeats` | `3` | Number of timing repetitions. |
| `--warmup` | `1` | Warmup repetitions before timing. |
| `--cv` | `3` | Cross-validation folds for downstream. |
| `--seed` | `42` | Random seed. |
| `--no-parallel` | `False` | Run pandazip serially. |
| `--compare-execution` | `False` | Run both parallel and serial modes. |
| `--no-downstream` | `False` | Skip downstream ML evaluation. |
| `--no-transform-check` | `False` | Skip the transform/check transformations. |
| `--plots` | `False` | Generate PNG charts (requires matplotlib). |
| `--strict` | `False` | Exit non-zero on unexpected failures. |
| `--quiet` | `False` | Suppress per-dataset output. |

### Status codes

Results carry a status: ``ok``, ``known_issue``, ``failed``, or ``skipped``.
``known_issue`` indicates a documented issue (e.g. ``nullable_dtypes`` with
extension dtypes). ``failed`` is unexpected and will cause a non-zero exit
with ``--strict``.

## License

MIT — see [LICENSE](LICENSE).
