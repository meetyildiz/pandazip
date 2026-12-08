# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.1] - 2026-12-08

### Added

- README "Benchmarks" section with results from a full benchmark-harness
  run (16 datasets): median ~4× deep-memory reduction, up to 17.3× on
  Titanic, downstream ML impact within ±0.001.
- Compression-ratio chart (`docs/images/compression-ratio.png`) embedded
  in the README; renders on both GitHub and PyPI.

### Changed

- Documentation only; no library code changes since 0.2.0.

## [0.2.0] - 2026-12-07

### Added

- `fit_transform` / `transform` pattern: learn compressed dtypes on a
  training frame and apply them to new data (scikit-learn-style API).
- Parallel column processing via `joblib` (`parallel=True`, the default),
  with a serial fallback.
- `pandas_int` option: float columns containing only whole numbers are
  converted to nullable `Int64`; fractional columns stay floating-point.
- Nullable-integer handling in `transform`: when a learned NumPy integer
  dtype meets `NaN`s, the column becomes `Int64` instead of crashing.
- Standalone benchmark harness (`python -m benchmarks`) measuring memory
  reduction, speed, fidelity, and downstream ML impact across toy and
  real-world datasets, with Markdown/JSON/CSV reports.
- CI test matrix on Python 3.11–3.13 including a benchmark smoke test.

### Changed

- Packaging migrated from legacy `setup.py` to `pyproject.toml`
  (PEP 621 metadata, PEP 639 SPDX license expression).
- `requires-python` raised to `>=3.11`, matching the tested CI matrix
  (previously claimed `>=3.6`).
- Tested against pandas 3.x; handles the dedicated pandas string dtype
  and non-NumPy dtypes in both `fit_transform` and `transform`.

### Fixed

- `transform()` no longer relies on deprecated implicit coercion of
  out-of-category values when casting categoricals (avoids
  `Pandas4Warning` on pandas 3, which becomes an error in pandas 4).
  Unseen categories still become `NaN`, as documented.
- Only whole-number floats are cast to `Int64` with `pandas_int=True`;
  columns with fractional values stay floating-point.
- Constructor banner now respects `verbose=False`.
- Renamed internal attribute `dtpes` to `dtypes`.

### Removed

- Unused root-level `utils.py` module (dead code).
- Duplicated sections in the README.

## [0.1.0] - 2022-11-10

### Added

- Initial public release on PyPI: downcast numeric columns to the
  smallest feasible dtype and convert low-cardinality object columns to
  categoricals, with optional parallel execution.

[0.2.1]: https://github.com/meetyildiz/pandazip/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/meetyildiz/pandazip/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/meetyildiz/pandazip/releases/tag/v0.1.0