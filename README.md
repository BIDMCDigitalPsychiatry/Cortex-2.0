# Cortex 2.0

**Cortex 2.0 — Reliability-Aware Personalized Health Phenotyping Engine**

Cortex 2.0 is an open-source framework for building reliable and personalized digital phenotyping pipelines from longitudinal smartphone and wearable data.

Cortex 2.0 is designed around the following processing chain:

```text
Raw sensing data
        ↓
Input adapters
        ↓
Canonical data representation
        ↓
Source / export availability
        ↓
Sensor observability and data quality
        ↓
Feature extraction
        ↓
Feature reliability
        ↓
Personalized baselines and deviations
        ↓
Clinical alignment
        ↓
Degradation and robustness analysis
        ↓
Personalized and transdiagnostic modeling
```

## Cortex 2.0 and legacy Cortex

Cortex 2.0 is a substantial redesign and extension of the original Cortex digital phenotyping framework.

The original Cortex implementation remains available as a legacy reference and comparison pipeline. Cortex 2.0 extends the framework with standardized ingestion, source availability, sensor observability, temporal missingness characterization, reliability-aware feature extraction, personalization, clinical alignment, degradation testing, and cross-pipeline validation.

Where appropriate, legacy Cortex, FOREST, RAPIDS, and other digital phenotyping pipelines can be evaluated alongside Cortex 2.0 to compare feature semantics, reliability, and transportability.

## Core principles

- Platform-agnostic architecture
- Standardized canonical sensing representation
- Separation of source availability from sensor observability
- Episode-aware participant identity
- Explicit distinction between missing data and behavioral zero
- Reliability-aware digital biomarker interpretation
- Participant- and feature-specific baselines
- Empirical evaluation of sensing degradation and feature robustness

## Current development status

The current implementation includes:

- canonical schemas
- generic CSV ingestion
- mindLAMP adapter
- GPS, accelerometer, and screen canonicalization
- episode-aware source identity
- virtual canonical streaming
- source-file manifests
- temporal file indexing
- source-file integrity checking
- source/export boundary representation
- source availability classification
- GPS and accelerometer temporal data quality
- ambient light recording quality on observed readings only (see [docs/ambient_light](docs/ambient_light/README.md))
- weekly clinical and daily survey GPS features with their recording quality (see [docs/gps](docs/gps/README.md))
- GPS, accelerometer and ambient light over the same exact windows (see [docs/multimodal](docs/multimodal/README.md))
- Reliability, missing data and rules, assessed by controlled loss (see [docs/validation](docs/validation/README.md))
- accelerometer preprocessing, data quality and epoch features on observed readings only (`cortex2_engine.accelerometer`; see [Accelerometer](#accelerometer))
- screen observation summaries
- temporal missingness metrics
- automated validation tests

The current test suite has 156 passing tests.

Cortex 2.0 is under active development and interfaces may change as the reliability, personalization, clinical alignment, degradation, and external-pipeline validation components are expanded.

## Installation

Install in editable mode:

```bash
pip install -e .
```

This installs the core dependencies. The accelerometer package uses NumPy,
pandas and pyarrow; it no longer calls SciPy, which stays a declared
dependency for other modules. This version of the accelerometer package is
tested with Python 3.11, NumPy 2.4, pandas 3.1 and pyarrow 26. The older
declared minimums (`numpy>=1.24`, `pandas>=1.5`, `pyarrow>=12`) are declared,
not tested with it.

Not declared (they predate the accelerometer features and are not in the
core list): `cortex2_engine.features.gps_literature` imports scikit-learn,
and the scripts in `workflows/` also need packages such as matplotlib,
statsmodels, scikit-learn, timezonefinder, Pillow, LAMP-core, usaddress,
us, patsy, orjson, tqdm, pyproj and pyogrio. Install them separately to
run those scripts.

For development dependencies:

```bash
pip install -e ".[dev]"
```

Run the test suite:

```bash
pytest -q
```

## Accelerometer

`cortex2_engine.accelerometer` turns one device's raw accelerometer rows
into a native table with provenance, then epoch data-quality tables and epoch
features. Every value rests on delivered readings: nothing is interpolated,
resampled or filled. Quick start, on synthetic data:

```python
import numpy as np, pandas as pd
from cortex2_engine.accelerometer import acc_intensity_features, preprocess, quality_tables

t = 1_700_000_400_100 + np.arange(300) * 200               # 60 s at 5 Hz, UTC ms
z = 1 + 0.3 * np.sin(2 * np.pi * 1.3 * (t - t[0]) / 1000)  # vertical motion, g
df = pd.DataFrame({"timestamp_ms": t, "x": 0.0, "y": 0.0, "z": z, "unit": "g"})
res = preprocess(df, window=(1_700_000_400_000, 1_700_000_460_000))
q = quality_tables(res, epoch_ms=10_000)
mad = acc_intensity_features(res, q.report, features="mad_native_5hz")
mad.epochs                                                  # value, n_used, reason
q.epochs[["n_slots_occupied", "n_slots_expected", "supported_pair_ms"]]
```

Public API (`cortex2_engine.accelerometer`):

- `preprocess(df, config=None, *, window=None, device_metadata=None, record_unit=None)`:
  raw rows to the native table, rate runs, segments and a report
  (`AccPreprocessResult`); settings in `AccPreprocessConfig`.
- `quality_tables(pre, *, epoch_ms=10_000, tz_name=None, ...)`: epoch,
  day, histogram and record quality tables (`AccQualityResult`).
- `acc_intensity_features(pre, quality_report, *, features=None)` returns one
  row per selected feature and quality epoch. Omit `features` for all six.
  Use `intensity_feature_names(pre).values()` for names and
  `f.report["features"]` for units. Retired selectors raise an error.
- `iter_lamp_jerk_pairs(pre)` yields historical pair values after preprocessing.
- [`inactive_duration(pre, tz_name=..., screen=...)`](docs/accelerometer/inactivity.md) returns daily continuous low-motion bouts with optional screen-off qualification.
- `acc_missingness(q.epochs)` gives occupancy, missingness class and gap onsets.
- `read_preprocess_outputs(paths, *, native_columns=None)`: reads the three
  preprocess files after checking their run identity.
- `JOIN_KEYS`: the footer keys that must match before a feature table is
  joined to a quality table.
- `bridges_missing`, `day_starts_utc_ms`, `full_record_unit` and
  `TimestampUnitError`: the missing-sample rule, local day starts, the
  record-level unit for slice runs, and the error for timestamps in seconds
  or microseconds.
- Parquet output: `cortex2_engine.accelerometer.tables` (`write_table`,
  `read_table`, `read_table_metadata`, `check_same_run`).

For a study of many recordings, use the
[study workflow](docs/accelerometer/study_pipeline.md). Start with the
[5 Hz workflow and equations](docs/accelerometer/intensity.md); users of the
earlier 5 Hz grid start with [migration](docs/accelerometer/migration.md).
Detailed references in `docs/accelerometer/`: `preprocessing.md`,
`quality.md`, `features.md`, `evidence.md` and `decisions.md`.

## Command line

```bash
cortex2 version
cortex2 info
```

## Repository structure

```text
src/cortex2_engine/
    accelerometer/
    adapters/
    canonical/
    quality/
    engines/
    features/
    baseline/
    clinical/
    degradation/
    transportability/
    validation/
    visualization/

workflows/
tests/
configs/
feature_registry/
docs/
examples/
```

## Project status

Cortex 2.0 is currently an early research and development version.
