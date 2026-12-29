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
- accelerometer preprocessing, data quality and epoch features: five primary features and MAD as a secondary feature, with sensitivity variants (`cortex2_engine.accelerometer`; see [Accelerometer](#accelerometer))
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

This installs the core dependencies, SciPy included: the accelerometer
features run their filters with `scipy.signal.sosfilt`
(`docs/accelerometer/features.md`, Filters), so importing
`cortex2_engine.accelerometer` needs SciPy. Its preprocessing and quality
code does not call SciPy; it uses NumPy and pandas, and pyarrow for Parquet
files. `scipy>=1.13.1` is the declared minimum and the oldest version tested;
the newest tested is 1.17.1. The accelerometer package
(`cortex2_engine.accelerometer`) is tested in two environments: Python 3.10
with NumPy 1.26, pandas 2.2, pyarrow 25 and SciPy 1.13.1, and Python 3.11
with NumPy 2.4, pandas 3.1, pyarrow 26 and SciPy 1.17.1. The older declared
minimums of the other dependencies (`numpy>=1.24`, `pandas>=1.5`,
`pyarrow>=12`) are declared, not tested with it.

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
into a native table and a canonical 5 Hz grid with provenance, then
epoch data-quality tables and epoch features. Quick start, on synthetic
data:

```python
import numpy as np, pandas as pd
from cortex2_engine.accelerometer import acc_intensity_features, grid_5hz, preprocess, quality_tables

t = 1_700_000_400_000 + np.arange(300) * 200               # 60 s at 5 Hz, UTC ms
z = 1 + 0.3 * np.sin(2 * np.pi * 1.3 * (t - t[0]) / 1000)  # vertical motion, g
df = pd.DataFrame({"timestamp_ms": t, "x": 0.0, "y": 0.0, "z": z, "unit": "g"})
res = preprocess(df, window=(int(t[0]), int(t[0]) + 60_000))
grid = grid_5hz(res.native, res.segments)
q = quality_tables(res, grid, epoch_ms=10_000)
f = acc_intensity_features(res, grid, q.report, features="enmo_native_5hz")
# Reuse the processed tables for another selection.
motion = acc_intensity_features(
    res, grid, q.report, features=["mad_uniform_5hz", "jerk_native_5hz", "jerk_lamp_native_5hz"]
)
f.epochs, f.report
```

Public API (`cortex2_engine.accelerometer`):

- `preprocess(df, config=None, *, window=None, device_metadata=None, record_unit=None)`:
  raw rows to the native table, rate runs, segments and a report
  (`AccPreprocessResult`); settings in `AccPreprocessConfig`.
- `grid_5hz(native, segments)`: the canonical 5 Hz grid.
- `quality_tables(pre, grid, *, epoch_ms=10_000, tz_name=None, ...)`: epoch,
  day, histogram and record quality tables (`AccQualityResult`).
- `acc_intensity_features(pre, grid, quality_report, *, features=None, include_gap_filled=False)`
  returns one row per selected feature and quality epoch. Omit `features` for all eleven.
  Use `intensity_feature_names(pre).values()` for names and `f.report["features"]` for units.
  `feature_tables` preserves the ten original labels for existing notebooks.
- `iter_lamp_jerk_pairs(pre)` yields historical pair values after preprocessing.
- [`inactive_duration(pre, tz_name=..., screen=...)`](docs/accelerometer/inactivity.md) returns daily continuous low-motion bouts with optional screen-off qualification.
- `acc_missingness(q.epochs)` gives grid coverage, missingness class and gap onsets.
- `read_preprocess_outputs(paths, *, native_columns=None, grid_columns=None)`:
  reads the four preprocess files after checking their run identity;
  `FEATURE_NATIVE_COLUMNS` and `FEATURE_GRID_COLUMNS` are the columns
  `acc_intensity_features` needs.
- `JOIN_KEYS`: the footer keys that must match before a feature table is
  joined to a quality table.
- `bridges_missing`, `day_starts_utc_ms`, `full_record_unit` and
  `TimestampUnitError`: the missing-sample rule, local day starts, the
  record-level unit for slice runs, and the error for timestamps in seconds
  or microseconds.
- Parquet output: `cortex2_engine.accelerometer.tables` (`write_table`,
  `read_table`, `read_table_metadata`, `check_same_run`).

Start with the [5 Hz workflow and equations](docs/accelerometer/intensity.md). Detailed references follow.

- `preprocessing.md`: signal processing, observation semantics, settings
  and constants, run identity.
- `quality.md`: quality measures, their denominators and interpretation.
- `features.md`: feature equations, units, inputs, availability and
  limitations.
- `evidence.md`: source checks and synthetic measurements behind the rules.
- `decisions.md`: current methodological decisions and rejected
  alternatives.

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
