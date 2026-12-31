# Ambient light: recording quality from observed readings

The workflow says where light readings exist, how many, how good they are and whether a study's own rules allow a window to be used. It gives no light exposure, behavioral, circadian or clinical measure. It never adds, estimates or moves a reading, and a reading stands for a moment, not for a span of time.

| Page | Contents |
|---|---|
| [methods.md](methods.md) | Rules, from source rows to eligibility |
| [field_dictionary.md](field_dictionary.md) | Every measure and field, with unit and null rule |
| [configuration.md](configuration.md) | Every setting |
| [migration.md](migration.md) | Moving from version 1, and going back |
| [../shared_processing.md](../shared_processing.md) | The code that this workflow shares with the accelerometer |

## Run a study

```bash
cortex2 ambient-light-quality --config study.yaml
```

Add `--eligibility-only` after a change of eligibility rules. It opens no source file. The command ends with status 1 if an episode failed.

```yaml
name: my_study
timezone: America/New_York
output_dir: out
windows:
  path: study_windows.csv
  participant_id_column: participant
  sensor_id_column: sensor_id
  start_column: start
  end_column: end
streams:
  ambient_light: {path: raw/ambient_light, filename_pattern: "ambient_light_*.csv"}
  screen: {path: raw/screen, filename_pattern: "screen_*.csv"}   # optional
analysis_windows: my_windows.csv      # optional
source_intervals: intervals.parquet   # optional
episode_links: links.csv              # optional
ambient_light: configs/ambient_light/digital_clinic_v2.yaml
```

The study tables follow the same rules as for the accelerometer: [study_inputs.md](../accelerometer/study_inputs.md).

From Python: `run_ambient_light_study(path)` for a study, and `run_episode(reader, episode_id, settings, folder)` for one episode with a reader of your own.

## Results

`out/ambient_light_observed/<profile>/` has `tables/`, `links/` and `run.json`. They always belong to one complete run. A run that failed or covered only some episodes leaves its results under `attempts/` and does not change them.

## Try it

```bash
PYTHONPATH=src python examples/ambient_light/run_demo.py --folder outputs/light_demo
```

It makes up its data, and shows the 61-second case of [methods.md](methods.md) and what is reused after a change.

## Profiles

| Profile | Status |
|---|---|
| `digital_clinic_v2.yaml` | The study's clock, windows and rules for days and weeks. How many readings an hour needs is **not decided**, so eligibility is unassessed |
| `alternative_example_v2.yaml` | Illustration only. Its 60 readings an hour are a candidate without evidence and never make a window eligible |
