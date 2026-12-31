# Ambient light: from version 1 to version 2

Version 1 credited each reading with up to two seconds and judged windows by the sum. Version 2 counts readings. **The two do not give the same eligibility, and no setting makes them do so.**

## Settings

Version 1 settings are refused before any output. The message names each one.

| Version 1 | Version 2 |
|---|---|
| no version | `settings_version: 2` |
| `observation_time.max_credit_s`, `terminal_sample` | Remove. A reading stands for no time |
| `eligibility.min_hour_recorded_s: 300` | `min_hour_readings`. **Not a conversion.** State a number for your study, or `null` |
| `eligibility.min_hour_samples` | `min_hour_readings` |
| `eligibility.min_hour_color_share` | `min_hour_color_fraction`, a share of readings |
| – | `eligibility.rule_version`, `rule_status` (`study_rule` or `candidate`) |
| `context.screen_assignment`, streams other than `screen` | Remove. Other sensors wait for Phase 6 |
| `computation.unreadable_files`, `read_retries` | `ingestion.unreadable_files`; a late failure ends the episode |
| `source_ownership` in the study file | `enrollment_id` in the window table or `episode_links`, and `source_intervals` |

## Fields

| Version 1 | Version 2 |
|---|---|
| `recorded_s`, `recorded_h`, `coverage`, `coverage_of_available` | None. See `n_valid`, `occupancy_fraction`, `gap_ms` |
| `zero_s`, `zero_share` | `zero_n`, `zero_fraction` (of readings) |
| `color_valid_s`, `color_valid_share` | `color_valid_n`, `color_valid_fraction` |
| `n_zero_episodes_started`, `zero_episode_*_s` | `n_zero_runs_started`, `zero_run_*_readings` |
| `n_bins`, `observed_bin_share`, `unobserved_*` | `n_occupancy_bins*`, `occupancy_fraction`, `*_empty_bin_run*` |
| `bounded_gap_s`, `edge_unobserved_s` | `gap_ms`, `edge_silence_ms` |
| `recording_dispersion` | `reading_dispersion`, from counts |
| `bouts_per_recorded_h` | None |
| other names in `_s` | the same in `_ms` |
| `exclusion_reasons` | `rule_result`, `reasons` |
| `recorded_screen_*`, `p_*_given_*` | `n_valid_screen_*`, `screen_on_fraction` |

## What stays and what changes

The same in both: decoding, valid lux and color, repeats and conflicts, order, gaps and the 10-second rule, interval classes, clock and windows. On the synthetic comparison of six recordings all admitted readings and 107,512 window figures were equal.

| Changed on purpose | Why |
|---|---|
| Everything from credited time is gone | It was never measured |
| Eligibility is `unassessed` until an hour rule is decided | 300 seconds say nothing about a number of readings |
| Readings of different phones are kept apart; files without an id too | Version 1 put them together, so two phones could repeat or contradict each other |
| A named unit other than lux makes a reading invalid | Its number is not lux |
| Screen shares count readings, and use only events inside the episode | Time shares came from credit |
| A window outside the declared source that has readings keeps them | A declaration can be wrong |

## Results on disk

Version 2 writes to `ambient_light_observed/<profile>/`. It never reads, reuses or changes `ambient_light/`, where version 1 wrote. Saved stages of version 1, or with another schema or code version, are not accepted, whatever stage they are.

## Going back

* **To an earlier result of version 2:** the study folder keeps the one before in `generations/`. Point `published` at it with one rename. This is safe while no run is active:

  ```bash
  ln -s generations/<earlier run> published.new && mv -fh published.new published   # Linux: mv -T
  ```

* **To version 1:** its results are where they were. Run it from its own checkout, with its own settings and `output_dir`. Version 2 cannot run a version 1 profile.
* **To remove version 2:** delete `ambient_light_observed/`. No other workflow reads it.
