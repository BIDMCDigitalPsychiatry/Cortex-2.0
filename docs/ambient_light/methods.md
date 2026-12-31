# Ambient light: methods

Values are those of `digital_clinic_v2`. Setting names are in brackets.

## 1. Source

iPhone SensorKit exports, `ambient_light_<source id>_<number>.csv`.

| Column | Read as |
|---|---|
| `timestamp` | UTC milliseconds. A time that is missing, not a number, or outside 1973 to 2100 is counted and left out |
| `lux` | `{'value': 12.0, 'unit': {'symbol': 'lx'}}` or a plain number. The text is searched, never run. Another unit makes the reading invalid (`other_unit`). A missing unit is taken as lux |
| `chromaticity` | `{'x': 0.33, 'y': 0.35}`, optional |
| `placement`, `device_id` | Optional text, kept as written |

Files may overlap and rows may be out of order. Both are handled exactly: a row waits until no unread file can hold an earlier one. If too many rows would wait (`computation.max_buffered_rows`, for all devices together), the run stops. Nothing is written to disk to make room.

**Devices.** Readings of two phones are never compared or joined. A file without device ids is a source of its own: `unknown`, or `<unidentified>-1`, `-2`, … where there are several. They become one phone only if the study states it (`ingestion.unidentified_files: one_device`), which the table `devices` then shows.

## 2. Which readings count

| Step | Rule |
|---|---|
| Valid lux | Finite and zero or more. Zero is a value. 150,000 lux is counted as a candidate limit and stays valid |
| Color | Valid if x > 0, y > 0 and x + y < 1. Color never decides about lux |
| Repeats | Same time, lux and color on one phone: one stays |
| Conflicts | Different valid readings at one time on one phone: none is used |

`rows in episode = valid + invalid + repeats + conflicts`, or the run stops.

Nothing is interpolated, imputed, resampled or filled, in any step or file. Which reconstruction suits a later analysis is for its researcher to decide, outside this workflow. No reading is saved: only sums, bouts, runs and counts are.

## 3. Counts and fractions

`n_valid` is the number of admitted readings of one device in the window.

```text
zero_fraction        = zero_n / n_valid
color_valid_fraction = color_valid_n / n_valid
```

Numerators and denominators are added first and divided once. Both fractions are null if `n_valid` is zero or unknown. They are shares of readings. A phone that records more often in the light has more readings there, so they are not shares of time.

**Example.** Lux 0, 10, 20 and 30 at 0, 1, 2 and 60 seconds; color valid for two; window of 61 seconds.

| Window | `n_valid` | `zero_fraction` | `color_valid_fraction` |
|---|---|---|---|
| [0, 61) s | 4 | 1/4 | 1/2 |
| [3, 60) s | 0 | null | null |

The second window has no reading, no measured zero and nothing to judge. Without the reading at 2 seconds the first has three readings.

## 4. No covered time

A reading is a point. How long the light stayed as it was, and whether the sensor was on in between, is not known. So `supported_ms` is null and `support_status` is `not_identifiable`. The estimate of version 1 (up to two seconds for each reading) is not made at all, and `estimated_ms` is null.

| Measure | Definition |
|---|---|
| Interval | From one admitted reading to the next |
| Gap | An interval of more than 10 seconds (`bout_gap_s`). Exactly 10 seconds is none |
| Bout | Readings between two gaps. Its length is a span from first to last reading; one reading has length 0 |
| Edge silence | Time of a window before the first or after the last reading of the episode. It is no gap: there is a reading on one side only |
| Run of zeros | Consecutive zero readings within a bout, reported as a number of readings |

Bouts, gaps and runs count in the window where they start. `gap_ms` and `edge_silence_ms` are the time inside the window. `bout_rate_hz` is the pace within bouts; it expects nothing elsewhere, and clock drift is not judged.

**Occupancy** counts bins of 15 minutes (`segment_minutes`) on the UTC grid from 1970. A bin is `[start, end)`, and counts for every window it touches. Only readings inside both the bin and the window occupy it. `n_occupancy_bins_cut` says how many bins are partial. A bin with one reading is occupied, not covered. The shared fields for expected bins stay null, because no cadence is expected.

## 5. Windows

All bounds are UTC milliseconds, start included and end not.

| Window | Rule |
|---|---|
| Hour | Local clock. The repeated autumn hour is two windows, the skipped spring hour none |
| Day | From 04:00 (`day_start`): 23, 24 or 25 hours |
| Calendar day | Midnight to midnight |
| Time of day | Named clock window of the day in which it starts |
| Week | Seven days from the study start, the first valid reading or a weekday (`week_start`) |
| Rolling | `rolling_days` ending with each day; whole windows only |
| Supplied | Exactly the given bounds |

Every window is reported, also without a reading. One that the episode cuts keeps its asked bounds in `nominal_*`. If weeks count from the first reading and there is none, `anchor_state` is `not_established` and the first study day is used. Windows are sums of whole segments that are cut at every edge a window needs; an edge that was never saved needs the source again and is never approximated.

## 6. States

| `observation_state` | Readings | Counts |
|---|---|---|
| `observed` | yes | numbers |
| `observed_outside_declared_source` | yes, only where the source is declared to have none. Kept and counted in `n_valid_outside_declared` | numbers |
| `only_unusable_observations` | rows, none usable | 0 |
| `no_observation`, `source_empty` | the source was read and has none | 0 |
| `outside_declared_source` | none, and none could be | 0 |
| `no_source_file`, `source_unreadable`, `outside_episode` | not known | null |

A failed episode has one row in `status` and nothing else. Without a declared source interval `source_status` is `boundary_unknown`.

## 7. Eligibility

It reads only the window tables. An hour, or the part of it inside a window, is usable with at least `min_hour_readings` valid readings and `min_hour_color_fraction`. A day needs 4 usable hours from 06:00 to 18:00, a week or supplied window 4 eligible days.

| `rule_result` | Meaning | `is_eligible` |
|---|---|---|
| `passed`, `failed` | Judged. `reasons` names each rule that failed | true, false; null for a candidate rule |
| `unavailable` | Nothing was observed; `reasons` has the state | false |
| `unassessed` | No rule, or it is not decided | null |

`is_computable` only says that a reading exists. Every window keeps its counts, whatever the rules say.

**Open decision.** The study has not said how many readings an hour needs. The former 300 credited seconds have no equal number of readings, because that depends on how densely a phone recorded. The profile states `min_hour_readings: null` and everything built on hours is `unassessed`.

## 8. Screen context (optional)

Each reading is counted by the screen state at its own time. A state is known between two events of the episode that are at most 2 hours (on) or 12 hours (off) apart. Everything else, and the time before the second change of the episode, is `unknown`, never off. Events outside the episode are not used. The screen stream changes no light result, and its failure is named in `context_state`. Relations to other sensors wait for Phase 6.

The screen files of a person are listed once per episode: the configured folder and pattern, and the exact source id. This one list gives the key of the saved stage, the files that are read and their count. A file outside the pattern is never opened and changes nothing. With no file in the list, the state is `no_events` and every count is null. If a listed file changes, comes or goes before the reading ends, the stream has `failed` and nothing is saved.

The key holds each file's path, size, modification time, change time and inode. So a file that is replaced by another of the same size and modification time is read again. The key rests on this metadata and not on the content: if a file system reports the same values for different data, the change is not seen. Copying or restoring the same files also changes the key, and then only the screen context is made again.

## 9. Reuse

| Stage | Made again when |
|---|---|
| readings | files, device rule, gap, interval classes, boundary values, segment length or their code change, or a window needs a new edge |
| context | readings, screen files or its limits change |
| windows | readings, time settings, supplied windows or source intervals change |
| eligibility | windows or rules change |

An eligibility-only run opens no source: no scan, light file or screen file. What it lacks fails with `InventoryError` or `RawReadNotAllowed`. A screen stream that failed is not saved, so such a run then fails and a normal run is needed.

## 10. Memory

One limit, at most half of the physical memory, holds for the parent and all workers. The adapter estimates its steps from these measured figures (made-up data, macOS, Python 3.11):

| Step | Measured | Assumed |
|---|---|---|
| Parsing and decoding, per row | about 500 bytes | 1,500 |
| Waiting for order, per row | 182 bytes | 200 |
| Screen events, per row of a chunk | up to 985 bytes | 2,000, and 8 per byte of the file |
| Window tables, one device, 100 windows over one hour with 1,800 runs of zeros | 3.1 MB | 4.6 MB |

Windows may overlap in any way. No step lists the runs or gaps of every window: medians are made in batches of 16,384 values, a window with more is worked on alone from one copy of its values, and the time of gaps comes from running totals. So the scratch space grows with the runs plus the windows and never with their product. The hours of each window are kept, because eligibility needs them; they are counted before they are made.

Memory is asked for before windows are laid out, before a worker is started, before a screen chunk is read, and again with the real numbers of runs, gaps and devices before the first window is described. A step that does not fit is not begun.

## 11. Limits

* The cause of a gap is unknown: phone not used, sensor covered, permission, system or export.
* The export does not state the sensor's accuracy, sampling plan or upper limit. Light at the phone is not light at the eye.
* One time zone per study. Overlapping episodes of one source are processed apart.
* A clock window that passes midnight and began on the day before the episode is not listed.
* No rule here is validated for a scientific use.
