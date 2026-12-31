# GPS, accelerometer and ambient light over the same time

One plan of exact windows is made from study tables. Each sensor is then processed by its own workflow over that plan, with its own rules. Joint figures come from what was recorded at the same time. A missing sensor removes no window and no person.

| Page | Contents |
|---|---|
| This page | Method, study file, commands, worked examples, reuse, limits, rollback |
| [field_dictionary.md](field_dictionary.md) | Every table and column with unit, numerator, denominator and null rule |
| [../shared_processing.md](../shared_processing.md) | Flow chart of the three sensors, and the code they share |

## A shared hour is not shared time

```
              09:00               09:20               09:40               10:00
 GPS            |###################|                   |                   |
 motion         |                   |###################|                   |
 light          |                   |                   |. . . . . . . . . .|

 60 min bin     |  GPS, motion and light: yes                               |   1 of 1
 20 min bins    |  GPS only         |  motion only      |  light only       |   0 of 3
 GPS and motion at once                                                         0 ms
 with light at once                                                         undefined
```

All three sensors recorded in this hour. None of them recorded while another did. A count of shared hours therefore says nothing about simultaneous observation, and these are reported apart.

## Three questions

Each is answered for every sensor, pair and the triple.

| Question | Table | What is counted |
|---|---|---|
| In how many bins does every sensor have a reading? | `joint_occupancy` | Bins with at least one admitted reading of each sensor, of all bins asked for. Bins are occupied, not occupied or unknown |
| Do all sensors pass their rules? | `joint_eligibility` | The existing rule of each sensor for its measure in this very window |
| For how long do they support time at once? | `joint_support` | Milliseconds: supported time of each sensor cut to the window, joined within the sensor, intersected between sensors |

**Supported time** follows each sensor's existing rule. GPS: two consecutive fixes of one UTC day at most 60,000 ms apart. Accelerometer: two consecutive readings of one segment whose distance fits the measured rate (150 to 250 ms at 5 Hz). Joint support is never the smaller of two durations, counts or bins.

**Support does not need a reading in the window.** Two readings support the time between them. A window that lies between them has that support and no reading of its own:

```
 ms after 09:00     0                 4050 4150                    10000   11000
 GPS                x=====================================================x        two fixes, one accepted pair
 motion             x=x=x=x=x=x=x=x=x=x=x=x=x=x=x=x=x=x=x=x=x=x=x=x=x=x=x=x=x=x=   a reading every 200 ms
 light                                  o 4080

 window                  GPS fixes   motion readings   GPS and motion at once   light readings in it
 [0, 11000)                  2             55                10,000 ms                   1
 [2000, 8000)                0             30                 6,000 ms                   1
 [4050, 4150)                0              0                   100 ms                   1
```

Readings, occupied bins and supported time are therefore taken each from its own evidence. Supported time is cut to the link of its source and to the members of the window. A sensor with support and no reading in a window is `supported_only` in `evidence_state`. It has 0 readings, occupies no bin and gets no measure or eligibility from it. A pair that the sensor's rule refuses supports nothing, however short the window. Its device counts in `n_devices`, so `devices: single` holds there as well.

**Light has readings and no duration.** Every duration and fraction of time that includes light is null with the reason `light_readings_are_points`. `light_in_support` counts how many light readings fall into time that GPS and the accelerometer both support. That is a count and never seconds.

**Unknown is not empty.** A bin is *not occupied* only if at least one sensor is known to have nothing there. That needs a verified link, a source whose every file was read, and no declared absence. Everything else is `unknown`, and `fraction` is then null. `fraction_of_known` leaves the unknown part out of the denominator. A file that is empty, unreadable or partly readable makes its whole link unknown. Readings that were found still count.

**Eligibility.** A combination is `eligible` only if every sensor is. Otherwise the first that applies of `ineligible`, `failed`, `unavailable`, `unassessed` is the answer, and `reasons` lists every sensor. No rule is a pass by default: a missing rule, a candidate rule and several devices under one rule are `unassessed`. A device is left aside here only if every file was read and it has no reading in the window. The sets are named in the study file. Without one, `joint_eligibility` is empty and `sensor_eligibility` still has every result.

**Missingness** is described in `co_observation` with one word per window and combination, and with what is known of each sensor. No cause is named.

| Word | Meaning | `basis` |
|---|---|---|
| `observed_together` | The recordings share a moment of the window | `shared_support`: GPS and motion support it. `light_in_support`: a light reading lies in time that every other sensor of the combination supports |
| `different_times` | All recorded in the window, and never at one moment | `separate_times`: the times in which each can have recorded nowhere meet |
| `insufficient_evidence` | Cannot be told | `shared_bins_only`: all occupy one bin. `no_decisive_evidence`: nor that. Null: a sensor itself is not known |
| `some_absent`, `all_absent` | Known to have neither a reading nor support in the whole window | null |
| `source_unavailable` | No link, no file, or no file that can be read | null |
| `processing_failed` | An error of the run | null |

**A bin decides nothing here.** Sensors can occupy one hour, or one second, one after the other, and a window can be shorter than any bin. The narrowest bin that all occupy stands beside the word in `narrowest_shared_bin_ms`, with `shared_supported_ms` and `n_light_in_support`, each on its own. `observed_together` is about recording: `n_observed` and `n_supported_only` say which sensors have a reading in this window.

*Separate* needs proof. Readings lie in occupied bins. If every reading of a sensor is in a supported pair, all of them also lie on its supported stretches, both ends included. What is left as possible, with all unknown time added, must have no moment in common. For this the evidence keeps the number of readings in no supported pair, and for light the number of readings in the possible time of the others. It keeps no time of a reading. Fixes too far apart to support time therefore often leave `insufficient_evidence`, unless bins separate them. So does a light reading exactly at the last fix, since the end of an interval is outside of it. With `light_in_support: false` light is not counted, and only bins can separate it.

Failing an eligibility rule is counted beside it in `n_ineligible_sets`. It is no missingness.

## The plan

* **Identities.** Study, person, enrollment, source, device, period of a source (*episode*) and window are separate. A source belongs to an enrollment only through a link with evidence and effective dates. Nothing is joined by person or by date alone.
* **Windows** are half-open intervals in whole UTC milliseconds. `daily`: every study day of an enrollment. `weekly`: the days −6 to 0 of an assessment. `supplied`: given bounds. Study days are calendar days of the named zone: seven days are 167, 168 or 169 hours in New York, and always 168 in UTC.
* **Members.** A window can consist of several intervals (`parts`), and it is cut at its enrollment (`partial: clip`) or left out with a reason (`exclude`). `member_ms` is the time really asked for and the denominator everywhere. `window_key` changes with any member.
* **Refused before any sensor file is listed:** a source with two persons at one time, a link given twice, an enrollment under two persons, a person with several enrollments and no `enrollment_id`, overlapping enrollments, and windows in `sensor_windows` with the id of a planned one and other time in them, also when only the inner intervals differ.

Every requested window stays in `windows`. Those left out have `exclusion_reason` and are counted in `cohort_accounting`.

## Measures of a window

| Sensor | Available for | Otherwise |
|---|---|---|
| Accelerometer | any bounds, from whole ten-second epochs as in its own study | |
| Light | any bounds, from readings | |
| GPS, `daily_ema` profile | exactly one whole UTC day | `defined_for_one_whole_utc_day_only` |
| GPS, `clinical_weekly` profile | whole UTC days within seven UTC days ending with the assessment | `defined_for_the_utc_days_of_a_clinical_week_only` |

Entropy, displacement, places and trips cannot be put together from other days or from parts. A UTC day is never shown as a local one, nothing is prorated, and New York trip dates stay as they are. GPS support and occupancy exist for any window.

A window of several members adds counts: the accelerometer mean is over all epochs, and a light fraction over all readings. A source that is linked to only a part of a window has no measure there (`link_covers_part_of_window`). Its observations count in that part.

Light windows that are exactly one study day of the light profile are judged by that profile's rule for a day, all others by its rule for windows. An accelerometer window is judged by `min_window_epoch_coverage`, which the shipped profiles leave open: the result is `unassessed`, `no_rule`. GPS has a rule for shared entropy of a day only.

## Several devices or sources

`sensor_windows` has one row for each device and one `combined` row for each sensor and window. With `devices: union` time and bins of several devices are joined, and what two of them cover counts once. With `devices: single` a window with more than one device has no combined result. Measures are never combined over devices.

**Windows that overlap.** Such a window says nothing of a shorter one inside it in which one device recorded alone. In `time_profile` and `cohort_summary` the time of a sensor is therefore unknown for this reason only where *every* window that covers it has several devices. This is decided for each population on its own: `requested` looks at all included windows, `eligible:<set>` at those that are eligible for that combination. Lifting the restriction adds nothing. Time without a link, without support or in an unread file stays what it is, and nothing is supported from the last reading of one device to the first of the next.

Phone A records motion at 5 Hz in `[0, 60)` s and phone B in `[60, 120)` s, with `devices: single`:

| Windows | Requested | Supported | Known without | Unknown | Occupied hours |
|---|---:|---:|---:|---:|---|
| both minutes | 120,000 ms | 119,600 | 400 | 0 | 1 of 1 |
| both minutes and `[0, 120)` | 120,000 ms | 119,600 | 400 | 0 | 1 of 1 |
| `[0, 120)` and one minute | 120,000 ms | 59,800 | 200 | 60,000 | 1 of 1 |
| `[0, 120)` alone | 120,000 ms | 0 | 0 | 120,000 | 0 of 1, 1 unknown |

In each of them `[0, 120)` itself has no combined result, with the reason `several_devices`.

Accelerometer files without a device id count as separate devices, as in its own study.

## Study file

```yaml
name: my-study
profile: aligned                 # folder of the results
output_dir: out
enrollments: enrollments.csv     # participant_id, enrollment_id, period_start, period_end
source_links: source_links.csv   # participant_id, enrollment_id, stream, source_participant_id,
                                 # evidence; optional: effective_start_utc or _ms, effective_end_utc
                                 # or _ms, phone_platform, cadence
# aliases: aliases.csv           # participant_id (other name), alias_of, evidence
# source_intervals: declared.csv # declared times of the sources
# sensor_windows: {gps: gps_windows.csv}   # must be the windows of this plan

windows:
  kind: daily                    # daily, weekly (assessments: file), supplied (table: file)
  timezone: America/New_York
  day_start: "04:00"
  partial: clip                  # or exclude
  # parts: parts.csv             # window_id, enrollment_id, start_ms, end_ms

bins:
  widths_ms: [3600000, 300000]
  anchor: window_start           # or utc_epoch
  partial: exclude               # a bin counts if all of it is asked for; or clip

sensors:
  gps: {profile: configs/gps/daily_ema_v1.yaml, path: raw/gps, references: references}
  accelerometer: {profile: configs/accelerometer/four_measure_v2.yaml, path: raw/acc}
  ambient_light: {profile: configs/ambient_light/digital_clinic_v2.yaml, path: raw/light}

devices: union                   # or single
light_in_support: true
eligibility:
  main:
    gps: {measure: shared_eligible_location_entropy_nats}
    accelerometer: {measure: original_jerk, rules: per_feature_v2}
    ambient_light: {measure: zero_fraction}

computation: {workers: 1, memory_fraction: 0.5}
```

Paths are relative to the file. `period_end` is included when it is a date. Local days read the dates of the enrollments as study days; UTC days read UTC dates. `measures: [...]` under a sensor chooses its measures. A name that the sensor does not have is reported as `no_such_measure`.

Window resolutions and context streams of a sensor's profile are not used here. All other settings of the profile hold.

## Run it

```bash
PYTHONPATH=src python -m cortex2_engine.cli multimodal --config study.yaml
```

| Option | Effect |
|---|---|
| `--reuse-only` | Opens no sensor file, scans included. What is not saved is refused |
| `--participant` | One person, may be repeated. Never published |
| `--check` | Computes nothing. Compares the published study with the study file and tables |

Exit code 0: done. 1: refused, or an enrollment failed.

```python
from cortex2_engine.multimodal import load_multimodal_study, read_table, run_multimodal_study

if __name__ == "__main__":       # needed with more than one worker
    out = run_multimodal_study(load_multimodal_study("study.yaml"))
    support, _ = read_table(f"{out['root']}/tables/joint_support.parquet")
```

An example with made-up recordings:

```bash
PYTHONPATH=src python examples/multimodal/run_demo.py --folder outputs/joint_demo
```

## Worked examples

1. **Overlap.** GPS supports `[0, 10)` and `[20, 30)` s, motion `[5, 25)` s. Shared are `[5, 10)` and `[20, 25)`: 10 s. The smaller of the two sums would be 20 s. Light readings at 4.999, 5, 9.999, 10, 15, 20, 24.999 and 25 s: four of eight lie inside. The end of an interval is outside of it.
2. **Six readings** of a 5 Hz recording at 0, 200, 400, 600, 1000 and 1200 ms in 1,400 ms: six of seven 200 ms slots are occupied. Four pairs of 200 ms give 800 ms of support. The pair over 400 ms gives none. It is one of the five pairs of the original jerk. Nothing is added at 800 ms.
3. **Light** of 0, 10, 20 and 30 lux at 0, 1, 2 and 60 s, two with a color: zero fraction 1/4, color fraction 1/2. From 3 to 60 s there is no reading, which is a count of 0 and no duration.
4. **Unknown.** GPS has a fix in 2 of 24 hours. The accelerometer file cannot be read. Jointly occupied: 0, not occupied: 22, unknown: 2.
5. **No whole bin.** In the drawing above, light is moved to 0 ms, and the window is `[0, 6000)` with bins of one hour. No bin is whole, so none is assessed. GPS and motion share 6,000 ms and the light reading lies in it: `observed_together`, `light_in_support`. Every duration with light stays null.
6. **One hour.** A second window `[2000, 4000)` is added. The enrollment still asks for 6,000 ms in one clock hour, and that hour is occupied: 1 of 1.

## Cohort tables

`time_profile` adds up time and clock hours of each enrollment. Each moment counts once, however many windows and devices cover it.

* **Time** is cut at window edges, so `requested_ms`, `supported_ms` and `unknown_ms` are exact.
* **Hours** are not. `n_hours` is the number of real local clock hours in which the population asks for any time. The pieces that windows cut out of an hour are put together again for each sensor, and then the sensors are compared. An hour is occupied if every sensor has a reading somewhere in the time asked for, also in different pieces. It is unknown if that may be so. More windows in the same time change nothing.
* The hour that repeats in autumn is two hours. The one that is left out in spring is none.
* `requested` and every `eligible:<set>` put together their own pieces. An hour can be occupied in one and not in the other.
* A study day that starts within an hour, such as 04:30, shares that hour with the day before. It counts in both days and once in `all`.

`cohort_summary` adds that up by combination and by person, study day, local hour, weekday and, where the link table gives them, phone platform and cadence. Two figures stand side by side:

* `pooled_fraction`: shared over known time of all persons. A person counts by known time.
* `participant_mean`: the mean over persons of each one's fraction. Every person counts once.

`population` is `requested` or `eligible:<set>`. A set that nobody passes has no rows there; `cohort_accounting` has its count of zero.

`cohort_accounting` gives each participant, enrollment, window and bin one answer in each scope. The answers add up to `n_total`, or the run stops.

These tables describe what was recorded. They give no cause and no measure of reliability, and they validate no threshold.

## What is saved and reused

```
<output_dir>/multimodal/<profile>/
  sensors/                each sensor's inventory and stages, made for this plan
  evidence/<sensor>.recording   fingerprints of the rows that all of this was made from
  evidence/<sensor>.support     supported time as merged intervals, and totals
  evidence/<sensor>.counts      readings per window, bin and piece of a clock hour, and those
                                in no supported pair; zeros left out
  evidence/ambient_light.in_support    readings in supported and possible time of the others
  generations/<run>/      complete results; the last two are kept
  published, tables, run.json   -> the last complete result
```

No reading, coordinate or single time of a reading is saved. The first and last time of a supported stretch are.

| Change | Made again | Files opened |
|---|---|---|
| Eligibility sets, device policy, accelerometer window rule | results | none |
| Bins | counts of all sensors | all |
| Windows inside the same enrollments and links | counts, measures of new windows | all |
| One file, also when its size and time of modification are the old ones | the stages of that source; light readings in changed GPS or motion support | of that source, and light |
| Sensor settings that decide which readings count | the stages of that sensor | of that sensor |
| Code of a stage, or a schema | that stage | as needed |
| From an earlier version of these tables | evidence of all sensors and all results; the sensors' own stages stay | all, once |
| From a study without the table `recordings` | everything, once | all, once, scans included |
| Workers, chunk size, memory limit | nothing | none |

A stage is reused only if its files, link, declared times, settings, exact intervals and code are the same and its tables read back.

### Which recording a study was made from

The published table `recordings` has a SHA-256 of the rows that the study was given: for each source and each UTC hour with a row, and one for the source as a whole. It is taken from the rows on their way from the reader to the sensor's workflow. No file is read for it.

* **What it proves.** Two studies with the same fingerprint for an hour were given the same rows in it: times, values, device and order. Names, folders and times of files, chunk size, workers and study ids have no part in it, so a copy in another folder has the same fingerprints.
* **What it does not prove.** That the recording is right, or that a result was calculated correctly. An hour without rows has no line; the line of the source says that it was read. Other fingerprints mean other rows, or the same rows divided into files at another place within that hour.
* **One content for each source.** The two passes must give the same rows. The fingerprints are saved after everything that was made from the source. Saved results are used only while they are there and belong to the files as they are, by size, modification time and the file system's time of change. Otherwise the source is read again. Old values never get a new fingerprint.
* **A file that changes during a run.** All listed files are looked at again before the switch, without opening them. If one changed, nothing is published and the study before stays.
* **Copying, changing rights or attributes of a file** also changes its time of change. The source is then read once more, with the same result.
* `unit` says in which unit the whole accelerometer source was read. The validation workflow needs it to tell how far a change reaches.
* **Studies published earlier have no such table** and nothing can tell later what they read. `--check` refuses them. Run them again: this reads all recordings once. `--reuse-only` refuses instead of reading.

The table has no reading, coordinate, path or time of a reading. The fingerprint of an hour with very few readings could be found by trying values, so the table is participant data like the others.

**Two passes.** The first run opens a file once for the sensor's own measures and once for the joint evidence. In return the workflows of the single sensors stay unchanged, and each part is reused on its own. Both passes use the sensor's own readers and rules. If their counts or supported times differ, the sensor counts as failed and nothing is published.

**Failures.** A sensor that fails is `failed` in its windows, and the others go on. The result is kept under `attempts/` and not published. The published study stays as it was, also after an interruption, a memory breach or a run for chosen persons. Studies of single sensors are neither read nor changed.

**Memory.** Parent, workers and their children share one limit: the lowest `memory_fraction` of the study file and the sensor profiles, at most 0.5 of physical memory. Sources are read one at a time. A worker that passes its own share while the whole still fits runs once more alone; before joint version 2.2 such a worker ended without an answer and its enrollment failed. The share now also counts what a process keeps of the other sensors, and the rows of very many windows, such as single minutes.

## Versions

Version 2 (schema, evidence and joint figures):

| | Version 1 | Version 2 |
|---|---|---|
| Support in a window without a reading | left out of `sensor_windows`, `joint_support` and `light_in_support` | counted; `evidence_state` has the new word `supported_only`, and such a device has a row |
| `co_observation.state` | could rest on a shared bin, or on no assessed bin | rests on times; new columns `basis`, `shared_supported_ms`, `n_light_in_support`, `narrowest_shared_bin_ms`, `n_supported_only` |
| `n_hours`, `n_hours_occupied`, `n_hours_unknown` and the occupied hours of `cohort_summary` | pieces of hours | clock hours |

Tables of version 1 are not read, `--check` refuses them, and saved evidence of version 1 is made again. Results of the two versions must not be put together.

Version 2.1 of `time_profile` and `cohort_summary` (joint figures 2.1): with `devices: single`, version 2.0 took the time of a window with several devices as unknown also where another window had one device. Only studies with `devices: single` and overlapping windows can have other figures. The two tables of version 2.0 are not read, and `--check` refuses a study that has them. All other tables stay at 2.0.

Version 2.2 of the joint figures: **one source id may name several sensors.** A link is now known by sensor and source together. Before, two sensors with one source id over the same dates shared one place: usually the enrollment failed with a `KeyError` and was not published, and `source_links` could take its counts from another sensor. Studies whose source ids differ between sensors have the same values as before. Joint results of version 2.1 are made again once from saved evidence, without opening a recording. A source id that names two persons within one sensor at the same time is still refused.

Version 1.0 of `recordings`: new. Figures of all other tables are the same as before, and their versions too.

## Limits

* Long accelerometer periods need the memory of that sensor's epoch tables: 2.3 GB for 90 days with four measures. The joint steps add little to it.
* GPS fixes of a whole link are held while its evidence is made.
* A short accelerometer window without a declared or measurable unit and rate has no admitted reading, by that sensor's rules.
* GPS exports name no device. Two phones in one GPS source cannot be told apart.
* Phone platform and cadence are taken from the link table and not checked against the recordings.
* An empty export file says nothing about time here, so its link is unknown. The light and GPS workflows on their own treat such a source as read and empty.
* The light rule for windows asks for several eligible days. Shorter windows that are not one study day fail it, as in the light workflow.
* Only recordings of the MindLAMP exports can be linked.

## Going back

An earlier result: let `published` in the study folder lead to the older folder in `generations/`, then use `--check` with the study file of that time. A result of version 1 can be read and checked only with the code of version 1. To remove the feature: delete `src/cortex2_engine/multimodal/`, `src/cortex2_engine/windows/interval_sets.py`, `src/cortex2_engine/io/recordings.py`, the command `multimodal` in `cli.py`, and the folder `<output_dir>/multimodal/`. Only `validation` uses them, and no result of a single sensor changes.
