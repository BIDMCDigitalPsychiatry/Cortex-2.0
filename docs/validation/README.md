# Reliability, sampling, missing data, rules and alignment

This workflow asks how far the figures of GPS, accelerometer and ambient light can be trusted. It takes multimodal studies that are already published, leaves rows out of their recordings in a controlled way, lets each sensor's own workflow run again, and compares. It changes no sensor workflow, no rule in use and no published result.

| Page | Contents |
|---|---|
| This page | Plan, study file, methods, how to read the results, commands, limits |
| [field_dictionary.md](field_dictionary.md) | Every table and column with unit and null rule |
| [protocol.md](protocol.md) | Proposed later analysis of 48 participants. Not carried out |
| [../multimodal/README.md](../multimodal/README.md) | The studies that serve as references |

**What the software tests show, and what they do not.** The tests and the example use made-up recordings. They show that the calculations do what this page says. They say nothing about how reliable any measure is in people. That needs real recordings and a separate approval.

## The five questions

| Question | Existing code it uses | Input | Estimate | Tables (figure) | Tests |
|---|---|---|---|---|---|
| 1. How far does a measure move when evidence is lost? How alike are a person's figures in two periods? | Sensor workflows through `multimodal`; masks of `features/missingness_simulation.py`; ICC of `features/gps_pipeline_validation.py` | Recordings again; published values for the periods | Bias, mean absolute error, error quantiles, loss of values, change of decisions; matched and unmatched change, rank correlation, ICC(A,1) | `reference_windows`, `reference_measures`, `realized_loss`, `outage_placements`, `paired`, `loss_summary`, `stability_pairs`, `stability_summary` (1, 2) | `test_validation_methods.py`, `test_validation_parity.py`, `test_validation_rules.py` |
| 2. What do sampling rate and irregular times do? | Readers and jerk of the accelerometer; support rules of `multimodal` | Recordings again; one generated motion | Quantiles of the time between readings, bursts, gaps, repeats, departure from a declared rate; difference from the exact value of a known motion | `cadence`, `known_motion`, `loss_summary` by strata | `test_validation_study.py` |
| 3. What is missing, when, and whose? | Counts and reasons of `multimodal` | Published hourly study; recordings again for made loss | Empty share of known hours, runs, transitions, co-missingness; slopes within and between persons; selection effect against complete made-up data | `missingness_profile`, `outages`, `co_missingness`, `accounting`, `populations`, `population_differences`, `associations`, `selection_effects`, `selection_replicates` (3) | `test_validation_methods.py`, `test_validation_rules.py` |
| 4. What does a rule cost and gain? | Shipped rules as they are; `accelerometer/study/eligibility.py` for candidate epoch rules | Outcomes of question 1 | Error and share kept for each rule, in its own windows and in common ones | `threshold_rules`, `threshold_splits`, `threshold_results`, `threshold_exclusions`, `threshold_choices` (4) | `test_validation_methods.py`, `test_validation_rules.py` |
| 5. What does the resolution do to joint figures? | `multimodal.joint`, `windows/interval_sets.py` | Published joint tables; recordings again for other bins, for synchronized loss and for lengths of windows that no study has | Joint occupancy, supported time, light readings in it, eligibility, retention; the same for windows of six lengths, with values, what each length lacks and differences over the same time | `scales`, `scale_comparisons`, `scale_recordings`, `scale_features`, `scale_occupancy`, `resolution`, `joint_retention`, `bin_changes`, `measure_availability` (5) | `test_validation_methods.py`, `test_validation_parity.py`, `test_validation_scales.py`, `test_validation_ownership.py`, `test_validation_recordings.py` |

Not reused: the older GPS degradation helpers score a GPS day against a denser GPS day and assume GPS slots. Their formulas do not carry over to light or acceleration. Their files and frozen references are untouched.

Whose a value is, and the limit of memory, concern all five: `test_validation_ownership.py`, `test_validation_memory.py`.

## Whose an enrollment is

Every study names persons and enrollments for itself, so an enrollment id alone says nothing about another study. Two enrollments are the same only when person and enrollment have the same names in both, and the studies either have the same `name` or read one source of that person at the same time; or when the table `correspondence` says so. That table has the columns `study_label`, `participant_id`, `enrollment_id`, `other_study_label`, `other_participant_id`, `other_enrollment_id` and `evidence`. Labels, file order and aliases have no part in it.

* **A contradiction stops the run before a recording is listed or opened**: one enrollment of one study name with two persons, one source with two persons at the same time, or one enrollment whose sensor has different sources in two studies at the same time.
* **A missing counterpart is no contradiction.** What needs it (outages in active or quiet hours, matching by hour, activity mechanisms) is unavailable for that enrollment with the reason. Everything else goes on.
* Only the time that both studies have is carried over.
* The random parts for development and evaluation, and all counts of persons over several studies, use the verified person.

## What the hourly study must be

Its windows are placed by their exact bounds. A window counts as an hour only if it is one whole local clock hour. The repeated hour in autumn is two hours, and the skipped hour in spring is none.

* A shorter window is set aside and counted in `references` (`n_other_windows`); it never speaks for the rest of its hour. The same hour given twice counts once (`n_repeated_hours`).
* A window that is longer than an hour, reaches into another clock hour or has several parts makes the study unusable as `hourly`. `hourly_problem` says which. Analyses that need hours are then unavailable.
* **Several devices.** Where the study says `devices: single` and a window has more than one, its combined decision is `unresolved_multiple_devices`. Such a window gives no activity, no matched value, no pair of hours and no reference window. With one device, or with `devices: union`, it does. Rows of single devices stay in the tables that describe devices.
* Activity of zero is known activity. An hour without a value is unknown.

## How a loss is made

```
 published study  ------------------------------------------>  its values and decisions
        |                                                              |
 its plan: persons, links, windows, bins                               |  same person, enrollment,
        |                                                              |  source, device, measure,
 source file -> [mask: this row stays or goes] -> the sensor's own     |  profile and window
                                                  workflow -> values --+--> error, lost value,
                                                                            changed decision
```

* A mask only removes rows. Times and values of the rows that stay are not touched. No row is added, moved or filled in.
* Everything after the mask is the sensor's own workflow, with the requested windows, links, device policy and rules of the published study.
* **Control.** Every enrollment is first computed without any loss. Each published row must come out again exactly. If one does not, the enrollment fails and nothing is published.
* **Complete loss** removes every row. The requested windows stay, with the reason for each missing value.
* Each study day is divided into slots (5 minutes by default). Every pattern removes the same number of slots from each day: `distributed` single slots, `contiguous` one outage, `repeated` several outages. What was really lost is in `realized_loss`: rows, supported time and longest gap.
* One outage a day can also be placed in the person's `active` or `quiet` hours, or at a clock time. `outage_placements` has what was asked and where the outage lies. A clock time belongs to the study day: when days begin at 04:00, 02:00 is on the next calendar date. An outage begins with the first slot at or after its time (`rounded_up_to_a_slot`), never before. A time that the clock skips in spring becomes the moment to which it is moved forward (`clock_time_skipped`); one that comes twice in autumn is the first (`first_of_two`). An outage that would pass the end of the study day is not moved: it is unavailable with `outage_does_not_fit_between_its_clock_time_and_the_end_of_the_day`. Hours without a known value are never taken for quiet. If no outage of that length lies in known hours, the experiment is `not_identifiable` for the enrollment.
* `thin` keeps one of several nominal steps. **A thinned 5 Hz recording is no 5 Hz recording.** Measures defined at 5 Hz are then null with `rate_not_admitted_as_5_hz`. Original Jerk uses the elapsed time of each pair and stays computable.

**What stays fixed.** GPS home and place references are files that were made before, from all fixes. An experiment does not make them again. A GPS error here is therefore conditional on known places. It leaves out the error of finding the places from fewer fixes.

**Random choices** come from the seed and the identity of the experiment, enrollment, sensor and day. The number of workers, the order of files and an interruption cannot change them. Complete loss and placed outages contain no random choice.

## 1. Reliability

**Reference windows.** A window serves as reference if its untouched recording meets the criteria of `reference_windows` in the study file. They are fixed before any error is computed. `reference_windows` in the results lists every window with the criteria it fails, and `population_differences` compares the chosen windows with all others. The untouched recording is the best one available and has errors of its own.

* **Quarters.** A window is divided into four equal parts from its own start to its own end; for one clock hour these are the quarters of the hour. A window that was cut is divided as it is. In a window with gaps, a quarter that lies in a gap has no reading. `n_quarters_observed` counts quarters with an admitted reading *at its own time*; `[start, end)` holds for each. Time that is supported between two readings occupies no quarter. Hours and days are counted in the same way by local clock hour and study day. Other windows have no influence.
* **Criteria for each measure.** `min_n_base` (accelerometer and light: number of inputs under a value) and `min_epoch_coverage` (accelerometer: share of the epochs of the window that pass `epoch_rules`) are decided for each measure, source and device, in `reference_measures`. The denominator of the share is every epoch of the window. `epoch_rules` names a set of `thresholds.epoch_rules`, or `shipped:` and a set of the accelerometer's profile; without it the setting is refused, since a share exists only under one rule. Settings that a sensor cannot have are refused when the file is read.
* A criterion whose figure is missing is in `unavailable_criteria` and not in `failed_criteria`. Either way the window is no reference.

**Errors.** Error is value after loss minus reference value. A lost value has no error. It counts in `computability_lost`, so read the two together. A relative error is given only where a share has a meaning: never for a reference of zero, for ratios, or for vector magnitude, which contains 1 g of gravity.

**Two periods.** Periods have equal length and share no day.

* `unadjusted`: mean of all windows with a value.
* `matched`: only combinations of local hour and weekday that both periods have, each counted once. Matching by hour needs the values of the hourly study. Daily values are matched by weekday alone, and weekly ones not at all.

`agreement_icc_a1` is ICC(A,1): two-way model, absolute agreement, single figure. The unit is one person with one figure in each period. A shift of everybody between the periods lowers it. It assumes equal error spread in all persons and in both periods. Rank correlation stands beside it and is no agreement: figures that all double keep a rank correlation of 1.

**What is left after matching is not simply behaviour change.** It also contains measurement error, a changed way of carrying the phone, season, other activities within the same hour, and hours that no period recorded.

## 2. Sampling

`cadence` describes the time between consecutive readings of one device: quantiles, spread of the middle half over the median (`jitter`), bursts, gaps, and repeated times. Only a sensor with a declared `nominal_ms` has a departure from a schedule. GPS has none by default. **Light is recorded on events and can have no schedule: a long pause is no missing reading.**

A clock that runs fast or slow cannot be told from a phone that samples a little faster or slower. Without an outside clock, `clock_drift` is therefore always `not_identifiable`.

`known_motion` samples one generated movement, whose value is known at every moment, at several schedules: even, jittered, in bursts, at other rates. This separates the effect of timing from the effect of losing time. Results of real recordings are shown by strata of cadence and jitter. Those strata differ in more than timing, so they are descriptions and no effects.

## 3. Missing data

An hour of the hourly study is `observed`, `empty` (every file was read and there is nothing) or `unknown` (no link, unreadable file, failed or refused source). Shares use known hours as the denominator, and unknown hours are counted beside them. Missing motion is never inactivity, and missing light is never darkness.

* `outages`: runs of empty hours. An unknown hour ends a run and is counted in `n_outages_cut`. `clustering` above 1 means that empty hours follow each other more often than chance would give.
* `co_missingness`: hours that two sensors lack together, against what each person's own shares would give if the two were independent.
* `populations`, `accounting`: every requested window appears once with its reason. Persons without any eligible window stay in the counts.
* `associations`: does the value of one hour go with a reading in the next? `within`: hours of one person at the same clock hour on the same kind of day (weekday or weekend). `between`: means of persons. Hours without an earlier value are excluded and counted. The unavailable value of the missing hour itself is never used.
* `selection_effects`: loss made at random, by calendar or by activity, with equally many affected days. Four means over persons, each person with the same weight: **A** the reference of everybody with a value; **B** the reference of those who keep a window, over all their windows; **C** their reference over the windows they keep; **D** their value after the loss in these windows.

| Part | Is | Meaning |
|---|---|---|
| `participant_selection` | B - A | Persons who lose every window are gone |
| `window_selection` | C - B | Those who stay lose some windows |
| `selection` | C - A | Both |
| `measurement` | D - C | The windows that stay have other values |
| `total` | D - A | All three |

  Every rule, mechanism and repeat has its own means in `selection_replicates`, with persons lost and windows left out. A repeat in which nobody keeps a window has A and no other mean, with the reason. An interval draws persons from everybody in A, with all their repeats, and computes the whole contrast each time. `pooled` rows weight windows and are no part of this sum.

**These results cannot show why data are missing.** The recordings do not establish MCAR, MAR or MNAR, or any cause. The made mechanisms show what such a mechanism would do.

## 4. Rules

Every rule in use is evaluated as it is, with `unassessed` kept as an answer. Candidate rules come from the study file and have a version. They are never applied to a study and no default changes. There is no rule for all sensors at once.

* `subset = own`: windows that this rule keeps. `common`: windows that every rule keeps. `discarded`: windows that it drops. **A rule that drops difficult windows looks more accurate in `own` without measuring anything better.** Compare rules in `common`, and compare what they drop.
* The accelerometer's rules on 45 inputs stay apart from the candidate for MAD that asks for 45 readings and 45 occupied slots. Window coverage that no rule states stays `unassessed`.
* No reading requirement for an hour of light is set in production. Candidates count recorded readings.
* **Split.** Persons are divided at random into development and evaluation, with all their enrollments, windows and repeats. A rule may be chosen in development only: among those within `max_error`, the one that keeps most windows. The evaluation part then confirms it or not.
* `n_development_with_error` and `n_evaluation_with_error` count different persons with a finite error under that candidate. Persons who only add to what is kept do not count, and further enrollments, devices, windows and repeats add nobody. With fewer than `min_participants` in development the candidate cannot be chosen. The choice is then frozen: if the evaluation part has too few persons or too large an error, nothing is recommended and no second candidate is tried. `numerical_result` is this answer before the safeguard for made-up recordings.
* The recommendation is `withheld` without `max_error`, for made-up recordings, or with fewer than `min_participants` persons in a part. At best it is `for_review`.

## 5. Resolution

Bin width and window length are two things: an hour bin can count inside a day window. GPS occupancy and support exist at every width. **GPS measures exist for UTC days and clinical weeks only**, and `measure_availability` lists every combination that does not exist with the reason. A day is never divided into smaller values.

`resolution` keeps joint occupancy, supported time and light readings inside that support in columns of their own. A shared bin does not mean that sensors recorded at the same moment. The anchor of the bins and the treatment of cut bins are varied alone, on the same rows (`bin_changes`). The run compares every value, supported time and decision with the published ones and fails if other bins changed any. `synchrony` takes the same amount of time from each sensor separately, or from all at the same moment.

**Windows of six lengths.** `scales` compares 1 minute, 5 minutes, 1 hour, 1 day, 1 week and the whole enrollment. Each is an exact length on the study's clock: whole minutes, whole clock hours, whole study days, seven whole study days one after the other, and the exact bounds of the enrollment. Days of 23 and 25 hours are days. Windows that were cut, have gaps or have another length are counted in `n_other_windows` and used nowhere. Of windows that overlap, as assessments can, the earlier one counts (`n_overlapping_windows`).

* A length comes from a published study that has such windows, or from the sensors' own workflows when `resolution.scales.compute` names it. These then read the same recordings again with windows of that length, in `scales/<length>/` of the validation run, with the profiles, devices and rules of `base`. If a recording changed after `base` was published, the length describes the new version and is compared with `base` only where the two read the same rows.
* A length without either has the reason and what it needs in `scales` (`reason`, `required_input`). No value is divided, averaged or added up into another length. GPS measures are undefined below a day; bins and supported time are shown there.
* `population`: `own` has all windows of the length, and `same_persons` those of persons who have every length that is there. Both describe a length and compare nothing: their windows can be of other times, enrollments, sources and versions of a recording. Differences exist in `same_time` only.
* Read `scale_occupancy` in two directions: one `scale` with several `bin_ms` keeps the windows and varies the bins; one `bin_ms` with several scales keeps the bins and varies the windows. A bin that is wider than the window is no bin.
* `n_windows` counts different windows, `elapsed_ms` and `n_clock_hours` count time once. Repeats of an experiment are in none of them.

**What is compared.** `comparison` names the lengths that are compared at once, and `scale_comparisons` has a row for each of them:

| Comparison | Lengths |
|---|---|
| `all_six_lengths` | All six |
| `minutes_to_day` | 1 minute, 5 minutes, 1 hour, 1 day |
| `hour_day_week` | 1 hour, 1 day, 1 week |
| `<length>_with_1_day` | One length and 1 day, five pairs |

Each is made on its own and can rest on other persons and days. A pair or group says nothing about all six. If one length is missing, the comparison is unavailable; no length is dropped to get a number.

1. **The same enrollment.** The studies of all lengths must be verified to have it ([Whose an enrollment is](#whose-an-enrollment-is)). A shared name or date is not enough. Only time that lies in the enrollment of every study counts. A length `whole_enrollment` also needs the same bounds in every study.
2. **The same time.** Compared time comes in stretches that whole windows of every length fill exactly, to the millisecond and with the same gaps. A window that does not fit is left out, and with it the same time at every other length. So `elapsed_ms` is equal at all lengths of a comparison. No window is cut and no value is divided.
3. **The same recording.** For each sensor, all studies must link the same sources during the whole stretch, have read the same rows of them ([below](#the-same-recording)) by the same rules, and have the same number of observations in it. A stretch with several devices in a study that says `devices: single` is left out. Joint figures need this for every sensor in them. The shipped GPS profiles for days and for clinical weeks treat repeated and doubtful fixes differently, so GPS and joint figures with GPS are not compared between them. Weeks from `scales.compute` follow the rules of `base` and are.
4. **The same evidence of a value.** In every stretch, the values of a measure must rest on the same evidence (`n_base`) of the same device at every length, by the same definition. Otherwise the stretch is left out for this measure at every length.

### The same recording

A file can be replaced after one study was published and before the next. So every multimodal study publishes a fingerprint of the rows that it read, by source and UTC hour (`recordings`, see the [multimodal page](../multimodal/README.md#which-recording-a-study-was-made-from)). Lengths are compared by these alone. No recording is opened or looked at for it, and today's files are never taken as proof of what a study read before.

| Reason | Meaning | What to do |
|---|---|---|
| `the_studies_read_different_versions_of_the_recording` | Confirmed: in an hour of this time the studies were given different rows | Run the studies again |
| `a_different_version_of_other_hours_may_reach_into_this_time` | The rows of this time are the same, and a changed hour near it could still have a part in its results | The same |
| `a_study_has_no_proof_of_the_recording_it_read` | Not known: the study was published before fingerprints existed, by another version of them, or its table is missing, damaged or does not hold together | Run that study again |

* **Where.** Each enrollment, sensor and stretch of time is judged on its own. The other sensors, enrollments and days stay in the comparison. A joint figure needs every one of its sensors. Descriptions (`own`) stay as they were.
* **How far a change reaches.** For GPS and light: the hour and the longest gap that the sensor joins. The accelerometer finds units and rates from more readings than one, so there it is the UTC day of the changed hour and all hours with rows that follow one another without an empty one, with an hour on either side. If the source was not read in one known unit in both studies, it is all of the source. This leaves out more than has to be, and running the older study again brings it back.
* **Which study to run again.** `scale_recordings` has a row for each sensor and length: the study of its windows, the one it is held against, and the enrollments with another version or without proof. `--plan` shows for every reference when it was published and, in `recordings_problem`, why it has no proof. A conflict does not say which of the two is right. Run each study that is named again, as usual. It reads only sources whose files changed since, and one that is up to date opens nothing.
* The figure of values by length is not drawn for a sensor with a conflict or without proof. `captions.md` says so.
* The same holds where another study gives the active hours for a placed outage or the cadence group of a person: hours of another version are not used.
* An experiment with loss is refused when an hour that lost nothing does not hold the rows of the published study.

`mean_change_from_1_day` is made within each enrollment, then averaged over the enrollments of a person and over persons. Every person counts once. It is the difference of the two means shown under `weighting = participant`.

Three things are kept apart: planned time (`elapsed_ms`), what was observed in it (`n_observations`, `supported_ms`), and windows with a value (`n_windows_with_value`). An hour without a reading stays in the comparison without a value, and its day is not taken for fully observed. `enrollments_left_out`, `windows_left_out` and `not_compared_ms` give every reason with its amount:

| Reason | Meaning |
|---|---|
| `no_verified_counterpart_in_the_other_study`, `same_names_in_another_study_without_shared_evidence`, `no_time_in_common_with_the_counterpart` | Not verified as one enrollment, or never at the same time |
| `the_studies_match_this_enrollment_to_different_ones` | The verified matches of three studies contradict each other |
| `a_length_of_this_comparison_has_no_windows`, `the_enrollment_has_no_window_of_one_of_the_lengths` | A length is missing, for all or for this enrollment |
| `no_window_of_this_length_in_the_time_that_all_scales_have` | No time that whole windows of every length fill, or this window is outside of it |
| `a_whole_enrollment_has_other_bounds_in_another_study` | The window is whole in one study and a part in the other |
| `the_studies_read_different_versions_of_the_recording`, `a_different_version_of_other_hours_may_reach_into_this_time`, `a_study_has_no_proof_of_the_recording_it_read` | See [the same recording](#the-same-recording) |
| `the_studies_link_different_sources_at_this_time`, `the_studies_read_the_sensor_by_different_rules`, `the_studies_do_not_have_the_same_observations`, `sensor_not_in_every_study` | The recordings behind the lengths are not known to be the same |
| `several_devices_that_a_study_does_not_join` | See `devices: single` |
| `values_rest_on_different_evidence`, `no_value_at_one_of_the_lengths` | The value of one length uses more, less or another device |
| `no_value_at_any_length` | Nothing was recorded that gives a value |
| `measure_not_defined_at_every_length`, `the_studies_define_the_measure_differently` | Such as GPS measures of days and of weeks |

**When a whole enrollment can be compared.** With 1 day: when whole study days fill the enrollment from its first to its last millisecond. With all six: when, in addition, one week after the other fills it exactly and minutes, five minutes and hours exist for all of it, without `days`. An enrollment of 14 days can be; one of 84 days and an afternoon cannot. It is described in `own` in any case.

## Uncertainty

`weighting = participant` counts every person once; `pooled` counts every value. Intervals come from drawing whole persons with everything they have (percentile bootstrap). Repeats of a mask and repeated enrollments therefore add no precision. The change within one person uses blocks of consecutive days, since neighbouring days are alike. With fewer than `min_participants` persons, or no variation, the interval is null and `reason` says why. Intervals are not corrected for the number of comparisons.

## Study file

[configs/validation/observability_v1.yaml](../../configs/validation/observability_v1.yaml) is a complete file. Paths are relative to it. An unknown setting is an error.

| Setting | Meaning |
|---|---|
| `name`, `version`, `output_dir`, `seed`, `is_synthetic` | Folder `<output_dir>/validation/<name>`, version of the choices, start of all random choices, and whether figures say that they are made up |
| `studies` | Label -> study file of a published multimodal study |
| `correspondence` | Table of enrollments that are the same under other names or in studies without a shared source. See [Whose an enrollment is](#whose-an-enrollment-is) |
| `hourly` | Label of the study whose windows are clock hours. Without it, hour patterns, matching by hour and `active` outages are unavailable |
| `activity_measure`, `day_support_fraction` | What tells active from quiet hours; supported share from which a day counts |
| `reference_windows` | Criteria for each sensor: `min_observations`, `min_supported_fraction`, `max_gap_ms`, `min_hours_observed`, `min_quarters_observed`, `min_days_observed`, `min_days_supported`, `min_n_base`, `min_epoch_coverage` with `epoch_rules`. Support and gaps do not exist for light, `min_n_base` not for GPS, and epochs only for the accelerometer |
| `analyses` | Any of `reliability`, `sampling`, `missingness`, `thresholds`, `resolution` |
| `figures` | Measures with figures of their own; all by default |
| `reliability` | `period_days`, `n_periods`, `gap_days`, `block_days`, `min_windows`, `studies` |
| `loss` | `slot_ms`, `retained`, `patterns`, `n_outages`, `replicates`, `placements`, `placement_retained`, `thin`, `nominal_ms`, `studies` |
| `synchrony` | `retained`, `patterns`, `replicates` |
| `mechanisms` | `kinds`, `low_share` of the days that keep only `low_retained`, `replicates` |
| `timing` | `nominal_ms`, `burst_ms`, `gap_ms`, `jitter_strata`, `known_motion`, `known_motion_minutes` |
| `thresholds` | `version`, `candidates`, `epoch_rules`, `development_share`, `max_error`, `min_participants` |
| `resolution` | `anchors`, `partial`, `studies`, `scales` |
| `scales` in `resolution` | `published` (length -> label), `compute` (lengths to make), `base` (label of the recordings for that), `days` (study days that computed windows below a day cover) |
| `statistics` | `n_bootstrap`, `confidence`, `min_participants` |
| `computation` | `workers`, `memory_fraction` (at most 0.5) |

The criteria and candidates in the file are starting points for a protocol. None is a validated threshold.

## Run it

```bash
PYTHONPATH=src python -m cortex2_engine.cli validation --config validation.yaml --plan
```

```bash
PYTHONPATH=src python -m cortex2_engine.cli validation --config validation.yaml
```

| Option | Effect |
|---|---|
| `--config` | The study file |
| `--plan` | Computes and writes nothing. Shows references, unavailable analyses with reasons, experiments to compute, source files and bytes to open at most, and memory limits |
| `--reuse-only` | Opens no sensor file. If a needed outcome was never saved, nothing is published and the earlier result stays |
| `--check` | Compares the published run with the study file, the references and the hashes of its files |

In Python: `load_validation_study`, `plan_validation`, `run_validation`, `check_validation` and `read_table` from `cortex2_engine.validation`. A script that runs with several workers needs `if __name__ == "__main__":` around the call, as every program with worker processes does.

The example makes eight people and three studies, runs everything twice, and takes about twenty minutes with four workers:

```bash
PYTHONPATH=src python examples/validation/run_demo.py --folder outputs/validation_demo
```

`--people 3 --days 2` is a version of about a minute, with too few persons for intervals.

### What is written

```
<output_dir>/validation/<name>/
  published -> generations/<run>/     tables/*.parquet   figures/*.svg, captions.md   run.json
  outcomes/                           one saved outcome for each experiment and enrollment
  scales/<length>/                    windows of a length that `scales.compute` names
  attempts/                           notes of every try
```

`run.json` has the identities of the references, settings, seeds, code, schema and software versions, hashes of every table and figure, peak memory of all processes and files opened. No reading, coordinate, source file name or path is saved. Tables hold participant and enrollment ids, so they stay where participant data may stay.

**What is computed again.** Outcomes rest on the reference, source files, code, experiment and candidate epoch rules. A change of statistics, reference criteria, candidate window rules, periods or figures needs no source file. Another seed computes the random experiments again. A changed reference study computes everything again.

**Without any source file.** With `loss: {studies: []}` and `resolution: {studies: []}` nothing is computed again. Stability, missing data, populations and joint coverage then come from the published studies alone, and `--reuse-only` works from the first run on.

**After an update.** Version 2 of these tables and outcomes corrects ownership, selection, choices, quarters, hours, placed outages and reference criteria. Results of version 1 are not reused and `--check` refuses them. Every outcome is therefore computed once more and opens the recordings once more.

Version 3 of the tables that compare lengths (`scales`, `scale_comparisons`, `scale_features`, `scale_occupancy`) corrects which enrollments, sources and times are compared. `--check` refuses earlier runs. Another `correspondence` also makes an earlier run out of date.

Version 3.1 of these tables, with matching version 2.0, compares only [the same recording](#the-same-recording) and adds `scale_recordings`. `--check` refuses earlier runs: they can hold a difference between two versions of a recording. Outcomes and computed lengths are made once more, which opens the recordings. Published studies without `recordings` stay readable and are not compared. Tables of the single sensors, and their saved stages outside of a multimodal study, are not touched.

**Memory.** The limit is the smallest of 0.5 and every `memory_fraction` of this file, of the multimodal references and of their sensors. It is worked out from the study files before a published table is read, and the plan, the reading of references, all workers, computed lengths, analysis, figures, publication and `--check` use this one value. It holds for all processes together. An enrollment or table that does not fit is refused before it is read. If the limit is passed or memory cannot be measured, the run stops and the published result stays.

## Figures

Five types, each in files of its own, with numbered captions in `captions.md`:

1. Every person's figure and rank in two periods, unadjusted and matched.
2. Error against retained time, for each pattern of loss.
3. Empty hours by local hour and weekday, with unknown hours beside them.
4. Error of each rule against the windows and the persons it keeps.
5. Joint occupancy, supported time and light readings over bin widths, in separate plots; bins and values in windows of six lengths. `5_window_lengths_<measure>` describes each length alone. `5_window_length_changes_<measure>` and `5_window_lengths_bins_<comparison>` rest on the same time.

A type without enough data is not drawn, and `captions.md` says why. Colors mean the same in every figure.

## Limits

* The reference is a recording with gaps of its own. Errors are differences from it and not from the truth.
* Reference windows are the well recorded ones. Errors in poorly recorded windows can be larger.
* GPS errors are conditional on known places.
* The percentile bootstrap is too narrow with few persons. The lower limit of eight persons avoids the worst of it and no more.
* Matching handles recorded hours only. It cannot give back hours that a person never recorded.
* One hour is the finest unit of the missing-data figures. Outages inside an hour that has readings do not show there.
* Lengths are compared where recordings, links and times agree. Days that are left out can differ from those that are kept; look at `scale_comparisons` before a difference is read.
* Every experiment reads the recordings again. Cost grows with persons, days and experiments: see [protocol.md](protocol.md).
