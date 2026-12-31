# Proposed analysis of 48 participants

**A proposal. It has not been carried out and is not approved.** No participant data was opened for it. Values marked *decide* are choices for the researchers.

## Aim

Estimate in the Digital Clinic cohort (1) how far each measure moves when observations are lost, (2) how alike a person's figures are in separate periods, (3) what is missing and in whom, (4) what the rules in use cost and gain, and (5) what joint coverage looks like at each resolution. All of it is descriptive. No outcome of care is used.

## Population

* All 48 participants with their enrollments, whether or not a sensor recorded anything. Nobody is removed for missing data.
* Participant and enrollment ids are the same in all three studies. Where they are not, `correspondence` names the pairs with evidence. The run stops if two studies disagree about whose a source is.
* Links between participants and sources come from the verified list. A missing or ambiguous link stays in the counts as such.
* Three multimodal studies are run and published first, by their own workflow and with the shipped profiles: daily EMA windows, clinical weeks, and clock hours. The hourly study has whole local clock hours only, each once.

## Fixed before any error is seen

| Choice | Proposed | Status |
|---|---|---|
| Reference windows, GPS | Supported share of at least 0.6, readings in at least 18 of 24 hours | *decide* |
| Reference windows, accelerometer | The same | *decide* |
| Reference windows, light | At least 48 readings in at least 12 hours. No supported share | *decide* |
| Primary measures | `original_jerk`, `mad_native_5hz`, `supported_displacement_distance_m`, `location_entropy_nats`, `zero_fraction` | *decide* |
| Retained time | 0.9, 0.7, 0.5, 0.3; distributed, one outage, four outages; 2 repeats | *decide* |
| Periods | Two of 7 days for daily figures; adjacent, without assessments of the same week in both | *decide* |
| Largest acceptable error | None proposed. It has to come from what difference matters clinically | *decide* |
| Candidate rules | Those of `configs/validation/observability_v1.yaml` | *decide* |
| Persons with an error for a rule | At least 20 different persons in each part, counted for every candidate. No second candidate is tried after the evaluation part was seen | *decide* |
| Outages at a clock time | 08:00 in the study day. Rounded up to a slot, unavailable when it does not fit | *decide* |
| Lengths of windows | 1 hour, 1 day and 1 week from the published studies. 1 minute, 5 minutes and the whole enrollment computed from the daily study, the short ones for the first *n* days | *decide* |
| Short lengths | `minutes_to_day`: 1 minute, 5 minutes, 1 hour and 1 day over identical days, those chosen with `days`. Bins of one minute | *decide* |
| Hours, days and weeks | `hour_day_week`: over identical complete weeks. Days outside of a complete week are in no difference | *decide* |
| Whole enrollment | Described (`own`), without a difference. A difference only where the conditions below hold | *decide* |
| Interval | 95 %, 2,000 draws of persons, at least 8 persons | proposed |

The study file is committed with its version before the first run with loss. A later change gets a new version and is reported as such.

## Which lengths are compared, and over what time

Three questions, each with days of its own. Their results are reported apart and are not put into one row.

1. **Short term.** 1 minute, 5 minutes, 1 hour and 1 day in the same selected days of an enrollment. Which days is a decision: the first *n* whole study days are one possibility and can differ from later ones.
2. **Hours, days and weeks.** The same complete weeks. A clinical week that overlaps an earlier one is left out, and one that was cut is no week. The clinical-weekly GPS profile has other rules for fixes than the daily one. Joint figures with GPS over a week therefore need weeks computed from the daily study (`scales.compute: [1_week]`), which follow each other from the first study day and are no clinical weeks (*decide*). The number of weeks, days and persons left out is reported beside every difference.
3. **Whole enrollment.** A description of each person's whole period. A difference from days is valid only when whole study days fill the enrollment exactly, with the same bounds in every study. All six lengths at once also need complete weeks one after the other that fill it, and minutes for all of it. With enrollments of different lengths few persons can meet this, and those who do are not a sample of all.

For every difference: the enrollments are verified as the same in all studies, with the same sources and the same rows read from them at that time, and every length covers the same milliseconds. Differences are made within an enrollment, averaged within a person and then over persons. `scale_comparisons` is reported with them: persons, enrollments, windows and time asked for and compared, and each reason for leaving something out. A comparison without such time stays unavailable; no other is put in its place.

Planned time is not observed time. Observations and supported time in the compared days are reported beside the values.

## Before the first run

* **Every multimodal study is run again once with this version before it is used here**, also one that was published and checked before. Only then does it say which recordings it read (`recordings`). Earlier publications can be described and not compared. This reads all recordings: one scan and two passes for each file and study, as a first run does.
* One source id for all sensors of a phone is accepted.
* The recordings are not changed, added to or synchronized from the first of these runs to the last. If they are, each of the studies is run again; sources that did not change are not read again.
* `--check` accepts each of the studies, and `--plan` of this workflow shows no `recordings_problem` for any of them.
* Rules, selection effects, placed outages and reference windows of an earlier version of this workflow are not used: they are computed again.
* Devices: where a study says `devices: single`, windows with two phones give no reference and no activity. Count them in the plan of the hourly and daily study first.

## Steps

1. `--plan`: check persons, unavailable analyses, bytes and memory. Stop if the counts do not match the enrollment list.
2. Missing data and joint coverage from published tables only (`loss: {studies: []}`, `resolution: {studies: []}` without `scales.compute`, `--reuse-only`), so no recording is opened.
3. A pilot with one retained share and one repeat in every enrollment, to measure time and memory.
4. The full set of experiments.
5. Lengths of windows, for the persons and days chosen above: first `scale_comparisons` and `scale_recordings`, from published studies and `--reuse-only`, to see what can be compared. If `scale_recordings` has a state other than `same_recording` or `nothing_to_compare`, the studies it names are run again before anything is read from a difference. Then the computed lengths.
6. Rules: chosen in 24 persons, confirmed in 24. **With 24 in each part the result is exploratory in most cases.** Intervals for subgroups will be wide or absent. No rule is adopted from it; adoption needs a separate decision and, better, other participants.

## Privacy

* Recordings stay on the approved computer. No network is used and nothing is sent anywhere.
* Outputs go to a folder of their own next to the other restricted outputs. No reading, coordinate or path is saved, but tables carry participant ids and are participant data.
* Figures of type 1 draw one line for each person. Share them only after review, or leave them out with `figures: []`.
* Groups of fewer than five persons are not reported outside the team (*decide*).

## Resources

Measured on made-up recordings on the development computer (16 GiB, 10 cores), with continuous motion at 5 Hz, a fix every 30 s and a light reading every minute: 1.8 s for one experiment on one day and 2.7 to 3.0 s on two days, so about 1.2 s for each further person-day; peak below 650 MiB for one process over two days.

| Item | For 48 persons with 84 days each (*assumed*) |
|---|---|
| Person-days | 4,032 |
| Experiments for each study | about 40 (two repeats, all patterns) |
| Time for one study | 4,032 x 40 x 1.2 s = 54 hours of one process, about 14 hours with four |
| Daily and weekly study | about twice that |
| Computed lengths of windows | One more run of the three sensors for each length. Windows of 1 minute are 1,440 rows for each person, day, sensor and measure: limit `days` |
| Reading | About 9 MB of source for each person-day, up to twice for each experiment: 36 GB of source, about 2.9 TB read in all for one study |
| Saved outcomes and tables | a few GB at most |
| Memory | At most 8 GiB for all processes together. Long enrollments need more for each worker, so fewer run at once |

These are extrapolations over a factor of 40 in days for each person. Real files are larger or smaller, and reading from a synchronized folder is slower. Step 3 replaces them by measured values. Fewer experiments are the best way to save time: one repeat and three retained shares halve it.

## Decisions needed

1. Approval to open the recordings of the 48 participants for this purpose, and where outputs may lie.
2. The choices marked *decide*, above all the largest acceptable errors, and the days for the short lengths.
3. Which assessments count when windows of an enrollment overlap.
4. Whether figures by person may be made.
5. Who decides on rules afterwards, and on what further data they would be confirmed.
