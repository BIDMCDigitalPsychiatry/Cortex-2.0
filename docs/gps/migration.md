# GPS: moving to the shared pipeline

## What is the same

Commands without arguments, input tables, `*_with_trips` and `daily_ema_gps_features` files: names, columns, order, types and values. `tests/reference/gps_reference.json` holds what the builders of commit `555bce2` returned for a made-up study; the new route gives the same. `gps_conflicts_reference.json` holds the same for studies with different fixes at one time, see [below](#different-fixes-at-one-time).

## What changed

| Before | Now |
|---|---|
| The checkpoint runner needed `_gps_clinical_checkpoint_shim/sitecustomize.py`, which is not in the repository, and looked for file names without `_with_trips` that the builder does not write | `--participant` and `--output-dir`. The runner and the builder are the same command |
| A run was complete if a file of the right name existed | `run.json` states persons, windows, settings, schemas and file digests. `--check` verifies them |
| Points came from a cache of raw points | From the export files of the inventory. `--raw-points` still takes the cache |
| Two names of one source: the first by the alphabet was taken | Refused, until `--aliases` says which name counts |
| Daily: an error while intervals were made became a null | The person fails |
| Daily: which of two different fixes at one time counted followed from an unstable sort | The same sort over the same rows, so the same fix. It holds for one environment, see [below](#different-fixes-at-one-time) |
| An assessment was joined by its window id alone | Whatever else it says of the person, source, cohort, date, enrollment or period must agree, or the run is refused |
| A bound of a requested day was cut to a whole number | A bound that is no exact whole number is refused |
| A changed reference was not noticed | Its content is part of the key |

`--aliases` is a table with `participant_id`, `alias_of` and `evidence`. **The first run on the study data may need it.** In the weekly workflow it also settles an assessment that names its person otherwise than the request. A source has no alias.

## Different fixes at one time

An export can hold two fixes with the same time and different places. One of them counts, and which one changes distances and places.

* **Weekly**: the first in the order of the files. Nothing is sorted before.
* **Daily**: the earlier cache joined all files, dropped exact repeats, and sorted everything from the first to the last requested date by time, the days between included. Its sort does not keep the order of equal times. This version repeats that sort on the same rows, once, and only then divides them into days. Chunk size, workers and a longer enrollment change nothing.
* **`--raw-points`**: the order of the table counts as it is. The earlier cache has been sorted already.

What such a sort does with equal times depends on numpy and the processor. Compared with the earlier scripts, cell by cell: Python 3.11.1, pandas 3.1.2, numpy 2.4.6 and Python 3.10.7, pandas 2.2.3, numpy 1.26.4, both on macOS arm64. **Not settled**: which fix the deployed daily files used if they were made with another numpy or on another processor. For another environment, make its reference with `python tests/freeze_gps_reference.py --conflicts`; without one, the tests of this case are skipped and say so. The numpy version and the processor type are part of the key of the daily evidence, so a change of either reads the exports again.

`n_duplicate_timestamp` in `source_days` counts the fixes that lost against another one of their time. Where it is 0, no order matters.

## File names without `_with_trips`

Several analysis scripts read `gps_clinical_weekly_features.parquet` and names with `_with_home`. No program in this repository writes them, so nothing shows that they are equal to today's tables. This version does not write, link or accept them. The programs that read them still get the older files.

## The first run

1. Build the place references if there are none (`workflows/build_gps_shared_place_reference.py`).
2. Run the workflow into an empty `--output-dir` and compare its `older/` files with the deployed ones.
3. Run it into the real folder. A file that stood under a former name is kept in `before_gps_observed/<run>/`; the name becomes a link. All names change in the same moment as the study.

If the command stops before that moment, every name shows what it showed before. If the process was killed, some names may already be links that lead to the kept files, and `--check` fails. Do not repair them by hand: run the command again. A real folder under a former name needs a file system that can exchange two entries in one step; otherwise the run is refused and nothing is changed.

## Restart and reuse

Run the same command again. Finished persons are reused. A person's work has three stages:

| Change | Made again | Opens GPS files |
|---|---|---|
| nothing, or `computation` | nothing | no |
| a score or survey value | features | no |
| a declared source interval | features: quality only, no value of a feature | no |
| the reference, or its settings | shared, features | no |
| requested dates, fix, support, place or trip settings | all three, for persons concerned | yes |
| a source file, also one of the same size and time | all three for that person | yes |
| code of a stage | that stage and later ones | if evidence changed |

A failed, interrupted or refused run leaves the published study as it was. So does every run for a chosen person, also when that person is the only one in the requests.

Saved stages of a version before `gps-1.1` are not used. The first run opens the GPS files once.

## What `--check` compares

Without opening a GPS file or changing anything:

* the study name, the periods with their owners and bounds, the period of each window, the requested days, and the declared source intervals, where unknown, one-sided and known are different;
* scores, survey values and settings;
* rows and digests of every file of the study;
* the former file names, if the study was published with them: each must lead through `published` and show this study. A missing name, a copy, a link elsewhere and a link straight into one run all fail.

The order of rows and the format of a table make no difference. A changed source file or place reference is seen by the next run, not by the check. A manifest of an earlier version lacks some of this. It fails the check with that reason, and its tables stay readable.

## Going back

* **To the run before**, while no run is active. The study folder keeps it in `generations/`:

  ```bash
  ln -s generations/<earlier run> published.new && mv -fh published.new published   # Linux: mv -T
  ```

* **To the earlier scripts**: restore the four workflow scripts from `555bce2`, delete the links in the output folder and move the files of `before_gps_observed/<run>/` back. As long as one of the links is there, the next run makes all of them again. They need the caches of raw points, which the cache scripts still write. The references stay readable for both.
* **To remove this version's results**: delete `gps_observed/` after the step before.
