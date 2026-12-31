# GPS methods

## 1. Requests and owners

Requests are read and linked before a GPS file is opened (`quality/gps_requests.py`, `io/study_inputs.py`). A person, an enrollment, a source, an episode and a clinical window are five things. With a table of periods, that table says whose a source was and when. Without one, a person must have one source and a source one person. Two names of one source are refused unless an alias table with a reason settles them. No window is linked by its date alone, and none is dropped: a window without GPS has a row.

An assessment may have only its window id and scores. Anything more that it says of whose the window is must agree with the request, and an enrollment or episode with the period of the window. An empty cell says nothing. Bounds and `window_day` must be exact whole numbers; they are compared before any conversion.

## 2. Reading

`adapters/mindlamp_gps.py` describes the export to `io/source_files.py`. Each file is scanned once for its bounds, and read once if it can hold a requested day, however many windows hold that day. A file is known by size, modification time, change time and file number.

Missing, unreadable and empty files are different states. If one file of a source could not be read, a day without a fix is `no_fix_in_readable_files`, not an empty day.

## 3. Which fixes count

Every row of a requested day has one outcome in `source_days`, and the outcomes add up to `n_rows`. The precedence is that of `features/gps_pipeline_qc.py`: missing field, coordinates out of range, accuracy not above zero, accuracy limit (none is set), repeated time. In the weekly workflow an invalid fix is refused before repeats are looked for, so a valid one at the same time counts.

Of several fixes with coordinates at one time the first counts. In the weekly workflow that is the first in source order. In the daily one it is the first after the whole requested range was sorted as the earlier cache did it, and out-of-range coordinates count as coordinates. [migration.md](migration.md#different-fixes-at-one-time) says what that rests on.

## 4. Support

| Two consecutive fixes | Class | Supported time |
|---|---|---|
| ≤ 60,000 ms apart | `within_limit` | the time between them |
| > 60,000 ms apart | `recording_gap` | none |

A pair belongs to one UTC day. The time from the last fix of a day to the first of the next is in no day. A fix alone covers no time. GPS has no justified cadence, so expected fixes, occupied bins and estimated time are null, never zero.

## 5. Values of a day

* **Displacement**: the great-circle length of supported pairs that are farther apart than the sum of both accuracies and not faster than 1,000 km/h.
* **Radius of gyration**: around the centre weighted by supported time.
* **Entropy** of time over places, in nats. A day at one place has a true 0. A day without a place has null.
* **Window places** are made from the stays of the window (weekly) or the day (daily). **Reference places** are the person's own, from all their recorded days; only these know a home.

## 6. Trips (weekly)

A trip runs from one stay of at least 10 minutes to the next. Both may be at the same place, when the way out had no such stay. The time between them may hold gaps; `n_dates_without_support` shows where. Smoothing evaluates observed times only; nothing is interpolated. A trip over local midnight has its length divided by a proxy, named in `trip_allocation_proxy_method`. Its count and displacement belong to the date of departure.

Zero trips means: supported time, known places, and no trip found. Without these the values are null.

### Two calendars

Windows and days are UTC dates. The lengths of trips are divided on New York dates, and the two are joined **by the name of the date**. That is what the earlier builder did, and it is kept. It has three effects, which `trip_allocation` and `common_accounting` count and nothing corrects:

* a trip between 00:00 and 04:00 or 05:00 UTC goes to the date before;
* on the first date of a window that part belongs to no window day and is lost (`path_length_outside_window_m`), and at the end nothing replaces it;
* a trip across a long gap can give a value to a date without supported time (`n_dates_without_support`), and a date can have a length without a departure.

`trips.allocation_timezone: UTC` would remove the first two. It changes estimates, so it needs a scientific decision and a profile of its own.

## 7. Weekly figures

Means and medians take each day with a value once, whatever its support. Sums of trips need at least one value. `pooled_*` figures are computed from the time of all days together; they are not means of days. `pooled_eligible_*` uses eligible days only.

## 8. The place reference

It is made by `workflows/build_gps_shared_place_reference.py` and never during a run. A run checks owner, schema, scope, multiplier, required dates, content digests and that home is one of its places. A reference that fails any of these stops the person, and nothing is rebuilt or replaced. References saved before the digests were written are used and marked `not_recorded`. Whether the points behind a reference are still the same cannot be seen from it.

## 9. Quality

`source_days`, `day_timing`, `day_intervals`, `integrity` and `trip_allocation` hold the detail. `common_window` and `common_accounting` hold the fields that all sensors share.

| State of a day | Common category |
|---|---|
| `supported` | `included` |
| `no_supported_interval`, `single_fix` | `unsupported_time` |
| `no_valid_fix` | `invalid_observation` |
| `no_fix`, `source_empty` | `no_observation` |
| `no_fix_in_readable_files`, `source_unreadable` | `failed_read` |
| `no_source_file` | `no_source` |

A window has the best state of its days. These fields change no inclusion rule and no value.

## 10. Memory

One limit, at most half of physical memory, holds for the command and all its workers. Each step asks before it begins, and a step that does not fit is refused. Nothing is thinned or cut. Bytes allowed for each row, and what was measured on made-up data:

| Step | Allowed | Measured |
|---|---|---|
| scan a file | 80 | 31 |
| parse a chunk | 300 | 147–207 |
| order all fixes of a person (daily) | 300 | 147–250 |
| describe a day | 1,600 | up to 1,098 |
| keep pairs and stays for later windows | 240 | up to 155 |
| find and smooth trips of a window | 800 | up to 489 |
| reference stays | 650 | up to 425 |

A day and the trips of a window need all their fixes at once. A person whose window does not fit is refused, not approximated.
