"""The five kinds of figures, drawn from the published tables alone.

Every file shows one measure, sensor or quantity. It has axes with units and a legend
and no title; ``captions.md`` numbers the figures and says for each whom it shows, how
it was calculated, what is left out, and how it is to be read.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd

from cortex2_engine.io.publication import file_facts
from cortex2_engine.multimodal.config import STREAMS
from cortex2_engine.validation.config import SCALES, ValidationStudy
from cortex2_engine.validation.drawing import (
    RULE,
    SERIES,
    SHADES,
    SHAPES,
    SOFT,
    STEPS,
    Canvas,
    Plot,
    legend,
    number,
    ticks,
    width_of,
)
from cortex2_engine.validation.matching import COMPARISONS, Comparison
from cortex2_engine.validation.missingness import WEEKDAYS
from cortex2_engine.validation.scales import CHANGE

SYNTHETIC = "Synthetic example: made-up recordings, not a finding about people"
NAMES = {"gps": "GPS", "accelerometer": "Accelerometer", "ambient_light": "Light"}
MEASURES = {
    "original_jerk": "Original Jerk",
    "vector_magnitude_native_5hz": "Vector magnitude (native 5 Hz)",
    "enmo_native_5hz": "ENMO (native 5 Hz)",
    "mad_native_5hz": "MAD (native 5 Hz)",
    "n_valid": "Light readings",
    "zero_fraction": "Share of light readings at zero",
    "color_valid_fraction": "Share of light readings with a valid colour",
}
PATTERNS = ("distributed", "contiguous", "repeated")
_PATTERN_NAMES = {
    "distributed": "Scattered slots",
    "contiguous": "One outage a day",
    "repeated": "Several outages a day",
}
_NOBODY = "Nothing to draw."


def measure_name(measure: str) -> str:
    plain = measure.replace("_", " ")
    return MEASURES.get(measure, plain[:1].upper() + plain[1:])


def _with_unit(measure: str, unit: str) -> str:
    return measure_name(measure) + ("" if unit in ("-", "ratio") else f" ({unit})")


def together(combination: str) -> str:
    return " + ".join(NAMES.get(s, s) for s in combination.split("+"))


def scale_name(scale: str) -> str:
    return scale.replace("_", " ").capitalize()


_GROUPS = {
    "all_six_lengths": "all six lengths",
    "minutes_to_day": "minutes to day",
    "hour_day_week": "hour, day, week",
}


def _members(one: Comparison) -> str:
    return ", ".join(s.replace("_", " ") for s in one.members)


def _span(milliseconds: float) -> str:
    for size, word in ((3_600_000, "h"), (60_000, "min"), (1000, "s")):
        if milliseconds >= size:
            return f"{milliseconds / size:g} {word}"
    return f"{milliseconds:g} ms"


class Figures:
    """Writes the figures and collects their captions.

    Args:
        folder: Where they go.
        read: ``read(table, columns=None, **values)`` of the published tables.
        study: The validation study.
    """

    def __init__(self, folder: Path, read: Callable, study: ValidationStudy):
        self.folder, self.read, self.study = folder, read, study
        self.files: dict[str, dict] = {}
        self.captions: list[tuple[str, str, str]] = []
        self.missing: list[str] = []
        self.interval = f"{study.statistics.confidence:.0%} intervals"

    def _canvas(self, width: float, height: float, label: str) -> Canvas:
        canvas = Canvas(width, height, label)
        if self.study.is_synthetic:
            canvas.text(12, height - 10, SYNTHETIC, size=11, colour=SOFT)
        return canvas

    def _save(self, kind: str, name: str, canvas: Canvas, caption: str) -> None:
        name = f"{name}.svg"
        path = self.folder / name
        path.write_text(canvas.svg(), encoding="utf-8")
        self.files[name] = {"sha256": file_facts(path, 0)["sha256"]}
        self.captions.append((kind, name, " ".join(caption.split())))

    def _wanted(self, measure: str) -> bool:
        return self.study.figures is None or measure in self.study.figures

    # 1. Two periods ----------------------------------------------------------------

    def stability(self) -> None:
        pairs = self.read("stability_pairs", is_ranked=True)
        pairs = pairs[pairs["measure_id"].map(self._wanted)] if len(pairs) else pairs
        # Only persons with both kinds of figures, so that both panels show the same.
        keys = ["study_label", "stream", "measure_id", "period_a", "period_b"]
        drawn = 0
        for key, own in pairs.groupby(keys, observed=True):
            both = own.groupby("enrollment_id")["method"].nunique()
            own = own[own["enrollment_id"].isin(both[both == 2].index)]
            if own["participant_id"].nunique() < 2:
                continue
            drawn += 1
            self._two_periods(key, own.copy())
        if not drawn:
            self.missing.append(
                "Figure type 1: fewer than two persons have both periods, "
                "unadjusted and matched."
            )

    def _two_periods(self, key, own: pd.DataFrame) -> None:
        label, stream, measure, a, b = key
        unit, n = str(own["unit"].iloc[0]), own["participant_id"].nunique()
        for method, rows in own.groupby("method"):  # Ranks among those shown.
            for side in "ab":
                own.loc[rows.index, f"rank_{side}"] = rows[f"value_{side}"].rank()
        whom = f"""{n} persons of the study "{label}" with values in both periods, each
            with the first pair of periods of one enrollment. Persons without both are
            left out; stability_pairs gives their number and reasons."""
        how = """Left, the mean of all windows with a value. Right, the mean over the
            weekdays, or local hours and weekdays, that a person has in both periods,
            each with the same weight."""
        for what in ("values", "ranks"):
            canvas = self._canvas(740, 400, f"{measure_name(measure)}, two periods")
            top = "rank" if what == "ranks" else "value"
            columns = [f"{top}_a", f"{top}_b"]
            found = own[columns].to_numpy(float)
            low, high = found.min(), found.max()
            marks = (
                sorted({1, *range(5, n + 1, 5), n})
                if what == "ranks" and n > 6
                else list(range(1, n + 1))
                if what == "ranks"
                else ticks(low, high)
            )
            for i, method in enumerate(("unadjusted", "matched")):
                left = 90 + i * 350
                box = (left, 50, left + 260, 320)
                plot = Plot(canvas, box, [0, 1], marks)
                plot.x_text = lambda v, a=a, b=b: f"Period {a if v == 0 else b}"
                name = "Rank (1 = lowest)" if what == "ranks" else _with_unit(
                    measure, unit)  # fmt: skip
                plot.axes("", name if i == 0 else "", with_y=True)
                words = {"unadjusted": "All windows", "matched": "Matched windows"}
                canvas.text(left, 32, words[method], bold=True)
                rows = own[own["method"] == method]
                for before, after in rows[columns].to_numpy(float):
                    ends = [(plot.x(0), plot.y(before)), (plot.x(1), plot.y(after))]
                    canvas.path(ends, SERIES[0], 1.5)
                    for x, y in ends:
                        canvas.mark(x, y, SERIES[0], size=4.5)
            read = {
                "values": f"""A steep line is a person whose figure moved. What is left
                    after matching can be behaviour, measurement error or conditions
                    that were not matched, such as wear or place, and is no proof of a
                    change in behaviour. {self._intervals_of(key)}""",
                "ranks": """Crossing lines are persons who changed places. Crossings on
                    the left only are due to what was recorded when. Equal ranks do not
                    show that the values agree.""",
            }[what]
            self._save(
                "1",
                f"1_stability_{what}_{label}_{measure}_{a}_{b}",
                canvas,
                f"""{measure_name(measure)} ({NAMES[stream]}) in two periods that share
                    no day: {what} of each person. {whom} {how} One line is one
                    person. {read}""",
            )

    def _intervals_of(self, key) -> str:
        label, stream, measure, a, b = key
        rows = self.read(
            "stability_summary", study_label=label, stream=stream, measure_id=measure
        )
        rows = rows[rows["period_a"].eq(a) & rows["period_b"].eq(b)]
        rows = rows[rows["statistic"].eq("agreement_icc_a1")]
        words = []
        for method in ("unadjusted", "matched"):
            own = rows[rows["method"].eq(method)]
            if not len(own):
                continue
            row = own.iloc[0]
            words.append(f"{method} {_estimate(row)}")
        if not words:
            return ""
        return f"Agreement, ICC(A,1) with {self.interval} from drawing persons: " + (
            "; ".join(words) + "."
        )

    # 2. Error and coverage -----------------------------------------------------------

    def error(self) -> None:
        rows = self.read("loss_summary", grouping="all")
        rows = rows[rows["family"].isin(["control", "loss"])]
        rows = rows[rows["weighting"].eq("participant")]
        drawn = 0
        for key, own in rows.groupby(["study_label", "stream", "measure_id"]):
            if not self._wanted(key[2]):
                continue
            wide = own.pivot(index="experiment_group", columns="statistic")
            wide = wide["estimate"].join(
                own.drop_duplicates("experiment_group").set_index("experiment_group")[
                    ["pattern", "family"]
                ]
            )
            error = own[own["statistic"].eq("mean_absolute_error")]
            wide = wide.join(error.set_index("experiment_group")[["ci_low", "ci_high"]])
            unit = str(error["unit"].iloc[0]) if len(error) else "-"
            wide = wide.dropna(subset=["mean_absolute_error", "observations_retained"])
            if not wide["family"].eq("loss").any():
                continue
            drawn += 1
            self._error_curve(key, own, wide, unit)
        if not drawn:
            self.missing.append("Figure type 2: no value was left to compare.")

    def _error_curve(self, key, own, wide, unit) -> None:
        label, stream, measure = key
        canvas = self._canvas(640, 420, f"Error of {measure_name(measure)}")
        high = max(wide["mean_absolute_error"].max(), wide["ci_high"].max(skipna=True))
        high = high if high > 0 else 1.0
        plot = Plot(canvas, (90, 56, 610, 340), [0, 0.2, 0.4, 0.6, 0.8, 1],
                    [t for t in ticks(0, high) if t >= 0],
                    x_text=lambda v: f"{v:.0%}")  # fmt: skip
        plot.axes(
            "Recorded readings that were kept",
            f"Mean absolute error{'' if unit in ('-', 'ratio') else f' ({unit})'}",
        )
        start = wide[wide["family"].eq("control")]
        shown = [p for p in PATTERNS if wide["pattern"].eq(p).any()]
        for i, pattern in enumerate(PATTERNS):
            if pattern not in shown:
                continue
            rows = pd.concat([wide[wide["pattern"].eq(pattern)], start])
            rows = rows.sort_values("observations_retained")
            # Side by side, so that no interval hides another.
            points = [
                (
                    plot.x(r.observations_retained)
                    + (0 if r.family == "control" else 5 * (i - 1)),
                    plot.y(r.mean_absolute_error),
                )
                for r in rows.itertuples()
            ]
            for r, (x, _) in zip(rows.itertuples(), points, strict=True):
                if pd.notna(r.ci_low):
                    ends = plot.y(r.ci_low), plot.y(r.ci_high)
                    canvas.line(x, ends[0], x, ends[1], SERIES[i], 1.5)
            canvas.path(points, SERIES[i])
            for x, y in points:
                canvas.mark(x, y, SERIES[i], SHAPES[i])
        legend(canvas, 90, 30, [
            (_PATTERN_NAMES[p], SERIES[i], SHAPES[i], False)
            for i, p in enumerate(PATTERNS) if p in shown
        ])  # fmt: skip
        n = int(own["n_participants"].max())
        windows = int(own["n_windows"].max())
        few = (
            ""
            if wide["ci_low"].notna().any()
            else f"""No interval is drawn: fewer
            than {self.study.statistics.min_participants} persons, or no variation."""
        )
        gone = own[own["family"].eq("loss") & own["statistic"].eq("computability_lost")]
        gone = gone["estimate"].max()
        self._save(
            "2",
            f"2_error_{label}_{measure}",
            canvas,
            f"""{measure_name(measure)} ({NAMES[stream]}): error of windows from which
                recorded rows were taken away. {n} persons and up to {windows} reference
                windows of the study "{label}". Error is the value after the loss minus
                the value of the untouched recording in the same window; every person
                counts the same, and repeats of a mask are averaged within the person.
                Vertical lines are {self.interval} from drawing persons. {few} Windows
                that lost their value have no error and are not in the lines: up to
                {gone:.0%} of them under one pattern (loss_summary,
                computability_lost). Every pattern removes the same time of each day.
                The untouched recording has errors of its own, which this does not
                show.""",
        )

    # 3. Missing hours ----------------------------------------------------------------

    def missingness(self) -> None:
        rows = self.read("missingness_profile", dimension="hour_and_weekday")
        if not len(rows):
            self.missing.append(
                "Figure type 3: there is no usable study of clock hours."
            )
            return
        for stream in (s for s in STREAMS if rows["stream"].eq(s).any()):
            own = rows[rows["stream"].eq(stream)]
            label = own["study_label"].iloc[0]
            total = own[["n_hours", "n_unknown", "n_empty"]].sum()
            known = int(total["n_hours"] - total["n_unknown"])
            people = int(own["n_participants"].max())
            whom = f"""{int(total["n_hours"])} requested clock hours of the study
                "{label}", with up to {people} persons in a cell; {known} are known and
                {int(total["n_unknown"])} are not."""
            own = own.assign(
                unknown=own["n_unknown"] / own["n_hours"],
                n_known=own["n_hours"] - own["n_unknown"],
            )
            self._hours(own, "empty_fraction_of_known", "n_known",
                        "Known hours without a reading", f"3_empty_hours_{stream}",
                        f"""{NAMES[stream]}: share of the known hours that have no
                        reading, by local hour and weekday. {whom} Hours that are not
                        known are in no share; a cell with a stroke has no known hour.
                        An hour without a reading is a missing recording. It says
                        nothing about rest or darkness. No interval is shown.""")  # fmt: skip
            self._hours(own, "unknown", "n_hours",
                        "Requested hours that are not known",
                        f"3_unknown_hours_{stream}",
                        f"""{NAMES[stream]}: share of the requested hours in which it is
                        not known whether anything was recorded, by local hour and
                        weekday. {whom} The denominator is all requested hours. Where
                        this share is high, the share of empty hours rests on few hours.
                        No interval is shown.""")  # fmt: skip

    def _hours(self, own, column, base, name, file, caption) -> None:
        canvas = self._canvas(800, 330, name)
        cell, left, top = 26, 96, 30
        cells = {
            (r.level, int(r.local_hour)): (getattr(r, column), getattr(r, base))
            for r in own.itertuples()
        }
        for i, day in enumerate(WEEKDAYS):
            y = top + i * cell
            canvas.text(left - 8, y + 17, day.capitalize(), "end", 12)
            for hour in range(24):
                x = left + hour * cell
                value, n = cells.get((day, hour), (None, 0))
                if value is None or pd.isna(value) or not n:
                    canvas.crosses(x + 1, y + 1, cell - 2, cell - 2)
                    continue
                place = min(int(value * len(SHADES)), len(SHADES) - 1)
                shade = "#f7f7f7" if value == 0 else SHADES[place]
                canvas.rect(x + 1, y + 1, cell - 2, cell - 2, shade, 2)
            n = own.loc[own["level"].eq(day), base].sum()
            canvas.text(
                left + 24 * cell + 8, y + 17, f"{int(n)} h", size=11, colour=SOFT
            )
        bottom = top + 7 * cell
        for hour in range(0, 24, 3):
            canvas.text(left + (hour + 0.5) * cell, bottom + 16, str(hour), "middle", 11,
                        SOFT)  # fmt: skip
        canvas.text(left + 12 * cell, bottom + 34, "Local hour of the day", "middle")
        x, y = left, bottom + 52
        canvas.text(x, y + 11, f"{name}:", size=12)
        x += width_of(f"{name}:") + 12
        canvas.rect(x, y, 14, 14, "#f7f7f7", 2)
        canvas.line(x, y + 14, x + 14, y + 14, RULE)
        canvas.text(x + 19, y + 11, "0%", size=11, colour=SOFT)
        x += 46
        for shade in SHADES:
            canvas.rect(x, y, 24, 14, shade)
            x += 25
        canvas.text(x + 5, y + 11, "100%", size=11, colour=SOFT)
        canvas.crosses(x + 52, y, 14, 14)
        canvas.text(x + 71, y + 11, "no such hour", size=11, colour=SOFT)
        self._save("3", file, canvas, caption)

    # 4. Rules ------------------------------------------------------------------------

    def rules(self) -> None:
        rows = self.read("threshold_results", pattern="all", weighting="participant")
        rows = rows[rows["subset"].eq("own")] if len(rows) else rows
        drawn = 0
        for key, own in rows.groupby(["study_label", "stream", "measure_id"]):
            if not self._wanted(key[2]):
                continue
            wide = own.pivot_table(
                index=["part", "rule"], columns="statistic", values="estimate",
                aggfunc="first",
            )  # fmt: skip
            need = {"mean_absolute_error", "windows_retained", "participants_retained"}
            if not need <= set(wide):
                continue
            wide = wide.dropna(subset=["mean_absolute_error"]).reset_index()
            if wide["rule"].nunique() < 2:
                continue
            drawn += 1
            error = own[own["statistic"].eq("mean_absolute_error")]
            self._rules_of(key, own, wide, str(error["unit"].iloc[0]))
        if not drawn:
            self.missing.append(
                "Figure type 4: no measure has two rules with a window left."
            )

    def _rules_of(self, key, own, wide, unit) -> None:
        label, stream, measure = key
        rules = sorted(
            set(wide["rule"]), key=lambda r: (r != "computable", ":" not in r, r)
        )
        numbers = {r: i + 1 for i, r in enumerate(rules)}
        kinds = {r: _kind_of(r) for r in rules}
        people = own.groupby("part")["n_participants"].max()
        for what, word in (("windows", "Windows"), ("participants", "Persons")):
            column = f"{what}_retained"
            height = max(400, 90 + 18 * len(rules) + 40)
            names = {r: "every window with a value" if r == "computable" else r
                     for r in rules}  # fmt: skip
            width = 700 + max(width_of(n, 11) for n in names.values())
            canvas = self._canvas(width, height, f"Rules for {measure_name(measure)}")
            high = wide["mean_absolute_error"].max() or 1.0
            marks = [t for t in ticks(0, high) if t >= 0]
            for i, part in enumerate(("development", "evaluation")):
                left = 90 + i * 290
                plot = Plot(canvas, (left, 66, left + 250, 320), [0, 0.25, 0.5, 0.75, 1],
                            marks, x_text=lambda v: f"{v:.0%}")  # fmt: skip
                name = "Mean absolute error of the windows kept"
                name += "" if unit in ("-", "ratio") else f" ({unit})"
                plot.axes(f"{word} kept", name if i == 0 else "")
                n = int(people.get(part, 0))
                canvas.text(left, 52, f"{part.capitalize()}, {n} persons", bold=True)
                places: dict[tuple[int, int], list[str]] = {}
                for r in wide[wide["part"].eq(part)].itertuples():
                    x, y = plot.x(getattr(r, column)), plot.y(r.mean_absolute_error)
                    kind = kinds[r.rule]
                    canvas.mark(x, y, SERIES[kind], SHAPES[kind], 5.5)
                    places.setdefault((round(x / 12), round(y / 12)), []).append(
                        (x, y, numbers[r.rule])
                    )
                for own_marks in places.values():
                    x = max(m[0] for m in own_marks)
                    y = min(m[1] for m in own_marks)
                    text = ", ".join(str(m[2]) for m in sorted(own_marks,
                                                               key=lambda m: m[2]))  # fmt: skip
                    side = "end" if x > left + 215 else "start"
                    dx = 0 if side == "end" else 4
                    canvas.text(x + dx, y - 9, text, side, 11)
            entries = [("No rule", 0), ("Rule in use", 1), ("Candidate", 2)]
            legend(canvas, 90, 26, [
                (n, SERIES[k], SHAPES[k], False) for n, k in entries
                if k in kinds.values()
            ])  # fmt: skip
            for rule in rules:
                y = 70 + 18 * (numbers[rule] - 1)
                canvas.text(672, y, numbers[rule], "end", 11, SOFT)
                canvas.text(680, y, names[rule], size=11)
            silent = own[own["n_unassessed"].gt(0) & own["n_kept"].eq(0)]["rule"]
            silent = sorted(set(silent))
            silent = (
                f"""Not shown, since they leave every window unassessed:
                {", ".join(silent)}."""
                if silent
                else ""
            )
            self._save(
                "4",
                f"4_rules_{what}_{label}_{measure}",
                canvas,
                f"""{measure_name(measure)} ({NAMES[stream]}): error of the windows that a
                    rule keeps against the share of {what} it keeps, over all patterns of
                    made loss in the reference windows of the study "{label}". Persons
                    are in one part only, with all their enrollments and repeats
                    ({int(people.get("development", 0))} in development,
                    {int(people.get("evaluation", 0))} in evaluation); each counts the
                    same. Numbers name the rules at the right. {silent} No interval is
                    drawn; threshold_results has them. A rule can have a small error only
                    because it leaves out the hard windows: compare the same windows
                    under subset "common". No rule was adopted.""",
            )

    # 5. Resolutions -------------------------------------------------------------------

    def resolution(self) -> None:
        rows = self.read("resolution")
        if not len(rows):
            self.missing.append("Figure type 5: it was not asked for.")
            return
        published = rows[rows["variant"].eq("published")]
        for (label, kind), own in published.groupby(["study_label", "window_kind"]):
            self._occupancy(label, kind, own)
            self._support(label, kind, own)
            self._light(label, kind, own)
        made = rows[rows["variant"].isin(
            ["control", "independent_loss", "synchronized_loss"])]  # fmt: skip
        for (label, kind), own in made.groupby(["study_label", "window_kind"]):
            self._synchrony(label, kind, own)
        self._scales()

    def _scales(self) -> None:
        """The six lengths of windows: bins of one rule, and values of measures."""
        scales = self.read("scales")
        asked = set(scales.loc[scales["source"].ne("missing"), "scale"].astype(str))
        if len(asked) < 2:
            self.missing.append(
                "Figure type 5, lengths of windows: fewer than two of the six lengths "
                "are there. The table scales says what the others need."
            )
            return
        bins = self.read("scale_occupancy", population="same_time")
        seen = set(bins["comparison"].astype(str))
        found = [c for c in COMPARISONS if c.name in seen]
        # Pairs are drawn when no group of lengths has any common time.
        for one in [c for c in found if len(c.members) > 2] or found:
            own = bins[bins["comparison"].eq(one.name)]
            most = max(_ordered(own["combination"]), key=lambda c: c.count("+"))
            self._scale_bins(one, most, own[own["combination"].eq(most)])
        if not found:
            self.missing.append(
                "Figure type 5, bins by length of windows: no two lengths have the same "
                "time of the same verified enrollments. scale_comparisons says why."
            )
        rows = self.read("scale_features", weighting="participant")
        rows = rows[rows["measure_id"].map(self._wanted)] if len(rows) else rows
        is_change = rows["statistic"].eq(CHANGE)
        means = rows[~is_change & rows["comparison"].isna()]
        told = self.read("scale_recordings")
        told = told[told["state"].isin(["different_versions", "not_proven"])]
        unlike = set(told["stream"].astype(str))
        for (stream, measure), own in means.dropna(subset=["estimate"]).groupby(
            ["stream", "measure_id"]
        ):
            if own["scale"].nunique() < 2:
                continue
            if str(stream) in unlike:
                self.missing.append(
                    f"Figure type 5, {measure_name(measure)} by length of windows: the "
                    "studies of the lengths are not known to have read the same "
                    f"recordings of {NAMES[stream]}, and lengths side by side would "
                    "show that. scale_recordings names the studies to run again."
                )
                continue
            self._scale_values(stream, measure, own)
        for (stream, measure), own in rows[is_change].groupby(["stream", "measure_id"]):
            if own["estimate"].notna().any():
                self._scale_changes(stream, measure, own)

    def _scale_bins(self, one: Comparison, combination: str, own) -> None:
        widths = sorted(set(own["bin_ms"]))
        shades = {w: STEPS[-(i + 1) % len(STEPS)] for i, w in enumerate(widths)}
        canvas, plot, places = self._rows_plot(
            one.members, [0, 0.25, 0.5, 0.75, 1], "Occupied share of the known bins",
            x_text=lambda v: f"{v:.0%}", called=scale_name,
        )  # fmt: skip
        seen = own.dropna(subset=["occupied_fraction"])
        for scale in one.members:
            these = seen[seen["scale"].eq(scale)]
            if not len(these):
                canvas.text(248, places[scale] + 4, "no known bin of these widths",
                            size=11, colour=SOFT)  # fmt: skip
            for x, width in zip(
                these["occupied_fraction"], these["bin_ms"], strict=True
            ):
                y = places[scale] + _beside(widths.index(width), len(widths))
                canvas.mark(plot.x(x), y, shades[width], size=5)
        legend(canvas, 160, 34, [
            (f"Bins of {_span(w)}", shades[w], "circle", False) for w in widths
        ])  # fmt: skip
        n = int(own["n_participants"].max())
        self._save(
            "5",
            f"5_window_lengths_bins_{one.name}",
            canvas,
            f"""Share of the known bins in which {together(combination)} all have a
                reading. Lengths compared: {_members(one)}. The windows of all of them
                cover the same time of the same verified enrollments and sources
                ({n} persons, {number(own["member_ms"].max() / 3_600_000)} h in all).
                Read along a row for wider bins of the same windows, and down one shade
                for longer windows with the same bins. A bin that is wider than the
                window is not drawn. Other comparisons can rest on other persons and
                times: scale_comparisons has them, with what each leaves out. No
                interval is shown.""",
        )

    def _scale_values(self, stream: str, measure: str, own: pd.DataFrame) -> None:
        """Lengths side by side, each with its own windows. No difference is made."""
        names = {
            "own": "All windows of the length",
            "same_persons": "Persons with every length",
        }
        unit = str(own["unit"].iloc[0])
        low = own[["estimate", "ci_low"]].min().min()
        high = own[["estimate", "ci_high"]].max().max()
        canvas, plot, places = self._rows_plot(
            SCALES, ticks(low, high), _with_unit(measure, unit), 52, called=scale_name
        )
        for i, population in enumerate(names):
            for row in own[own["population"].eq(population)].itertuples():
                y = places[str(row.scale)] + _beside(i, len(names), 14)
                self._estimate(canvas, plot, row, y, SERIES[i], SHAPES[i])
        for scale in SCALES:
            if not own["scale"].eq(scale).any():
                canvas.text(248, places[scale] + 4, "no value", size=11, colour=SOFT)
        legend(canvas, 60, 34, [
            (w, SERIES[i], SHAPES[i], False) for i, w in enumerate(names.values())
        ])  # fmt: skip
        counts = "; ".join(
            f"{scale_name(str(r.scale))} {r.n_windows_with_value} of "
            f"{r.n_windows_asked} windows, {r.n_participants} persons"
            for r in own[own["population"].eq("own")].itertuples()
        )
        self._save(
            "5",
            f"5_window_lengths_{measure}",
            canvas,
            f"""{measure_name(measure)} ({NAMES[stream]}) in windows of six lengths, each
                computed from the recordings and none from another length. A
                description of each length and no comparison: the rows can be of
                different persons, enrollments, sources and times. The mean over a
                person's windows, then over persons, with {self.interval} from drawing
                persons where there are enough. All windows of a length: {counts}.
                Windows without a value are left out. Differences between lengths over
                the same time are in 5_window_length_changes, where they can be
                made.""",
        )

    def _scale_changes(self, stream: str, measure: str, own: pd.DataFrame) -> None:
        """Differences from one day, each inside one comparison."""
        rows = {(str(r.comparison), str(r.scale)): r for r in own.itertuples()}
        known = {c.name: c for c in COMPARISONS}
        order = [(c.name, s) for c in COMPARISONS for s in c.members]
        order = [k for k in order if k in rows]
        unit = str(own["unit"].iloc[0])
        low = min(own[["estimate", "ci_low"]].min().min(), 0)
        high = max(own[["estimate", "ci_high"]].max().max(), 0)
        if high - low < 1e-9:  # No difference but that of rounding.
            low = high = 0
        canvas, plot, places = self._rows_plot(
            order, ticks(low, high), f"Difference from 1 day: {_with_unit(measure, unit)}",
            called=lambda k: f"{scale_name(k[1])} ({_GROUPS.get(k[0], 'pair')})",
        )  # fmt: skip
        for key in order:
            if pd.isna(rows[key].estimate):
                why = str(rows[key].reason).replace("_", " ")
                canvas.text(248, places[key] + 4, f"not compared: {why}", size=11,
                            colour=SOFT)  # fmt: skip
            else:
                self._estimate(
                    canvas, plot, rows[key], places[key], SERIES[0], SHAPES[0]
                )
        counts = "; ".join(
            f"{_members(known[name])}: {r.n_participants} persons, {r.n_enrollments} "
            f"enrollments, {number(r.compared_ms / 3_600_000)} h"
            for name, r in {k[0]: rows[k] for k in order}.items()
        )
        self._save(
            "5",
            f"5_window_length_changes_{measure}",
            canvas,
            f"""{measure_name(measure)} ({NAMES[stream]}): mean of the windows of a length
                less the mean of the days, made within each enrollment, then averaged
                over the enrollments of a person and over persons, with
                {self.interval} from drawing persons where there are enough. In one
                comparison the windows of all lengths cover the same time of the same
                verified enrollments and sources, and their values rest on the same
                evidence. Persons and time of each comparison: {counts}. Rows of
                different comparisons can rest on different persons and times. A
                comparison with a length that has no windows is not listed;
                scale_comparisons has it.""",
        )

    def _estimate(self, canvas, plot, row, y, colour, shape) -> None:
        if pd.notna(row.ci_low):
            canvas.line(plot.x(row.ci_low), y, plot.x(row.ci_high), y, colour, 1.5)
        canvas.mark(plot.x(row.estimate), y, colour, shape, 5)

    def _rows_plot(
        self, names, marks, x_name, height_of_row=34, x_text=None, called=together
    ):
        """Rows named at the left with a common horizontal axis."""
        height = 70 + height_of_row * len(names) + 80
        canvas = self._canvas(700, height, x_name)
        bottom = 60 + height_of_row * len(names)
        plot = Plot(canvas, (240, 60, 660, bottom), marks, [0, 1], x_text=x_text)
        for tick in marks:
            canvas.line(plot.x(tick), 60, plot.x(tick), bottom, "#e6e6e6")
            canvas.text(
                plot.x(tick), bottom + 18, plot.x_text(tick), "middle", 11, SOFT
            )
        canvas.line(240, 60, 240, bottom, RULE)
        canvas.text(450, bottom + 38, x_name, "middle")
        places = {}
        for i, name in enumerate(names):
            places[name] = 60 + (i + 0.5) * height_of_row
            canvas.text(230, places[name] + 4, called(name), "end")
        return canvas, plot, places

    def _occupancy(self, label, kind, own) -> None:
        own = own.dropna(subset=["occupied_fraction"])
        if not len(own):
            self.missing.append(f"Figure type 5, joint occupancy of {label}: no bin.")
            return
        widths = sorted(set(own["bin_ms"]))
        shades = {w: STEPS[-(i + 1) % len(STEPS)] for i, w in enumerate(widths)}
        names = _ordered(own["combination"])
        canvas, plot, places = self._rows_plot(
            names, [0, 0.25, 0.5, 0.75, 1], "Occupied share of the known bins",
            x_text=lambda v: f"{v:.0%}",
        )  # fmt: skip
        for name in names:
            these = own[own["combination"].eq(name)].sort_values("bin_ms")
            xs = [plot.x(v) for v in these["occupied_fraction"]]
            canvas.line(min(xs), places[name], max(xs), places[name], RULE, 1.5)
            for x, width in zip(xs, these["bin_ms"], strict=True):
                y = places[name] + _beside(widths.index(width), len(widths))
                canvas.mark(x, y, shades[width], size=5)
        legend(
            canvas, 240, 34, [(_span(w), shades[w], "circle", False) for w in widths]
        )
        n, windows = int(own["n_participants"].max()), int(own["n_windows"].max())
        unknown = int(own["n_unknown"].sum())
        bins = own.drop_duplicates("bin_ms")
        settings = (
            f"{bins['bin_anchor'].iloc[0]}, cut bins {bins['partial_bins'].iloc[0]}"
        )
        self._save(
            "5",
            f"5_joint_occupancy_{label}_{kind}",
            canvas,
            f"""Share of the known bins in which every named sensor has a reading, by
                width of the bin. {windows} {kind} windows of {n} persons of the study
                "{label}"; all bins are pooled. Bins that are not known
                ({unknown} over all rows and widths) are left out of the share (bins:
                {settings}). A wide bin is occupied by readings that can lie far apart,
                so a shared bin does not show that sensors recorded at one moment. No
                interval is shown.""",
        )

    def _support(self, label, kind, own) -> None:
        own = own.dropna(subset=["supported_ms"]).drop_duplicates("combination")
        if not len(own):
            return
        names = _ordered(own["combination"])
        own = own.set_index("combination")
        share = own["supported_ms"].astype(float) / own["member_ms"]
        hours = own["supported_ms"].astype(float) / 3_600_000 / own["n_windows"]
        canvas, plot, places = self._rows_plot(
            names, ticks(0, max(hours.max(), 1e-3)), "Supported hours per window"
        )
        for name in names:
            y, x = places[name], plot.x(hours[name])
            canvas.rect(240, y - 8, max(x - 240, 1), 16, SERIES[0], 3)
            canvas.text(x + 6, y + 4, number(hours[name]), size=11)
        words = "; ".join(f"{together(n)} {share[n]:.0%}" for n in names)
        n = int(own["n_participants"].max())
        self._save(
            "5",
            f"5_supported_time_{label}_{kind}",
            canvas,
            f"""Time that the sensors' own rules support, and for more than one sensor
                the time that all support at once. {int(own["n_windows"].max())} {kind}
                windows of {n} persons of the study "{label}"; the mean over windows,
                and as a share of the time asked for: {words}. It does not depend on any
                bin. Light has none: its readings are points without a duration. No
                interval is shown.""",
        )

    def _light(self, label, kind, own) -> None:
        own = own.dropna(subset=["n_light_in_support"]).drop_duplicates("combination")
        if not len(own):
            return
        names = _ordered(own["combination"])
        own = own.set_index("combination")
        each = own["n_light_in_support"].astype(float) / own["n_windows"]
        canvas, plot, places = self._rows_plot(
            names, ticks(0, max(each.max(), 1)), "Light readings per window"
        )
        for name in names:
            y, x = places[name], plot.x(each[name])
            canvas.rect(240, y - 8, max(x - 240, 1), 16, SERIES[2], 3)
            canvas.text(x + 6, y + 4, number(each[name]), size=11)
        self._save(
            "5",
            f"5_light_in_support_{label}_{kind}",
            canvas,
            f"""Light readings at a moment that the other named sensors support, per
                window. {int(own["n_windows"].max())} {kind} windows of
                {int(own["n_participants"].max())} persons of the study "{label}". A
                reading counts when its own time lies inside the supported time, not when
                it shares a bin. Counts depend on how often a phone reports light, so
                they do not compare between phones. No interval is shown.""",
        )

    def _synchrony(self, label, kind, own) -> None:
        lost = own[own["variant"].ne("control")]
        if not len(lost):
            return
        width = int(own["bin_ms"].min())
        own = own[own["bin_ms"].eq(width)].dropna(subset=["occupied_fraction"])
        for (pattern, share), rows in lost.groupby(["pattern", "retained_target"]):
            these = own[
                own["variant"].eq("control")
                | (own["pattern"].eq(pattern) & own["retained_target"].eq(share))
            ]
            if not these["variant"].ne("control").any():
                continue
            names = _ordered(these["combination"])
            canvas, plot, places = self._rows_plot(
                names, [0, 0.25, 0.5, 0.75, 1],
                f"Occupied share of the known {_span(width)} bins",
                x_text=lambda v: f"{v:.0%}",
            )  # fmt: skip
            entries = (
                ("control", "Nothing lost"),
                ("synchronized_loss", "Same outages"),
                ("independent_loss", "Separate outages"),
            )
            for name in names:
                mine = these[these["combination"].eq(name)].set_index("variant")
                xs = {v: plot.x(mine.at[v, "occupied_fraction"]) for v, _ in entries
                      if v in mine.index}  # fmt: skip
                canvas.line(min(xs.values()), places[name], max(xs.values()),
                            places[name], RULE, 1.5)  # fmt: skip
                for i, (variant, _) in enumerate(entries):
                    if variant in xs:
                        y = places[name] + _beside(i, len(entries))
                        canvas.mark(xs[variant], y, SERIES[i], SHAPES[i], 5)
            legend(canvas, 240, 34, [
                (w, SERIES[i], SHAPES[i], False) for i, (_, w) in enumerate(entries)
            ])  # fmt: skip
            n = int(rows["n_participants"].max())
            self._save(
                "5",
                f"5_outages_together_{label}_{kind}_{pattern}_{share:g}",
                canvas,
                f"""Occupied share of the known {_span(width)} bins when each sensor loses
                    {1 - share:.0%} of every day on its own, or all lose the same time
                    ({_PATTERN_NAMES.get(pattern, pattern).lower()}). {kind.capitalize()}
                    windows of {n} persons of the study "{label}", all repeats pooled.
                    Single sensors lose equally much either way, so what differs between
                    the two is how the losses overlap. The loss was made and says
                    nothing about how real outages arise. No interval is shown.""",
            )


def _beside(i: int, n: int, apart: float = 7.0) -> float:
    """Moves equal values of a row apart, so that none hides another."""
    return apart * (i - (n - 1) / 2)


def _ordered(names) -> list[str]:
    place = {s: i for i, s in enumerate(STREAMS)}

    def key(name: str) -> tuple:
        parts = name.split("+")
        return len(parts), [place.get(p, 9) for p in parts]

    return sorted(set(names), key=key)


def _kind_of(rule: str) -> int:
    return 0 if rule == "computable" else 1 if rule.startswith("shipped:") else 2


def _estimate(row) -> str:
    if pd.isna(row["estimate"]):
        return f"not estimable ({row['reason']})".replace("_", " ")
    text = f"{row['estimate']:.2f}"
    if pd.isna(row["ci_low"]):
        return f"{text} (no interval: {row['reason']})".replace("_", " ")
    return f"{text} ({row['ci_low']:.2f} to {row['ci_high']:.2f})"


def draw_figures(
    folder: Path, read: Callable, study: ValidationStudy, *, memory
) -> dict[str, dict]:
    """Draws every figure that the tables allow, and ``captions.md``.

    Returns:
        File name -> its content hash.
    """
    folder.mkdir()
    own = Figures(folder, read, study)
    for draw in (own.stability, own.error, own.missingness, own.rules, own.resolution):
        memory.check("drawing figures")
        draw()
    lines = ["# Figures", ""]
    if study.is_synthetic:
        lines += [f"{SYNTHETIC}.", ""]
    if not own.captions:
        lines += [_NOBODY, ""]
    for i, (_, name, caption) in enumerate(own.captions, 1):
        lines += [f"**Figure {i}.** {caption} File: `{name}`.", ""]
    if own.missing:
        lines += ["## Not drawn", ""] + [f"- {text}" for text in own.missing] + [""]
    path = folder / "captions.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    own.files[path.name] = {"sha256": file_facts(path, 0)["sha256"]}
    return own.files
