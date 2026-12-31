"""Joint coverage at several widths of bins and lengths of windows.

The width of a bin and the length of a window are two things. A bin says how close in time
two readings must be to be counted together. A window says over what a measure is taken.
GPS measures exist for UTC days and clinical weeks only; at finer steps GPS has occupied
bins and supported time and no measure.

An occupied bin says that every sensor recorded in it at some time. Whether they recorded
at one moment is told by supported time and by light readings inside it, neither of which
depends on bins. Bins of two kinds are compared window by window, on the same members.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cortex2_engine.validation.statistics import Sampler

_BINS = ["bin_ms", "bin_anchor", "partial_bins"]
_GROUP = ["study_label", "window_kind", "experiment_group", "variant", "pattern"]
_GROUP += ["retained_target", *_BINS, "combination"]
#: Whole numbers that are added up.
_SUMS = ("n_bins", "n_occupied", "n_unknown", "member_ms")
_MAYBE = ("supported_ms", "support_unknown_ms", "n_light_in_support")


def published_joint(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The published joint tables in the form of ``outcome_joint``."""
    keys = ["window_key", "combination"]
    support = tables["joint_support"][
        [*keys, "member_ms", "supported_ms", "unknown_ms"]
    ]
    support = support.rename(columns={"unknown_ms": "support_unknown_ms"})
    seen = tables["co_observation"][[*keys, "n_light_in_support", "state", "basis"]]
    decided = tables["joint_eligibility"]
    words = (
        decided["eligibility_set"].astype(str) + ":" + decided["decision"].astype(str)
    )
    words = words.groupby([decided[k] for k in keys], observed=True).agg("|".join)
    out = tables["joint_occupancy"].merge(support, on=keys).merge(seen, on=keys)
    if len(out) != len(tables["joint_occupancy"]):
        raise RuntimeError("The joint tables do not have the same windows.")
    at = pd.MultiIndex.from_frame(out[keys])
    return out.assign(decisions=words.reindex(at).to_numpy(object))


def with_variant(joint: pd.DataFrame, experiments: pd.DataFrame, labels: pd.DataFrame):
    """Adds what each experiment is and the kind of each window."""
    own = joint.merge(
        experiments[["experiment_id", "experiment_group", "variant", "pattern",
                     "retained_target"]],
        on="experiment_id",
    )  # fmt: skip
    kinds = labels[["window_key", "kind"]].rename(columns={"kind": "window_kind"})
    return own.merge(kinds, on="window_key")


def resolution_rows(joint: pd.DataFrame) -> list[dict]:
    """Bins, supported time and light inside it, over all persons."""
    out = []
    for key, own in joint.groupby(_GROUP, observed=True, dropna=False):
        row = dict(zip(_GROUP, key, strict=True))
        row["experiment_group"] = row["experiment_group"] or None
        total = {k: int(own[k].sum()) for k in _SUMS}
        maybe = {
            k: None if own[k].isna().all() else int(own[k].astype("Int64").sum())
            for k in _MAYBE
        }
        known = total["n_bins"] - total["n_unknown"]
        each = own.groupby(own["participant_id"].astype(str))[list(_SUMS)].sum()
        each_known = (each["n_bins"] - each["n_unknown"]).to_numpy(float)
        has = each_known > 0
        shares = each["n_occupied"].to_numpy(float)[has] / each_known[has]
        state, basis = own["state"].astype(object), own["basis"].astype(object)
        out.append(
            {
                **row,
                "n_participants": own["participant_id"].nunique(),
                "n_windows": len(own),
                **total,
                **maybe,
                "occupied_fraction": total["n_occupied"] / known if known else None,
                "participant_mean": float(shares.mean()) if len(shares) else None,
                "n_observed_together": int(state.eq("observed_together").sum()),
                "n_shared_bins_only": int(basis.eq("shared_bins_only").sum()),
                "n_different_times": int(state.eq("different_times").sum()),
                "reason": None
                if total["n_bins"]
                else "no_whole_bin_of_this_width_in_the_windows",
            }
        )
    return out


def retention_rows(joint: pd.DataFrame) -> list[dict]:
    """How many windows pass a set of rules for every combination of sensors."""
    own = joint[joint["decisions"].notna()]
    names = ["study_label", "window_kind", "experiment_group", "variant", "combination"]
    own = own.drop_duplicates(["experiment_id", "window_key", "combination"])
    words = own["decisions"].astype(str).str.split("|")
    own = own.assign(word=words).explode("word")
    if not len(own):
        return []
    two = own["word"].str.rsplit(":", n=1, expand=True)
    own = own.assign(eligibility_set=two[0], decision=two[1])
    out = []
    for key, rows in own.groupby(
        [*names, "eligibility_set"], observed=True, dropna=False
    ):
        for decision, these in rows.groupby("decision"):
            row = dict(zip([*names, "eligibility_set"], key, strict=True))
            row["experiment_group"] = row["experiment_group"] or None
            out.append(
                {
                    **row,
                    "decision": decision,
                    "n_windows": len(these),
                    "n_total": len(rows),
                    "n_participants": these["participant_id"].nunique(),
                }
            )
    return out


def bin_changes(label: str, joint: pd.DataFrame, sampler: Sampler) -> list[dict]:
    """What another anchor or treatment of cut bins does to the same windows.

    Args:
        joint: Rows of the control and of the ``bins`` experiments of one study.
    """
    keys = ["window_key", "bin_ms", "combination"]

    def share(rows: pd.DataFrame) -> pd.Series:
        known = (rows["n_bins"] - rows["n_unknown"]).to_numpy(float)
        top = rows["n_occupied"].to_numpy(float)
        out = np.divide(top, known, out=np.full(len(rows), np.nan), where=known > 0)
        return pd.Series(out, index=pd.MultiIndex.from_frame(rows[keys]))

    own = share(joint[joint["variant"] == "control"])
    out = []
    other = joint[joint["variant"] == "bins"]
    for (width, anchor, partial, name), rows in other.groupby(
        [*_BINS, "combination"], observed=True
    ):
        found = share(rows)
        change = found.to_numpy() - own.reindex(found.index).to_numpy()
        means = sampler.means(
            change,
            rows["participant_id"].to_numpy(object),
            (label, width, anchor, partial, name),
        )
        n = rows["window_key"][np.isfinite(change)].nunique()
        for weighting, estimate in means.items():
            out.append(
                {
                    "study_label": label,
                    "bin_ms": width,
                    "bin_anchor": anchor,
                    "partial_bins": partial,
                    "combination": name,
                    **estimate.row(
                        "change_of_occupied_fraction", weighting, "ratio", n
                    ),
                }
            )
    return out


def availability_rows(
    label: str, features: pd.DataFrame, labels: pd.DataFrame
) -> list[dict]:
    """Which measures the windows of a study have, and why not the others."""
    rank = features["feature_status"].map({"available": 0}).fillna(1)
    own = features.assign(_rank=rank, _why=features["reason"].fillna("").astype(str))
    own = own.sort_values(["_rank", "_why"], kind="stable")
    own = own.drop_duplicates(["window_key", "stream", "measure_id"])
    own = own.merge(labels[["window_key", "kind", "participant_id"]], on="window_key",
                    suffixes=("_own", ""))  # fmt: skip
    names = ["kind", "stream", "measure_id", "feature_status", "reason"]
    out = []
    for key, rows in own.groupby(names, observed=True, dropna=False):
        kind, stream, measure, status, reason = key
        out.append(
            {
                "study_label": label,
                "window_kind": kind,
                "stream": stream,
                "measure_id": measure,
                "status": status,
                "reason": None if pd.isna(reason) else reason,
                "n_windows": len(rows),
                "n_participants": rows["participant_id"].nunique(),
            }
        )
    return out
