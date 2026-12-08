import os
import ast
import re
import ipaddress
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.umask(0o077)

# Offline protection
source = Path(__file__).with_name("match_nad_addresses.py")
tree = ast.parse(source.read_text())

nodes = [
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name == "assert_offline"
]

assert len(nodes) == 1

exec(
    compile(
        ast.Module(body=nodes, type_ignores=[]),
        str(source), "exec"
    ),
    globals()
)

assert_offline()

ROOT = (
    Path.home()
    / "Research/degauss_social_media"
    / "final_reference_validation"
    / "dual_address_validation"
)

OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(
    ROOT / "participant_dual_address_validation.csv"
)

# Include only participants with complete references
df = df[
    df["reference_availability"].isin([
        "same_reported_address",
        "both_distinct_addresses"
    ])
].copy()

assert len(df) == 141

distances = df["either_address_m"]
thresholds = [25, 50, 100, 200]

counts = np.array([
    distances.le(t).sum()
    for t in thresholds
])

percentages = 100 * counts / len(df)

# Figure styling
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})

fig, ax = plt.subplots(figsize=(8.5, 4.2))

y = np.arange(len(thresholds))

ax.barh(
    y,
    percentages,
    height=0.52,
    color="#245A81",
    zorder=3
)

for i, (pct, count) in enumerate(
    zip(percentages, counts)
):
    ax.text(
        pct + 1.5,
        i,
        f"{pct:.1f}% ({count}/{len(df)})",
        va="center",
        ha="left",
        fontsize=11,
        fontweight="bold"
    )

ax.set_yticks(y)
ax.set_yticklabels([
    f"{t} m" for t in thresholds
])

ax.invert_yaxis()

ax.set_xlim(0, 122)
ax.set_xticks(np.arange(0, 101, 20))
ax.set_xticklabels([
    f"{x}%" for x in range(0, 101, 20)
])

ax.set_xlabel("Participants within distance threshold")
ax.set_ylabel("Distance threshold")

ax.set_title(
    "Home location agreement\n"
    "Participants with complete address references (n = 141)",
    fontweight="bold",
    pad=18
)

ax.grid(
    axis="x",
    alpha=0.18,
    linewidth=0.7,
    zorder=0
)

for spine in ["top", "right", "left"]:
    ax.spines[spine].set_visible(False)

ax.spines["bottom"].set_color("#AAAAAA")
ax.tick_params(axis="both", length=0)

fig.tight_layout()

assert_offline()

for ext in ["png", "pdf", "svg"]:
    fig.savefig(
        OUT / f"complete_reference_agreement.{ext}",
        dpi=600,
        bbox_inches="tight",
        facecolor="white"
    )

plt.close(fig)

print("\nCOMPLETE REFERENCE AGREEMENT")
print("=" * 50)
print("Participants:", len(df))

for t, count, pct in zip(
    thresholds, counts, percentages
):
    print(f"Within {t:3d} m: {count}/141 ({pct:.1f}%)")

print("\nFigures saved to:", OUT)

assert_offline()
