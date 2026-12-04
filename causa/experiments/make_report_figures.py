"""Generate the report's figures as print-ready PNGs.

Replaces the table-heavy Results and Analysis chapters with charts. Every number
is transcribed from a saved results JSON, not retyped from the report prose.

Palette: validated categorical slots 1 (blue) and 2 (orange) from the data-viz
reference palette; context series in muted ink. Validator output:
  CVD separation  worst pair dE 24.7 (protan)   [PASS, target >= 8]
  Normal vision   worst pair dE 33.6            [PASS, floor 15]
  Contrast        both >= 3:1 vs surface        [PASS]

    python experiments/make_report_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).parent.parent.parent / "End Sem" / "DiagramsPlots"
OUT.mkdir(parents=True, exist_ok=True)

SURFACE = "#fcfcfb"
INK      = "#0b0b0b"
INK2     = "#52514e"
MUTED    = "#a8a7a1"
GRID     = "#e4e3df"
S1       = "#2a78d6"   # causal / graph-aware
S2       = "#eb6834"   # correlational baseline / temporal rule

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "font.family": "DejaVu Sans",
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": GRID,
    "xtick.color": INK2, "ytick.color": INK2, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
})


def _clean(ax, xgrid=False, ygrid=False):
    ax.grid(axis="y" if ygrid else "x", color=GRID, linewidth=0.8, alpha=1.0, zorder=0)
    ax.set_axisbelow(True)
    if not xgrid and not ygrid:
        ax.grid(False)


def _save(fig, name):
    p = OUT / name
    fig.savefig(p, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"  {p.relative_to(OUT.parent)}")


# ── Figure 7.1 — arm comparison, 1000 real SWE-bench instances ────────────
def fig_71():
    arms = ["NO_MEMORY", "REACT", "COT", "LLM_SCORER", "CAUSAL"]
    vals = [1.6, 4.2, 17.3, 73.6, 79.4]
    colors = [MUTED, MUTED, MUTED, S2, S1]

    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    bars = ax.barh(arms, vals, height=0.62, color=colors, zorder=3)
    for b in bars:                                   # 4px rounded data-end
        b.set_joinstyle("round")
    for b, v in zip(bars, vals, strict=True):
        ax.text(v + 1.4, b.get_y() + b.get_height()/2, f"{v:.1f}%",
                va="center", ha="left", fontsize=9.5, color=INK, fontweight="bold")
    ax.set_xlim(0, 112)   # headroom so the significance bracket clears the value labels
    ax.set_xlabel("Task success rate (%)")
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels(arms, fontsize=9)
    for lbl, c in zip(ax.get_yticklabels(), colors, strict=True):
        lbl.set_color(INK if c != MUTED else INK2)
        lbl.set_fontweight("bold" if c == S1 else "normal")
    _clean(ax, xgrid=True)
    BR = 94.0   # bracket x, clear of the widest value label
    ax.text(BR + 2.5, 3.5, "+5.8 pp\np = 0.002", fontsize=8.5, color=INK2,
            ha="left", va="center")
    ax.plot([BR, BR], [3, 4], color=INK2, lw=1.0)
    ax.plot([BR - 1.2, BR], [3, 3], color=INK2, lw=1.0)
    ax.plot([BR - 1.2, BR], [4, 4], color=INK2, lw=1.0)
    ax.set_title("Task success on 1,000 real SWE-bench instances",
                 fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=10)
    _save(fig, "fig-7-1-arms.png")


# ── Figure 7.2 — the efficiency frontier ──────────────────────────────────
def fig_72():
    pts = [("CAUSAL", 524.9, 79.4, S1), ("LLM_SCORER", 1361.9, 73.6, S2),
           ("COT", 2533.6, 17.3, MUTED), ("REACT", 1029.5, 4.2, MUTED),
           ("NO_MEMORY", 1058.8, 1.6, MUTED)]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    # label offsets tuned per point: REACT/NO_MEMORY sit ~30 s apart and would
    # otherwise overprint each other
    offsets = {"CAUSAL": (0, 17), "LLM_SCORER": (0, 17), "COT": (0, 17),
               "REACT": (-42, 4), "NO_MEMORY": (0, -21)}
    for name, x, y, c in pts:
        ax.scatter([x], [y], s=190 if c != MUTED else 110, color=c,
                   edgecolor=SURFACE, linewidth=2, zorder=4)
        ax.annotate(name, (x, y), textcoords="offset points",
                    xytext=offsets[name],
                    ha="right" if name == "REACT" else "center",
                    fontsize=9, color=INK if c != MUTED else INK2,
                    fontweight="bold" if c != MUTED else "normal")
    ax.annotate("", xy=(570, 77.6), xytext=(1320, 74.4),
                arrowprops=dict(arrowstyle="->", color=INK2, lw=1.2,
                                connectionstyle="arc3,rad=-0.28"))
    # placed in the empty upper-right quadrant, clear of every mark and label
    ax.text(2050, 62, "better:\nmore solved,\nless time", fontsize=8.5,
            color=INK2, ha="center", linespacing=1.4)
    ax.set_xlabel("Wall-clock time for 1,000 instances (seconds)")
    ax.set_ylabel("Task success rate (%)")
    ax.set_xlim(300, 2800); ax.set_ylim(-6, 94)
    _clean(ax, ygrid=True)
    ax.set_title("Accuracy against cost — the causal arm dominates",
                 fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=10)
    _save(fig, "fig-7-2-frontier.png")


# ── Figure 7.3 — collider strength sweep ──────────────────────────────────
def fig_73():
    k     = [0.0, 0.2, 0.4, 0.6, 0.8]
    graph = [0.00687, 0.00687, 0.00687, 0.00687, 0.00687]
    temp  = [0.00687, 0.01264, 0.03849, 0.05706, 0.06644]

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(k, temp, color=S2, lw=2.0, marker="o", ms=7,
            mec=SURFACE, mew=1.8, zorder=4, label="Temporal rule (adjusts for the collider)")
    ax.plot(k, graph, color=S1, lw=2.0, marker="o", ms=7,
            mec=SURFACE, mew=1.8, zorder=4, label="Graph-aware (excludes the collider)")
    ax.text(0.815, 0.0672, "9.7× worse", fontsize=9, color=INK, fontweight="bold", va="bottom")
    ax.text(0.815, 0.0060, "flat — unbiased", fontsize=9, color=INK, va="top")
    ax.scatter([0.0], [0.00687], s=150, facecolor="none", edgecolor=INK2,
               lw=1.2, zorder=5)
    ax.annotate("null control:\narms agree", xy=(0.0, 0.00687), xytext=(0.10, 0.030),
                fontsize=8.5, color=INK2,
                arrowprops=dict(arrowstyle="->", color=INK2, lw=1.0))
    ax.set_xlabel("κ  —  collider strength")
    ax.set_ylabel("Mean abs. error vs ground truth")
    ax.set_xlim(-0.05, 1.02); ax.set_ylim(0, 0.078)
    _clean(ax, ygrid=True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left",
              labelcolor=INK2, handlelength=1.6)
    ax.set_title("Effect-estimate error under collider bias",
                 fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=10)
    _save(fig, "fig-7-3-kappa.png")


# ── Figure 7.4 — THE boundary chart ───────────────────────────────────────
def fig_74():
    m   = [0.2000, 0.1375, 0.1000, 0.0500, 0.0200, 0.0100]
    x   = list(range(len(m)))
    ben = {"graph": [100, 100, 100, 100, 88, 88], "temp": [100, 100, 100, 100, 100, 100]}
    adv = {"graph": [100, 100, 100, 100, 100, 88], "temp": [88, 0, 0, 0, 0, 0]}

    # Wide aspect and no figure title: the slide/report caption carries the message,
    # and a 3.2:1 figure fills the available column instead of being height-capped.
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 2.8), sharey=True)
    for ax, data, title in zip(
            axes, (ben, adv),
            ("Bias helps the best tool", "Bias hurts the best tool"), strict=True):
        ax.plot(x, data["temp"], color=S2, lw=2.0, marker="o", ms=7,
                mec=SURFACE, mew=1.8, zorder=4, label="Temporal rule")
        ax.plot(x, data["graph"], color=S1, lw=2.0, marker="o", ms=7,
                mec=SURFACE, mew=1.8, zorder=5, label="Graph-aware")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:.4g}" for v in m], fontsize=8)
        ax.set_xlabel("Decision margin")
        ax.set_title(title, fontsize=9.5, color=INK, fontweight="bold", pad=8)
        _clean(ax, ygrid=True)
        ax.axvline(1, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
    # Label the marker line on the LEFT panel only — on the right it collided
    # with the callout, which is the more important annotation.
    axes[0].text(1.09, 26, "domain's own\nmargin", fontsize=7.5, color=INK2)
    axes[0].set_ylabel("Top-1 action accuracy (%)")
    axes[0].set_ylim(-8, 112)
    # No in-figure callout or suptitle: both duplicated the surrounding caption on
    # the slide and in the report, and cost vertical space the panels can use.
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left",
                   labelcolor=INK2, handlelength=1.6)
    _save(fig, "fig-7-4-boundary.png")


# ── Figure 8.1 — signal restored through the prior chain (dumbbell) ───────
def fig_81():
    labels = ["information_gained\n→ root_cause_identified",
              "patch_quality\n→ tests_passed",
              "information_gained\n→ tests_passed  (end to end)"]
    before = [-0.006, 0.323, -0.007]
    after  = [0.588, 0.814, 0.470]
    y = range(len(labels))

    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    for i, (b, a) in enumerate(zip(before, after, strict=True)):
        ax.plot([b, a], [i, i], color=MUTED, lw=2.0, zorder=2, solid_capstyle="round")
        ax.scatter([b], [i], s=110, color=MUTED, edgecolor=SURFACE, lw=1.6, zorder=4)
        ax.scatter([a], [i], s=140, color=S1, edgecolor=SURFACE, lw=1.6, zorder=4)
        ax.text(b - 0.03, i, f"{b:+.3f}", ha="right", va="center", fontsize=8.5, color=INK2)
        ax.text(a + 0.03, i, f"{a:+.3f}", ha="left", va="center", fontsize=8.5,
                color=INK, fontweight="bold")
    ax.axvline(0, color=GRID, lw=1.2, zorder=1)
    ax.set_yticks(list(y)); ax.set_yticklabels(labels, fontsize=8.5, color=INK2)
    ax.set_xlim(-0.22, 1.02); ax.set_xlabel("Correlation through the prior's causal chain")
    _clean(ax)
    ax.scatter([], [], s=110, color=MUTED, label="before repair")
    ax.scatter([], [], s=140, color=S1, label="after repair")
    # outside the axes: every in-plot corner is occupied by a dumbbell or its label
    ax.legend(frameon=False, fontsize=8.5, loc="lower right",
              bbox_to_anchor=(1.0, 1.005), ncol=2, labelcolor=INK2, scatterpoints=1,
              handletextpad=0.4, columnspacing=1.4)
    ax.set_title("The severed prior chain, before and after repair",
                 fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=26)
    _save(fig, "fig-8-1-chain.png")


if __name__ == "__main__":
    print(f"writing figures -> {OUT}")
    fig_71(); fig_72(); fig_73(); fig_74(); fig_81()
    print("done")
