"""The recall plots of the Appendix E.5 variants: fig_hopfield_hub_recall,
fig_hopfield_windows_recall, fig_hopfield_loop_recall and fig_hopfield_fixed_capacity.

Each series is a mean over draws, with the 10-90% range across draws as a band where drawn.
Inputs are per-draw values: {series: {level or P: [one value per draw, in draw order]}}.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .. import style
from ..style import BLUE, GREEN
from .protocol import spread

PAPER_W = 6.5                    # the text width, inches
H = 1.4
BAND = 0.15
PLOT_W = 0.6 * PAPER_W
ZOOM = dict(ylim=(0.6, 1.005), yticks=(0.6, 0.7, 0.8, 0.9, 1.0))
FLIPS = list(range(1, 11))


def stats(per_level):
    """{level: per-draw values} -> {level: mean / p10 / p90}."""
    return {m: spread(v) for m, v in per_level.items()}


def _fig():
    fig = plt.figure(figsize=(PLOT_W, H))
    ax = fig.add_axes([0.13, 0.27, 0.85, 0.69])
    return fig, ax


def _series(ax, x, st, color, marker, ls="-", label=None, band=True, mfc=None, z=3):
    m = np.array([st[k]["mean"] for k in st])
    if band:
        ax.fill_between(x, [st[k]["p10"] for k in st], [st[k]["p90"] for k in st], color=color,
                        alpha=BAND, lw=0, zorder=1)
    ax.plot(x, m, color=color, ls=ls, marker=marker, ms=3.2, lw=1.1, label=label, mfc=mfc or color,
            mec=color, zorder=z)


def _reference(ax, x, st, label):
    ax.plot(x, [st[k]["mean"] for k in st], color="black", ls=":", lw=0.9, label=label, zorder=2)


def _finish(ax, order):
    ax.set_xticks(FLIPS)
    ax.set_xlim(0.6, 10.4)
    ax.set_ylim(*ZOOM["ylim"])
    ax.set_yticks(ZOOM["yticks"])
    ax.set_xlabel("flipped pixels", labelpad=1)
    ax.set_ylabel("exact recall", labelpad=2)
    h, lab = ax.get_legend_handles_labels()
    h, lab = [h[lab.index(n)] for n in order], order
    ax.legend(h, lab, loc="lower left", frameon=False, fontsize=7.5, handlelength=2.2,
              borderaxespad=0.2, labelspacing=0.25)


def hub(d):
    """d: per-draw recall of "grid", "random", "central" and "nearest"."""
    with style.hopfield():
        fig, ax = _fig()
        _series(ax, FLIPS, stats(d["grid"]), GREEN, "s", label="grid springs")
        _series(ax, FLIPS, stats(d["random"]), GREEN, "s", ls="--", label="random wiring",
                band=False, mfc="white")
        _series(ax, FLIPS, stats(d["central"]), BLUE, "o", label="central unit", z=5)
        _reference(ax, FLIPS, stats(d["nearest"]), "nearest pattern")
        _finish(ax, ["central unit", "grid springs", "random wiring", "nearest pattern"])
        style.save_hopfield(fig, "fig_hopfield_hub_recall")


def loop(d):
    """d: per-draw recall of "loop", "central" and "nearest"."""
    with style.hopfield():
        fig, ax = _fig()
        _series(ax, FLIPS, stats(d["loop"]), GREEN, "s", label="winner's-lead loop")
        _series(ax, FLIPS, stats(d["central"]), BLUE, "o", label="central unit", z=5)
        _reference(ax, FLIPS, stats(d["nearest"]), "nearest pattern")
        _finish(ax, ["central unit", "winner's-lead loop", "nearest pattern"])
        style.save_hopfield(fig, "fig_hopfield_loop_recall")


def windows(d):
    """d: per-library recall of "window|heldout" (never-stored tilings), "window|seen"
    (stored), "central|seen" and "decoder|heldout"."""
    with style.hopfield():
        fig, ax = _fig()
        _series(ax, FLIPS, stats(d["window|heldout"]), GREEN, "s", label="window sheaf, not stored")
        _series(ax, FLIPS, stats(d["window|seen"]), GREEN, "s", ls="--",
                label="window sheaf, stored", band=False, mfc="white", z=4)
        _series(ax, FLIPS, stats(d["central|seen"]), BLUE, "o", label="central unit, stored", z=5)
        _reference(ax, FLIPS, stats(d["decoder|heldout"]), "per-window decoder, not stored")
        _finish(ax, ["central unit, stored", "window sheaf, stored", "window sheaf, not stored",
                     "per-window decoder, not stored"])
        style.save_hopfield(fig, "fig_hopfield_windows_recall")


def fixed(d, settled):
    """d: per-draw recall of "fixed", "central" and "nearest" by P; settled: {P: bool}, a
    hollow marker where it is False (more than 5 of 100 read-outs change, on average over
    the draws, when phase 2 runs ten times longer)."""
    Ps = sorted(d["fixed"])
    x = np.log2(Ps)
    st = stats({P: d["fixed"][P] for P in Ps})
    ok = np.array([bool(settled[P]) for P in Ps])
    y = np.array([st[P]["mean"] for P in Ps])
    with style.hopfield():
        fig, ax = _fig()
        _series(ax, x, stats({P: d["central"][P] for P in Ps}), BLUE, "o", label="central unit")
        ax.fill_between(x, [st[P]["p10"] for P in Ps], [st[P]["p90"] for P in Ps], color=GREEN,
                        alpha=BAND, lw=0)
        ax.plot(x, y, color=GREEN, lw=1.1, zorder=3)
        ax.plot(x[ok], y[ok], ls="none", marker="s", ms=3.4, color=GREEN, zorder=4)
        ax.plot(x[~ok], y[~ok], ls="none", marker="s", ms=3.4, mfc="white", mec=GREEN, mew=0.9,
                zorder=4)
        _reference(ax, x, stats({P: d["nearest"][P] for P in Ps}), "nearest pattern")
        hs = [Line2D([], [], color=BLUE, marker="o", ms=3.2, lw=1.1),
              Line2D([], [], color=GREEN, marker="s", ms=3.4, lw=1.1)]
        ls = ["central unit", "fixed stalks"]
        if (~ok).any():
            hs.append(Line2D([], [], color=GREEN, marker="s", ms=3.4, mfc="white", lw=0))
            ls.append("fixed stalks, not settled")
        hs.append(Line2D([], [], color="black", ls=":", lw=0.9))
        ls.append("nearest pattern")
        ax.set_ylim(0, 1.02)
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel("stored patterns $P$", labelpad=1)
        ax.set_ylabel("exact recall", labelpad=2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"$2^{{{int(v)}}}$" for v in x])
        ax.set_xlim(x[0] - 0.3, x[-1] + 0.3)
        ax.legend(hs, ls, loc="lower left", frameon=False, fontsize=7.5, handlelength=2.2,
                  borderaxespad=0.2, labelspacing=0.25)
        style.save_hopfield(fig, "fig_hopfield_fixed_capacity")
