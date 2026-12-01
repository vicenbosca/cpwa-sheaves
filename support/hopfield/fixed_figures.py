"""fig_hopfield_fixed_capacity: recall of the fixed-stalk sheaf against the number of stored
patterns, beside the central unit and the nearest-pattern decoder."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .. import style

BLUE, GREEN, INK = "#1f6feb", "#0b8a3d", "#000000"
PAPER_W = 6.5
H = 1.4
BAND = 0.15
PLOT_W = 0.6 * PAPER_W


def stat(v):
    """Mean and the 10th / 90th percentiles across draws."""
    v = np.asarray(v, float)
    return dict(mean=float(v.mean()), p10=float(np.percentile(v, 10)),
                p90=float(np.percentile(v, 90)), n=int(len(v)))


def _series(ax, x, st, color, marker, label=None):
    m = np.array([st[k]["mean"] for k in st])
    ax.fill_between(x, [st[k]["p10"] for k in st], [st[k]["p90"] for k in st], color=color,
                    alpha=BAND, lw=0, zorder=1)
    ax.plot(x, m, color=color, ls="-", marker=marker, ms=3.2, lw=1.1, label=label, mfc=color,
            mec=color, zorder=3)


def capacity(central, single, nearest, valid, name="fig_hopfield_fixed_capacity", out=None):
    """`central`, `single`, `nearest`: {P: stat}; `valid`: {P: bool} -- a hollow marker where
    the read-outs are not settled (more than 5 of 100 change, on average over the draws, when
    phase 2 runs ten times longer)."""
    Ps = sorted(single)
    x = np.log2(Ps)
    with style.hopfield():
        fig = plt.figure(figsize=(PLOT_W, H))
        ax = fig.add_axes([0.13, 0.27, 0.85, 0.69])
        _series(ax, x, {P: central[P] for P in Ps}, BLUE, "o", label="central unit")
        st = {P: single[P] for P in Ps}
        y = np.array([st[P]["mean"] for P in Ps])
        ok = np.array([bool(valid[P]) for P in Ps])
        ax.fill_between(x, [st[P]["p10"] for P in Ps], [st[P]["p90"] for P in Ps], color=GREEN,
                        alpha=BAND, lw=0)
        ax.plot(x, y, color=GREEN, lw=1.1, zorder=3)
        ax.plot(x[ok], y[ok], ls="none", marker="s", ms=3.4, color=GREEN, zorder=4)
        ax.plot(x[~ok], y[~ok], ls="none", marker="s", ms=3.4, mfc="white", mec=GREEN, mew=0.9,
                zorder=4)
        ax.plot(x, [nearest[P]["mean"] for P in Ps], color=INK, ls=":", lw=0.9,
                label="nearest pattern", zorder=2)
        hs = [Line2D([], [], color=BLUE, marker="o", ms=3.2, lw=1.1),
              Line2D([], [], color=GREEN, marker="s", ms=3.4, lw=1.1)]
        ls = ["central unit", "fixed stalks"]
        if (~ok).any():
            hs.append(Line2D([], [], color=GREEN, marker="s", ms=3.4, mfc="white", lw=0))
            ls.append("fixed stalks, not settled")
        hs.append(Line2D([], [], color=INK, ls=":", lw=0.9))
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
        style.save_hopfield(fig, name, out)
