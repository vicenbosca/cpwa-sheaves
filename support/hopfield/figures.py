"""The central-unit figures of the paper: the stored digits, one cue's retrieval traced
through both phases and held-out recall against flipped pixels (fig:hopfield-retrieval), and
recall against the number of stored patterns (fig:hopfield-capacity)."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from .. import style
from ..style import BLUE, DARK, GREEN, GREY, MAGENTA, ORANGE
from . import patterns
from .capacity import PS

SIZE = (3.3, 2.6)
TILE_STEPS = (20, 100, 500)            # phase-2 steps shown between the ends
TILE_FONT = 6.5


def tile(ax, img):
    """One 7x5 pixel tile: magma_r on [-1, 1], nearest-neighbour cells, a thin frame."""
    im = ax.imshow(np.asarray(img).reshape(patterns.ROWS, patterns.COLS), cmap="magma_r",
                   vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.4)
    return im


def digits(X):
    """The stored patterns xi^0 ... xi^9 in one row, full text width."""
    P = X.shape[0]
    W, Hh = 6.8, 1.1
    margin, gap, below = 0.02, 0.06, 0.03                       # inches
    w = (W - 2 * margin - (P - 1) * gap) / P
    h = w * patterns.ROWS / patterns.COLS
    with style.hopfield():
        fig = plt.figure(figsize=(W, Hh))
        for k in range(P):
            x0 = margin + k * (w + gap)
            ax = fig.add_axes([x0 / W, below / Hh, w / W, h / Hh])
            tile(ax, X[k].numpy())
            ax.set_title(rf"$\xi^{{{k}}}$", fontsize=TILE_FONT, pad=2)
        style.save_hopfield(fig, "fig_hopfield_digits")


def trace(xs, zs, k, source, cap, steps):
    """One cue's retrieval: the pixels at a few steps over the hidden code coordinates.
    xs (T, N), zs (T, P) hold every state, the end of phase 1 at index `steps`; k is the
    source pattern's index and `source` its pixels."""
    T = steps
    tiles = [(xs[0], "0"), (xs[T], f"{T}")]
    tiles += [(xs[T + t], f"{T}\n+ {t}") for t in TILE_STEPS]
    tiles += [(xs[2 * T], f"{T}\n+ {T}"), (source, rf"$\xi^{{{k}}}$")]
    P = zs.shape[1]
    with style.hopfield():
        fig = plt.figure(figsize=SIZE)
        top = fig.add_gridspec(1, len(tiles) + 1, width_ratios=[1] * len(tiles) + [0.16],
                               wspace=0.12, left=0.02, right=0.91, top=0.985, bottom=0.66)
        low = fig.add_gridspec(1, 1, left=0.15, right=0.95, top=0.55, bottom=0.15)
        for i, (img, label) in enumerate(tiles):
            ax = fig.add_subplot(top[i])
            im = tile(ax, img)
            ax.set_xlabel(label, fontsize=TILE_FONT, labelpad=2, linespacing=0.95)
        cax = fig.add_subplot(top[-1])
        cb = fig.colorbar(im, cax=cax, ticks=[-1, 0, 1])
        cb.ax.tick_params(labelsize=6.5, width=0.4, length=2)
        cb.outline.set_linewidth(0.4)

        ax = fig.add_subplot(low[0])
        t = np.arange(len(zs))
        for j in range(P):
            if j != k:
                ax.plot(t, zs[:, j], color=GREY, alpha=0.6, lw=0.8)
        ax.plot(t, zs[:, k], color=GREEN, lw=1.3)
        ax.axhline(cap, color=DARK, ls=":", lw=0.7)
        ax.axhline(0, color=DARK, ls=":", lw=0.7)
        ax.axvline(T, color=DARK, ls="--", lw=0.7)
        ax.text(2 * T - 40, cap + 0.03, "$c$", ha="right", va="bottom", fontsize=8)
        ax.text(T / 2, zs[T // 2, k] + 0.04, f"$z_{{{k}}}$", ha="center", va="bottom",
                fontsize=8, color=GREEN)
        ax.set_xlim(0, 2 * T)
        ax.set_xticks([0, 1000, 2000, 3000, 4000])
        ax.set_xlabel("step")
        ax.set_ylabel(r"$z_k$ (1 at the stored code $b_k$)", fontsize=7.5)
        style.save_hopfield(fig, "fig_hopfield_trace")


RECALL_ROWS = [("sheaf", "central-unit sheaf", BLUE, "-", "o"),
               ("nn", "nearest pattern", GREY, "--", "s"),
               ("map", "MAP", DARK, ":", "^"),
               ("projection", "projection rule", MAGENTA, "-.", "D")]


def recall(summary):
    """Held-out recall against flipped pixels: means over draws, the sheaf's 10-90% band.
    `summary` is protocol.summarize's {key: {m: {mean, p10, p90}}}."""
    levels = sorted(summary["sheaf"])
    m = np.array(levels)
    get = lambda key, f="mean": np.array([summary[key][i][f] for i in levels])  # noqa: E731
    with style.hopfield():
        fig, ax = plt.subplots(figsize=SIZE)
        fig.subplots_adjust(left=0.15, right=0.97, top=0.97, bottom=0.16)
        ax.fill_between(m, get("sheaf", "p10"), get("sheaf", "p90"), color=BLUE,
                        alpha=0.18, lw=0)
        for key, label, color, ls, mk in RECALL_ROWS:
            ax.plot(m, get(key), color=color, ls=ls, marker=mk, ms=3.2, lw=1.1, label=label,
                    zorder=3 if key == "sheaf" else 2)
        ax.set_xlim(0.6, 10.4)
        ax.set_ylim(0, 1.02)
        ax.set_xticks(m)
        ax.set_xlabel("flipped pixels")
        ax.set_ylabel("exact recall")
        ax.legend(loc="lower left", fontsize=7.5, handlelength=2.6)
        style.save_hopfield(fig, "fig_hopfield_recall")


CAPACITY_ROWS = [("capwall", "central-unit sheaf", BLUE, "-", "o"),
                 ("projection", "projection rule", MAGENTA, "-.", "D"),
                 ("nn", "nearest pattern", GREY, "--", "s"),
                 ("map", "MAP", DARK, ":", "^")]
HEBBIAN_ROW = ("hebbian", "Hebbian rule", ORANGE, (0, (5, 1.5)), "v")


def capacity(summ, base):
    """Exact recall against P (log scale): the sheaf with its 10-90% band across draws, the
    projection rule, nearest pattern and MAP; the Hebbian rule only if it clears 0.01.
    `summ` and `base` are capacity.capacity_summary's and capacity.baselines_summary's."""
    cells = summ["cells"]
    x = np.log2(PS)

    def get(f, q="mean"):
        return np.array([cells[f"n25|capwall|{P}"][f][q] for P in PS])

    with style.hopfield():
        fig, ax = plt.subplots(figsize=SIZE)
        fig.subplots_adjust(left=0.15, right=0.97, top=0.97, bottom=0.16)
        ax.fill_between(x, get("recall", "p10"), get("recall", "p90"), color=BLUE,
                        alpha=0.18, lw=0)
        rows = CAPACITY_ROWS + ([HEBBIAN_ROW] if base["hebbian_plotted"] else [])
        for key, label, color, ls, mk in rows:
            if key in ("projection", "hebbian"):
                y = np.array([base["rows"][f"{key}|{P}"]["recall"]["mean"] for P in PS])
            else:
                y = get("recall" if key == "capwall" else key)
            ax.plot(x, y, color=color, ls=ls, marker=mk, ms=3.2, lw=1.1, label=label,
                    zorder=3 if key == "capwall" else 2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"$2^{{{int(v)}}}$" for v in x])
        ax.set_xlim(x[0] - 0.3, x[-1] + 0.3)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("stored patterns $P$")
        ax.set_ylabel("exact recall")
        ax.legend(loc="lower left", fontsize=7.5, handlelength=2.6)
        style.save_hopfield(fig, "fig_hopfield_capacity")
