"""The network figures of the paper: training curves (fig:nn-regression), held-out bands
(fig:nn-bands) and decision boundaries (fig:nn-boundaries)."""

from __future__ import annotations

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D

from .. import style

ARM = {"gd": "#57606a", "momentum": "#0b8a3d", "rmsprop": "#b63679", "adam": "#1f6feb",
       "backprop": "#24292f"}
LABEL = {"gd": "Gradient descent", "momentum": "Momentum", "rmsprop": "RMSProp",
         "adam": "Adam", "backprop": "Backpropagation"}
ARMS = ("gd", "momentum", "rmsprop", "adam", "backprop")
MAGMA = mpl.colormaps["magma_r"]
HALO = [patheffects.withStroke(linewidth=2.0, foreground="white")]


def _arm_line(arm):
    return dict(color=ARM[arm], lw=1.4, ls="--" if arm == "backprop" else "-")


def _legend_below(fig, arms=ARMS, ncol=5, y=-0.01):
    handles = [Line2D([], [], **_arm_line(a)) for a in arms]
    fig.legend(handles, [LABEL[a] for a in arms], loc="upper center", ncol=ncol,
               bbox_to_anchor=(0.5, y), handlelength=2.4, columnspacing=1.6)


def regression(step, curves, name="fig_nn_regression_1H", out=None):
    """Training and test MSE against step, one line per arm. `curves[arm]` is a dict
    with "train" and "test" arrays aligned with `step`."""
    with style.nn():
        fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True)
        for ax, split in zip(axes, ("train", "test")):
            for arm in ARMS:
                ax.plot(step, curves[arm][split], **_arm_line(arm))
            ax.set_yscale("log")
            ax.set_xlim(0, 20000)
            ax.set_xlabel("step")
            ax.set_ylabel(f"{split} MSE")
            ax.yaxis.set_tick_params(labelleft=True)
        lo = min(np.asarray(curves[a][s])[5:].min() for a in ARMS for s in ("train", "test"))
        hi = max(np.asarray(curves[a][s])[2:].max() for a in ARMS for s in ("train", "test"))
        axes[0].set_ylim(lo / 1.3, hi * 1.3)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        _legend_below(fig, y=0.065)
        style.save_nn(fig, name, out)


def bands(d, name="fig_nn_bands_regression", out=None):
    """Median, interquartile band and 10-90% band over seeds, train and test, both depths.
    `d` maps "<depth>_step" to the recorded steps and "<depth>_<arm>_<split>" to a
    (seeds, records) array."""
    with style.nn():
        fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.8), sharex=True)
        for r, arch in enumerate(("1H", "2H")):
            step = d[f"{arch}_step"]
            for c, split in enumerate(("train", "test")):
                ax = axes[r, c]
                for arm in ARMS:
                    y = d[f"{arch}_{arm}_{split}"]
                    q10, q25, q50, q75, q90 = np.percentile(y, [10, 25, 50, 75, 90], axis=0)
                    ax.fill_between(step, q10, q90, color=ARM[arm], alpha=0.10, lw=0)
                    ax.fill_between(step, q25, q75, color=ARM[arm], alpha=0.25, lw=0)
                    ax.plot(step, q50, **_arm_line(arm))
                ax.set_yscale("log")
                ax.set_xlim(0, 20000)
                if r == 1:
                    ax.set_xlabel("step")
                ax.set_ylabel(f"{split} MSE" if c == 0 else "")
            lo = min(np.percentile(d[f"{arch}_{a}_{s}"], 10, axis=0)[5:].min()
                     for a in ARMS for s in ("train", "test"))
            hi = max(np.percentile(d[f"{arch}_{a}_{s}"], 90, axis=0)[2:].max()
                     for a in ARMS for s in ("train", "test"))
            for ax in axes[r]:
                ax.set_ylim(lo / 1.3, hi * 1.3)
            axes[r, 0].set_ylabel(f"{'one' if arch == '1H' else 'two'} hidden layer"
                                  f"{'' if arch == '1H' else 's'}\ntrain MSE")
            axes[r, 1].set_ylabel("test MSE")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        _legend_below(fig, y=0.035)
        style.save_nn(fig, name, out)


def _square(ax, lim=3.2):
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([-3, 0, 3])
    ax.set_yticks([-3, 0, 3])
    ax.spines[["top", "right"]].set_visible(True)


def boundaries(b, m, name="fig_nn_boundaries", out=None):
    """Decision boundaries of joint diffusion (Adam on the maps) and backpropagation.
    Top row, the binary task `b`: P(class 1) on a grid. Bottom row, the multiclass task
    `m`: the predicted class, its confidence as opacity. Test points by true class, errors
    crossed."""
    with style.nn():
        fig, axes = plt.subplots(2, 2, figsize=(6.5, 6.3))
        norm = mpl.colors.Normalize(0, 1)
        prob_cmap = mpl.colors.ListedColormap(MAGMA(np.linspace(0, 0.85, 256)))
        X, Y = b["Xte"], b["Yte"]
        for ax, arm in zip(axes[0], ("adam", "backprop")):
            ax.pcolormesh(b["gx"], b["gy"], b[f"{arm}_p"], cmap=prob_cmap, norm=norm,
                          shading="auto", rasterized=True)
            ax.contour(b["gx"], b["gy"], b[f"{arm}_p"], levels=[0.5], colors="k",
                       linewidths=0.9)
            for k, mk, col in ((0, "o", ARM["adam"]), (1, "^", ARM["momentum"])):
                s = Y == k
                ax.scatter(X[s, 0], X[s, 1], marker=mk, s=9, color=col, edgecolors="white",
                           lw=0.25)
            wrong = b[f"{arm}_pred"] != Y
            ax.scatter(X[wrong, 0], X[wrong, 1], marker="x", s=14, color="k", lw=0.8,
                       path_effects=HALO)
            _square(ax)

        cols = [mpl.colors.to_rgb(c) for c in (ARM["adam"], ARM["momentum"],
                                                MAGMA(0.55), MAGMA(0.85))]
        K = m["adam_p"].shape[-1]
        X, lab = m["Xte"], m["lab"]
        markers = ("o", "^", "s", "D")
        for ax, arm in zip(axes[1], ("adam", "backprop")):
            p = m[f"{arm}_p"]
            arg, pmax = p.argmax(-1), p.max(-1)
            rgba = np.zeros((*arg.shape, 4))
            rgba[..., :3] = np.asarray(cols)[arg]
            rgba[..., 3] = 0.75 * (pmax - 1 / K) / (1 - 1 / K)
            ax.imshow(rgba, origin="lower", extent=(-3.2, 3.2, -3.2, 3.2),
                      interpolation="nearest", rasterized=True)
            for k in range(K):
                others = np.delete(p, k, axis=-1).max(-1)
                ax.contour(m["gx"], m["gy"], p[..., k] - others, levels=[0], colors="k",
                           linewidths=0.8)
            for k in range(K):
                s = lab == k
                ax.scatter(X[s, 0], X[s, 1], marker=markers[k], s=8, color=cols[k],
                           edgecolors="white", lw=0.3)
            wrong = m[f"{arm}_pred"] != lab
            ax.scatter(X[wrong, 0], X[wrong, 1], marker="x", s=14, color="k", lw=0.8,
                       path_effects=HALO)
            _square(ax)
        for ax in axes[:, 1]:
            ax.set_yticklabels([])
        for ax in axes[0]:
            ax.set_xticklabels([])
        for ax in axes[1]:
            ax.set_xlabel("$x_1$")
        for ax in axes[:, 0]:
            ax.set_ylabel("$x_2$")
        fig.subplots_adjust(left=0.08, right=0.87, bottom=0.07, top=0.99, wspace=0.06,
                            hspace=0.06)
        pos = axes[0, 1].get_position()
        cax = fig.add_axes([0.89, pos.y0, 0.018, pos.height])
        fig.colorbar(mpl.cm.ScalarMappable(norm, prob_cmap), cax=cax,
                     label="$P(\\mathrm{class}\\ 1)$")
        style.save_nn(fig, name, out)
