"""The two one-edge sheaves of the paper: the trap sheaf (fig:trap-sheaf, Appendix A) and the
two-pattern sheaf (fig:two-pattern), built with the library, their flows, and their figures.

Both have scalar vertex stalks, so a 0-cochain is a point (x_u, x_v) of the plane and the
energy can be drawn as a map. Every restriction map is W1 relu(W0 x + b0) + b1 with one
hidden layer of width two.
"""

from __future__ import annotations

import colorsys

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.path import Path as MPath

from sheaf import CellularSheaf, Graph, infer

from . import style

DT = torch.float64
LIM = 1.75                            # plot window is [-LIM, LIM]^2
VMIN, VMAX = -1.7, 0.80               # colour range of log10(V + 1e-3)
WARM = LinearSegmentedColormap.from_list('warm', [
    (0.00, '#3B1308'), (0.10, '#7A2A10'), (0.22, '#B34A16'), (0.36, '#DA7A2E'),
    (0.52, '#EFA255'), (0.68, '#F7C489'), (0.84, '#FBDFBB'), (1.00, '#FEF4E6')])
C_OK, C_BAD = '#1E7A3C', '#A81B2B'    # reaches a global section / does not
INK = '#4A3B33'                       # frame and kink lines


# ---------------------------------------------------------------- sheaves

def set_weights(F, W0, b0, W1, b1):
    """Write a one-hidden-layer map F(x) = W1 relu(W0 x + b0) + b1 and freeze it."""
    with torch.no_grad():
        for layer, (W, b) in zip(F.layers, ((W0, b0), (W1, b1))):
            layer.weight.copy_(torch.tensor(W, dtype=DT))
            layer.bias.copy_(torch.tensor(b, dtype=DT))
    return F.requires_grad_(False)


def one_edge_sheaf(edge_dim, u_map, v_map):
    """Vertices u = 0 and v = 1 with stalk R, one edge u -> v with stalk R^edge_dim;
    u_map / v_map are (W0, b0, W1, b1) of the two restriction maps."""
    sheaf = CellularSheaf(Graph(2, [(0, 1)]), vertex_dim=1, edge_dim=edge_dim, hidden_dims=[2])
    set_weights(sheaf.source_maps[0], *u_map)
    set_weights(sheaf.target_maps[0], *v_map)
    return sheaf


TRAP_U = ([[2.], [-2.]], [1., 1.], [[0.5, -0.5], [-1., -1.], [0., 0.]], [0., 0., 0.])
TRAP_V = ([[12.], [-12.]], [1., 1.], [[0., 0.], [-1 / 66, -2 / 11], [3 / 110, 3 / 110]],
          [0., -119 / 66, -39 / 110])
TRAP_KINKS = ((-0.5, 0.5), (-1 / 12, 1 / 12))           # x_u and x_v where a unit switches

TWO_U = ([[1.], [-1.]], [-1., 1.], [[1., -1.], [0.5, 0.5]], [1., 0.])     # (x, |x - 1| / 2)
TWO_V = ([[1.], [-1.]], [0., 0.], [[0., 0.], [1.5, 1.5]], [1., -1.5])     # (1, 3 (|x| - 1) / 2)
TWO_KINKS = ((1.,), (0.,))


def trap_sheaf():
    return one_edge_sheaf(3, TRAP_U, TRAP_V)


def two_pattern_sheaf():
    return one_edge_sheaf(2, TWO_U, TWO_V)


def points(xy):
    """(B, 2) points of the plane as a batch of 0-cochains (B, 2, 1)."""
    return torch.as_tensor(np.asarray(xy, dtype=float), dtype=DT).reshape(-1, 2, 1)


def energy(sheaf, xy):
    """V at (B, 2) points."""
    with torch.no_grad():
        return sheaf.energy(points(xy)).numpy()


def log_energy_grid(sheaf, n):
    """(X, Y, log10(V + 1e-3)) on an n x n grid over the window, indexing 'ij'."""
    g = np.linspace(-LIM, LIM, n)
    X, Y = np.meshgrid(g, g, indexing='ij')
    V = energy(sheaf, np.stack([X.ravel(), Y.ravel()], 1)).reshape(n, n)
    return X, Y, np.log10(V + 1e-3)


def flow(sheaf, starts, steps, **optimizer):
    """Every iterate of a flow from each start: (steps + 1, B, 2). `optimizer` is
    passed to sheaf.infer (optimizer name, lr, shape hyperparameters)."""
    r = infer(sheaf, points(starts), steps=steps, record=True, **optimizer)
    return torch.stack(r.trajectory)[..., 0].numpy()


# ---------------------------------------------------------------- trajectories

TRAP_STARTS = [(-1., 1.), (1., 1.), (-1., 0.), (1., 0.), (-1., -1.), (1., -1.), (0., -1.)]
# tab:trap-optimizers as sheaf.infer settings. PyTorch's momentum step is eta (1 - beta),
# written 0.0065: computed, 0.065 * (1 - 0.9) is 0.006499999999999999.
TRAP_FLOWS = {"heat flow": dict(optimizer="gd", lr=0.03),
              "Momentum": dict(optimizer="momentum", lr=0.0065, momentum=0.9),
              "RMSProp": dict(optimizer="rmsprop", lr=0.012, alpha=0.999, eps=1e-8),
              "Adam": dict(optimizer="adam_nobc", lr=0.03, betas=(0.9, 0.999), eps=1e-8)}
TRAP_MIN, GLOBAL_SECTION = np.array([0., 0.]), np.array([0., 1.])
TWO_PATTERNS = [(1., 1.), (1., -1.)]
TWO_STARTS = [(-1., 1.), (-1., -1.)]


def tidy(tr, lim, rad=0.02):
    """Truncate at first approach within rad of lim, then decimate by arc length."""
    d = np.linalg.norm(tr - lim, axis=1)
    h = np.argmax(d < rad)
    if d[h] < rad:
        tr = tr[:h+1]
    keep = [0]; last = tr[0]
    for i in range(1, len(tr)):
        if np.linalg.norm(tr[i] - last) > 2e-3:
            keep.append(i); last = tr[i]
    if keep[-1] != len(tr) - 1:
        keep.append(len(tr) - 1)
    return tr[np.array(keep)]


def reaches_section(tr):
    """Whether a trap-sheaf run ends nearer the global section (0, 1) than the trap."""
    return np.linalg.norm(tr[-1] - GLOBAL_SECTION) < np.linalg.norm(tr[-1] - TRAP_MIN)


def classify(tr, rad=0.045):
    """The drawn path: truncated once within rad of the minimum the run ends nearer,
    then decimated by arc length. Returns (path, limit)."""
    lim = GLOBAL_SECTION if reaches_section(tr) else TRAP_MIN
    return tidy(tr, lim, rad=rad), lim


# ---------------------------------------------------------------- drawing

def frame(ax, vkinks, hkinks, numbers=True):
    for c in vkinks:
        ax.axvline(c, color=INK, ls=(0, (5, 4)), lw=1.0, zorder=3)
    for c in hkinks:
        ax.axhline(c, color=INK, ls=(0, (5, 4)), lw=1.0, zorder=3)
    ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM); ax.set_aspect('equal')
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    ax.set_xticklabels([r'$-1$', r'$0$', r'$1$'])
    ax.set_yticklabels([r'$-1$', r'$0$', r'$1$'])
    if not numbers:   # hide the numbers but keep the layout identical to the other panels
        ax.tick_params(length=0)
        plt.setp(ax.get_xticklabels() + ax.get_yticklabels(), color='none')
    ax.set_xlabel(r'$x_u$'); ax.set_ylabel(r'$x_v$')
    for sp in ax.spines.values():
        sp.set_color(INK)


def _arrow_path(ax, t, col):
    ax.plot(t[:, 0], t[:, 1], color=col, lw=1.9, solid_capstyle='round', zorder=5)
    ax.plot(t[0, 0], t[0, 1], 'o', ms=5.5, color=col, zorder=7)
    d = np.linalg.norm(t - t[-1], axis=1)
    j = np.argmax(d[::-1] > 0.035)
    prev = t[len(t)-1-j] if j > 0 else t[max(0, len(t)-2)]
    ax.annotate('', xy=t[-1], xytext=prev, zorder=8,
                arrowprops=dict(arrowstyle='-|>', color=col, lw=0,
                                mutation_scale=17, shrinkA=0, shrinkB=0))


def regions():
    """The nine top cells of the trap sheaf, coloured; tick numbers hidden."""
    h = [0, 40, 80, 120, 160, 200, 240, 280, 320]
    perm = [0, 4, 8, 3, 7, 2, 6, 1, 5]
    pal = ['#%02X%02X%02X' % tuple(int(255*v) for v in
           colorsys.hsv_to_rgb(h[perm[k]]/360., 0.42, 0.94)) for k in range(9)]
    col = [[pal[3*i + j] for j in range(3)] for i in range(3)]
    ku, kv = TRAP_KINKS[0][1], TRAP_KINKS[1][1]
    xe = [-LIM, -ku, ku, LIM];  ye = [-LIM, -kv, kv, LIM]
    with style.toy():
        fig, ax = plt.subplots(figsize=(4.4, 4.4))
        for i in range(3):
            for j in range(3):
                ax.add_patch(Rectangle((xe[i], ye[j]), xe[i+1]-xe[i], ye[j+1]-ye[j],
                                       fc=col[i][j], ec='none', zorder=0))
        frame(ax, *TRAP_KINKS, numbers=False)
        style.save_toy(fig, 'fig_trap_regions')


def energy_map(sheaf, kinks, name, *, trajs=(), outcomes=None, crosses=(),
               contour_lw=0.35, contour_alpha=0.5):
    """The 2D log-energy map, with optional trajectories (green, or red where
    `outcomes` marks a run that does not reach the global section) and crosses."""
    X, Y, LZ = log_energy_grid(sheaf, 900)
    with style.toy():
        fig, ax = plt.subplots(figsize=(4.4, 4.4))
        ax.pcolormesh(X, Y, LZ, cmap=WARM, shading='gouraud',
                      vmin=VMIN, vmax=VMAX, zorder=0, rasterized=True)
        ax.contour(X, Y, LZ, levels=16, colors='w', linewidths=contour_lw,
                   alpha=contour_alpha, zorder=1)
        for i, t in enumerate(trajs):
            ok = True if outcomes is None else outcomes[i]
            _arrow_path(ax, t, C_OK if ok else C_BAD)
        for p, col in crosses:
            ax.plot(*p, 'x', ms=11, mew=1.7, color=col, alpha=0.9, zorder=6)
        frame(ax, *kinks)
        style.save_toy(fig, name)


def trajectories(sheaf, runs, name):
    """One optimizer panel of fig:optimizer-trajectories: runs (steps + 1, B, 2)."""
    paths, ok = [], []
    for b in range(runs.shape[1]):
        t, lim = classify(runs[:, b])
        paths.append(t)
        ok.append(bool(np.allclose(lim, GLOBAL_SECTION)))
    energy_map(sheaf, TRAP_KINKS, name, trajs=paths, outcomes=ok,
               contour_lw=0.3, contour_alpha=0.4)


def _floor_contours(ax, X, Y, Z, offset, min_len=0.02, **kw):
    """`ax.contour(..., zdir='z', offset=offset)` minus level-line fragments shorter than
    min_len, which render as specks where a level clips a corner of the window."""
    had_data = ax.has_data()
    cset = Axes.contour(ax, X, Y, Z, **kw)
    paths = []
    for p in cset.get_paths():
        keep = [s for s in p._iter_connected_components()
                if np.linalg.norm(np.diff(s.vertices, axis=0), axis=1).sum() >= min_len]
        paths.append(MPath.make_compound_path(*keep) if keep
                     else MPath(np.empty((0, 2)), np.empty(0, MPath.code_type)))
    cset.set_paths(paths)
    ax.add_contour_set(cset, zdir='z', offset=offset)
    ax.auto_scale_xyz(X, Y, Z, had_data)
    return cset


def surface(sheaf, name, elev=32, azim=-60):
    """The 3D log-energy surface over its floor contours."""
    ns = 241
    SX, SY, SZ = log_energy_grid(sheaf, ns)
    with style.toy():
        fig = plt.figure(figsize=(5.6, 4.8))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(SX, SY, SZ, cmap=WARM, vmin=VMIN, vmax=VMAX,
                        rcount=ns, ccount=ns, linewidth=0,
                        antialiased=False, shade=False, alpha=0.55)
        _floor_contours(ax, SX, SY, SZ, offset=SZ.min()-1.1, levels=18,
                        cmap=WARM, vmin=VMIN, vmax=VMAX, linewidths=0.6)
        ax.set_zlim(SZ.min()-1.1, SZ.max())
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect((1, 1, 0.66))
        ax.set_axis_off(); ax.patch.set_alpha(0)
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        style.save_toy(fig, name)


def two_pattern_flow(sheaf, runs):
    """fig:two-pattern, left: heat flow from the corrupted patterns (-1, +-1)."""
    trajs = [tidy(runs[:, b], np.array(p)) for b, p in enumerate(TWO_PATTERNS)]
    crosses = [(p, C_OK) for p in TWO_PATTERNS] + [(p, C_BAD) for p in TWO_STARTS]
    energy_map(sheaf, TWO_KINKS, 'fig_two_pattern_flow', trajs=trajs, crosses=crosses)
