"""Pattern libraries, corrupted cues, the reference decoders and the classical Hopfield rules.

Patterns are rows of a (P, N) float64 tensor with entries +-1. The digits are 7 x 5
images, pixel index row * COLS + col, indexed by digit: row k is xi^k.

    flip_cues      B cues, each a uniformly drawn pattern with exactly k pixels flipped
    corrupt        the notebook-style cue set: `trials` cues per pattern, or every single flip
    references     per-cue credit of the nearest-pattern and MAP decoders, ties split
    hebbian / projection / settle      the classical networks and their asynchronous update
"""

from __future__ import annotations

import numpy as np
import torch

DT = torch.float64
ROWS, COLS = 7, 5
CHUNK_BYTES = 64 * 2 ** 20      # cap on one (cues, patterns) block in the references

_BITMAPS = {
    0: [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    1: ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
    2: [".###.", "#...#", "....#", "..##.", ".#...", "#....", "#####"],
    3: [".###.", "#...#", "....#", "..##.", "....#", "#...#", ".###."],
    4: ["#...#", "#...#", "#...#", "#####", "....#", "....#", "....#"],
    5: ["#####", "#....", "#....", ".###.", "....#", "#...#", ".###."],
    6: [".###.", "#....", "#....", "####.", "#...#", "#...#", ".###."],
    7: ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."],
    8: [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."],
    9: [".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."],
}


def digits():
    """The ten digits as a (10, 35) tensor: '#' is +1 and '.' is -1."""
    rows = [[1.0 if ch == "#" else -1.0 for line in _BITMAPS[d] for ch in line]
            for d in range(10)]
    return torch.tensor(rows, dtype=DT)


def images(x):
    """Fold flat 35-pixel states back to (..., ROWS, COLS) numpy, for drawing."""
    a = x.detach().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    return a.reshape(*a.shape[:-1], ROWS, COLS)


def _flat(X):
    a = X.detach().numpy() if isinstance(X, torch.Tensor) else np.asarray(X)
    return a[..., 0] if a.ndim == 3 else a


# --------------------------------------------------------------------------- cues

def flip_cues(X, k, B, seed):
    """B cues, each a uniformly drawn stored pattern with exactly k pixels flipped.

    Returns (cues (B, n), sources (B,)). The draw does not depend on k, so with the same
    seed the sources agree across k and the flip sets are nested."""
    rng = np.random.default_rng(seed)
    P, n = X.shape
    src = rng.integers(P, size=B)
    flips = np.argsort(rng.random((B, n)), axis=1)[:, :k]
    sign = np.ones((B, n))
    np.put_along_axis(sign, flips, -1.0, axis=1)
    return X[torch.as_tensor(src)] * torch.tensor(sign, dtype=DT), torch.as_tensor(src)


def corrupt(X, k, *, trials=None, seed=0):
    """k-flip cues of every stored pattern: (cues (n, N), sources (n,)).

    `trials=None` at k = 1 enumerates all M*N single flips; otherwise `trials` random
    flip sets are drawn per pattern, pattern by pattern."""
    a = _flat(X)
    M, N = a.shape
    if k == 1 and trials is None:
        cues = np.repeat(a[:, None, :], N, axis=1).copy()          # (M, N, N)
        idx = np.arange(N)
        cues[:, idx, idx] *= -1
        cues = cues.reshape(M * N, N)
        src = np.repeat(np.arange(M), N)
    else:
        rng = np.random.default_rng(seed)
        n = trials if trials is not None else 20
        cues = np.repeat(a[:, None, :], n, axis=1).copy()          # (M, n, N)
        for m in range(M):
            for t in range(n):
                cues[m, t, rng.choice(N, size=k, replace=False)] *= -1
        cues = cues.reshape(M * n, N)
        src = np.repeat(np.arange(M), n)
    return torch.tensor(cues, dtype=DT), torch.as_tensor(src)


# --------------------------------------------------------------------- references

def _chunks(B, P):
    step = max(1, CHUNK_BYTES // (8 * max(P, 1)))
    return range(0, B, step), step


def references(X, cues, src, k):
    """Per-cue credit of the decoders that know the library, on k-flip cues:

        nn        nearest pattern in Hamming distance: 1/t when the source is among the
                  t nearest
        nn_strict right only when the source is strictly nearest
        map       Bayes-optimal (MAP with a uniform prior): the posterior is uniform over
                  the patterns at distance exactly k, so 1/t when the source is one of t

    Chunked over cues, so memory stays bounded whatever P is."""
    n = X.shape[1]
    F = X
    out = {key: torch.empty(len(src), dtype=DT) for key in ("nn", "nn_strict", "map")}
    starts, step = _chunks(len(src), F.shape[0])
    for b0 in starts:
        c, s = cues[b0:b0 + step], src[b0:b0 + step]
        dist = ((n - c @ F.T) / 2).round()                  # Hamming distances, exact
        rows = torch.arange(len(s))
        dmin = dist.min(1, keepdim=True).values
        ties = dist == dmin
        hit = ties[rows, s]
        cnt = ties.sum(1)
        out["nn"][b0:b0 + step] = hit.to(DT) / cnt.to(DT)
        out["nn_strict"][b0:b0 + step] = (hit & (cnt == 1)).to(DT)
        atk = dist == k
        out["map"][b0:b0 + step] = atk[rows, s].to(DT) / atk.sum(1).to(DT)
    return out


# ------------------------------------------------------------- classical networks

def hebbian(X):
    """W = (1/N) sum_k xi^k (xi^k)^T with zero diagonal -- the outer-product rule."""
    a = _flat(X)
    W = a.T @ a / a.shape[1]
    np.fill_diagonal(W, 0.0)
    return W


def projection(X):
    """W = X^T (X X^T)^+ X with zero diagonal: the orthogonal projection onto the span of
    the patterns (the pseudo-inverse rule)."""
    a = _flat(X)
    W = a.T @ np.linalg.pinv(a @ a.T) @ a
    np.fill_diagonal(W, 0.0)
    return W


def settle(W, s, rng, *, sweeps=300):
    """s_i <- sgn((Ws)_i), one unit at a time in random order, until a whole sweep
    changes nothing."""
    s = s.copy()
    n = len(s)
    for _ in range(sweeps):
        moved = False
        for i in rng.permutation(n):
            new = 1.0 if W[i] @ s >= 0 else -1.0
            if new != s[i]:
                s[i], moved = new, True
        if not moved:
            break
    return s


def stored_as_fixed_points(W, X):
    """How many stored patterns the classical update leaves unchanged."""
    a = _flat(X)
    return int(sum(np.all(np.sign(W @ a[m] + 1e-12) == a[m]) for m in range(len(a))))


def classical_retrieve(X, cues, rule, *, seed=0):
    """One asynchronous descent per cue under the Hebbian or projection weights."""
    W = hebbian(X.numpy()) if rule == "hebbian" else projection(X.numpy())
    rng = np.random.default_rng(seed)
    out = [settle(W, c, rng) for c in cues.numpy()]
    return torch.tensor(np.array(out), dtype=DT)
