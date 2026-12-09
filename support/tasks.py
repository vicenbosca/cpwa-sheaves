"""The toy tasks of the network experiments, in the library's batch-leading layout.

Two regression surfaces on [-2, 2]^2 (the paraboloid and the saddle), the binary
disk-versus-annulus classification set, and the multiclass Gaussian lobes. The last
axis is the stalk and the leading axes are batch, (batch, dim).
"""

from __future__ import annotations

import math

import torch

DTYPE = torch.float64


def paraboloid(X):
    """f(x1, x2) = x1^2 + x2^2 - 2/3 -- a smooth symmetric bowl. (M, 2) -> (M, 1)."""
    return (X ** 2).sum(dim=-1, keepdim=True) - 2.0 / 3.0


def saddle(X):
    """f(x1, x2) = x1^2 - x2^2 + 0.5 sin(2 x1). (M, 2) -> (M, 1)."""
    x1, x2 = X[..., 0:1], X[..., 1:2]
    return x1 ** 2 - x2 ** 2 + 0.5 * torch.sin(2 * x1)


def regression_data(func, *, dim=2, n_train=300, n_test=100, input_range=(-2.0, 2.0),
                    noise_std=0.02, seed=42):
    """Inputs uniform on [lo, hi]^dim, targets func(X) plus Gaussian noise.

    Returns (X_train, Y_train, X_test, Y_test) with X (n, dim) and Y (n, 1).
    """
    g = torch.Generator().manual_seed(seed)
    n = n_train + n_test
    lo, hi = input_range
    X = torch.rand(n, dim, generator=g, dtype=DTYPE) * (hi - lo) + lo
    Y = func(X)
    Y = Y + torch.randn(Y.shape, generator=g, dtype=DTYPE) * noise_std
    return X[:n_train], Y[:n_train], X[n_train:], Y[n_train:]


def circular_data(*, n_train=300, n_test=100, noise=0.1, seed=42):
    """Binary classification: a unit disk (class 0) inside an annulus (class 1).

    Returns (X_train, Y_train, X_test, Y_test) with X (n, 2) and Y (n, 1) in {0, 1}.
    """
    g = torch.Generator().manual_seed(seed)
    half = (n_train + n_test) // 2
    total = 2 * half
    theta = torch.rand(total, generator=g, dtype=DTYPE) * (2.0 * math.pi)

    r0 = torch.rand(half, generator=g, dtype=DTYPE).sqrt() \
        + torch.randn(half, generator=g, dtype=DTYPE) * noise           # r < 1
    r1 = (1.5 ** 2 + torch.rand(half, generator=g, dtype=DTYPE) * (2.5 ** 2 - 1.5 ** 2)).sqrt() \
        + torch.randn(half, generator=g, dtype=DTYPE) * noise           # 1.5 < r < 2.5
    r = torch.cat([r0, r1])

    X = torch.stack([r * theta.cos(), r * theta.sin()], dim=-1)
    Y = torch.cat([torch.zeros(half), torch.ones(half)]).unsqueeze(-1).to(DTYPE)
    perm = torch.randperm(total, generator=g)
    X, Y = X[perm], Y[perm]
    return X[:n_train], Y[:n_train], X[n_train:total], Y[n_train:total]


# ------------------------------------------------------------------------- multiclass
#
# K classes as 2K Gaussian lobes on a circle, lobe j in class j mod K, so each class owns
# two diametrically opposite lobes and no hyperplane separates it from the rest: the task
# needs a hidden layer. The lobe width is a fraction of the distance between neighbouring
# centres, which keeps the best achievable accuracy near 0.90 whatever the class count.
SPREAD = 0.30
RADIUS = 2.0
LOBES = 2                 # lobes per class. 1 would make the task linear.


def blob_centres(n_classes, radius=RADIUS, lobes=LOBES):
    """The K*L lobe centres, (K*L, 2), equally spaced on a circle."""
    n = n_classes * lobes
    a = torch.arange(n, dtype=DTYPE) * (2.0 * math.pi / n)
    return torch.stack([radius * a.cos(), radius * a.sin()], dim=-1)


def blob_labels(n_classes, lobes=LOBES):
    """Which class each lobe belongs to, (K*L,)."""
    return torch.arange(n_classes * lobes) % n_classes


def blob_sigma(n_classes, radius=RADIUS, spread=SPREAD, lobes=LOBES):
    """The lobes' isotropic width: `spread` times the distance between neighbours."""
    n = n_classes * lobes
    return spread * 2.0 * radius * math.sin(math.pi / n)


def blobs_data(n_classes=3, *, n_train=300, n_val=600, n_test=600, seed=42,
               radius=RADIUS, spread=SPREAD, lobes=LOBES):
    """Gaussian lobes on a circle, in three splits with one-hot targets.

    Returns ((X_train, Y_train, X_test, Y_test), (X_val, Y_val), labels_test), with X
    (n, 2), Y (n, K) one-hot and the test labels as integers (n,). All three splits are
    slices of one draw.
    """
    g = torch.Generator().manual_seed(seed)
    n = n_train + n_val + n_test
    ctr = blob_centres(n_classes, radius, lobes)
    sigma = blob_sigma(n_classes, radius, spread, lobes)
    lobe = torch.randint(0, n_classes * lobes, (n,), generator=g)
    lab = blob_labels(n_classes, lobes)[lobe]
    X = ctr[lobe] + torch.randn(n, 2, generator=g, dtype=DTYPE) * sigma
    Y = torch.nn.functional.one_hot(lab, n_classes).to(DTYPE)
    a, b = n_train, n_train + n_val
    return (X[:a], Y[:a], X[b:], Y[b:]), (X[a:b], Y[a:b]), lab[b:]
