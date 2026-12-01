"""Central units for continuous images (Appendix E.5, fig:hopfield-color): MNIST 14 x 14
(grayscale) and CIFAR-10 16 x 16 (RGB), P = 10 stored images.

Images live on [-1, 1] (an 8-bit intensity u in [0, 1] is 2u - 1), one vertex per pixel with
stalk R^d (d = 1 or 3). The memory, CW+S, is the central unit with the magnitude channel
replaced by an anchor edge that compares sum_k z_k with 1 (the pixel map is the identity,
the hub map U^T z + b):

    V(x, z) = 1/2 ||x - z U - b||^2 + omega sum_k min(|z_k|, c) + zeta/2 ||relu(-z)||^2
              + mu/2 (sum_k z_k - 1)^2,          U = Xi - b,

b = 0 (or the library mean when `centred`). The hub holds h = s z, s chosen so the code
block's top curvature is 4.63 (lambda_max(U U^T) / s^2 = 4.63). A cell (omega_rel, c, mu_ratio,
centred) sets omega = omega_rel * median_k ||xi^k - b||^2, zeta = that median, mu = mu_ratio *
omega.

Retrieval: phase 1 momentum (beta 0.9, 4000 steps, at 1/4 of the code block's gd stability
limit) on the code with the cue pinned; phase 2 gd at 1/4 of the joint limit, run in
4000-step stretches until no pixel moves more than 1/20 of the 8-bit tolerance over two
stretches in a row (at most 80 000 steps), then a tenth of the steps run so far at 0.1x the
step. A cue is recalled when every pixel is within 2/255 of its source (exact at 8 bit).

Engines: `CW` runs it cue by cue (used for MNIST); `CWQ` is the same memory as built for the
RGB libraries and `RCW` runs CWQ's protocol reduced exactly to the code's P numbers and
batched over draws, each draw with its own adaptive schedule (used for CIFAR-10). `build`
gives the CellularSheaf; tests/test_fixed_color_engines.py checks the engines against it.

Corruptions: 'gaussian' x = xi + level N(0, I); 'erase' round(level n) random pixels set to
0, the method NOT told which, chosen by sorting uniforms drawn in double precision (the
paper's figure drew its erasure cues in single precision: see `corrupt`). Cue sets: 10 cues
of every pattern per draw (seed = draw).
Bands: rank 12000-12004, screen 12100-12129, report 12200-12229.

Selection (per context): every cell of the grid on the rank band; the 2 best by mean exact
recall (ties to the earlier cell) go to the screen band; the best there is the pick. Grids:
omega_rel in (0.002, 0.01, 0.05, 0.2, 0.8) x c in (0.2, 0.35, 0.5) x centred in (False, True),
mu_ratio 10; extended past an edge as `s6f_cells` (MNIST) and `s7_cells` (CIFAR) describe.
"""

from __future__ import annotations

import gzip
import hashlib
import math
import os
import pickle
import statistics
import tarfile
import urllib.request
from dataclasses import dataclass

import numpy as np
import torch

DT = torch.float64
EXACT8 = 2.0 / 255.0        # 1/255 on the [0, 1] display scale, measured on [-1, 1]
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "data", "raw")

BANDS = dict(rank=tuple(range(12000, 12005)),
             screen=tuple(range(12100, 12130)),
             report=tuple(range(12200, 12230)))
PER = 10
VER = 2
CONTEXTS = (("mnist14", "gaussian", 3.2, "s6f"), ("mnist14", "erase", 0.7, "s6f"),
            ("cifar16", "gaussian", 3.2, "s7b"), ("cifar16", "erase", 0.7, "s7b"))


# ------------------------------------------------------------------------------ data

_SOURCES = {
    "mnist_images": dict(
        file="t10k-images-idx3-ubyte.gz", md5="9fb629c4189551a2d022fa330f9573f3",
        urls=["https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz",
              "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz"]),
    "mnist_labels": dict(
        file="t10k-labels-idx1-ubyte.gz", md5="ec29112dd5afa0611ce80d1b7f02629c",
        urls=["https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz",
              "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz"]),
    "cifar": dict(
        file="cifar-10-python.tar.gz", md5="c58f30108f718f92721af3b95e74349a",
        urls=["https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"]),
}
_CIFAR_TEST_MD5 = "40351d587109b95175f43aff81a1287e"   # cifar-10-batches-py/test_batch


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name):
    """Path to raw file `name` in data/raw/, downloading it once. Refuses a file whose MD5 is
    not the published one."""
    src = _SOURCES[name]
    path = os.path.join(RAW, src["file"])
    if not os.path.exists(path):
        os.makedirs(RAW, exist_ok=True)
        last = None
        for url in src["urls"]:
            try:
                urllib.request.urlretrieve(url, path + ".part")
                os.replace(path + ".part", path)
                break
            except OSError as err:              # try the next mirror
                last = err
        else:
            raise RuntimeError(f"could not download {src['file']}: {last}")
    md5 = _md5(path)
    if md5 != src["md5"]:
        raise RuntimeError(f"{src['file']}: md5 {md5} is not the published {src['md5']}")
    return path


def _cache(key, build):
    """The parsed test split, cached as data/raw/<key>.npz."""
    path = os.path.join(RAW, f"{key}.npz")
    if not os.path.exists(path):
        images, labels = build()
        np.savez_compressed(path, images=images, labels=labels)
    with np.load(path) as z:
        return z["images"], z["labels"]


def _parse_mnist():
    with gzip.open(fetch("mnist_images")) as fh:
        magic, n, rows, cols = np.frombuffer(fh.read(16), ">i4")
        assert magic == 2051, magic
        images = np.frombuffer(fh.read(), np.uint8).reshape(n, rows, cols)
    with gzip.open(fetch("mnist_labels")) as fh:
        magic, n2 = np.frombuffer(fh.read(8), ">i4")
        assert magic == 2049 and n2 == n, (magic, n2)
        labels = np.frombuffer(fh.read(), np.uint8)
    return images.copy(), labels.copy()


def _parse_cifar():
    with tarfile.open(fetch("cifar")) as tar:
        raw = tar.extractfile("cifar-10-batches-py/test_batch").read()
    md5 = hashlib.md5(raw).hexdigest()
    if md5 != _CIFAR_TEST_MD5:
        raise RuntimeError(f"CIFAR test_batch md5 {md5} is not the published {_CIFAR_TEST_MD5}")
    d = pickle.loads(raw, encoding="bytes")
    images = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)      # (N, 32, 32, 3)
    return np.ascontiguousarray(images), np.asarray(d[b"labels"], np.uint8)


def fixed_subset(labels, P):
    """Pattern 10 k + c is the k-th test image of class c, in test-set order."""
    per = [np.flatnonzero(labels == c) for c in range(10)]
    return np.array([per[k % 10][k // 10] for k in range(P)])


def _to_values(u8):
    return torch.as_tensor(u8.astype(np.float64) / 255.0 * 2 - 1, dtype=DT)


def _pool2(img):
    """2x2 average pooling of (P, H, W, C)."""
    P, H, W, C = img.shape
    return img.reshape(P, H // 2, 2, W // 2, 2, C).mean(dim=(2, 4))


def flat(X):
    """(P, n*d) view of a (P, n, d) library."""
    return X.reshape(X.shape[0], -1)


@dataclass
class Library:
    """A pattern library with its image shape: X (P, n, d), values in [-1, 1]."""
    name: str
    X: torch.Tensor
    rows: int
    cols: int

    @property
    def P(self):
        return self.X.shape[0]

    @property
    def n(self):
        return self.X.shape[1]

    @property
    def d(self):
        return self.X.shape[2]

    @property
    def F(self):
        return flat(self.X)


def library(name, P=10):
    """'mnist14': MNIST test images 2x2-averaged to 14 x 14; 'cifar16': CIFAR-10 test images,
    RGB, 2x2-averaged to 16 x 16. The first test image of each class."""
    if name == "mnist14":
        images, labels = _cache("mnist_test", _parse_mnist)
        img = _pool2(_to_values(images[fixed_subset(labels, P)])[..., None])
        return Library(name, img.reshape(P, -1, 1), 14, 14)
    if name == "cifar16":
        images, labels = _cache("cifar_test", _parse_cifar)
        img = _pool2(_to_values(images[fixed_subset(labels, P)]))
        return Library(name, img.reshape(P, -1, 3), 16, 16)
    raise ValueError(f"unknown library {name!r}")


# ---------------------------------------------------------------------- corruptions

@dataclass
class Cues:
    x: torch.Tensor                     # (B, n*d)
    src: torch.Tensor                   # (B,)
    family: str
    level: float


def _pick_pixels(B, n, K, g, dtype):
    """(B, n) bool: exactly K pixels per row, uniformly (by sorting uniforms drawn in `dtype`:
    single and double precision give different pixels from one seed)."""
    order = torch.rand(B, n, generator=g, dtype=dtype).argsort(dim=1)
    hid = torch.zeros(B, n, dtype=torch.bool)
    hid.scatter_(1, order[:, :K], True)
    return hid


def corrupt(lib, family, level, *, per=PER, seed=0, mask_dtype=DT):
    """`per` cues of every pattern (pattern-major), corrupted by `family` at `level`. The
    erased pixels are drawn in `mask_dtype`: double precision for every record, single
    precision for the erasure rows of the paper's figure."""
    P, n, d = lib.X.shape
    F = lib.F
    g = torch.Generator().manual_seed(seed)
    src = torch.arange(P).repeat_interleave(per)
    B = len(src)
    base = lib.X[src].clone()                                          # (B, n, d)
    if family == "gaussian":
        x = F[src] + level * torch.randn(B, n * d, generator=g, dtype=DT)
        return Cues(x, src, family, level)
    if family == "erase":
        K = int(round(level * n))
        hid = _pick_pixels(B, n, K, g, mask_dtype)
        base = torch.where(hid[..., None], torch.zeros((), dtype=DT), base)
        return Cues(base.reshape(B, -1), src, family, level)
    raise ValueError(f"unknown family {family!r}")


def band_cues(lib, family, level, band):
    """A band's cues concatenated, with the per-draw sizes; 'report_x3' is the first 5
    report draws."""
    seeds = BANDS["report" if band == "report_x3" else band]
    if band == "report_x3":
        seeds = seeds[:5]
    sets = [corrupt(lib, family, level, seed=s) for s in seeds]
    return (Cues(torch.cat([c.x for c in sets]), torch.cat([c.src for c in sets]), family, level),
            [len(c.src) for c in sets])


CHUNK_BYTES = 2e8


def _chunked(fn, B, P, m, *args):
    rows = max(1, int(CHUNK_BYTES // (P * m * 8)))
    if B <= rows:
        return fn(*args)
    return torch.cat([fn(*[a[i:i + rows] for a in args]) for i in range(0, B, rows)])


def score(x, lib, cues):
    """Per-cue outcomes: exact8 (every pixel within 2/255 of the source), ident (the nearest
    stored pattern in L2 is the source), stored (within 2/255 of some pattern) and mse (on
    the [0, 1] scale)."""
    F = lib.F
    x = x.to(DT)
    err = (x - F[cues.src]).abs().amax(-1)
    to_all = _chunked(lambda a: (a[:, None, :] - F[None]).abs().amax(-1),
                      x.shape[0], F.shape[0], F.shape[1], x)
    sq = _chunked(lambda a: ((a[:, None, :] - F[None, :, :]) ** 2).sum(-1),
                  x.shape[0], F.shape[0], F.shape[1], x)
    mse = ((x - F[cues.src]) ** 2).mean(-1) / 4
    return dict(exact8=err <= EXACT8, ident=sq.argmin(-1) == cues.src,
                stored=(to_all <= EXACT8).any(-1), mse=mse)


# ----------------------------------------------------------------------- the memories

STIFF = 4.63            # lambda_max(U U^T) / s^2
FRAC = 0.25             # the step: 1/4 of the gd stability limit
SETTLE_CAP = 80000      # phase 2 at most


class CW:
    """CW+S cue by cue (the MNIST engine)."""

    def __init__(self, X, *, omega, cap, zeta, mu, centred=False):
        F = flat(X).to(DT)
        self.P, self.m = F.shape
        self.b = F.mean(0) if centred else torch.zeros(self.m, dtype=DT)
        self.U = F - self.b                                       # (P, m): report minus offset
        self.F = F
        self.omega, self.cap, self.zeta, self.mu = omega, cap, zeta, mu
        self.s = math.sqrt(float(torch.linalg.eigvalsh(self.U @ self.U.T).max()) / STIFF)
        self.params = dict(omega=omega, cap=cap, zeta=zeta, mu=mu, centred=centred, s=self.s)

    def energy(self, x, z):
        """Per state, paper coordinates."""
        data = 0.5 * ((x - z @ self.U - self.b) ** 2).sum(-1)
        anc = (self.omega * torch.clamp(z.abs(), max=self.cap)
               + 0.5 * self.zeta * torch.relu(-z) ** 2).sum(-1)
        return data + anc + 0.5 * self.mu * (z.sum(-1) - 1) ** 2

    def grad_h(self, x, h):
        """dV/dh at the hub value h = s z (library conventions: ReLU masks, sign(0) = 0)."""
        s = self.s
        z = h / s
        r = x - z @ self.U - self.b                               # (B, m)
        g = -(r @ self.U.T) / s                                   # data
        g = g + (self.omega / s) * torch.sign(h) * (h.abs() <= self.cap * s).to(DT)
        g = g + self.zeta / s ** 2 * torch.clamp(h, max=0)
        return g + (self.mu * (h.sum(-1, keepdim=True) / s - 1) / s)

    def residual(self, x, h):
        return x - (h / self.s) @ self.U - self.b

    def bounds(self):
        """(L1, L2): the code block (pixels pinned) and the joint state, every smooth term
        active, in hub units."""
        P, s = self.P, self.s
        K = (self.U @ self.U.T + self.zeta * torch.eye(P, dtype=DT)
             + self.mu * torch.ones(P, P, dtype=DT)) / s ** 2
        L1 = float(torch.linalg.eigvalsh(K).max())
        C = -self.U / s                                            # (P, m)
        M = torch.cat([torch.cat([torch.eye(self.m, dtype=DT), C.T], 1),
                       torch.cat([C, K], 1)], 0)
        L2 = float(torch.linalg.eigvalsh(M).max())
        return L1, L2

    def protocol(self):
        L1, L2 = self.bounds()
        return dict(phase1=dict(optimizer="momentum", lr=2 * FRAC / L1, steps=4000),
                    phase2=dict(optimizer="gd", lr=2 * FRAC / L2, steps=SETTLE_CAP))

    def _run(self, x, h, *, optimizer, lr, steps, move_x):
        beta = 0.9 if optimizer == "momentum" else 0.0
        vx = vh = None
        for _ in range(steps):
            gh = self.grad_h(x, h)
            if move_x:
                gx = self.residual(x, h)
            if beta:
                vh = gh if vh is None else beta * vh + gh
                gh = vh
                if move_x:
                    vx = gx if vx is None else beta * vx + gx
                    gx = vx
            h = h - lr * gh
            if move_x:
                x = x - lr * gx
        return x, h

    def retrieve(self, cues, *, phase1, phase2, chunk=4000, min_steps=0):
        """Phase 1 with the cue pinned, the code from zero; phase 2 adaptive (see the module
        docstring). Returns the pixels and the codes z; `self.z1` is the code after phase 1
        and `self.steps2` the phase-2 steps."""
        x = cues.to(DT).clone()
        h = torch.zeros(x.shape[0], self.P, dtype=DT)
        x, h = self._run(x, h, move_x=False, **phase1)
        self.z1 = h / self.s
        done, quiet = 0, 0
        while done < phase2["steps"]:
            x_prev = x
            x, h = self._run(x, h, move_x=True, steps=chunk, optimizer="gd", lr=phase2["lr"])
            done += chunk
            moved = float((x - x_prev).abs().max())
            quiet = quiet + 1 if moved <= EXACT8 / 20 else 0
            if quiet >= 2 and done >= min_steps:
                break
        tail = max(1, done // 10)
        x, h = self._run(x, h, move_x=True, steps=tail, optimizer="gd", lr=0.1 * phase2["lr"])
        self.steps2 = done + tail
        return x, h / self.s

    def classify(self, x, z, tol=5e-3):
        """Per cue: 0 one-hot, 1 blank (every code ~0), 2 two or more codes above the cap,
        3 every code under the cap and one non-zero, 4 other; and `unsettled`: a pixel further
        than 2/255 from its code's report."""
        res = self.residual(x, z * self.s).abs().amax(-1)
        hot = torch.nn.functional.one_hot(z.argmax(-1), self.P).to(DT)
        onehot = (z - hot).abs().amax(-1) <= tol
        blank = z.abs().amax(-1) <= tol
        above = (z > self.cap + tol).sum(-1)
        nz = z.abs() > tol
        kind = torch.full_like(res, 4, dtype=torch.long)
        kind[(above == 0) & nz.any(-1)] = 3
        kind[above >= 2] = 2
        kind[blank] = 1
        kind[onehot] = 0
        return kind, res > EXACT8


def cw_memory(lib, cell):
    """CW at a cell (omega_rel, cap, mu_ratio, centred) -- the MNIST memories."""
    w_rel, cap, mu_ratio, centred = cell
    F = flat(lib.X)
    U = F - F.mean(0) if centred else F
    med = float((U ** 2).sum(-1).median())
    om = w_rel * med
    return CW(lib.X, omega=om, cap=cap, zeta=med, mu=mu_ratio * om, centred=centred)


class CWQ:
    """CW+S as built for the RGB libraries: the data edges read through a per-pixel colour
    metric M (here always the identity), 1/2 sum_v (x_v - r_v)^T M (x_v - r_v)."""

    def __init__(self, X, *, omega, cap, zeta, mu, centred=False):
        X = X.to(DT)
        self.P, self.n, self.d = X.shape
        F = flat(X)
        self.F = F
        self.M = torch.eye(self.d, dtype=DT)
        self.b = F.mean(0) if centred else torch.zeros(F.shape[1], dtype=DT)
        self.U = F - self.b
        self.omega, self.cap, self.zeta, self.mu = omega, cap, zeta, mu
        G = self.U @ self._m(self.U).T
        self.s = math.sqrt(float(torch.linalg.eigvalsh(G).max()) / STIFF)
        self.params = dict(omega=omega, cap=cap, zeta=zeta, mu=mu, centred=centred, s=self.s,
                           eta=0.0)

    def _m(self, r):
        """Apply the per-pixel metric to flat rows (B, n d)."""
        B = r.shape[0]
        return (r.reshape(B, self.n, self.d) @ self.M).reshape(B, -1)

    def residual(self, x, h):
        return x - (h / self.s) @ self.U - self.b

    def energy(self, x, z):
        r = x - z @ self.U - self.b
        data = 0.5 * (r * self._m(r)).sum(-1)
        anc = (self.omega * torch.clamp(z.abs(), max=self.cap)
               + 0.5 * self.zeta * torch.relu(-z) ** 2).sum(-1)
        return data + anc + 0.5 * self.mu * (z.sum(-1) - 1) ** 2

    def bounds(self):
        """(L1, L2): the code block alone and the joint state, in hub units."""
        P, s = self.P, self.s
        Mt = torch.block_diag(*([self.M] * self.n))
        K = (self.U @ Mt @ self.U.T + self.zeta * torch.eye(P, dtype=DT)
             + self.mu * torch.ones(P, P, dtype=DT)) / s ** 2
        L1 = float(torch.linalg.eigvalsh(K).max())
        C = -(self.U @ Mt) / s
        J = torch.cat([torch.cat([Mt, C.T], 1), torch.cat([C, K], 1)], 0)
        L2 = float(torch.linalg.eigvalsh(J).max())
        return L1, L2

    def protocol(self):
        L1, L2 = self.bounds()
        return dict(phase1=dict(optimizer="momentum", lr=2 * FRAC / L1, steps=4000),
                    phase2=dict(optimizer="gd", lr=2 * FRAC / L2, steps=SETTLE_CAP))

    classify = CW.classify


def cwq_memory(lib, cell):
    """CWQ at a cell (omega_rel, cap, mu_ratio, centred) -- the CIFAR-10 memories; the median
    is read in the metric."""
    w_rel, cap, mu_ratio, centred = cell
    F = flat(lib.X)
    U = F - F.mean(0) if centred else F
    M = torch.eye(lib.d, dtype=DT)
    med = float(((U.reshape(lib.P, -1, lib.d) @ M) * U.reshape(lib.P, -1, lib.d)).sum((1, 2)).median())
    om = w_rel * med
    return CWQ(lib.X, omega=om, cap=cap, zeta=med, mu=mu_ratio * om, centred=centred)


class RCW:
    """CWQ's protocol reduced exactly and batched over draws. With the identity metric every
    coordinate has weight 1, so the image is one group of n d coordinates; the code sees it
    only through P numbers yfree = (x - b) U^T, and the part of the free pixels orthogonal to
    the code maps' rows is carried as one coefficient per cue."""

    SUB = 400                       # every event of the adaptive schedule is a multiple of this

    def __init__(self, cw: CWQ):
        self.cw = cw
        n, d = cw.n, cw.d
        self.nc = n * d
        self.m = torch.ones(1, dtype=DT)
        self.Uh = cw.U[None].contiguous()                                # (1, P, n d)
        self.bh = cw.b[None].contiguous()                                # (1, n d)
        self.G = self.Uh @ self.Uh.transpose(1, 2)
        self.mx = self.m

    def _par(self, S, coef):
        """The free pixels whose projection is `coef` (1, B, P) and which lie in the free row
        space: coef G_F^+ U, restricted to the free pixels."""
        return ((coef[:, :, None, :] @ S["pinv"])[:, :, 0] @ self.Uh) * S["fm"]

    def _gh(self, h, y):
        """dV/dh from the projections y (1, B, P), as the full model's."""
        cw, s = self.cw, self.cw.s
        z = h / s
        r = (self.m[:, None, None] * (y - z[None] @ self.G)).sum(0)      # (B, P) = (M r) U^T
        g = -r / s
        g = g + (cw.omega / s) * torch.sign(h) * (h.abs() <= cw.cap * s).to(DT)
        g = g + cw.zeta / s ** 2 * torch.clamp(h, max=0)
        return g + (cw.mu * (h.sum(-1, keepdim=True) / s - 1) / s)

    def retrieve(self, cues, sizes, *, phase1, phase2, chunk=4000, min_steps=0):
        """Every draw (`sizes`, consecutive) at once; returns x (B, n d), z (B, P) and the
        phase-2 steps per draw. min_steps: an int or one per draw."""
        cw = self.cw
        d, P = self.Uh.shape[0], cw.P
        x0 = cues.to(DT)
        B = x0.shape[0]
        xh0 = x0[None]                                                   # (1, B, n d)
        eta_g = torch.zeros(d, dtype=DT)
        t = torch.zeros(d, B, self.nc, dtype=DT)
        Ut = self.Uh.transpose(1, 2)                                     # (1, n d, P)

        def setup(freemask):
            S = {}
            fm = torch.ones(B, self.nc, dtype=DT) if freemask is None else freemask
            dev = xh0 - self.bh[:, None, :]                              # (1, B, n d)
            S["fm"] = fm
            S["yfix"] = (dev * (1 - fm)) @ Ut                            # (1, B, P)
            yfree = (dev * fm) @ Ut
            if freemask is None:                     # every pixel free: one Gram
                S["GF"] = None
                S["pinv"] = torch.linalg.pinv(self.G, hermitian=True)[:, None]   # (1, 1, P, P)
            else:
                GF = torch.einsum("gpn,bn,gqn->gbpq", self.Uh, fm, self.Uh)
                S["GF"] = GF
                S["pinv"] = torch.linalg.pinv(GF, hermitian=True)        # (1, B, P, P)
            Tdev = (t - self.bh[:, None, :]) * fm
            S["X0p"] = dev * fm - self._par(S, (dev * fm) @ Ut)
            S["Tp"] = Tdev - self._par(S, Tdev @ Ut)
            S["yt"] = Tdev @ Ut
            return S, yfree

        def recon(S, yfree, a, c):
            free_part = self._par(S, yfree) + a * S["X0p"] + c * S["Tp"]
            xh = self.bh[:, None, :] + (xh0 - self.bh[:, None, :]) * (1 - S["fm"]) + free_part
            return xh[0]

        def step_block(S, st, eff, steps, beta, eta):
            h, yf, a, c = st["h"], st["yf"], st["a"], st["c"]
            m = self.mx[:, None, None]
            e = eta[:, None, None]
            for _ in range(steps):
                gh = self._gh(h, S["yfix"] + yf)
                if st["move"]:
                    zG = ((h / cw.s)[None] @ self.G if S["GF"] is None
                          else ((h / cw.s)[None, :, None, :] @ S["GF"])[:, :, 0])
                    gy = m * (yf - zG) + e * (yf - S["yt"])
                    ga = (m + e) * a
                    gc_ = (m + e) * c - e
                if beta:
                    st["vh"] = gh if st["vh"] is None else beta * st["vh"] + gh
                    gh = st["vh"]
                    if st["move"]:
                        if st["vy"] is None:
                            st["vy"], st["va"], st["vc"] = gy, ga, gc_
                        else:
                            st["vy"] = beta * st["vy"] + gy
                            st["va"] = beta * st["va"] + ga
                            st["vc"] = beta * st["vc"] + gc_
                        gy, ga, gc_ = st["vy"], st["va"], st["vc"]
                h = h - eff * gh
                if st["move"]:
                    ef = eff[None]
                    yf = yf - ef * gy
                    a = a - ef * ga
                    c = c - ef * gc_
            st["h"], st["yf"], st["a"], st["c"] = h, yf, a, c

        # phase 1: the cue pinned
        S, yfree = setup(torch.zeros(B, self.nc, dtype=DT))
        ones = torch.ones(d, B, 1, dtype=DT)
        st = dict(h=torch.zeros(B, P, dtype=DT), yf=yfree, a=ones.clone(),
                  c=torch.zeros(d, B, 1, dtype=DT), move=False, vh=None, vy=None, va=None,
                  vc=None)
        beta1 = 0.9 if phase1["optimizer"] == "momentum" else 0.0
        lr1 = torch.full((B, 1), phase1["lr"], dtype=DT)
        step_block(S, st, lr1, phase1["steps"], beta1, eta_g)
        self.z1 = st["h"] / cw.s
        # phase 2: every pixel moves; re-decompose at x = cue
        S, yfree = setup(None)
        st.update(yf=yfree, a=ones.clone(), c=torch.zeros(d, B, 1, dtype=DT))
        st.update(move=True, vh=None, vy=None, va=None, vc=None)
        zero_eta = torch.zeros(d, dtype=DT)
        lr2 = phase2["lr"]
        draw = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
        D = len(sizes)
        if chunk % self.SUB:
            raise ValueError("chunk must be a multiple of SUB")
        mins = (torch.full((D,), min_steps) if isinstance(min_steps, int)
                else torch.as_tensor(min_steps))
        cap_ = torch.clamp(mins, min=phase2["steps"])
        mode = torch.zeros(D, dtype=torch.long)            # 0 main, 1 tail, 2 done
        done = torch.zeros(D, dtype=torch.long)
        quiet = torch.zeros(D, dtype=torch.long)
        tail_left = torch.zeros(D, dtype=torch.long)
        tail_tot = torch.zeros(D, dtype=torch.long)
        x_prev = recon(S, st["yf"], st["a"], st["c"])
        while bool((mode < 2).any()):
            eff_d = torch.where(mode == 0, torch.tensor(lr2, dtype=DT),
                                torch.where(mode == 1, torch.tensor(0.1 * lr2, dtype=DT),
                                            torch.tensor(0.0, dtype=DT)))
            step_block(S, st, eff_d[draw][:, None], self.SUB, 0.0, zero_eta)
            main, tail = mode == 0, mode == 1
            done[main] += self.SUB
            tail_left[tail] -= self.SUB
            mode[tail & (tail_left <= 0)] = 2
            if bool(main.any()) and int(done[main][0]) % chunk == 0:
                x = recon(S, st["yf"], st["a"], st["c"])
                moved = torch.zeros(D, dtype=DT).scatter_reduce(
                    0, draw, (x - x_prev).abs().amax(-1), reduce="amax")
                x_prev = torch.where(main[draw][:, None], x, x_prev)
                q = moved <= EXACT8 / 20
                quiet = torch.where(main, torch.where(q, quiet + 1, 0), quiet)
                go = main & (((quiet >= 2) & (done >= mins)) | (done >= cap_))
                tail_tot[go] = torch.clamp(done[go] // 10, min=1)
                tail_left[go] = tail_tot[go]
                mode[go] = 1
        steps2 = (done + tail_tot).tolist()
        x = recon(S, st["yf"], st["a"], st["c"])
        self.steps2 = steps2
        return x, st["h"] / cw.s, steps2


def memory(lib, stage, cell):
    """The memory a stage built: CW for 's6f' (MNIST), CWQ for 's7b' (CIFAR-10)."""
    return cw_memory(lib, cell) if stage == "s6f" else cwq_memory(lib, cell)


# ----------------------------------------------------------------- the library sheaf

def build(cw):
    """The memory as a CellularSheaf: pixels 0..n-1 (stalk d, pixel map the identity), the hub
    n (stalk P, maps U_v^T h / s + b_v), and three stubborn anchors on the hub: the cap
    (omega/s) min(|h|, c s) under L1, the wall sqrt(zeta)/s relu(-h), and the sum
    sqrt(mu) (sum_k h_k / s - 1). Returns (sheaf, cost, anchor stalks)."""
    from sheaf import CellularSheaf, Graph, L1Potential, RestrictionMap
    n, d, P, s = cw.F.shape[1] // _dim(cw), _dim(cw), cw.P, cw.s
    code = n
    edges = [(v, code) for v in range(n)] + [(code, n + 1 + k) for k in range(3)]
    graph = Graph(n + 4, edges, stubborn=range(n + 1, n + 4))
    sheaf = CellularSheaf(graph, [d] * n + [P, P, P, 1], [d] * n + [P, P, 1])
    U = cw.U.reshape(P, n, d)
    bv = cw.b.reshape(n, d)

    def linear(i, o, W, b):
        f = RestrictionMap(i, o, (), activation="linear")
        with torch.no_grad():
            f.layers[0].weight.copy_(W)
            f.layers[0].bias.copy_(b)
        return f.requires_grad_(False)

    for v in range(n):
        sheaf.source_maps[v] = linear(d, d, torch.eye(d, dtype=DT), torch.zeros(d, dtype=DT))
        sheaf.target_maps[v] = linear(P, d, U[:, v, :].T / s, bv[v])
    eye, zero = torch.eye(P, dtype=DT), torch.zeros(P, dtype=DT)
    cut = torch.full((P,), cw.cap * s, dtype=DT)
    cap = RestrictionMap(P, P, (4 * P,), activation="linear")
    with torch.no_grad():
        cap.layers[0].weight.copy_(torch.cat([eye, eye, -eye, -eye]))
        cap.layers[0].bias.copy_(torch.cat([zero, -cut, zero, -cut]))
        cap.layers[1].weight.copy_(cw.omega / s * torch.cat([eye, -eye, eye, -eye], dim=1))
        cap.layers[1].bias.zero_()
    wall = RestrictionMap(P, P, (), activation="relu")
    with torch.no_grad():
        wall.layers[0].weight.copy_(-(cw.zeta ** 0.5 / s) * eye)
        wall.layers[0].bias.zero_()
    total = linear(P, 1, torch.full((1, P), cw.mu ** 0.5 / s, dtype=DT),
                   torch.tensor([-cw.mu ** 0.5], dtype=DT))
    for k, m in enumerate((cap.requires_grad_(False), wall.requires_grad_(False), total)):
        sheaf.source_maps[n + k] = m
        stalk = P if k < 2 else 1
        sheaf.target_maps[n + k] = RestrictionMap(stalk, stalk, identity=True)
    return sheaf, {n: L1Potential()}, (P, P, 1)


def _dim(cw):
    return getattr(cw, "d", 1)


def library_state(cw, x, h, stalks):
    """Per-vertex state: pixels x (B, n d) and the hub value h = s z; anchors at zero."""
    d = _dim(cw)
    B = x.shape[0]
    xp = x.reshape(B, -1, d)
    return ([xp[:, v].clone() for v in range(xp.shape[1])] + [h.clone()]
            + [torch.zeros(B, k, dtype=DT) for k in stalks])


# ------------------------------------------------------------------------ selection

S6F_OMEGA = (0.002, 0.01, 0.05, 0.2, 0.8)
S6F_CAP = (0.2, 0.35, 0.5)
S6F_MU = 10.0
S6F_CELLS = [(w, c, S6F_MU, cen) for w in S6F_OMEGA for c in S6F_CAP for cen in (False, True)]
SHORTLIST = 2
OMEGA_UP, OMEGA_DOWN = (3.2, 12.8), (0.0005, 0.0001)
CAP_UP, CAP_DOWN = (0.65, 0.8), (0.1, 0.05)
# MNIST: the edges the base grid's pick sat on, extended once around that pick
S6F_EXT = {("mnist14", "gaussian", 3.2): ("omega_up",),
           ("mnist14", "erase", 0.7): ("cap_down", "omega_down")}


def key(*, stage, lib, family, level, method, cell, band, ver=VER):
    cell = "-" if cell is None else "/".join(str(c) for c in cell)
    return "|".join(str(v) for v in (ver, stage, lib, family, level, method, cell, band))


def pick(means, *, top=None, order):
    """The best cells by mean score, ties broken by `order`."""
    ranked = sorted(means, key=lambda c: (-round(means[c], 12), order(c)))
    return ranked if top is None else ranked[:top]


def _near(vals, v):
    vals = sorted(vals)
    i = vals.index(v)
    return vals[max(0, i - 1):i + 2]


def _get(recs, stage, lib, fam, lev, cell, band):
    return recs.get(key(stage=stage, lib=lib, family=fam, level=lev, method="CW", cell=cell,
                        band=band))


def _pick_over(recs, stage, lib, fam, lev, cells):
    """Rank band -> the 2 best -> screen band -> the best; None if a record is missing."""
    rank = {c: _get(recs, stage, lib, fam, lev, c, "rank") for c in cells}
    if any(v is None for v in rank.values()):
        return None
    order = lambda c: cells.index(c)
    short = pick({c: statistics.fmean(v["exact8"]) for c, v in rank.items()},
                 top=SHORTLIST, order=order)
    screen = {c: _get(recs, stage, lib, fam, lev, c, "screen") for c in short}
    if any(v is None for v in screen.values()):
        return None
    return pick({c: statistics.fmean(v["exact8"]) for c, v in screen.items()}, order=order)[0]


def _ext_cells(pk, dirs):
    """Cells past the named edges of the grid, around `pk`: each new omega with the caps next
    to pk's and the new caps, each new cap with the omegas next to pk's and the new ones."""
    w0, c0, mu, cen = pk
    ws = {"omega_up": OMEGA_UP, "omega_down": OMEGA_DOWN}
    cs = {"cap_up": CAP_UP, "cap_down": CAP_DOWN}
    new_w = [w for d in dirs for w in ws.get(d, ())]
    new_c = [c for d in dirs for c in cs.get(d, ())]
    out = set()
    for w in new_w:
        for c in _near(S6F_CAP, c0) + new_c:
            out.add((w, c, mu, cen))
    for c in new_c:
        for w in _near(S6F_OMEGA, w0) + new_w:
            out.add((w, c, mu, cen))
    return sorted(out)


def s6f_cells(recs, lib, fam, lev):
    """MNIST: the base grid plus, past the edges in S6F_EXT, cells around the base grid's
    pick (one extension)."""
    base = [tuple(c) for c in S6F_CELLS]
    if (lib, fam, lev) not in S6F_EXT or recs is None:
        return base
    pk = _pick_over(recs, "s6f", lib, fam, lev, base)
    if pk is None:
        return base
    return base + [c for c in _ext_cells(pk, S6F_EXT[(lib, fam, lev)]) if c not in base]


def _s7_extend(cells, pk):
    """Cells past every outer edge of the grid so far that `pk` sits on, around pk."""
    ws, cs = sorted({c[0] for c in cells}), sorted({c[1] for c in cells})
    w0, c0, rest = pk[0], pk[1], tuple(pk[2:])
    new_w = ([w for w in OMEGA_UP if w > ws[-1]] if w0 == ws[-1] else []) + \
            ([w for w in OMEGA_DOWN if w < ws[0]] if w0 == ws[0] else [])
    new_c = ([c for c in CAP_UP if c > cs[-1]] if c0 == cs[-1] else []) + \
            ([c for c in CAP_DOWN if c < cs[0]] if c0 == cs[0] else [])
    out = {(w, c) + rest for w in new_w for c in _near(cs, c0) + new_c}
    out |= {(w, c) + rest for c in new_c for w in _near(ws, w0) + new_w}
    return [c for c in sorted(out) if c not in cells]


def s7_cells(recs, lib, fam, lev):
    """CIFAR-10: the base grid, extended automatically -- round 0 around the base grid's
    rank-band best, later rounds around the current pick -- while that cell sits on an outer
    edge and scores below 0.995 on the rank band (at most 4 rounds)."""
    cells = list(S6F_CELLS)
    if recs is None:
        return cells
    for rnd in range(4):
        rank = {c: _get(recs, "s7b", lib, fam, lev, c, "rank") for c in cells}
        if any(v is None for v in rank.values()):
            return cells
        means = {c: statistics.fmean(v["exact8"]) for c, v in rank.items()}
        pk = (pick(means, order=cells.index)[0] if rnd == 0
              else _pick_over(recs, "s7b", lib, fam, lev, cells))
        if pk is None or means[pk] >= 0.995:
            return cells
        new = _s7_extend(cells, pk)
        if not new:
            return cells
        cells = cells + new
    return cells


def cells_for(recs, stage, lib, fam, lev):
    return (s6f_cells if stage == "s6f" else s7_cells)(recs, lib, fam, lev)


def select(recs, stage, lib, fam, lev):
    """The pick for one context from its records, or None."""
    return _pick_over(recs, stage, lib, fam, lev, cells_for(recs, stage, lib, fam, lev))


# ---------------------------------------------------------------------- evaluation

def _per_draw(values, sizes):
    out, i = [], 0
    for n in sizes:
        out.append(float(values[i:i + n].to(DT).mean()))
        i += n
    return out


def evaluate(lib, stage, fam, lev, cell, band):
    """One (context, cell, band) record: CW draw by draw for MNIST, RCW with the whole band in
    one batch for CIFAR-10. 'report_x3' re-runs the first 5 report draws with phase 2 at least
    3x as long as the plain run took."""
    cues, sizes = band_cues(lib, fam, lev, band)
    cw = memory(lib, stage, cell)
    ph = cw.protocol()
    m = {}
    if stage == "s6f":
        xs, zs, used, i = [], [], [], 0
        for n in sizes:
            x, z = cw.retrieve(cues.x[i:i + n], **ph)
            if band == "report_x3":
                mins = 3 * cw.steps2
                ph3 = dict(ph, phase2=dict(ph["phase2"], steps=max(ph["phase2"]["steps"], mins)))
                x, z = cw.retrieve(cues.x[i:i + n], **ph3, min_steps=mins)
            xs.append(x)
            zs.append(z)
            used.append(cw.steps2)
            i += n
        x, z, steps = torch.cat(xs), torch.cat(zs), used
    else:
        red = RCW(cw)
        x, z, steps = red.retrieve(cues.x, sizes, **ph)
        m["steps2_plain"] = steps
        if band == "report_x3":
            x, z, steps = red.retrieve(cues.x, sizes, **ph, min_steps=[3 * s for s in steps])
    sc = score(x, lib, cues)
    m.update(exact8=_per_draw(sc["exact8"], sizes), ident=_per_draw(sc["ident"], sizes),
             stored=_per_draw(sc["stored"], sizes), mse=_per_draw(sc["mse"], sizes))
    kind, uns = cw.classify(x, z)
    for k, name in enumerate(("onehot", "blank", "valley", "plateau", "other")):
        m[name] = _per_draw(kind == k, sizes)
    m["unsettled"] = _per_draw(uns, sizes)
    m["steps2"] = steps
    m["exact_cues"] = (sc["exact8"].tolist() if band in ("report", "report_x3") or
                       (stage == "s6f" and len(sizes) == 30) else None)
    m["draws"] = len(sizes)
    m["params"] = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in cw.params.items()}
    return dict(key=key(stage=stage, lib=lib.name, family=fam, level=lev, method="CW",
                        cell=cell, band=band),
                ver=VER, stage=stage, lib=lib.name, family=fam, level=lev, method="CW",
                cell=list(cell), band=band, **m)


def draw0(lib, stage, fam, lev, cell, mask_dtype=DT):
    """The first report draw (seed 12200, 100 cues) through the engine of the context's
    records. Returns (cues, x, z, z after phase 1, phase-2 steps, memory)."""
    c = corrupt(lib, fam, lev, seed=BANDS["report"][0], mask_dtype=mask_dtype)
    cw = memory(lib, stage, cell)
    if stage == "s6f":
        x, z = cw.retrieve(c.x, **cw.protocol())
        return c, x, z, cw.z1, cw.steps2, cw
    red = RCW(cw)
    x, z, st = red.retrieve(c.x, [len(c.src)], **cw.protocol())
    return c, x, z, red.z1, st[0], cw
