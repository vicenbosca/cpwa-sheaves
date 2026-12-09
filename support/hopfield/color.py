"""Central units for continuous images (Appendix E.5, fig:hopfield-color): MNIST 14 x 14
(grayscale) and CIFAR-10 16 x 16 (RGB), P = 10 stored images.

Images live on [-1, 1] (an 8-bit intensity u in [0, 1] is 2u - 1), one vertex per pixel with
stalk R^d (d = 1 or 3). The memory, CW+S, is the central unit with the magnitude channel
replaced by an anchor edge that compares sum_k z_k with 1 (the pixel map is the identity,
the hub map U^T z + b):

    V(x, z) = 1/2 ||x - z U - b||^2 + omega sum_k min(|z_k|, c) + zeta/2 ||relu(-z)||^2
              + mu/2 (sum_k z_k - 1)^2,          U = Xi - b,

b = 0 (or the library mean when `centred`). The hub holds h = s z, with s chosen so that
lambda_max(U U^T) / s^2 = 4.63. A cell (omega_rel, c, mu_ratio, centred) sets
zeta = median_k ||xi^k - b||^2 (torch's lower median: the 5th of the 10 values),
omega = omega_rel * zeta and mu = mu_ratio * omega.

`CW` runs retrieval on a batch of cues (one draw of 100 at a time, for MNIST); `RCW` runs it
reduced exactly to the code's P numbers and batched over draws, each draw with its own
adaptive schedule (for CIFAR-10). `build` gives the CellularSheaf, and
tests/test_fixed_color_engines.py checks the engines against it.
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

from sheaf import CellularSheaf, Graph, L1Potential, RestrictionMap
from sheaf import hopfield as SH

DT = torch.float64
EXACT8 = 2.0 / 255.0        # 1/255 on the [0, 1] display scale, measured on [-1, 1]
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "data", "raw")

STORED = 10                 # images per library
BANDS = dict(rank=tuple(range(12000, 12005)),
             screen=tuple(range(12100, 12130)),
             report=tuple(range(12200, 12230)))
PER = 10
VER = 2
CONTEXTS = (("mnist14", "gaussian", 3.2), ("mnist14", "erase", 0.7),
            ("cifar16", "gaussian", 3.2), ("cifar16", "erase", 0.7))
# the picks the selection makes on the records in data/
PICKS = {("mnist14", "gaussian"): (0.8, 0.35, 10.0, False),
         ("mnist14", "erase"): (0.0005, 0.2, 10.0, False),
         ("cifar16", "gaussian"): (0.05, 0.5, 10.0, False),
         ("cifar16", "erase"): (0.0005, 0.2, 10.0, False)}
# the stage name in each library's record keys and records
KEY_STAGE = {"mnist14": "s6f", "cifar16": "s7b"}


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


def library(name):
    """'mnist14': MNIST test images 2x2-averaged to 14 x 14; 'cifar16': CIFAR-10 test images,
    RGB, 2x2-averaged to 16 x 16. The first test image of each class."""
    if name == "mnist14":
        images, labels = _cache("mnist_test", _parse_mnist)
        img = _pool2(_to_values(images[fixed_subset(labels, STORED)])[..., None])
        return Library(name, img.reshape(STORED, -1, 1), 14, 14)
    if name == "cifar16":
        images, labels = _cache("cifar_test", _parse_cifar)
        img = _pool2(_to_values(images[fixed_subset(labels, STORED)]))
        return Library(name, img.reshape(STORED, -1, 3), 16, 16)
    raise ValueError(f"unknown library {name!r}")


# ---------------------------------------------------------------------- corruptions

@dataclass
class Cues:
    x: torch.Tensor                     # (B, n*d)
    src: torch.Tensor                   # (B,) each cue's pattern


def _pick_pixels(B, n, K, g, dtype):
    """(B, n) bool: K pixels per row, the first K of the argsort of uniforms drawn in
    `dtype`."""
    order = torch.rand(B, n, generator=g, dtype=dtype).argsort(dim=1)
    hid = torch.zeros(B, n, dtype=torch.bool)
    hid.scatter_(1, order[:, :K], True)
    return hid


def corrupt(lib, family, level, *, per=PER, seed=0, mask_dtype=DT):
    """`per` cues of every pattern (pattern-major), corrupted by `family` at `level`:
    'gaussian' adds level N(0, I); 'erase' sets round(level n) random pixels to 0, drawn
    from uniforms in `mask_dtype`."""
    P, n, d = lib.X.shape
    g = torch.Generator().manual_seed(seed)
    src = torch.arange(P).repeat_interleave(per)
    B = len(src)
    if family == "gaussian":
        return Cues(lib.F[src] + level * torch.randn(B, n * d, generator=g, dtype=DT), src)
    if family == "erase":
        hid = _pick_pixels(B, n, int(round(level * n)), g, mask_dtype)
        x = torch.where(hid[..., None], torch.zeros((), dtype=DT), lib.X[src].clone())
        return Cues(x.reshape(B, -1), src)
    raise ValueError(f"unknown family {family!r}")


def band_cues(lib, family, level, band):
    """A band's cues concatenated, with the per-draw sizes; 'report_x3' is the first 5
    report draws."""
    seeds = BANDS["report"][:5] if band == "report_x3" else BANDS[band]
    sets = [corrupt(lib, family, level, seed=s) for s in seeds]
    return (Cues(torch.cat([c.x for c in sets]), torch.cat([c.src for c in sets])),
            [len(c.src) for c in sets])


def score(x, lib, cues):
    """Per-cue outcomes: exact8 (every pixel within 2/255 of the source), ident (the nearest
    stored pattern in L2 is the source), stored (within 2/255 of some pattern) and mse (on
    the [0, 1] scale)."""
    F = lib.F
    x = x.to(DT)
    err = (x - F[cues.src]).abs().amax(-1)
    to_all = (x[:, None, :] - F[None]).abs().amax(-1)
    sq = ((x[:, None, :] - F[None, :, :]) ** 2).sum(-1)
    mse = ((x - F[cues.src]) ** 2).mean(-1) / 4
    return dict(exact8=err <= EXACT8, ident=sq.argmin(-1) == cues.src,
                stored=(to_all <= EXACT8).any(-1), mse=mse)


# ----------------------------------------------------------------------- the memory

STIFF = 4.63            # lambda_max(U U^T) / s^2
FRAC = 0.25             # the step: 1/4 of the gd stability limit
SETTLE_CAP = 80000      # phase 2 at most
CHUNK = 4000            # phase 2 runs in stretches of this many steps


class CW:
    """CW+S on a batch of cues. X (P, n, d)."""

    def __init__(self, X, *, omega, cap, zeta, mu, centred=False):
        F = flat(X).to(DT)
        self.P, self.n, self.d = X.shape
        self.m = F.shape[1]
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

    def _run(self, x, h, *, lr, steps, move_x, optimizer="gd"):
        """`steps` steps on the hub, and on the pixels when move_x; momentum (beta 0.9) is
        only ever used with the pixels pinned."""
        beta = 0.9 if optimizer == "momentum" else 0.0
        vh = None
        for _ in range(steps):
            gh = self.grad_h(x, h)
            if move_x:
                gx = self.residual(x, h)
            if beta:
                vh = gh if vh is None else beta * vh + gh
                gh = vh
            h = h - lr * gh
            if move_x:
                x = x - lr * gx
        return x, h

    def retrieve(self, cues, *, phase1, phase2, min_steps=0):
        """Phase 1 with the cue pinned, the code from zero; phase 2 in CHUNK-step stretches
        until no pixel moves more than EXACT8 / 20 over two stretches in a row (and at least
        min_steps, at most phase2's steps), then a tenth of the steps so far at 0.1x the step.
        Returns the pixels and the codes z; `self.z1` is the code after phase 1 and
        `self.steps2` the phase-2 steps."""
        x = cues.to(DT).clone()
        h = torch.zeros(x.shape[0], self.P, dtype=DT)
        x, h = self._run(x, h, move_x=False, **phase1)
        self.z1 = h / self.s
        done, quiet = 0, 0
        while done < phase2["steps"]:
            x_prev = x
            x, h = self._run(x, h, move_x=True, steps=CHUNK, lr=phase2["lr"])
            done += CHUNK
            moved = float((x - x_prev).abs().max())
            quiet = quiet + 1 if moved <= EXACT8 / 20 else 0
            if quiet >= 2 and done >= min_steps:
                break
        tail = max(1, done // 10)
        x, h = self._run(x, h, move_x=True, steps=tail, lr=0.1 * phase2["lr"])
        self.steps2 = done + tail
        return x, h / self.s

    def classify(self, x, z, tol=5e-3):
        """Per cue: 0 one-hot, 1 blank (every code ~0), 2 two or more codes above the cap,
        3 every code under the cap and at least one non-zero, 4 other; and `unsettled`: a
        pixel further than 2/255 from its code's report."""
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


def memory(lib, cell):
    """CW at a cell (omega_rel, cap, mu_ratio, centred)."""
    w_rel, cap, mu_ratio, centred = cell
    F = flat(lib.X)
    U = F - F.mean(0) if centred else F
    med = float((U ** 2).sum(-1).median())
    om = w_rel * med
    return CW(lib.X, omega=om, cap=cap, zeta=med, mu=mu_ratio * om, centred=centred)


class RCW:
    """CW's retrieval reduced exactly and batched over draws. The code sees the pixels only
    through the P numbers y = (x - b) U^T. With the pixels pinned (phase 1) y is the cue's;
    once they are free (phase 2) they stay of the form x = b + y G^+ U + a X0p, where X0p is
    the part of the cue orthogonal to the rows of U, so the flow moves y and one coefficient
    a per cue. The leading axis of size 1 on U, b and G keeps the matrix products as they
    were recorded."""

    SUB = 400                       # every event of the adaptive schedule is a multiple of this

    def __init__(self, cw: CW):
        self.cw = cw
        self.Uh = cw.U[None].contiguous()                                # (1, P, n d)
        self.bh = cw.b[None].contiguous()                                # (1, n d)
        self.G = self.Uh @ self.Uh.transpose(1, 2)

    def _gh(self, h, y):
        """dV/dh from the projections y (1, B, P), as CW.grad_h."""
        cw, s = self.cw, self.cw.s
        z = h / s
        r = (y - z[None] @ self.G)[0]                                    # (B, P) = r U^T
        g = -r / s
        g = g + (cw.omega / s) * torch.sign(h) * (h.abs() <= cw.cap * s).to(DT)
        g = g + cw.zeta / s ** 2 * torch.clamp(h, max=0)
        return g + (cw.mu * (h.sum(-1, keepdim=True) / s - 1) / s)

    def retrieve(self, cues, sizes, *, phase1, phase2, min_steps=0):
        """Every draw (`sizes`, consecutive) at once, each with CW.retrieve's schedule;
        returns x (B, n d), z (B, P) and the phase-2 steps per draw. min_steps: an int or one
        per draw. `self.z1` is the code after phase 1."""
        cw = self.cw
        s, P = cw.s, cw.P
        B = cues.shape[0]
        Ut = self.Uh.transpose(1, 2)                                     # (1, n d, P)
        dev = cues.to(DT)[None] - self.bh[:, None, :]                    # (1, B, n d)
        y = dev @ Ut                                                     # (1, B, P)

        # phase 1: the cue pinned
        h, vh = torch.zeros(B, P, dtype=DT), None
        lr1 = torch.full((B, 1), phase1["lr"], dtype=DT)
        beta = 0.9 if phase1["optimizer"] == "momentum" else 0.0
        for _ in range(phase1["steps"]):
            gh = self._gh(h, y)
            if beta:
                vh = gh if vh is None else beta * vh + gh
                gh = vh
            h = h - lr1 * gh
        self.z1 = h / s

        # phase 2: every pixel moves, from x = cue
        pinv = torch.linalg.pinv(self.G, hermitian=True)[:, None]       # (1, 1, P, P)

        def par(coef):
            """The pixels in the row space of U whose projections are coef (1, B, P)."""
            return (coef[:, :, None, :] @ pinv)[:, :, 0] @ self.Uh

        X0p = dev - par(y)
        a = torch.ones(1, B, 1, dtype=DT)

        def recon():
            return (self.bh[:, None, :] + (par(y) + a * X0p))[0]

        def step_block(eff, steps):
            nonlocal h, y, a
            ef = eff[None]
            for _ in range(steps):
                gh = self._gh(h, y)
                gy = y - (h / s)[None] @ self.G
                ga = a
                h = h - eff * gh
                y = y - ef * gy
                a = a - ef * ga

        lr2 = phase2["lr"]
        draw = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
        D = len(sizes)
        mins = (torch.full((D,), min_steps) if isinstance(min_steps, int)
                else torch.as_tensor(min_steps))
        cap_ = torch.clamp(mins, min=phase2["steps"])
        mode = torch.zeros(D, dtype=torch.long)            # 0 main, 1 tail, 2 done
        done = torch.zeros(D, dtype=torch.long)
        quiet = torch.zeros(D, dtype=torch.long)
        tail_left = torch.zeros(D, dtype=torch.long)
        tail_tot = torch.zeros(D, dtype=torch.long)
        x_prev = recon()
        while bool((mode < 2).any()):
            eff_d = torch.where(mode == 0, torch.tensor(lr2, dtype=DT),
                                torch.where(mode == 1, torch.tensor(0.1 * lr2, dtype=DT),
                                            torch.tensor(0.0, dtype=DT)))
            step_block(eff_d[draw][:, None], self.SUB)
            main, tail = mode == 0, mode == 1
            done[main] += self.SUB
            tail_left[tail] -= self.SUB
            mode[tail & (tail_left <= 0)] = 2
            if bool(main.any()) and int(done[main][0]) % CHUNK == 0:
                x = recon()
                moved = torch.zeros(D, dtype=DT).scatter_reduce(
                    0, draw, (x - x_prev).abs().amax(-1), reduce="amax")
                x_prev = torch.where(main[draw][:, None], x, x_prev)
                q = moved <= EXACT8 / 20
                quiet = torch.where(main, torch.where(q, quiet + 1, 0), quiet)
                go = main & (((quiet >= 2) & (done >= mins)) | (done >= cap_))
                tail_tot[go] = torch.clamp(done[go] // 10, min=1)
                tail_left[go] = tail_tot[go]
                mode[go] = 1
        return recon(), h / s, (done + tail_tot).tolist()


# ----------------------------------------------------------------- the library sheaf

def _linear(W, b):
    f = RestrictionMap(W.shape[1], W.shape[0], (), activation="linear")
    with torch.no_grad():
        f.layers[0].weight.copy_(W)
        f.layers[0].bias.copy_(b)
    return f.requires_grad_(False)


def build(cw):
    """The memory as a CellularSheaf: pixels 0..n-1 (stalk d, pixel map the identity), the hub
    n (stalk P, maps U_v^T h / s + b_v), and three stubborn anchors on the hub: the cap
    (omega/s) min(|h|, c s) under L1, the wall sqrt(zeta)/s relu(-h), and the sum
    sqrt(mu) (sum_k h_k / s - 1). Returns (sheaf, cost)."""
    n, d, P, s = cw.n, cw.d, cw.P, cw.s
    edges = [(v, n) for v in range(n)] + [(n, n + 1 + k) for k in range(3)]
    graph = Graph(n + 4, edges, stubborn=range(n + 1, n + 4))
    sheaf = CellularSheaf(graph, [d] * n + [P, P, P, 1], [d] * n + [P, P, 1])
    U = cw.U.reshape(P, n, d)
    bv = cw.b.reshape(n, d)
    for v in range(n):
        sheaf.source_maps[v] = _linear(torch.eye(d, dtype=DT), torch.zeros(d, dtype=DT))
        sheaf.target_maps[v] = _linear(U[:, v, :].T / s, bv[v])
    total = _linear(torch.full((1, P), cw.mu ** 0.5 / s, dtype=DT),
                    torch.tensor([-cw.mu ** 0.5], dtype=DT))
    anchors = (SH.capped_map(P, cw.omega / s, cw.cap * s), SH.wall_map(P, cw.zeta, s), total)
    for k, (m, stalk) in enumerate(zip(anchors, (P, P, 1))):
        sheaf.source_maps[n + k] = m
        sheaf.target_maps[n + k] = RestrictionMap(stalk, stalk, identity=True)
    return sheaf, {n: L1Potential()}


def library_state(cw, x, h):
    """Per-vertex state: pixels x (B, n d) and the hub value h = s z; anchors at zero."""
    B = x.shape[0]
    xp = x.reshape(B, cw.n, cw.d)
    return ([xp[:, v].clone() for v in range(cw.n)] + [h.clone()]
            + [torch.zeros(B, k, dtype=DT) for k in (cw.P, cw.P, 1)])


# ------------------------------------------------------------------------ selection

GRID = [(w, c, 10.0, cen) for w in (0.002, 0.01, 0.05, 0.2, 0.8) for c in (0.2, 0.35, 0.5)
        for cen in (False, True)]
SHORTLIST = 2
OMEGA_UP, OMEGA_DOWN = (3.2, 12.8), (0.0005, 0.0001)
CAP_UP, CAP_DOWN = (0.65, 0.8), (0.1, 0.05)


def key(lib, family, level, cell, band):
    cell = "/".join(str(c) for c in cell)
    return "|".join(str(v) for v in (VER, KEY_STAGE[lib], lib, family, level, "CW", cell, band))


def pick(means, *, top=None, order):
    """The best cells by mean score, ties broken by `order`."""
    ranked = sorted(means, key=lambda c: (-round(means[c], 12), order(c)))
    return ranked if top is None else ranked[:top]


def _near(vals, v):
    vals = sorted(vals)
    i = vals.index(v)
    return vals[max(0, i - 1):i + 2]


def _extend(cells, pk):
    """Cells past every outer edge of the grid so far that `pk` sits on, around pk: each new
    omega with the caps next to pk's and the new caps, each new cap with the omegas next to
    pk's and the new ones."""
    ws, cs = sorted({c[0] for c in cells}), sorted({c[1] for c in cells})
    w0, c0, rest = pk[0], pk[1], tuple(pk[2:])
    new_w = ([w for w in OMEGA_UP if w > ws[-1]] if w0 == ws[-1] else []) + \
            ([w for w in OMEGA_DOWN if w < ws[0]] if w0 == ws[0] else [])
    new_c = ([c for c in CAP_UP if c > cs[-1]] if c0 == cs[-1] else []) + \
            ([c for c in CAP_DOWN if c < cs[0]] if c0 == cs[0] else [])
    out = {(w, c) + rest for w in new_w for c in _near(cs, c0) + new_c}
    out |= {(w, c) + rest for c in new_c for w in _near(ws, w0) + new_w}
    return [c for c in sorted(out) if c not in cells]


def _records(recs, lib, fam, lev, cells, band):
    return {c: recs.get(key(lib, fam, lev, c, band)) for c in cells}


def _pick_over(recs, lib, fam, lev, cells):
    """Rank band -> the 2 best -> screen band -> the best; None if a record is missing."""
    rank = _records(recs, lib, fam, lev, cells, "rank")
    if any(v is None for v in rank.values()):
        return None
    short = pick({c: statistics.fmean(v["exact8"]) for c, v in rank.items()},
                 top=SHORTLIST, order=cells.index)
    screen = _records(recs, lib, fam, lev, short, "screen")
    if any(v is None for v in screen.values()):
        return None
    return pick({c: statistics.fmean(v["exact8"]) for c, v in screen.items()},
                order=cells.index)[0]


def cells_for(recs, lib, fam, lev):
    """The grid, extended past its outer edges (`_extend`) while the cell it is extended
    around sits on one and scores below 0.995 on the rank band: for MNIST once, around the
    base grid's pick; for CIFAR-10 up to four times, first around the base grid's best on the
    rank band, then around the current pick. Grows as the records it reads arrive."""
    cells = list(GRID)
    for rnd in range(1 if lib == "mnist14" else 4):
        rank = _records(recs, lib, fam, lev, cells, "rank")
        if any(v is None for v in rank.values()):
            return cells
        means = {c: statistics.fmean(v["exact8"]) for c, v in rank.items()}
        pk = (pick(means, order=cells.index)[0] if rnd == 0 and lib == "cifar16"
              else _pick_over(recs, lib, fam, lev, cells))
        if pk is None or means[pk] >= 0.995:
            return cells
        new = _extend(cells, pk)
        if not new:
            return cells
        cells = cells + new
    return cells


def select(recs, lib, fam, lev):
    """(the pick, the jobs still needed) for one context; the pick is None while jobs are
    needed. A job is (library, family, level, cell, band)."""
    cells = cells_for(recs, lib, fam, lev)
    rank = _records(recs, lib, fam, lev, cells, "rank")
    need = [c for c, v in rank.items() if v is None]
    if need:
        return None, [(lib, fam, lev, c, "rank") for c in need]
    short = pick({c: statistics.fmean(v["exact8"]) for c, v in rank.items()},
                 top=SHORTLIST, order=cells.index)
    need = [c for c, v in _records(recs, lib, fam, lev, short, "screen").items() if v is None]
    if need:
        return None, [(lib, fam, lev, c, "screen") for c in need]
    return _pick_over(recs, lib, fam, lev, cells), []


# ---------------------------------------------------------------------- evaluation

def _per_draw(values, sizes):
    out, i = [], 0
    for n in sizes:
        out.append(float(values[i:i + n].to(DT).mean()))
        i += n
    return out


def evaluate(lib, fam, lev, cell, band):
    """One (context, cell, band) record: MNIST through CW one draw at a time, CIFAR-10
    through RCW with the whole band in one batch. 'report_x3' re-runs the first 5 report
    draws with phase 2 at least 3x as long as the plain run took."""
    cues, sizes = band_cues(lib, fam, lev, band)
    cw = memory(lib, cell)
    ph = cw.protocol()
    m = {}
    if lib.name == "mnist14":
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
    keep = band in ("report", "report_x3") or (lib.name == "mnist14" and band == "screen")
    m["exact_cues"] = sc["exact8"].tolist() if keep else None
    m["draws"] = len(sizes)
    m["params"] = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in cw.params.items()}
    return dict(key=key(lib.name, fam, lev, cell, band), ver=VER, stage=KEY_STAGE[lib.name],
                lib=lib.name, family=fam, level=lev, method="CW", cell=list(cell), band=band,
                **m)


def draw0(lib, fam, lev, cell, mask_dtype=DT):
    """The first report draw (seed 12200, 100 cues) through the engine of the context's
    records. Returns (cues, x, z, z after phase 1, phase-2 steps, memory)."""
    c = corrupt(lib, fam, lev, seed=BANDS["report"][0], mask_dtype=mask_dtype)
    cw = memory(lib, cell)
    if lib.name == "mnist14":
        x, z = cw.retrieve(c.x, **cw.protocol())
        return c, x, z, cw.z1, cw.steps2, cw
    red = RCW(cw)
    x, z, st = red.retrieve(c.x, [len(c.src)], **cw.protocol())
    return c, x, z, red.z1, st[0], cw
