#!/usr/bin/env python
"""Appendix A: the trap sheaf -- its critical points, tab:trap-optimizers, and the claims around it.

    python scripts/trap.py [outcomes] [refine] [constants]       (default: all three)

    outcomes   the four flows of tab:trap-optimizers from the seven starts, 20000 steps each:
               which starts reach the global section (0, 1), how close the last iterate is to
               its limit, the largest coordinate reached, and how many iterates land exactly
               on a kink line; plus the energies of the three generalized critical points
    refine     the same outcomes with Delta t divided by r = 4 and 10 at fixed kappa, c1, c2:
               eta -> eta / r, 1 - beta -> (1 - beta) / r, 1 - beta2 -> (1 - beta2) / r, and
               r times the steps, so the total integration time is unchanged
    constants  c1 / kappa for Momentum (underdamped below 16) and c2 / c1 for Adam (the
               mechanical energy decreases for c2 / c1 <= 4)

Every stage asserts the paper's statement and exits 1 if it does not hold. It trains nothing
that needs recording: the whole script runs in about ten minutes on one core.
"""

from __future__ import annotations

import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                       # noqa: E402
import torch                             # noqa: E402

from sheaf import infer                  # noqa: E402
from support import toy                  # noqa: E402

STEPS = 20000
# tab:trap-optimizers in the paper's form: (optimizer, eta, beta1 or beta, beta2, eps)
TABLE = {"heat flow": ("gd", 0.03, None, None, None),
         "Momentum": ("momentum", 0.065, 0.9, None, None),
         "RMSProp": ("rmsprop", 0.012, None, 0.999, 1e-8),
         "Adam": ("adam_nobc", 0.03, 0.9, 0.999, 1e-8)}
REACHES = {"heat flow": 2, "Momentum": 7, "RMSProp": 2, "Adam": 7}
# the exact settings the figures use (PyTorch's momentum step lr = eta (1 - beta))
FIGURE = {"heat flow": dict(optimizer="gd", lr=0.03),
          "Momentum": dict(optimizer="momentum", lr=0.0065, momentum=0.9),
          "RMSProp": dict(optimizer="rmsprop", lr=0.012, alpha=0.999, eps=1e-8),
          "Adam": dict(optimizer="adam_nobc", lr=0.03, betas=(0.9, 0.999), eps=1e-8)}


def settings(name, r):
    """infer's settings for Delta t / r at fixed kappa, c1, c2 (r = 1: the figure's)."""
    if r == 1:
        return FIGURE[name]
    opt, eta, b1, b2, eps = TABLE[name]
    eta, b1 = eta / r, None if b1 is None else 1 - (1 - b1) / r
    b2 = None if b2 is None else 1 - (1 - b2) / r
    if opt == "gd":
        return dict(optimizer="gd", lr=eta)
    if opt == "momentum":
        return dict(optimizer="momentum", lr=eta * (1 - b1), momentum=b1)
    if opt == "rmsprop":
        return dict(optimizer="rmsprop", lr=eta, alpha=b2, eps=eps)
    return dict(optimizer="adam_nobc", lr=eta, betas=(b1, b2), eps=eps)


def pattern(ends):
    return "".join("G" if toy.reaches_section(np.array([e])) else "T" for e in ends)


def outcomes():
    sheaf = toy.trap_sheaf()
    ok = True
    V = toy.energy(sheaf, [(0, 1), (0, 0), (0, 1 / 12)])
    print(f"generalized critical points: V(0, 1) = {V[0]:.3g} (global section), "
          f"V(0, 0) = {V[1]:.6f} (the trap), V(0, 1/12) = 0.045 + {V[2] - 0.045:.6f} "
          f"(the saddle; 1/72 = {1 / 72:.6f})")
    ok &= abs(V[0]) < 1e-15 and abs(V[1] - 0.045) < 1e-15 and abs(V[2] - 0.045 - 1 / 72) < 1e-14
    ku, kv = toy.TRAP_KINKS[0][1], toy.TRAP_KINKS[1][1]
    print(f"\n{'flow':10s} {'starts (-1,1) (1,1) (-1,0) (1,0) (-1,-1) (1,-1) (0,-1)':>56s}  "
          f"reaches  |last - limit|  max |x|  on a kink")
    for name in TABLE:
        t0 = time.time()
        runs = toy.flow(sheaf, toy.TRAP_STARTS, STEPS, **FIGURE[name])     # (T, 7, 2)
        pat = pattern(runs[-1])
        lims = [toy.GLOBAL_SECTION if c == "G" else toy.TRAP_MIN for c in pat]
        dist = max(np.linalg.norm(runs[-1, b] - lims[b]) for b in range(len(pat)))
        kinks = int(np.isin(runs[..., 0], (-ku, ku)).sum() + np.isin(runs[..., 1], (-kv, kv)).sum())
        print(f"{name:10s} {pattern(runs[-1]):>56s}  {pat.count('G')} of 7  {dist:13.2e}  "
              f"{np.abs(runs).max():7.4f}  {kinks:9d}   ({time.time() - t0:.0f}s)")
        ok &= pat.count("G") == REACHES[name] and kinks == 0 and np.abs(runs).max() < toy.LIM
        if REACHES[name] == 2:          # only the two starts above the trap's cell
            ok &= pat == "GGTTTTT"
    print("\noutcomes:", "as tab:trap-optimizers" if ok else "DIFFER from tab:trap-optimizers")
    return ok


def refine():
    sheaf = toy.trap_sheaf()
    x0 = toy.points(toy.TRAP_STARTS)
    want = {}
    ok = True
    for r in (1, 4, 10):
        for name in TABLE:
            t0 = time.time()
            end = infer(sheaf, x0, steps=STEPS * r, **settings(name, r)).x[..., 0].numpy()
            pat = pattern(end)
            want.setdefault(name, pat)
            same = pat == want[name]
            ok &= same
            print(f"Delta t / {r:2d}  {name:10s} {pat}  {'same' if same else 'CHANGED'}"
                  f"   ({time.time() - t0:.0f}s)")
    print("refine:", "every outcome unchanged" if ok else "an outcome CHANGED")
    return ok


def constants():
    """With beta = 1 - c1 dt, beta2 = 1 - c2 dt and eta = kappa dt, the ratios below do not
    depend on dt."""
    _, eta, b1, _, _ = TABLE["Momentum"]
    momentum = (1 - b1) / eta
    _, _, a1, a2, _ = TABLE["Adam"]
    adam = (1 - a2) / (1 - a1)
    print(f"Momentum: c1 / kappa = {momentum:.3f} (underdamped in x_u below 16)")
    print(f"Adam: c2 / c1 = {adam:.3f} (mechanical energy decreases for c2 / c1 <= 4)")
    return round(momentum, 2) == 1.54 and abs(adam - 0.01) < 1e-12


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("stages", nargs="*", choices=("outcomes", "refine", "constants"),
                    default=None, help="default: all three")
    stages = ap.parse_args(argv).stages or ["outcomes", "refine", "constants"]
    torch.set_num_threads(1)
    ok = True
    for stage in stages:
        print(f"\n=== {stage}")
        ok &= {"outcomes": outcomes, "refine": refine, "constants": constants}[stage]()
    print("\nALL CLAIMS HOLD" if ok else "\nA CLAIM FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
