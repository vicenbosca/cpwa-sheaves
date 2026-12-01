"""The selection of the anchor constants omega and c of the digit memory (Appendix E.2).

The grid: kappa = omega / s in {0.125, 0.175, 0.25, 0.35, 0.5, 0.7, 1.0} (omega = 0.75 ... 6,
s = 6) times c in {0.2, 0.25, 0.3, 0.35, 0.42}; lambda = 0.05 and zeta = 10 are fixed. A
cell is scored by the heat-flow protocol (gd at lr 0.02, 2000 steps with the pixels
pinned, then 2000 with every vertex free) on 100 cues per draw at 4, 7 and 10 flipped
pixels, cues from patterns.flip_cues with seed 100000 + draw.

    rank     every cell on draws 59000-59004
    shortlist  the six best cells by mean recall over the rank band's three levels, among
             those whose certified share (exactly one |z_k| > c and the read-out is that
             pattern) is at least 0.8 at 4 and at 7 flips
    screen   the shortlist on draws 59100-59129; on the first ten of these draws, phase 2
             is then run 10x longer (18000 more gd steps) and the share of read-outs that
             change is recorded
    rule     a cell is valid when at least 85% of its screen cues at 4 and at 7 flips end
             with exactly one |z_k| > c, and at most 1% of read-outs change under the
             10x continuation at 4, 7 and 10 flips (worst draw); the pick is the valid cell
             with the most screen cues recalled over the three levels

"Exactly one |z_k| > c" is 1 - commit0 - commit2 per record (the shares with none, and with
two or more, coordinates past the cap), counted as round(100 x share) per record so no
float sum decides a threshold. A record also stores the step-size bounds of the flow and is
marked unstable, without a run, when the step exceeds them.
"""

from __future__ import annotations

import time

import torch

from . import engine, patterns

DT = torch.float64
S, LAM, ZETA = 6.0, 0.05, 10.0
GRID = dict(kappa=(0.125, 0.175, 0.25, 0.35, 0.5, 0.7, 1.0),
            capf=(0.2, 0.25, 0.3, 0.35, 0.42))
LEVELS = (4, 7, 10)
B = 100
BANDS = {"rank": tuple(range(59000, 59005)), "screen": tuple(range(59100, 59130))}
HEAT = dict(optimizer="gd", lr=0.02, steps=2000)
CONT = 10                       # phase 2 continued to 10x its length
CONT_DRAWS = 10                 # ... on the first ten draws of the screen band
SHORTLIST, RANK_CERT = 6, 0.8
FLOOR, CHANGED_MAX = 0.85, 0.01
VER = 2
COMPARE = ("recall", "stored", "other", "cert", "absx", "zmax", "zneg", "commit0", "commit2",
           "L_code", "L_joint", "cert_cont", "recall_cont", "changed", "unstable")


def key(job):
    f = [f"v{job['ver']}", job["mem"], job["arm"], f"kap{job['kappa']:.6g}",
         f"cap{job.get('capf', 0):.6g}", f"k{job['k']}", f"d{job['draw']}",
         f"cont{int(job['cont'])}"]
    return "|".join(f)


def cells():
    return [dict(kappa=k, capf=c) for k in GRID["kappa"] for c in GRID["capf"]]


def job(cell, k, draw, band):
    cont = band != "rank" and draw in BANDS[band][:CONT_DRAWS]
    return dict(mem="central", arm="capwall", k=k, draw=draw, band=band, cont=cont, ver=VER,
                **cell)


def memory(cell, X):
    """The central unit with anchors kappa sum min(|h|, c s) and zeta / 2 ||relu(-z)||^2."""
    anchors = (engine.capped(cell["kappa"], cell["capf"] * S), engine.wall(ZETA))
    return engine.Memory(X, engine.onehot_decoder(X), anchors, lam=LAM, s=S)


def step_bounds(mem):
    """(code curvature, joint curvature) of the quadratic parts: gd on the code is stable
    for lr < 2 / L_code, gd on everything for lr < 2 / L_joint. Kinks add none."""
    A = mem.decoder.A
    g2, s = mem.gamma ** 2, mem.s
    lam_max = float(torch.linalg.eigvalsh(A.T @ A).max()) if A.shape[1] < A.shape[0] \
        else float(torch.linalg.eigvalsh(A @ A.T).max())
    extra = 0.0
    for a in mem.anchors:
        if a.kind == "wall":
            extra += a.weight / s ** 2
    code = g2 * lam_max / s ** 2 + extra
    return code, g2 + mem.lam ** 2 + code


def outcomes(bits, X, src):
    """Per cue: 'correct' (the source), 'stored' (another stored pattern, or any
    complement), 'other'. Three (B,) boolean tensors."""
    n = X.shape[1]
    o = bits @ X.T
    rows = torch.arange(len(src))
    correct = o[rows, src] == n
    stored = (o.abs() == n).any(1) & ~correct
    return correct, stored, ~(correct | stored)


def committed(z, thr):
    """How many coordinates of the hub value are past `thr` in magnitude, per cue."""
    return (z.abs() > thr).sum(1)


def certified(bits, z, X, thr):
    """Exactly one coordinate past `thr`, and the read-out is its pattern with its sign."""
    n = X.shape[1]
    one = committed(z, thr) == 1
    mu = z.abs().argmax(1)
    sign = torch.sign(z[torch.arange(len(mu)), mu])
    match = (bits * X[mu]).sum(1) * sign == n
    return one & match


def run_one(j):
    """One cell, one level, one draw: the record the rank and screen stages store."""
    torch.set_num_threads(1)
    t0 = time.time()
    X = patterns.digits()
    cues, src = patterns.flip_cues(X, j["k"], B, seed=100000 + j["draw"])
    mem = memory(j, X)
    rec = dict(j, key=key(j))
    code_L, joint_L = step_bounds(mem)
    lr = HEAT["lr"]
    rec.update(L_code=code_L, L_joint=joint_L)
    if lr * joint_L >= 2.0 or lr * code_L >= 2 * 1.9:
        rec.update(recall=None, unstable=True, seconds=time.time() - t0)
        return rec
    r = engine.retrieve(mem, cues, phase1=HEAT, phase2=HEAT)
    ok, st, ot = outcomes(r.bits, X, src)
    z = r.z
    thr = j["capf"] * S
    cert = certified(r.bits, z, X, thr)
    rec.update(recall=float(ok.double().mean()), stored=float(st.double().mean()),
               other=float(ot.double().mean()), cert=float(cert.double().mean()),
               absx=float(r.x.abs().mean()),
               zmax=float(z.abs().max(1).values.mean() / S),
               zneg=float((-z).clamp_min(0).max(1).values.mean() / S),
               commit0=float((committed(z, thr) == 0).double().mean()),
               commit2=float((committed(z, thr) >= 2).double().mean()))
    if j["cont"]:
        x2, z2 = engine.continue_flow(mem, r.x, r.z, lr=HEAT["lr"],
                                      steps=(CONT - 1) * HEAT["steps"])
        bits2 = engine.read(x2)
        rec.update(cert_cont=float(certified(bits2, z2, X, thr).double().mean()))
        ok2, _, _ = outcomes(bits2, X, src)
        rec.update(recall_cont=float(ok2.double().mean()),
                   changed=float((bits2 != r.bits).any(1).double().mean()))
    rec.update(seconds=time.time() - t0)
    return rec


# ------------------------------------------------------------------------------ the rule

def _mean(v):
    return sum(v) / len(v) if v else float("nan")


def summary(have, cell, band):
    """Per level: mean recall and certified share, worst changed; None if incomplete."""
    out = {}
    for k in LEVELS:
        recs = [have.get(key(job(cell, k, d, band))) for d in BANDS[band]]
        recs = [r for r in recs if r is not None]
        if not recs or any(r.get("unstable") for r in recs):
            return None
        ch = [r["changed"] for r in recs if "changed" in r]
        out[k] = dict(recall=_mean([r["recall"] for r in recs]),
                      cert=_mean([r["cert"] for r in recs]),
                      changed=max(ch) if ch else None, n=len(recs))
    return out


def ranked(have, band):
    """(mean recall over the three levels, cell, summary), best first, over the grid."""
    rows = []
    for cell in cells():
        s = summary(have, cell, band)
        if s is not None:
            rows.append((_mean([s[k]["recall"] for k in LEVELS]), cell, s))
    return sorted(rows, key=lambda r: -r[0])


def shortlist(have):
    """The best rank-band cells whose certified share is at least RANK_CERT at 4 and 7."""
    return [cell for _, cell, s in ranked(have, "rank")
            if s[4]["cert"] >= RANK_CERT and s[7]["cert"] >= RANK_CERT][:SHORTLIST]


def counts(have, cell, band):
    """Per level: cues recalled, certified, with exactly one |z_k| > c, worst changed."""
    out = {}
    for k in LEVELS:
        recs = [have.get(key(job(cell, k, d, band))) for d in BANDS[band]]
        if any(r is None for r in recs):
            return None
        one = sum(B - round(B * r["commit0"]) - round(B * r["commit2"]) for r in recs)
        cert = sum(round(B * r["cert"]) for r in recs)
        ch = [r["changed"] for r in recs if "changed" in r]
        out[k] = dict(n=B * len(recs), recall=sum(round(B * r["recall"]) for r in recs),
                      cert=cert, one=one, changed=max(ch) if ch else None)
    out["score"] = sum(out[k]["recall"] for k in LEVELS)
    return out


def judge(have, short):
    """The rule on the screen band: ([{cell, counts, valid, why}], pick or None)."""
    rows, valid = [], []
    for cell in short:
        c = counts(have, cell, "screen")
        why = []
        if c is None:
            why.append("not run on the screen band")
        else:
            for k in (4, 7):
                if c[k]["one"] < FLOOR * c[k]["n"]:
                    why.append(f"exactly one past the cap {c[k]['one']}/{c[k]['n']} < "
                               f"{FLOOR} at {k} flips")
            for k in LEVELS:
                if c[k]["changed"] is None or c[k]["changed"] > CHANGED_MAX:
                    why.append(f"changed {c[k]['changed']} > {CHANGED_MAX} at {k} flips")
        rows.append(dict(cell=cell, counts=c, valid=not why, why=why))
        if not why:
            valid.append((c["score"], cell))
    pick = max(valid, key=lambda v: v[0])[1] if valid else None
    return rows, pick
