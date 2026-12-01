"""Capacity of the central-unit sheaf on random libraries (Appendix E.4).

    library        P random +-1 patterns of length N = 25, no two equal or complementary,
                   library seed = draw; cues: 100 per draw, 5 pixels flipped (flip_cues, seed
                   100000 + draw)
    the flow       heat flow from (x^0, 0): 2000 gd steps on the hub with the pixels pinned,
                   then 2000 on every vertex but the anchors; lr 0.02 on the pixels and on
                   h = 6 z; read-out sgn x with sgn 0 = +1, exact recall
    the 10x check  phase 2 carried on for 18 000 more gd steps (exact: gd keeps no state);
                   a read-out "changes" if any pixel's sign differs from the end of phase 2

SELECTION of (omega, c) for each P in 16, 32, ..., 1024, as the code applies it:
    grid           omega in {0.75, 1.05, 1.5, 2.1, 3, 4.2, 6}, c in {0.2, 0.25, 0.3, 0.35,
                   0.42}, each cell run on the 5 selection draws 59000-59004 (zeta 10,
                   lambda 0.05)
    eligible       every run stable (lr L_code < 2 and lr L_joint < 2, closed-form curvature
                   of the quadratic parts) and finite, and a mean recall over the 5 draws > 0
    order          by mean recall, best first; ties to the smaller omega, then the smaller c
    valid          the 10x check on the SAME 5 draws: every run finite, and on the worst
                   draw at most `cap` of the 100 read-outs change
    pick           the first valid cell in that order (validity checked lazily, in order)
    one extension  if the pick sits on an edge of either axis, one rung is added beyond it
                   (omega by the grid's own end ratio, c to 0.15 below or 0.49 above), across
                   every value of the other axis, and the rule is applied again on the union;
                   this is done once per pass
    two passes     the rule ran first with cap 1, then with cap 5 (at large P no cell met cap
                   1), the second pass starting from the first pass's extended ladders: its
                   round 0 ranks that union and its extension is added to it
Each pick is then run once on the held-out draws 59200-59229, with the 10x check.

BASELINES. The Hebbian and projection rules (zeroed diagonal) on the same libraries and
cues, one asynchronous descent per cue (patterns.settle, at most 300 sweeps), unit order
seeded 300000 + draw, one generator per (rule, P, draw).

BOUNDEDNESS. Whether 0 lies in conv{xi^k}, decided exactly by Lawson-Hanson NNLS with a
certificate either way (convex weights with |Xi^T l| ~ 1e-15, or a w with
min_k <xi^k, w> > 0); and, on two held-out draws per P > N, the largest |z_k|, sum_k |z_k|
and |x_i| reached over every step of both phases.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from . import engine, patterns

DT = torch.float64
N, K = 25, 5
PS = (16, 32, 64, 128, 256, 512, 1024)
S, LAM, ZETA = 6.0, 0.05, 10.0
LR, STEPS, CONT = 0.02, 2000, 10
COLLAPSE = 1e-3
B = 100
LIB_SEED, CUE_SEED, CLASSICAL_SEED = 0, 100000, 300000
SELECT = tuple(range(59000, 59005))
HELDOUT = tuple(range(59200, 59230))
OMEGA = (0.75, 1.05, 1.5, 2.1, 3.0, 4.2, 6.0)
CAP = (0.2, 0.25, 0.3, 0.35, 0.42)
CHANGED_MAX = 5
VER = 1
RULES = ("projection", "hebbian")
HULL_PS = (32, 64, 128, 256, 512, 1024)
TRAJ_DRAWS = HELDOUT[:2]


# ------------------------------------------------------------------ libraries and cues

def random_library(P, n, seed):
    """P random +-1 patterns of length n as (P, n), no two equal or complementary."""
    if P > 2 ** (n - 1):
        raise ValueError(f"only {2 ** (n - 1)} patterns of length {n} are pairwise "
                         f"distinct up to sign, asked for {P}")
    rng = np.random.default_rng(seed)
    seen, rows = set(), []
    while len(rows) < P:
        for r in rng.choice(np.array([-1, 1], dtype=np.int8), size=(2 * (P - len(rows)) + 8, n)):
            key = (r * r[0]).tobytes()          # a pattern and its complement share a key
            if key in seen:
                continue
            seen.add(key)
            rows.append(r)
            if len(rows) == P:
                break
    return torch.tensor(np.array(rows), dtype=DT)


def library(P, draw):
    return random_library(P, N, seed=LIB_SEED + draw)


def cues(X, draw):
    return patterns.flip_cues(X, K, B, seed=CUE_SEED + draw)


def memory(X, omega, c):
    """The central unit with cap omega min(|z|, c) and the wall zeta = 10."""
    return engine.central(X, lam=LAM, omega=omega, cap=c, zeta=ZETA, s=S)


def step_bounds(mem):
    """(code curvature, joint curvature) of the quadratic parts: gd on the hub alone is
    stable for lr < 2 / L_code, gd on everything for lr < 2 / L_joint. The kinks add none;
    the wall adds zeta / s^2."""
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


# ------------------------------------------------------------------------------ runs

def key(j):
    """Resume key: every field that changes the measurement."""
    return "|".join([f"v{j['ver']}", f"N{j['N']}", f"k{j['k']}", f"P{j['P']}", j["arm"],
                     f"om{j['omega']:.6g}", f"c{j.get('c', 0):.6g}", f"nu{j.get('nu', 0):.6g}",
                     f"d{j['draw']}", f"cont{int(j['cont'])}", f"npz{int(j.get('npz', False))}"])


def job(P, cell, draw, *, cont, cues_out=False):
    """One (cell, draw). `cues_out` keeps the per-cue arrays (the held-out runs)."""
    j = dict(ver=VER, N=N, k=K, P=P, arm="capwall", draw=draw, cont=bool(cont),
             npz=bool(cues_out), omega=float(cell["omega"]), c=float(cell["c"]), nu=0.0)
    j["key"] = key(j)
    return j


def heat(mem, x0, h0):
    """The heat-flow protocol from (x0, h0): (x, h) at the end of phase 2."""
    with torch.no_grad():
        x, h = engine.phase(mem, x0.clone(), h0.clone(), free_x=False, optimizer="gd",
                            lr=LR, steps=STEPS)
        x, h = engine.phase(mem, x, h, free_x=True, optimizer="gd", lr=LR, steps=STEPS)
    return x, h


def committed(mem, z, src, c):
    """Exactly one |z_k| > c, and it is the source's coordinate."""
    past = z.abs() > c
    want = mem.decoder.codes[src] > 0.5
    return (past.sum(1) == 1) & (past == want).all(1)


def hits(bits, X, src):
    return (bits == X[src]).all(1)


def run_one(j):
    """100 cues through the heat-flow protocol; with cont, phase 2 carried to 10x. With
    npz, the per-cue arrays are kept in the record under "cues"."""
    torch.set_num_threads(1)
    t0 = time.time()
    X = library(j["P"], j["draw"])
    q, src = cues(X, j["draw"])
    mem = memory(X, j["omega"], j["c"])
    rec = dict(j)
    code_b, joint_b = step_bounds(mem)
    code_l, joint_l = LR * code_b, LR * joint_b
    rec.update(lrL_code=code_l, lrL_joint=joint_l)
    if code_l >= 2 or joint_l >= 2:
        rec.update(unstable=True, finite=None, seconds=time.time() - t0)
        return rec
    x, h = heat(mem, q, torch.zeros(len(q), mem.d, dtype=DT))
    finite = bool(torch.isfinite(x).all() and torch.isfinite(h).all())
    z = h / S
    bits = engine.read(x)
    hit = hits(bits, X, src)
    zmax = z.abs().max(1).values
    rec.update(unstable=False, finite=finite, recall=float(hit.double().mean()),
               zmax_median=float(zmax.median()), absx=float(x.abs().mean()),
               zneg=float((-z).clamp_min(0).max(1).values.mean()),
               collapsed=float((z.abs() < COLLAPSE).all(1).double().mean()))
    com = committed(mem, z, src, j["c"])
    rec.update(committed=float(com.double().mean()),
               committed_readout=float((com & hit).double().mean()))
    changed = None
    if j["cont"]:
        x2, h2 = engine.continue_flow(mem, x.clone(), h.clone(), lr=LR, steps=(CONT - 1) * STEPS)
        bits2 = engine.read(x2)
        changed = (bits2 != bits).any(1)
        rec.update(changed=float(changed.double().mean()), changed_n=int(changed.sum()),
                   recall_cont=float(hits(bits2, X, src).double().mean()),
                   finite_cont=bool(torch.isfinite(x2).all() and torch.isfinite(h2).all()))
    if j["npz"]:
        ref = patterns.references(X, q, src, K)
        rec.update(nn=float(ref["nn"].mean()), map=float(ref["map"].mean()),
                   nn_strict=float(ref["nn_strict"].double().mean()))
        rec["cues"] = dict(
            src=src.tolist(), hit=hit.tolist(), zmax=zmax.tolist(),
            absx=x.abs().mean(1).tolist(), nn=ref["nn"].tolist(), map=ref["map"].tolist(),
            collapsed=(z.abs() < COLLAPSE).all(1).tolist(), committed=com.tolist(),
            changed=changed.tolist())
    rec.update(seconds=time.time() - t0)
    return rec


# ------------------------------------------------------------------------- selection

def cells_of(lad):
    return [{"omega": o, "c": c} for o in lad["omega"] for c in lad["c"]]


def extend_value(axis, ladder, side):
    """One rung beyond the ladder's edge: omega by the ladder's own end ratio, c to 0.15 or
    0.49."""
    lo, hi = min(ladder), max(ladder)
    s = sorted(ladder)
    if axis == "omega":
        r = s[1] / s[0] if side < 0 else s[-1] / s[-2]
        v = lo / r if side < 0 else hi * r
    else:
        v = 0.15 if side < 0 else 0.49
    return float(f"{v:.6g}")


BASE = {"omega": OMEGA, "c": CAP}


def ladders(ext):
    out = {a: list(BASE[a]) for a in ("omega", "c")}
    for a, v in ext.items():
        out[a] = sorted(set(out[a]) | set(v))
    return out


def summary(have, P, cell):
    """(mean recall over the selection draws or None, status) for one cell."""
    rank = [have.get(job(P, cell, d, cont=False)["key"]) for d in SELECT]
    if any(r is None for r in rank):
        return None, "missing"
    if any(r["unstable"] for r in rank):
        return None, "unstable"
    if not all(r["finite"] for r in rank):
        return None, "nonfinite"
    return sum(r["recall"] for r in rank) / len(rank), "ok"


def order(have, P, cells):
    """Eligible cells, best mean recall first; ties to the smaller omega, then c."""
    rows = []
    for cell in cells:
        m, st = summary(have, P, cell)
        if st == "ok" and m > 0:
            rows.append((-m, cell["omega"], cell["c"], cell, m))
    rows.sort(key=lambda r: r[:3])
    return [(r[3], r[4]) for r in rows]


def validity(have, P, cell, cmax):
    """None (not checked yet), or (valid, worst changed count) under the cap `cmax`."""
    recs = [have.get(job(P, cell, d, cont=True)["key"]) for d in SELECT]
    if any(r is None for r in recs):
        return None
    if any(r["unstable"] or not r["finite"] or not r["finite_cont"] for r in recs):
        return False, None
    worst = max(r["changed_n"] for r in recs)
    return worst <= cmax, worst


def pick(have, P, cells, cmax):
    """(pick or None, [(cell, mean, validity)] in the order examined, done?)."""
    examined = []
    for cell, m in order(have, P, cells):
        v = validity(have, P, cell, cmax)
        examined.append((cell, m, v))
        if v is None:
            return None, examined, False
        if v[0]:
            return cell, examined, True
    return None, examined, True


def on_edge(lad, cell):
    out = []
    for a, vals in lad.items():
        if len(vals) > 1 and cell[a] == min(vals):
            out.append((a, -1))
        if len(vals) > 1 and cell[a] == max(vals):
            out.append((a, +1))
    return out


def extend(have, P, ext0, cmax):
    """The ladder extension one pass of the rule makes: the pick on the ladder `ext0` gives,
    and one rung beyond the base grid on every edge it sits on. Returns (new ext, done)."""
    ext = {a: list(v) for a, v in ext0.items()}
    lad = ladders(ext0)
    p, _, done = pick(have, P, cells_of(lad), cmax)
    if p is None or not done:
        return ext, done
    for axis, side in on_edge(lad, p):
        new = extend_value(axis, BASE[axis], side)
        cur = ext.setdefault(axis, [])
        if new not in cur:
            cur.append(new)
    return ext, done


# The rule was applied in two passes: first with a validity cap of 1 changed read-out of
# 100, then -- because at large P no cell met it -- again with the cap of 5, starting from
# the first pass's extended ladders (its round 0 runs on that union, its one extension is
# added to it). PASSES lists the caps in that order.
PASSES = (1, CHANGED_MAX)


def history(have, P):
    """[(cap, ladder extensions after the pass)] for the two passes."""
    out, ext = [], {}
    for cmax in PASSES:
        ext, _ = extend(have, P, ext, cmax)
        out.append((cmax, ext))
    return out


def picked(have, P, ext, cmax):
    """The pick on the ladder `ext` gives under the cap `cmax`, in the shipped format."""
    lad = ladders(ext)
    p, examined, done = pick(have, P, cells_of(lad), cmax)
    return dict(ctx="n25", N=N, k=K, P=P, arm="capwall", pick=p, done=done,
                edge=[list(e) for e in on_edge(lad, p)] if p else None, extended=ext,
                examined=[dict(cell=c, mean=m, valid=None if v is None else v[0],
                               changed=None if v is None else v[1]) for c, m, v in examined],
                n_cells=len(cells_of(lad)))


def final(have, P):
    """The pick for P: both passes, then the pick on the final ladder under the cap of 5."""
    return picked(have, P, history(have, P)[-1][1], CHANGED_MAX)


def todo(have, P, ext, cmax, lookahead=2):
    """The jobs one round of the rule needs next on the ladder `ext` gives: the rank runs of
    every cell, then the 10x runs of the next `lookahead` unchecked cells in order."""
    lad = ladders(ext)
    cells = cells_of(lad)
    rank = [job(P, c, d, cont=False) for c in cells for d in SELECT]
    rank = [j for j in rank if j["key"] not in have]
    if rank:
        return rank
    p, examined, done = pick(have, P, cells, cmax)
    if done:
        return []
    cands = [c for c, _ in order(have, P, cells)
             if validity(have, P, c, cmax) is None][:lookahead]
    return [job(P, c, d, cont=True) for c in cands for d in SELECT]


# ---------------------------------------------------------------------------- tables

def spread(v):
    v = np.asarray(v, float)
    return dict(mean=float(v.mean()), p10=float(np.percentile(v, 10)),
                p90=float(np.percentile(v, 90)), n=int(len(v)))


def sign_test(diffs):
    from .. import harness as H
    p, pos, neg = H.sign_test(list(diffs))
    return dict(mean=float(np.mean(diffs)), wins=int(pos), losses=int(neg),
                ties=int(len(diffs) - pos - neg), p=float(p))


def summarise(recs):
    """One pick's held-out row from its 30 records (with per-cue arrays)."""
    cat = lambda f: np.concatenate([np.asarray(r["cues"][f]) for r in recs])   # noqa: E731
    return dict(
        recall=spread([r["recall"] for r in recs]),
        nn=spread([r["nn"] for r in recs]),
        map=spread([r["map"] for r in recs]),
        changed=float(cat("changed").mean()),
        changed_worst_draw=int(max(r["changed_n"] for r in recs)),
        zmax_median=float(np.median(cat("zmax"))),
        absx_mean=float(cat("absx").mean()),
        collapsed=float(cat("collapsed").mean()),
        finite=bool(all(r["finite"] and r["finite_cont"] for r in recs)),
        lrL_code_max=float(max(r["lrL_code"] for r in recs)),
        per_draw=dict(recall=[r["recall"] for r in recs], nn=[r["nn"] for r in recs],
                      map=[r["map"] for r in recs]),
        seconds=float(sum(r["seconds"] for r in recs)),
        committed=spread([np.mean(r["cues"]["committed"]) for r in recs]),
        committed_readout=float(np.mean([r["committed_readout"] for r in recs])))


def p_c(Ps, recall):
    """(largest P with recall >= 0.5, P at 0.5 by linear interpolation in log2 P between the
    bracketing points; None when no bracket)."""
    above = [P for P, r in zip(Ps, recall) if r >= 0.5]
    if not above:
        return None, None
    last = max(above)
    i = list(Ps).index(last)
    if i + 1 >= len(Ps) or recall[i + 1] >= 0.5:
        return last, None
    r1, r2 = recall[i], recall[i + 1]
    l1, l2 = math.log2(Ps[i]), math.log2(Ps[i + 1])
    return last, float(2 ** (l1 + (r1 - 0.5) / (r1 - r2) * (l2 - l1)))


def capacity_summary(heldout, picks, hull_rows, traj):
    """summary.json: per-P rows of the picks, the sign test against the nearest-pattern
    decoder, P at recall 0.5, the hull counts and the trajectory bounds."""
    out = dict(cells={}, tests={}, p_c={}, threshold=N * LAM ** 2 / (1 + LAM ** 2),
               p_c_missing={})
    for P in PS:
        pk = picks[f"n25|capwall|{P}"]
        recs = [heldout[job(P, pk["pick"], d, cont=True, cues_out=True)["key"]] for d in HELDOUT]
        row = summarise(recs)
        row.update(pick=pk["pick"], edge=pk["edge"], extended=pk["extended"],
                   examined=pk["examined"], n_cells=pk["n_cells"])
        out["cells"][f"n25|capwall|{P}"] = row
        d = np.asarray(row["per_draw"]["recall"]) - np.asarray(row["per_draw"]["nn"])
        out["tests"][f"n25|{P}|capwall-nearest"] = sign_test(d)
    cells = out["cells"]
    get = lambda f: [cells[f"n25|capwall|{P}"][f]["mean"] for P in PS]   # noqa: E731
    out["p_c"]["capwall"] = p_c(PS, get("recall"))
    out["p_c_missing"]["capwall"] = []
    out["p_c"]["nearest"] = p_c(PS, get("nn"))
    out["p_c"]["map"] = p_c(PS, get("map"))
    out["hull"] = hull_rows
    out["traj"] = traj
    return out


# ------------------------------------------------------------------------- baselines

def weights(X, rule):
    return patterns.hebbian(X.numpy()) if rule == "hebbian" else patterns.projection(X.numpy())


def is_fixed(W, S_):
    """Every unit of every state satisfies settle's own test, s_i = +1 iff W[i] @ s >= 0,
    with the same per-row dot product (a matrix product would round exact zeros the other
    way)."""
    n = W.shape[0]
    return np.array([all((1.0 if W[i] @ s >= 0 else -1.0) == s[i] for i in range(n))
                     for s in S_])


def tie_share(W, S_, tol=1e-9):
    """Share of units whose field |(W s)_i| < tol at the final state."""
    return float((np.abs(S_ @ W.T) < tol).mean())


def baseline_key(rule, P, draw):
    return f"v2|{rule}|N25|k5|P{P}|d{draw}"


def baseline_one(j):
    """One (rule, P, draw): the classical network's recall and what its end states are."""
    rule, P, draw = j["rule"], j["P"], j["draw"]
    X = library(P, draw)
    q, src = cues(X, draw)
    A = X.numpy()
    W = weights(X, rule)
    S_ = patterns.classical_retrieve(X, q, rule, seed=CLASSICAL_SEED + draw).numpy()
    eq = S_ @ A.T == A.shape[1]
    neg = S_ @ A.T == -A.shape[1]
    hit = eq[np.arange(len(src)), src.numpy()]
    fixed = is_fixed(W, S_)
    rec = dict(key=baseline_key(rule, P, draw), rule=rule, N=N, k=K, P=P, draw=draw,
               recall=float(hit.mean()), stored=float(eq.any(1).mean()),
               complement=float(neg.any(1).mean()), not_fixed=int((~fixed).sum()),
               tie_units=tie_share(W, S_), all_ones=float((S_ == 1).all(1).mean()),
               max_abs_w=float(np.abs(W).max()), w_zero=bool(np.all(W == 0)))
    if rule == "projection":
        rec["rank"] = int(np.linalg.matrix_rank(A))
    return rec


def baselines_summary(recs, cells):
    """baselines_summary.json: per (rule, P) the recall spread and what the end states are,
    and the sign test of the sheaf against each rule."""
    out = dict(rows={}, tests={})
    for rule in RULES:
        for P in PS:
            rs = sorted((r for r in recs if r["rule"] == rule and r["P"] == P),
                        key=lambda r: r["draw"])
            assert [r["draw"] for r in rs] == list(HELDOUT), (rule, P)
            row = dict(recall=spread([r["recall"] for r in rs]),
                       stored=float(np.mean([r["stored"] for r in rs])),
                       complement=float(np.mean([r["complement"] for r in rs])),
                       all_ones=float(np.mean([r["all_ones"] for r in rs])),
                       not_fixed=int(sum(r["not_fixed"] for r in rs)),
                       tie_units=float(np.mean([r["tie_units"] for r in rs])),
                       max_abs_w=[float(min(r["max_abs_w"] for r in rs)),
                                  float(max(r["max_abs_w"] for r in rs))],
                       w_zero_draws=int(sum(r["w_zero"] for r in rs)),
                       per_draw=[r["recall"] for r in rs])
            if rule == "projection":
                row["rank"] = sorted({r["rank"] for r in rs})
            out["rows"][f"{rule}|{P}"] = row
            cw = cells[f"n25|capwall|{P}"]["per_draw"]["recall"]
            out["tests"][f"{rule}|{P}"] = sign_test(np.asarray(cw) - np.asarray(row["per_draw"]))
    heb = [out["rows"][f"hebbian|{P}"]["recall"]["mean"] for P in PS]
    out["hebbian_max_mean"] = float(max(heb))
    out["hebbian_plotted"] = bool(max(heb) > 0.01)
    return out


# ---------------------------------------------------------------------- boundedness

def nnls(A, b, tol=1e-12):
    """Lawson-Hanson: argmin_{x >= 0} ||A x - b||."""
    m, n = A.shape
    P = np.zeros(n, bool)
    x = np.zeros(n)
    w = A.T @ (b - A @ x)
    for _ in range(3 * n + 50):
        if P.all() or w[~P].max() <= tol:
            break
        j = int(np.argmax(np.where(P, -np.inf, w)))
        P[j] = True
        while True:
            z = np.zeros(n)
            z[P] = np.linalg.lstsq(A[:, P], b, rcond=None)[0]
            if z[P].min() > tol:
                break
            Q = P & (z <= tol)
            alpha = np.min(x[Q] / (x[Q] - z[Q]))
            x = x + alpha * (z - x)
            P &= x > tol
            x[~P] = 0.0
        x = z
        w = A.T @ (b - A @ x)
    return x


def hull(X):
    """(0 in conv{xi^k}?, certificate): |Xi^T l|_inf for the convex weights l, or
    min_k <xi^k, w> / |w| > 0 for the separating w."""
    X = np.asarray(X, dtype=np.float64)
    P, n = X.shape
    A = np.vstack([X.T, np.ones((1, P))])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    lam = nnls(A, b)
    r = b - A @ lam
    if np.linalg.norm(r) < 1e-9:
        lam = lam / lam.sum()
        return True, float(np.abs(X.T @ lam).max())
    w = -r[:n]
    margin = float((X @ w).min() / np.linalg.norm(w))
    if margin <= 0:
        raise RuntimeError("NNLS returned neither certificate")
    return False, margin


def wendel(P, n):
    """P(0 not in the hull) for P symmetric points in general position in R^n."""
    return sum(math.comb(P - 1, k) for k in range(n)) / 2 ** (P - 1)


def hull_row(P):
    flags = [hull(library(P, d).numpy()) for d in HELDOUT]
    inside = [bool(f[0]) for f in flags]
    return dict(P=P, draws=len(flags), inside=sum(inside), per_draw=inside,
                wendel=1 - wendel(P, N),
                cert_in=max((f[1] for f in flags if f[0]), default=None),
                cert_out=min((f[1] for f in flags if not f[0]), default=None))


def traj_one(j):
    """The heat flow one gd step at a time (the same run, gd keeps no state), with the
    largest |z_k|, sum_k |z_k| and |x_i| over every step of both phases."""
    torch.set_num_threads(1)
    X = library(j["P"], j["draw"])
    q, src = cues(X, j["draw"])
    mem = memory(X, j["omega"], j["c"])
    x, h = q.clone(), torch.zeros(len(q), mem.d, dtype=DT)
    zmax = z1max = 0.0
    xmax = float(x.abs().max())
    with torch.no_grad():
        for free in (False, True):
            for _ in range(STEPS):
                x, h = engine.phase(mem, x, h, free_x=free, optimizer="gd", lr=LR, steps=1)
                z = h / S
                zmax = max(zmax, float(z.abs().max()))
                z1max = max(z1max, float(z.abs().sum(1).max()))
                xmax = max(xmax, float(x.abs().max()))
    recall = float(hits(engine.read(x), X, src).double().mean())
    return dict(j, zmax=zmax, z1max=z1max, xmax=xmax, recall=recall)


def traj_job(P, cell, draw):
    j = dict(P=P, draw=draw, omega=cell["omega"], c=cell["c"])
    j["key"] = f"traj|P{P}|d{draw}|om{cell['omega']:.6g}|c{cell['c']:.6g}"
    return j


# ----------------------------------------------------------------------------- figure

BLUE, GREY, DARK, MAGENTA, ORANGE = "#1f6feb", "#57606a", "#24292f", "#b63679", "#eb6834"
ROWS = [("capwall", "central-unit sheaf", BLUE, "-", "o"),
        ("projection", "projection rule", MAGENTA, "-.", "D"),
        ("nn", "nearest pattern", GREY, "--", "s"),
        ("map", "MAP", DARK, ":", "^")]
HEBBIAN = ("hebbian", "Hebbian rule", ORANGE, (0, (5, 1.5)), "v")


def figure(summ, base, name="fig_hopfield_capacity", out=None):
    """Exact recall against P (log scale): the sheaf with its 10-90% band across draws, the
    projection rule, nearest pattern and MAP; the Hebbian rule only if it clears 0.01."""
    import matplotlib.pyplot as plt
    from .. import style
    cells = summ["cells"]
    x = np.log2(PS)

    def get(f, q="mean"):
        return np.array([cells[f"n25|capwall|{P}"][f][q] for P in PS])

    with style.hopfield():
        fig, ax = plt.subplots(figsize=(3.3, 2.6))
        fig.subplots_adjust(left=0.15, right=0.97, top=0.97, bottom=0.16)
        ax.fill_between(x, get("recall", "p10"), get("recall", "p90"), color=BLUE,
                        alpha=0.18, lw=0)
        rows = ROWS + ([HEBBIAN] if base["hebbian_plotted"] else [])
        for key_, label, colour, ls, mk in rows:
            if key_ in ("projection", "hebbian"):
                y = np.array([base["rows"][f"{key_}|{P}"]["recall"]["mean"] for P in PS])
            else:
                y = get("recall" if key_ == "capwall" else key_)
            ax.plot(x, y, color=colour, ls=ls, marker=mk, ms=3.2, lw=1.1, label=label,
                    zorder=3 if key_ == "capwall" else 2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"$2^{{{int(v)}}}$" for v in x])
        ax.set_xlim(x[0] - 0.3, x[-1] + 0.3)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("stored patterns $P$")
        ax.set_ylabel("exact recall")
        ax.legend(loc="lower left", fontsize=7.5, handlelength=2.6)
        style.save_hopfield(fig, name, out)
