#!/usr/bin/env python
"""Appendix D.2 (numerical aspects): every number of that subsection, and the runs behind it.

    python scripts/nn_numerics.py <stage> [<stage> ...] [--workers N] [--records DIR] [--seeds N]

All runs are regression runs of tab:nn-hyper at the shipped cells (support/nn/protocol.py
SHIPPED), 20000 steps. Records are appended to out/nn_numerics/<name>.jsonl, resumable.

Run stages                                                         full cost (CPU-h)
  bias            E1: Adam on the maps without bias correction, the shipped     0.8
                  Adam cells, seeds 200-229, both depths (60 runs)
  update          E2: the simultaneous update (both gradients at the same       1.9
                  state), all four map optimizers, seeds 200-229 (240 runs)
  gap             the relaxation-gap probe, shipped cells, seeds 200-204       7.8
                  (40 runs; the 2H ones solve the stalks at 60 checkpoints)
  norms2h         the 2H shipped runs' layer norms, seeds 200-204 (20 runs)     1.2
  relaxed1h-tune  the relaxed 1H arm's map rate, by the sweep's protocol        5
  relaxed1h       its report runs on seeds 200-229 (with maps and unit states), 2.5
                  and the lagged 1H runs' norms on the same seeds (240 runs)
  relaxed2h-tune  the relaxed 2H arm's map rate                                 60
  relaxed2h       its report runs on seeds 200-229 (120 runs)                   10

Reading stages
  report  every D.2 number, from the records in --records (default data/nn/numerics, the
          shipped records; out/nn_numerics after re-running) -> out/nn_numerics/report.md.
          Also replays both relaxed arms' rate selection from their records and checks it
          lands on the recorded picks.
  check   re-runs one or two runs per stage into out/nn_numerics/check/ (about 5 minutes on
          two workers) and compares them field by field with the shipped records.

How each number is computed:
  * bias / update: paired by seed with the stored shipped run (data/.../reference), on the
    final test MSE; a pair counts only when both runs are usable (finite, not diverged, not
    collapsed); "better" = strictly lower; p = exact two-sided sign test, ties dropped.
  * relaxation gap: at k = 20000, per seed, median over the 300 training patterns of
    Psi_m(A_k) - Psi_m(A*) divided by the median of Psi_m(A_k) (A* the exact minimizer at
    1H; at 2H the local minimum the stalk descent reaches from A_k); median over seeds.
  * eta_A lambda_max: 2 x the probe's lam_max * eta_A / 2, its maximum over patterns, median
    over seeds, at k = 20000 and over every checkpoint k >= 1000.
  * ||W2||^2 at 1H: the lagged runs' value at k = 20000, median over seeds 200-229, beside
    2 / eta_A - 1.
  * relaxed arms: increase of ||W_l||^2 over k = 10000 -> 20000, per seed; test MSE paired
    with the shipped runs. The cancellation (1H, gd and momentum): over k = 10000 -> 20000,
    the change of the training predictions splits into dW2 at the k = 10000 features plus
    the feature change times W2(20000); their cosine, median over seeds. The units (1H
    RMSProp and Adam; 2H output layer): the share of the growth of sum_i v_i^2 (v the
    outgoing weights) on units dead on every training input at both ends, or live at both.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                    # noqa: E402

from support import harness as H                      # noqa: E402
from support.nn import arcs as A                      # noqa: E402
from support.nn import protocol as P                  # noqa: E402
from support.nn import relaxed as R                   # noqa: E402

DATA = ROOT / "data" / "nn" / "numerics"
OUT = ROOT / "out" / "nn_numerics"
METHODS, ARCHS = P.METHODS, P.ARCHS
REPORT_SEEDS = R.BANDS["report"]
GAP_SEEDS = REPORT_SEEDS[:5]
NAME = {"gd": "Gradient descent", "momentum": "Momentum", "rmsprop": "RMSProp", "adam": "Adam"}


# ------------------------------------------------------------------------- records

def load(dirpath, name):
    """Records of `name` in `dirpath` (gzipped or plain), keyed by "key"."""
    d = pathlib.Path(dirpath)
    for p in (d / f"{name}.jsonl.gz", d / f"{name}.jsonl"):
        if p.exists():
            return H.load(p)
    return {}


def load_picks(dirpath, arm):
    p = pathlib.Path(dirpath) / f"picks_{arm}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _usable(r):
    return (r is not None and r.get("status") == "ok" and r.get("score") is not None
            and not A.collapsed(r))


def _ref(ref, arch, method, seed):
    return ref.get(R.sweep_key(arch, method, seed))


def _pair(a_recs, b_recs):
    """(diffs b - a, sign test) over usable pairs."""
    diffs = [b["score"] - a["score"] for a, b in zip(a_recs, b_recs)
             if _usable(a) and _usable(b)]
    p, pos, neg = H.sign_test(diffs)
    return diffs, p, pos, neg


def _rows(rec, metric, step, col=2):
    return next(r[col] for r in rec["rows"] if r[0] == step and r[1] == metric)


def _norm(rec, metric, step, field="norms"):
    return next(r[2] for r in rec[field] if r[0] == step and r[1] == metric)


# ----------------------------------------------------------------- the D.2 numbers

def bias_numbers(ref, var):
    out = {}
    for arch in ARCHS:
        a = [_ref(ref, arch, "adam", s) for s in REPORT_SEEDS]
        b = [var.get(R.variant_key(("e1", arch, "adam_nobc", s))) for s in REPORT_SEEDS]
        diffs, p, pos, neg = _pair(a, b)
        out[arch] = {"uncorrected_better": neg, "n": pos + neg, "p": p,
                     "median_diff": H.median(diffs)}
    return out


def update_numbers(ref, var):
    out = {}
    for arch in ARCHS:
        for m in METHODS:
            a = [_ref(ref, arch, m, s) for s in REPORT_SEEDS]
            b = [var.get(R.variant_key(("e2", arch, m, s))) for s in REPORT_SEEDS]
            diffs, p, pos, neg = _pair(a, b)
            out[f"{arch}|{m}"] = {"sequential_better": pos, "n": pos + neg, "p": p,
                                  "unusable": sum(not _usable(r) for r in b),
                                  "resolved": p < 0.05 and pos > neg}
    return out


def gap_numbers(gap, lag1):
    out = {}
    for arch in ARCHS:
        gk = "gap" if arch == "1H" else "gap_Ak"
        for m in METHODS:
            rs = [gap[R.gap_key((arch, m, s))] for s in GAP_SEEDS]
            rel = [_rows(r, gk, R.STEPS) / _rows(r, "energy", R.STEPS) for r in rs]
            late = sorted({row[0] for row in rs[0]["rows"] if row[0] >= 1000})
            late_max = [H.median([2 * _rows(r, "ratio", k, 3) for r in rs]) for k in late]
            cell = {"gap_fraction": H.median(rel),
                    "etaA_lam_at_end_max": H.median([2 * _rows(r, "ratio", R.STEPS, 3) for r in rs]),
                    "etaA_lam_at_end_median": H.median([2 * _rows(r, "ratio", R.STEPS) for r in rs]),
                    "etaA_lam_late_range": [min(late_max), max(late_max)],
                    "eta_A": rs[0]["eta_A"]}
            if arch == "1H" and lag1:
                w2 = [_norm(lag1[R.lagnorms_key((m, s))], "W2_sq", R.STEPS) for s in REPORT_SEEDS]
                cell["W2_sq"] = H.median(w2)
                cell["W2_sq_range"] = [min(w2), max(w2)]
                cell["W2_target"] = 2 / rs[0]["eta_A"] - 1
            out[f"{arch}|{m}"] = cell
    return out


def _growth(rec, metric, field="norms"):
    return _norm(rec, metric, R.STEPS, field) - _norm(rec, metric, R.NORM_WINDOW_START, field)


def _cos_parts(maps_, X):
    """Cosine between dW2 at the k = 10000 features and the feature change times W2(20000),
    on the training inputs, and the RMS of each part and of their sum's net effect."""
    m = {k: {n: np.asarray(v, dtype=np.float64) for n, v in maps_[str(k)].items()}
         for k in R.CAPTURE}
    ka, kb = R.CAPTURE
    act = lambda k: np.maximum(X @ m[k]["W1"].T + m[k]["b1"], 0.0)       # noqa: E731
    pred = lambda k: act(k) @ m[k]["W2"] + m[k]["b2"]                     # noqa: E731
    dW = m[kb]["W2"] - m[ka]["W2"]
    fx, ft = act(ka) @ dW, (act(kb) - act(ka)) @ m[kb]["W2"]
    rms = lambda v: float(np.sqrt(np.mean(v ** 2)))                       # noqa: E731
    return {"cos": float(fx @ ft / np.linalg.norm(fx) / np.linalg.norm(ft)),
            "fixed_rms": rms(fx), "feature_rms": rms(ft), "net_rms": rms(pred(kb) - pred(ka))}


def _unit_shares(rec, state):
    """(share of the growth of sum v_i^2 on units dead -- state "dead" -- or live at both
    ends, on the training inputs; units dead at k = 20000)."""
    u = {k: d for k, d in rec["units"]}
    ka, kb = R.CAPTURE
    va, vb = np.asarray(u[ka]["v"]), np.asarray(u[kb]["v"])
    da, db = np.asarray(u[ka]["dead"]), np.asarray(u[kb]["dead"])
    d = vb ** 2 - va ** 2
    sel = (da & db) if state == "dead" else (~da & ~db)
    return float(d[sel].sum() / d.sum()), int(db.sum())


def relaxed1_numbers(ref, rel, lag1, picks):
    (Xa, _, _, _), _ = A.data(R.ARC)
    X = Xa.numpy()
    out = {}
    for m in METHODS:
        mult = picks[m]["mult"]
        rr = [rel.get(R.relaxed1_key((m, mult, s))) for s in REPORT_SEEDS]
        ll = [_ref(ref, "1H", m, s) for s in REPORT_SEEDS]
        diffs, p, pos, neg = _pair(ll, rr)
        inc = [_growth(r, "W2_sq") for r in rr]
        lag_inc = [_growth(lag1[R.lagnorms_key((m, s))], "W2_sq") for s in REPORT_SEEDS]
        cell = {"mult": mult, "map_lr": mult * R.shipped_lr("1H", m),
                "test_lagged": H.median([r["score"] for r in ll]),
                "test_relaxed": H.median([r["score"] for r in rr]),
                "relaxed_better": neg, "lagged_better": pos, "p": p,
                "W2_sq_end": H.median([_norm(r, "W2_sq", R.STEPS) for r in rr]),
                "W2_increased": sum(v > 0 for v in inc), "n": len(inc),
                "lagged_W2_increased": sum(v > 0 for v in lag_inc),
                "lagged_W2_median_increase": H.median(lag_inc)}
        if m in ("gd", "momentum"):
            parts = [_cos_parts(r["maps"], X) for r in rr]
            cell["cos_parts"] = H.median([c["cos"] for c in parts])
            cell["part_rms"] = H.median([c["fixed_rms"] for c in parts])
            cell["net_rms"] = H.median([c["net_rms"] for c in parts])
        shares = [_unit_shares(r, "dead") for r in rr]
        cell["dead_share"] = H.median([s for s, _ in shares])
        cell["dead_units"] = sum(n for _, n in shares)
        out[m] = cell
    return out


def relaxed2_numbers(ref, rel, nrm2, picks):
    out = {}
    for m in METHODS:
        mult = picks[m]["mult"]
        rr = [rel.get(R.relaxed2_key((m, mult, s))) for s in REPORT_SEEDS]
        ll = [_ref(ref, "2H", m, s) for s in REPORT_SEEDS]
        diffs, p, pos, neg = _pair(ll, rr)
        cell = {"mult": mult, "map_lr": mult * R.shipped_lr("2H", m),
                "test_lagged": H.median([r["score"] for r in ll]),
                "test_relaxed": H.median([r["score"] for r in rr]),
                "relaxed_better": neg, "lagged_better": pos, "p": p,
                "relaxed_resolved_better": p < 0.05 and neg > pos,
                "lagged_resolved_better": p < 0.05 and pos > neg}
        for metric in ("W2_sq", "W3_sq"):
            inc = [_growth(r, metric) for r in rr]
            lag = [nrm2[R.norms_key(("2H", m, s))] for s in GAP_SEEDS]
            lag_inc = [_growth(r, metric, "rows") for r in lag]
            cell[metric] = {"relaxed_increased": sum(v > 0 for v in inc), "n": len(inc),
                            "relaxed_end": H.median([_norm(r, metric, R.STEPS) for r in rr]),
                            "relaxed_median_increase": H.median(inc),
                            "lagged_end": H.median([_norm(r, metric, R.STEPS, "rows") for r in lag]),
                            "lagged_median_increase": H.median(lag_inc)}
        cell["live_share_W3"] = H.median([_unit_shares(r, "live")[0] for r in rr])
        out[m] = cell
    return out


def replay_picks(dirpath, arm):
    """Rerun the rate selection of a relaxed arm on its stored records; (picks, stored)."""
    have = load(dirpath, arm)
    key = R.relaxed1_key if arm == "relaxed1h" else R.relaxed2_key

    def lookup(jobs, label):
        missing = [j for j in jobs if key(j) not in have]
        if missing:
            raise KeyError(f"{arm} replay ({label}): {len(missing)} runs not in the records, "
                           f"e.g. {key(missing[0])}")
        return have
    return R.tune(lookup, key), load_picks(dirpath, arm)


def numbers(dirpath=DATA):
    """Every D.2 number from the records in `dirpath`."""
    d = pathlib.Path(dirpath)
    ref = load(d, "reference") or load(DATA, "reference")
    var = load(d, "variants")
    out = {}
    if var:
        out["bias"] = bias_numbers(ref, var)
        out["update"] = update_numbers(ref, var)
    gap, lag1 = load(d, "gap"), load(d, "lagnorms1h")
    if gap:
        out["gap"] = gap_numbers(gap, lag1)
    for arm, fn, extra in (("relaxed1h", relaxed1_numbers, lambda: lag1),
                           ("relaxed2h", relaxed2_numbers, lambda: load(d, "norms2h"))):
        picks = load_picks(d, arm)
        rel = load(d, arm)
        if picks and rel and extra():
            out[arm] = fn(ref, rel, extra(), picks)
            got, stored = replay_picks(d, arm)
            out[arm + "_replay"] = all(
                got[m]["mult"] == stored[m]["mult"] and got[m]["grid"] == stored[m]["grid"]
                and got[m]["edge"] == stored[m]["edge"] for m in METHODS)
    return out


# ------------------------------------------------------------------------ report

def _pct(v):
    v = 100 * v
    return f"{v:.0f}%" if v >= 1 else f"{v:.1g}%"


def report(dirpath):
    n = numbers(dirpath)
    L = ["# Appendix D.2 -- numerical aspects", "", f"Records: `{dirpath}`.", ""]
    if "bias" in n:
        b = n["bias"]
        L += ["## Bias correction (E1)", "",
              "Adam on the maps without bias correction against the shipped (corrected) runs, "
              "final test MSE, seeds 200-229: uncorrected better on "
              + " and ".join(f"{b[a]['uncorrected_better']}/{b[a]['n']} ({a}, p = {b[a]['p']:.2g})"
                             for a in ARCHS) + ".", ""]
        u = n["update"]
        L += ["## Sequential vs simultaneous update (E2)", "",
              "| depth | map optimizer | sequential better | p | resolved |", "|---|---|---|---|---|"]
        for k, c in u.items():
            a, m = k.split("|")
            L.append(f"| {a} | {NAME[m]} | {c['sequential_better']}/{c['n']}"
                     + (f" ({c['unusable']} unusable)" if c["unusable"] else "")
                     + f" | {c['p']:.2g} | {'yes' if c['resolved'] else 'no'} |")
        L += ["", f"Sequential resolved better in {sum(c['resolved'] for c in u.values())} of "
              f"{len(u)} cells.", ""]
    if "gap" in n:
        g = n["gap"]
        L += ["## Relaxation gap and the stalk step's stability (seeds 200-204, k = 20000)", "",
              "| depth | optimizer | eta_A | median gap / median Psi | eta_A lam_max (max over patterns) | late range (k >= 1000) | median over patterns |",
              "|---|---|---|---|---|---|---|"]
        for k, c in g.items():
            a, m = k.split("|")
            L.append(f"| {a} | {NAME[m]} | {c['eta_A']:g} | {_pct(c['gap_fraction'])} "
                     f"({100 * c['gap_fraction']:.3g}%) | {c['etaA_lam_at_end_max']:.3f} | "
                     f"[{c['etaA_lam_late_range'][0]:.3f}, {c['etaA_lam_late_range'][1]:.3f}] | "
                     f"{c['etaA_lam_at_end_median']:.3f} |")
        L += ["", "1H: ||W2||^2 of the shipped runs at k = 20000, median over seeds 200-229, "
              "against 2 / eta_A - 1:", ""]
        for m in METHODS:
            c = g[f"1H|{m}"]
            if "W2_sq" not in c:
                continue
            L.append(f"- {NAME[m]}: {c['W2_sq']:.4g} (range {c['W2_sq_range'][0]:.4g}-"
                     f"{c['W2_sq_range'][1]:.4g}); 2 / eta_A - 1 = {c['W2_target']:.4g}")
        L.append("")
    if "relaxed1h" in n:
        L += ["## Relaxed activations, one hidden layer (seeds 200-229)", "",
              f"Rate selection replayed from the records: "
              f"{'matches the recorded picks' if n['relaxed1h_replay'] else 'DIFFERS'}.", "",
              "| optimizer | map step | test MSE lagged / relaxed | relaxed better | p | ||W2||^2 at 20000 | increased (10k -> 20k) | lagged increased |",
              "|---|---|---|---|---|---|---|---|"]
        for m, c in n["relaxed1h"].items():
            L.append(f"| {NAME[m]} | x{c['mult']:.4g} = {c['map_lr']:.3g} | "
                     f"{c['test_lagged']:.4g} / {c['test_relaxed']:.4g} | {c['relaxed_better']}/30 | "
                     f"{c['p']:.2g} | {c['W2_sq_end']:.4g} | {c['W2_increased']}/{c['n']} | "
                     f"{c['lagged_W2_increased']}/30 (median {c['lagged_W2_median_increase']:+.2g}) |")
        L.append("")
        for m in ("gd", "momentum"):
            c = n["relaxed1h"][m]
            L.append(f"- {NAME[m]}: over k = 10000 -> 20000 the change of the training "
                     f"predictions from dW2 at fixed features and from the feature change have "
                     f"cosine {c['cos_parts']:.3f} (median); each part RMS {c['part_rms']:.3g}, "
                     f"their net effect {c['net_rms']:.3g}.")
        for m in ("rmsprop", "adam"):
            c = n["relaxed1h"][m]
            L.append(f"- {NAME[m]}: {_pct(c['dead_share'])} of the growth of sum_i v_i^2 is on "
                     f"units dead on every training input at both ends (median over seeds; "
                     f"{c['dead_units']} dead units at k = 20000 over the 30 seeds).")
        L.append("")
    if "relaxed2h" in n:
        L += ["## Relaxed activations, two hidden layers (seeds 200-229)", "",
              f"Rate selection replayed from the records: "
              f"{'matches the recorded picks' if n['relaxed2h_replay'] else 'DIFFERS'}.", "",
              "| optimizer | map step | test MSE lagged / relaxed | relaxed better | p | ||W2||^2 increased, end | ||W3||^2 increased, end | lagged ||W2||^2, ||W3||^2 increase (5 seeds) | ||W3||^2 growth on live units |",
              "|---|---|---|---|---|---|---|---|---|"]
        for m, c in n["relaxed2h"].items():
            w2, w3 = c["W2_sq"], c["W3_sq"]
            L.append(f"| {NAME[m]} | x{c['mult']:.4g} = {c['map_lr']:.3g} | "
                     f"{c['test_lagged']:.4g} / {c['test_relaxed']:.4g} | {c['relaxed_better']}/30 | "
                     f"{c['p']:.2g} | {w2['relaxed_increased']}/{w2['n']}, {w2['relaxed_end']:.4g} | "
                     f"{w3['relaxed_increased']}/{w3['n']}, {w3['relaxed_end']:.4g} | "
                     f"{w2['lagged_median_increase']:+.3g} (of {w2['lagged_end']:.3g}), "
                     f"{w3['lagged_median_increase']:+.3g} (of {w3['lagged_end']:.3g}) | "
                     f"{_pct(c['live_share_W3'])} |")
        L.append("")
    text = "\n".join(L)
    print(text)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text(text + "\n")
    (OUT / "numbers.json").write_text(json.dumps(n, indent=1, default=float) + "\n")
    return n


# ------------------------------------------------------------------------ run stages

def _run(jobs, label, workers, name, fn, key, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    return H.run(jobs, label, workers, out / f"{name}.jsonl", key=key, fn=fn, progress=10)


def _band(seeds, limit):
    return list(seeds)[:limit] if limit else list(seeds)


def stage(name, workers, limit):
    rep, gs = _band(REPORT_SEEDS, limit), _band(GAP_SEEDS, limit)
    if name == "bias":
        _run([("e1", a, "adam_nobc", s) for a in ARCHS for s in rep], "E1", workers,
             "variants", R.variant_job, R.variant_key)
    elif name == "update":
        _run([("e2", a, m, s) for a in ARCHS for m in METHODS for s in rep], "E2", workers,
             "variants", R.variant_job, R.variant_key)
    elif name == "gap":
        _run([(a, m, s) for a in ARCHS for m in METHODS for s in gs], "gap probe", workers,
             "gap", R.probe_job, R.gap_key)
    elif name == "norms2h":
        _run([("2H", m, s) for m in METHODS for s in gs], "2H norms", workers, "norms2h",
             R.norms_job, R.norms_key)
    elif name in ("relaxed1h-tune", "relaxed2h-tune"):
        arm = name.split("-")[0]
        fn, key = ((R.relaxed1_job, R.relaxed1_key) if arm == "relaxed1h"
                   else (R.relaxed2_job, R.relaxed2_key))
        picks = R.tune(lambda jobs, label: _run(jobs, f"{arm} {label}", workers, arm, fn, key),
                       key)
        (OUT / f"picks_{arm}.json").write_text(json.dumps(picks, indent=1) + "\n")
        print(json.dumps(picks, indent=1))
    elif name == "relaxed1h":
        picks = load_picks(OUT, "relaxed1h") or load_picks(DATA, "relaxed1h")
        _run([(m, picks[m]["mult"], s) for m in METHODS for s in rep], "relaxed 1H report",
             workers, "relaxed1h", R.relaxed1_report_job, R.relaxed1_key)
        _run([(m, s) for m in METHODS for s in rep], "lagged 1H norms", workers,
             "lagnorms1h", R.lagnorms_job, R.lagnorms_key)
    elif name == "relaxed2h":
        picks = load_picks(OUT, "relaxed2h") or load_picks(DATA, "relaxed2h")
        _run([(m, picks[m]["mult"], s) for m in METHODS for s in rep], "relaxed 2H report",
             workers, "relaxed2h", R.relaxed2_job, R.relaxed2_key)
    else:
        raise ValueError(name)


# ------------------------------------------------------------------------ check

def _check_gap_2h(j):
    """The 2H probe at k = 20000 only: its rows there do not depend on the other
    checkpoints, so this is the stored run's k = 20000 rows at a fraction of the cost."""
    return R.probe_job(j, steps={R.STEPS})


def _check_norms_2h(j):
    return R.probe_job(j, R.NormProbe, steps=set(R.CAPTURE), key=R.norms_key)


def _check_lagnorms(j):
    method, seed = j
    rec = R.probe_job(("1H", method, seed), R.NormProbe, steps=set(R.CAPTURE),
                      key=lambda _: R.lagnorms_key(j))
    return {**rec, "norms": rec.pop("rows")}


def _check_relaxed2(j):
    """The relaxed 2H run cut at 2000 steps: its test curve up to there is the stored one's."""
    return R.relaxed2_job(j, steps=2000)


def _cmp(label, new, old, fields, fails):
    bad = [f for f in fields if new.get(f) != old.get(f)]
    print(f"  {label:58s} {'identical' if not bad else 'DIFFERS in ' + ', '.join(bad)}")
    if bad:
        fails.append(label)


def _cmp_rows(label, new_rows, old_rows, fails):
    """Every stored row must be reproduced exactly by the re-run."""
    new = {(r[0], r[1]): r[2:] for r in new_rows}
    missing = [(r[0], r[1]) for r in old_rows if (r[0], r[1]) not in new]
    bad = [(r[0], r[1]) for r in old_rows if (r[0], r[1]) in new and new[(r[0], r[1])] != r[2:]]
    print(f"  {label:58s} {len(old_rows) - len(bad) - len(missing)}/{len(old_rows)} rows identical"
          + (f"; differ at {bad[:3]}" if bad else "") + (f"; missing {missing[:3]}" if missing else ""))
    if bad or missing:
        fails.append(label)


def check(workers):
    cdir = OUT / "check"
    if cdir.exists():
        shutil.rmtree(cdir)
    s0 = REPORT_SEEDS[0]
    fails = []
    BASE = ("status", "score", "train", "test")

    var = load(DATA, "variants")
    jobs = [("e1", "1H", "adam_nobc", s0), ("e1", "2H", "adam_nobc", s0),
            ("e2", "1H", "gd", s0), ("e2", "2H", "adam", s0)]
    got = _run(jobs, "check: E1 / E2", workers, "variants", R.variant_job, R.variant_key, cdir)
    for j in jobs:
        _cmp(R.variant_key(j), got[R.variant_key(j)], var[R.variant_key(j)],
             BASE + ("test_curve",), fails)

    gap = load(DATA, "gap")
    got = _run([("1H", "adam", s0)], "check: 1H gap probe", workers, "gap", R.probe_job,
               R.gap_key, cdir)
    k = R.gap_key(("1H", "adam", s0))
    _cmp_rows(k, got[k]["rows"], gap[k]["rows"], fails)
    got = _run([("2H", "gd", s0)], "check: 2H gap probe at k = 20000", workers, "gap2",
               _check_gap_2h, R.gap_key, cdir)
    k = R.gap_key(("2H", "gd", s0))
    _cmp_rows(k + " (k = 20000)", got[k]["rows"],
              [r for r in gap[k]["rows"] if r[0] == R.STEPS], fails)

    nrm = load(DATA, "norms2h")
    got = _run([("2H", "rmsprop", s0)], "check: 2H norms", workers, "norms2h",
               _check_norms_2h, R.norms_key, cdir)
    k = R.norms_key(("2H", "rmsprop", s0))
    _cmp_rows(k, got[k]["rows"], nrm[k]["rows"], fails)

    lag = load(DATA, "lagnorms1h")
    got = _run([("adam", s0)], "check: 1H lagged norms", workers, "lagnorms1h",
               _check_lagnorms, R.lagnorms_key, cdir)
    k = R.lagnorms_key(("adam", s0))
    _cmp_rows(k, got[k]["norms"], lag[k]["norms"], fails)

    rel1, picks1 = load(DATA, "relaxed1h"), load_picks(DATA, "relaxed1h")
    jobs = [(m, picks1[m]["mult"], s0) for m in ("gd", "rmsprop")]
    got = _run(jobs, "check: relaxed 1H report runs", workers, "relaxed1h",
               R.relaxed1_report_job, R.relaxed1_key, cdir)
    for j in jobs:
        k = R.relaxed1_key(j)
        _cmp(k, got[k], rel1[k], BASE + ("test_curve", "units") + (("maps",) if "maps" in rel1[k] else ()),
             fails)
        _cmp_rows(k + " norms", [[r[0], r[1], r[2]] for r in got[k]["norms"]], rel1[k]["norms"], fails)

    rel2, picks2 = load(DATA, "relaxed2h"), load_picks(DATA, "relaxed2h")
    j = ("rmsprop", picks2["rmsprop"]["mult"], s0)
    got = _run([j], "check: relaxed 2H, first 2000 steps", workers, "relaxed2h",
               _check_relaxed2, R.relaxed2_key, cdir)
    k = R.relaxed2_key(j)
    n = len(got[k]["test_curve"])
    ok = got[k]["test_curve"] == rel2[k]["test_curve"][:n]
    print(f"  {k + ' test curve to k = 2000':58s} {'identical' if ok else 'DIFFERS'} ({n} records)")
    if not ok:
        fails.append(k)

    for arm in ("relaxed1h", "relaxed2h"):
        got, stored = replay_picks(DATA, arm)
        ok = all(got[m]["mult"] == stored[m]["mult"] and got[m]["grid"] == stored[m]["grid"]
                 for m in METHODS)
        print(f"  {arm + ' rate selection replayed from the records':58s} "
              f"{'= the recorded picks' if ok else 'DIFFERS'}")
        if not ok:
            fails.append(arm + " picks")

    print("\nCHECK " + ("PASSED" if not fails else f"FAILED: {fails}"))
    return not fails


# ------------------------------------------------------------------------ main

STAGES = ("bias", "update", "gap", "norms2h", "relaxed1h-tune", "relaxed1h",
          "relaxed2h-tune", "relaxed2h", "report", "check")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("stages", nargs="+", choices=STAGES)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--records", type=pathlib.Path, default=DATA,
                    help="where `report` reads the records (default: the shipped ones)")
    ap.add_argument("--seeds", type=int, default=None, metavar="N",
                    help="only the first N seeds of each band -- a smoke test")
    args = ap.parse_args(argv)
    H.single_thread()
    for st in args.stages:
        if st == "report":
            report(args.records)
        elif st == "check":
            if not check(args.workers):
                return 1
        else:
            stage(st, args.workers, args.seeds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
