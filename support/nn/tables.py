"""tab:nn-hyper and tab:nn-results, computed from the recorded runs (no torch).

    hyper()               the step sizes of every arm in the paper's form: eta_A on the
                          0-cochains (per training point) and eta on the maps, Momentum in
                          the moving-average form eta = lr / (1 - beta)
    results(have)         per column (task, depth): median and quartiles of the held-out
                          score per arm, the best median, the BOLD set -- the best arm and
                          every arm not resolved against it -- and every pairwise sign test
    latex_hyper / latex_results   the two tables' rows as printed in the paper

Scores: regression, the final test MSE at 20000 steps; classification, the test
cross-entropy at the step of lowest validation cross-entropy. A comparison is resolved
when the exact two-sided sign test on the 30 paired held-out seeds gives p < 0.05.
Collapsed runs are excluded (none occur on the held-out bands).
"""

from __future__ import annotations

import itertools
import math

from .. import harness as H
from . import arcs as A
from . import protocol as P

NAME = {"gd": "Gradient descent", "momentum": "Momentum", "rmsprop": "RMSProp",
        "adam": "Adam", "backprop": "Backpropagation"}
COLUMNS = (("regression", "1H"), ("regression", "2H"),
           ("classification", "1H"), ("classification", "2H"))


def cellspec(c):
    return tuple(c) if isinstance(c, (list, tuple)) else (c,)


def hyper():
    """{(task, depth): {arm: (eta_A, eta)} for the methods, {"backprop": lr}}."""
    out = {}
    for arc, arch in COLUMNS:
        dt = P.ARCS[arc]["archs"][arch][1]
        row = {}
        for arm in P.METHODS:
            stalk, lr = P.absolute_rates(dt, *P.SHIPPED[arc][arch][arm])
            beta = P.MAP_HPARAMS[arm].get("momentum")
            row[arm] = (stalk, lr / (1 - beta) if beta else lr)
        row[P.CONTROL] = P.SHIPPED[arc][arch][P.CONTROL]
        out[(arc, arch)] = row
    return out


def jobs(arc, arch, arm):
    return [A.arm_job(arc, arch, arm, cellspec(P.SHIPPED[arc][arch][arm]), s)
            for s in P.ARCS[arc]["bands"]["report"]]


def _values(have, arc, arch, arm, field="score"):
    return H.cell(have, jobs(arc, arch, arm), key=A.key, field=field, reject=A.collapsed)


def _pair(have, arc, arch, a, b):
    """Sign test of b against a: (wins of a, wins of b, n, p)."""
    pr = H.paired(have, jobs(arc, arch, a), jobs(arc, arch, b), key=A.key, field="score",
                  reject=A.collapsed)
    return {"a": a, "b": b, "a_wins": pr["n"] - pr["b_better"], "b_wins": pr["b_better"],
            "n": pr["n"], "p": pr["p"], "resolved": pr["p"] < 0.05}


def results(have):
    """{(task, depth): {"rows", "best", "bold", "vs_best", "pairs"}} on the held-out band."""
    out = {}
    for arc, arch in COLUMNS:
        rows = {}
        for arm in P.ARMS:
            v, bad = _values(have, arc, arch, arm)
            lo, hi = H.quartiles(v)
            r = {"n": len(v), "unusable": bad, "median": H.median(v), "q25": lo, "q75": hi}
            if P.ARCS[arc]["early_stop"]:
                r["acc"] = H.median(_values(have, arc, arch, arm, "acc")[0])
                r["stop"] = H.median(_values(have, arc, arch, arm, "stop")[0])
            rows[arm] = r
        best = min(rows, key=lambda a: rows[a]["median"])
        vs_best = {arm: _pair(have, arc, arch, best, arm) for arm in P.ARMS if arm != best}
        bold = [a for a in P.ARMS if a == best or not vs_best[a]["resolved"]]
        pairs = [_pair(have, arc, arch, a, b) for a, b in itertools.combinations(P.ARMS, 2)]
        out[(arc, arch)] = {"rows": rows, "best": best, "bold": bold, "vs_best": vs_best,
                            "pairs": pairs}
    return out


def find_pair(res, arc, arch, a, b):
    """The sign test between arms a and b: (wins of a, wins of b, n, p)."""
    for pr in res[(arc, arch)]["pairs"]:
        if (pr["a"], pr["b"]) == (a, b):
            return pr["a_wins"], pr["b_wins"], pr["n"], pr["p"]
        if (pr["a"], pr["b"]) == (b, a):
            return pr["b_wins"], pr["a_wins"], pr["n"], pr["p"]
    raise KeyError((a, b))


# --------------------------------------------------------------------------- printing

def tex_num(v):
    """1 -> 1.0, 0.15 -> 0.15, 2.5e-4 -> 2.5\\cdot10^{-4}, 1e-3 -> 10^{-3}."""
    if v >= 1 and v == int(v):
        return f"{v:.1f}"
    if v >= 0.01:
        return f"{v:g}"
    e = math.floor(math.log10(v))
    m = round(v / 10 ** e, 6)
    return f"10^{{{e}}}" if m == 1 else f"{m:g}\\cdot10^{{{e}}}"


def latex_hyper():
    h = hyper()
    lines = []
    for arm in P.ARMS:
        cells = []
        for col in COLUMNS:
            if arm == P.CONTROL:
                cells += ["--", f"${tex_num(h[col][arm])}$"]
            else:
                cells += [f"${tex_num(x)}$" for x in h[col][arm]]
        lines.append(f"{NAME[arm]} & " + " & ".join(cells) + " \\\\")
    return lines


def printed(r):
    """(median, q25, q75) in units of 1e-2, one decimal, as the table prints them."""
    return tuple(float(f"{100 * r[k]:.1f}") for k in ("median", "q25", "q75"))


def latex_results(res):
    lines = []
    for arm in P.ARMS:
        cells = []
        for col in COLUMNS:
            med, lo, hi = printed(res[col]["rows"][arm])
            m = f"\\textbf{{{med}}}" if arm in res[col]["bold"] else f"${med}$"
            cells.append(f"{m} {{\\scriptsize$[{lo}, {hi}]$}}")
        lines.append(f"{NAME[arm]} & " + " & ".join(cells) + " \\\\")
    return lines


def markdown(res):
    out = ["| arm | " + " | ".join(f"{a} {d}" for a, d in COLUMNS) + " |",
           "|---|" + "---|" * len(COLUMNS)]
    for arm in P.ARMS:
        cells = []
        for col in COLUMNS:
            r = res[col]["rows"][arm]
            b = "**" if arm in res[col]["bold"] else ""
            cells.append(f"{b}{r['median']:.4g}{b} [{r['q25']:.4g}, {r['q75']:.4g}]")
        out.append(f"| {NAME[arm]} | " + " | ".join(cells) + " |")
    out.append("")
    for col in COLUMNS:
        out.append(f"{col[0]} {col[1]}: best {NAME[res[col]['best']]}; sign tests "
                   "(wins a / wins b / n, p):")
        for pr in res[col]["pairs"]:
            out.append(f"- {pr['a']} vs {pr['b']}: {pr['a_wins']}/{pr['b_wins']}/{pr['n']}, "
                       f"p = {pr['p']:.3g}{'  RESOLVED' if pr['resolved'] else ''}")
        if col[0] == "classification":
            out.append("- median accuracy: " + ", ".join(
                f"{a} {res[col]['rows'][a]['acc']:.3f}" for a in P.ARMS))
        out.append("")
    return out
