"""Resumable sweep bookkeeping, statistics, and the safeguards a sweep needs.

Nothing here knows about sheaves. It runs a list of picklable jobs through worker
processes, appends one JSON line per result so a killed sweep resumes where it stopped,
and provides the statistics a comparison over seeds is read with.

`torch` is imported lazily, inside the one function that touches it, so a summary can be
re-derived from a JSONL on a machine with no torch installed.

FIVE SAFEGUARDS, AND WHAT EACH IS FOR. Every one of them exists because its absence
produced a number that looked fine:

  1. A screen that rejects only NaN passes a COLLAPSED run -- a network that never
     improved on its initialization, sitting at chance accuracy with a perfectly finite
     loss and no exception anywhere.
     -> `degenerate`, on by default in `cell` and `paired`.

  2. Under a criterion that stops at a validation minimum, a run still descending when
     the budget ends is reported where it was cut off rather than where it was best. The
     budget is then part of the measurement, and it penalizes exactly the flows that do
     not overfit.
     -> `check_interior`.

  3. Disjoint rank/screen/report bands stop selection from contaminating reporting. They
     are not a licence to skip the seed the published figure is drawn on: a cell can
     screen cleanly on thirty seeds and still collapse on that one.
     -> `check_seed_covered`.

  4. A RATIO of losses needs its denominator bounded away from zero, and the obvious
     guard -- drop pairs where either value is non-positive -- removes exactly the runs
     where the challenger did best.
     -> `paired`, which leads with the difference and treats the ratio as a labelled
        extra, reporting how many pairs it had to skip.

  5. A design that cannot reach its own significance threshold: at 8 paired observations
     a two-sided sign test needs 8 of 8 for p < 0.05, so every "not resolvable" it
     reports is a statement about the design rather than the effect.
     -> `wins_needed` / `assert_powered`, to be called when CHOOSING n.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import random
import statistics
import time

WORKERS = max(1, min(6, (os.cpu_count() or 2) - 2))


# ------------------------------------------------------------------ worker processes

def single_thread():
    """Pin torch to one thread and float64. Call at the top of a sweep.

    The sheaves here are small enough that torch's intra-op threading has nothing to
    bite on, and oversubscribing cores is actively slower. Parallelism belongs across
    configurations, not inside one.
    """
    import torch
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)


def imap(fn, jobs, workers=WORKERS):
    """Yield each result as it completes. `fn` must be module-level, jobs picklable.

    Unordered on purpose: the yield order drives the incremental write, and zipping
    against submission order lets one slow run stall every result behind it.
    """
    jobs = list(jobs)
    if workers <= 1:
        for j in jobs:
            yield fn(j)
        return
    with mp.get_context("spawn").Pool(workers, initializer=single_thread) as pool:
        yield from pool.imap_unordered(fn, jobs, chunksize=1)


# -------------------------------------------------------------------- resume and I/O

def load(path):
    """Every record in a JSONL (or a gzipped one, .jsonl.gz), keyed by its "key" field.
    Missing file -> {}.

    An unparseable line is skipped with a warning rather than raising: a run killed
    mid-write leaves a partial final line, and losing the other thousand records to it
    would be the worse outcome.
    """
    out = {}
    if not path.exists():
        return out
    if path.suffix == ".gz":
        import gzip
        with gzip.open(path, "rt") as fh:
            text = fh.read()
    else:
        text = path.read_text()
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            print(f"  (skipping an unparseable line in {path.name})", flush=True)
            continue
        out[rec["key"]] = rec
    return out


def close_last_line(path):
    """Terminate a half-written final line before appending after it."""
    if path.exists() and path.stat().st_size:
        with path.open("rb") as fh:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":
                with path.open("a") as out:
                    out.write("\n")


def run(jobs, label, workers, path, *, key, fn, progress=25):
    """Run whatever is not already recorded, appending each result as it lands.

    `key` and `fn` are arguments rather than globals, which is what lets one copy of
    this serve every stage. `progress` is how often to print a line -- it has nothing to
    do with how often a run records its loss.

    Appending per result is what makes a sweep resumable at any granularity: kill it,
    restart it, and only the unrecorded configurations run again.
    """
    have = load(path)
    todo, seen, skipped = [], set(), 0
    for j in jobs:
        k = key(j)
        if k in have or k in seen:
            skipped += 1
            continue
        seen.add(k)
        todo.append(j)
    print(f"\n=== {label}: {len(todo)} runs"
          f"{f' ({skipped} already recorded)' if skipped else ''}, "
          f"{workers} worker(s)", flush=True)
    if not todo:
        return have
    t0, done = time.perf_counter(), 0
    close_last_line(path)
    with path.open("a") as fh:
        for rec in imap(fn, todo, workers):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            have[rec["key"]] = rec
            done += 1
            if done % progress == 0 or done == len(todo):
                rate = (time.perf_counter() - t0) / done
                print(f"    {done}/{len(todo)}  {rate:.1f}s/run  "
                      f"~{rate * (len(todo) - done) / 60:.0f} min left", flush=True)
    print(f"  [{time.perf_counter() - t0:.0f}s]", flush=True)
    return have


# ------------------------------------------------------------------------- statistics

def median(v):
    """statistics.median, or nan for an empty sequence."""
    return statistics.median(v) if v else float("nan")


def quartiles(v):
    """(q25, q75); for fewer than two values, the value itself twice."""
    if len(v) < 2:
        return (v[0], v[0]) if v else (float("nan"), float("nan"))
    q = statistics.quantiles(v, n=4)
    return q[0], q[2]


def iqr(v):
    """Interquartile range; 0 for fewer than two values."""
    lo, hi = quartiles(v)
    return 0.0 if len(v) < 2 else hi - lo


def bootstrap(values, draws=2000, seed=0):
    """Percentile interval on the median. Seeded, so the interval is reproducible."""
    if len(values) < 2:
        return (values[0], values[0]) if values else (float("nan"), float("nan"))
    rng = random.Random(seed)
    meds = sorted(statistics.median(rng.choices(values, k=len(values)))
                  for _ in range(draws))
    return meds[int(0.025 * draws)], meds[int(0.975 * draws) - 1]


def sign_test(diffs):
    """(two-sided exact binomial p, n_positive, n_negative) on paired differences.

    Distribution-free, and it asks only how often one side beats the other rather than
    by how much -- which is what heavy-tailed losses can support. Ties are dropped, the
    conventional handling, and dropping them cannot manufacture significance.
    """
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    n = pos + neg
    if n == 0:
        return 1.0, pos, neg
    k = min(pos, neg)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail), pos, neg


def roughness(curve):
    """Total upward movement of a loss curve, in decades of log10. 0 = monotone.

    None when the curve is too short or leaves the positive domain, which callers treat
    as unusable rather than as smooth. On a fixed objective the TRAINING loss should
    descend, so this measures how far a run's own optimizer fought its own objective.
    """
    y = [v for v in curve or [] if v is not None and v > 0]
    if len(y) < 5:
        return None
    logs = [math.log10(v) for v in y]
    return sum(max(0.0, b - a) for a, b in zip(logs, logs[1:]))


def median_roughness(have, jobs, *, key, field="train_curve"):
    """Median roughness over a band, or None if nothing is usable.

    The test belongs on the median, not on every run: a cell whose typical run descends
    smoothly is a smooth cell even if one draw in thirty ripples, and requiring all
    thirty to be clean rejects cells that are fine on 28 or 29 of them. Measured medians
    separate cleanly anyway -- rough cells sit at 2 to 5 decades, well-behaved ones under 1.
    """
    rs = [r for j in jobs
          if (rec := have.get(key(j))) is not None
          and (r := roughness(rec.get(field))) is not None]
    return median(rs) if rs else None


# ------------------------------------------------------------------------- safeguards

def wins_needed(n, alpha=0.05):
    """Fewest wins out of `n` for a two-sided sign test to reach `alpha`; None if never.

    CALL THIS WHEN CHOOSING n. At n = 8 the answer is 8: the design can only resolve
    anything by being unanimous, so 7 of 8 gives p = 0.070 and reads as "not resolvable"
    when it is really "not powered".
    """
    for w in range(n, n // 2, -1):
        if sign_test([1] * w + [-1] * (n - w))[0] > alpha:
            return w + 1 if w + 1 <= n else None
    return n // 2 + 1


def assert_powered(n, alpha=0.05, tolerate=1):
    """Raise if `n` pairs cannot reach `alpha` while losing `tolerate` of them.

    `tolerate=1` encodes the usual intent: a real effect should still resolve when one
    observation goes the other way. A design needing unanimity does not meet that.
    """
    need = wins_needed(n, alpha)
    if need is None or need > n - tolerate:
        raise ValueError(
            f"{n} pairs cannot reach p<{alpha} while losing {tolerate}: it needs "
            f"{need} wins. Raise n (at 15 pairs {wins_needed(15, alpha)} suffice, at "
            f"30 pairs {wins_needed(30, alpha)}).")
    return need


def degenerate(rec, *, stop_field="stop", first_record=25, acc_field="acc",
               min_acc=0.90, status_field="status"):
    """Did this run TRAIN, or merely fail to crash?

    A run whose validation minimum is its first record never improved on its
    initialization. Early stopping then hands back an untrained network at chance-ish
    accuracy, with a finite loss and no exception -- which a NaN-only screen passes.

    False for a record that already failed under its own status: that is counted there,
    and counting it twice would inflate the failure rate.
    """
    if rec.get(status_field) != "ok":
        return False
    stop, acc = rec.get(stop_field), rec.get(acc_field)
    return ((stop is not None and stop <= first_record)
            or (acc is not None and acc < min_acc))


def cell(have, jobs, *, key, field, reject=None):
    """(values, {reason: count}) over a set of jobs. Failures are COUNTED, never averaged.

    A failure folded into an average becomes a slightly worse mean; counted, it is a
    reason to reject the cell outright. `reject` is the collapse predicate -- what counts
    as "ran but learned nothing" differs by criterion, so the caller supplies it.
    """
    vals, bad = [], {}
    for j in jobs:
        rec = have.get(key(j))
        if rec is None:
            continue
        if reject is not None and reject(rec):
            bad["collapsed"] = bad.get("collapsed", 0) + 1
        elif rec.get("status") == "ok" and rec.get(field) is not None:
            vals.append(rec[field])
        else:
            bad[rec.get("status")] = bad.get(rec.get("status"), 0) + 1
    return vals, bad


def paired(have, a_jobs, b_jobs, *, key, field, reject=None):
    """Paired comparison of b against a. The DIFFERENCE is the statistic; the ratio rides.

    Returns None if nothing pairs, else `median`/`ci`/`p`/`b_better`/`n` for the
    difference and `ratio_median`/`ratio_n`/`ratio_skipped` for the ratio over the pairs
    where it is defined. `b_better` counts pairs where b is LOWER, since every field
    compared here is a loss.
    """
    def usable(r):
        return (r is not None and r.get("status") == "ok"
                and r.get(field) is not None
                and not (reject is not None and reject(r)))

    diffs, ratios, dropped, skipped = [], [], 0, 0
    for ja, jb in zip(a_jobs, b_jobs):
        ra, rb = have.get(key(ja)), have.get(key(jb))
        if not (usable(ra) and usable(rb)):
            dropped += 1
            continue
        diffs.append(rb[field] - ra[field])
        if ra[field] > 0 and rb[field] > 0:
            ratios.append(rb[field] / ra[field])
        else:
            skipped += 1
    if not diffs:
        return None
    lo, hi = bootstrap(diffs)
    p, pos, neg = sign_test(diffs)
    return {"median": statistics.median(diffs), "ci": [lo, hi], "p": p,
            "b_better": neg, "n": pos + neg, "dropped": dropped,
            "ratio_median": statistics.median(ratios) if ratios else None,
            "ratio_n": len(ratios), "ratio_skipped": skipped,
            "resolved": hi < 0.0 or lo > 0.0}


def check_interior(stops, budget, *, frac=0.8, label=""):
    """Report which chosen stops sit near the budget's end. Returns the offenders.

    A curve still falling when the budget ends has its validation minimum AT the end, so
    the number reported is where the run was cut off rather than where it was best.
    """
    late = [k for k, s in stops.items() if s is not None and s > frac * budget]
    print(f"  budget check{' ' + label if label else ''}: "
          + (f"every stop sits clear of the {budget}-step budget" if not late else
             f"{', '.join(map(str, late))} stop past {frac:.0%} of the budget "
             f"-- CENSORED, raise it"))
    return late


def check_seed_covered(bands, shipped_seed, *, label="the shipped seed"):
    """Raise unless the seed the published figure draws is in one of the given bands."""
    if not any(shipped_seed in b for b in bands):
        raise ValueError(
            f"{label} ({shipped_seed}) is in none of the screening bands. Disjoint bands "
            f"protect the report; they do not excuse skipping the seed that ships. Add "
            f"it as a constraint -- never as the ranking, which would tune the choice to "
            f"flatter one figure.")
    return True
