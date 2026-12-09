"""Running sweeps and reading their records.

`run` sends a list of jobs through worker processes and appends one JSON line per result,
so a killed sweep resumes where it stopped; `load` / `records` read the lines back, keyed
by their "key" field. The rest are the statistics the comparisons over seeds use.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import pathlib
import random
import statistics
import time


# ------------------------------------------------------------------ worker processes

def single_thread():
    """One torch thread and float64: every recorded run was made this way."""
    import torch
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)


def imap(fn, jobs, workers):
    """fn(job) for every job, yielded as each finishes (fn module-level, jobs picklable)."""
    jobs = list(jobs)
    if workers <= 1:
        for j in jobs:
            yield fn(j)
        return
    with mp.get_context("spawn").Pool(workers, initializer=single_thread) as pool:
        yield from pool.imap_unordered(fn, jobs, chunksize=1)


# -------------------------------------------------------------------- resume and I/O

def load(path):
    """{key: record} of a .jsonl or .jsonl.gz file ({} if it does not exist). A line that
    does not parse (a run killed mid-write) is skipped."""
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


def records_file(folder, name):
    """<name>.jsonl in `folder` (a run's output), or <name>.jsonl.gz if there is none (data/)."""
    plain = pathlib.Path(folder) / f"{name}.jsonl"
    return plain if plain.exists() else plain.with_suffix(".jsonl.gz")


def records(folder, name):
    """{key: record} of records_file(folder, name)."""
    return load(records_file(folder, name))


def close_last_line(path):
    """Terminate a half-written final line before appending after it."""
    if path.exists() and path.stat().st_size:
        with path.open("rb") as fh:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":
                with path.open("a") as out:
                    out.write("\n")


def run(jobs, label, workers, path, *, key, fn, progress=25):
    """fn(job) for every job whose key(job) is not yet in `path`, each result appended to
    `path` as it arrives; returns every record in `path`. A job may return a list of
    records, with key(job) the list of their keys: it runs if any of them is missing.
    Prints progress every `progress` runs."""
    have = load(path)
    todo, seen, skipped = [], set(), 0
    for j in jobs:
        k = key(j)
        ks = tuple(k) if isinstance(k, list) else (k,)
        if all(x in have for x in ks) or ks in seen:
            skipped += 1
            continue
        seen.add(ks)
        todo.append(j)
    print(f"\n=== {label}: {len(todo)} runs"
          f"{f' ({skipped} already recorded)' if skipped else ''}, "
          f"{workers} worker(s)", flush=True)
    if not todo:
        return have
    t0, done = time.perf_counter(), 0
    path.parent.mkdir(parents=True, exist_ok=True)
    close_last_line(path)
    with path.open("a") as fh:
        for out in imap(fn, todo, workers):
            for rec in out if isinstance(out, list) else [out]:
                fh.write(json.dumps(rec) + "\n")
                have[rec["key"]] = rec
            fh.flush()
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


def bootstrap(values, draws=2000, seed=0):
    """Percentile interval on the median. Seeded, so the interval is reproducible."""
    if len(values) < 2:
        return (values[0], values[0]) if values else (float("nan"), float("nan"))
    rng = random.Random(seed)
    meds = sorted(statistics.median(rng.choices(values, k=len(values)))
                  for _ in range(draws))
    return meds[int(0.025 * draws)], meds[int(0.975 * draws) - 1]


def sign_test(diffs):
    """(two-sided exact binomial p, n_positive, n_negative) of paired differences, ties
    dropped."""
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    n = pos + neg
    if n == 0:
        return 1.0, pos, neg
    k = min(pos, neg)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail), pos, neg


def roughness(curve):
    """The total rise of a loss curve, in decades (0 for a monotone curve); None for a
    curve with fewer than 5 positive values."""
    y = [v for v in curve or [] if v is not None and v > 0]
    if len(y) < 5:
        return None
    logs = [math.log10(v) for v in y]
    return sum(max(0.0, b - a) for a, b in zip(logs, logs[1:]))


def median_roughness(have, jobs, *, key, field="train_curve"):
    """The median roughness of the recorded runs of `jobs`, or None if none is usable."""
    rs = [r for j in jobs
          if (rec := have.get(key(j))) is not None
          and (r := roughness(rec.get(field))) is not None]
    return median(rs) if rs else None


# --------------------------------------------------------------------- run outcomes

def degenerate(rec, *, first_record, min_acc):
    """A run that finished without training: its validation minimum is at or before
    step `first_record`, or its accuracy is below `min_acc`. False for a failed run."""
    if rec.get("status") != "ok":
        return False
    stop, acc = rec.get("stop"), rec.get("acc")
    return ((stop is not None and stop <= first_record)
            or (acc is not None and acc < min_acc))


def cell(have, jobs, *, key, field, reject=None):
    """(values of `field` over the usable runs of `jobs`, {failure: count} over the
    others); a run for which reject(record) holds counts as "collapsed"."""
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
    """b against a, paired job by job on `field` (a loss): the median difference b - a,
    its bootstrap interval `ci` and `resolved` (the interval excludes 0), the sign test's
    `p`, `b_better` (pairs where b is lower) of `n`, and the median ratio b / a over the
    pairs where both are positive. None if nothing pairs."""
    def usable(r):
        return (r is not None and r.get("status") == "ok"
                and r.get(field) is not None
                and not (reject is not None and reject(r)))

    diffs, ratios = [], []
    for ja, jb in zip(a_jobs, b_jobs):
        ra, rb = have.get(key(ja)), have.get(key(jb))
        if not (usable(ra) and usable(rb)):
            continue
        diffs.append(rb[field] - ra[field])
        if ra[field] > 0 and rb[field] > 0:
            ratios.append(rb[field] / ra[field])
    if not diffs:
        return None
    lo, hi = bootstrap(diffs)
    p, pos, neg = sign_test(diffs)
    return {"median": statistics.median(diffs), "ci": [lo, hi], "p": p,
            "b_better": neg, "n": pos + neg,
            "ratio_median": statistics.median(ratios) if ratios else None,
            "resolved": hi < 0.0 or lo > 0.0}


def same(label, new, old):
    """Print whether the re-run record `new`, as it would be stored, repeats every field of
    the stored record `old` but "seconds"; True if it does."""
    new = json.loads(json.dumps(new))
    diff = [k for k in old if k != "seconds" and new.get(k) != old[k]]
    print(f"  {label:55s} {'identical' if not diff else 'DIFFERS in ' + ', '.join(diff)}")
    return not diff
