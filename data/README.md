# data/

The records behind every table, figure and number of the paper. A `.jsonl.gz` file holds one
JSON object per run, keyed by its `key` field (`support.harness.records` reads them). The
stages that run write the same records, uncompressed, into `out/<script>/`, and every stage
that reads takes `--records out/<script>` to use those instead. Some files here drop fields
that fresh records carry (run times, curves no figure draws, a few diagnostics); no stage reads
those fields.

`raw/` is not in the repository: `hopfield_color.py` downloads MNIST t10k and the CIFAR-10
test batch into it on first use and checks their published MD5s.

`SHA256SUMS` lists every other file: `cd data && sha256sum -c SHA256SUMS`.

## nn/sweep: `scripts/nn_sweep.py` (Appendix D.1-D.3)

| file | records | written by | read by |
|---|---|---|---|
| regression.jsonl.gz | 2715 | rank, screen, report | tables, figures, replay, check |
| classification.jsonl.gz | 2738 | rank, screen, report | tables, replay, fields, check |
| picks.json | | rank, screen, report | replay |
| boundaries_binary.npz | | fields | figures, check |

## nn/numerics: `scripts/nn_numerics.py` (Appendix D.2)

| file | records | written by | read by |
|---|---|---|---|
| variants.jsonl.gz | 300 | bias, update | report, check |
| reference.jsonl.gz | 240 | (the regression report runs of nn/sweep at the recorded cells) | report |
| gap.jsonl.gz | 40 | gap | report, check |
| norms2h.jsonl.gz | 20 | norms2h | report, check |
| relaxed1h.jsonl.gz | 906 | relaxed1h-tune, relaxed1h | report, check |
| picks_relaxed1h.json | | relaxed1h-tune | relaxed1h, report, check |
| lagnorms1h.jsonl.gz | 120 | relaxed1h | report, check |
| relaxed2h.jsonl.gz | 867 | relaxed2h-tune, relaxed2h | report, check |
| picks_relaxed2h.json | | relaxed2h-tune | relaxed2h, report, check |

## nn/beyond: `scripts/nn_beyond.py` (Appendix D.4)

| file | records | written by | read by |
|---|---|---|---|
| limits.json | | limits | search, replay, check |
| picks.json | | control, search | report, table, replay, fields, check |
| depth.jsonl.gz | 1611 | control, search, report | table, replay, check |
| saddle.jsonl.gz | 474 | control, search, report | table, replay, check |
| blobs.jsonl.gz | 1062 | control, search, report | table, replay, check |
| variants.jsonl.gz | 708 | control, search, report | table, replay, check |
| controls_unified.jsonl.gz | 762 | control, report (backpropagation runs of every task; a re-run writes them into the task's own file) | table, replay, check |
| boundaries_multiclass.npz | | fields | check; `nn_sweep.py figures` |

## hopfield/digits: `scripts/hopfield_digits.py` (main text and Appendix E.2)

| file | records | written by | read by |
|---|---|---|---|
| selection.jsonl.gz | 1065 | rank, screen | report, check |
| heldout.jsonl.gz | 30 | heldout | report, figures, check; the reports and figures of hopfield_hub and hopfield_loop |

## hopfield/dynamics: `scripts/hopfield_dynamics.py` (Appendix E.3)

| file | records | written by | read by |
|---|---|---|---|
| steps.jsonl.gz | 25 | steps | grid, report, check |
| grid.jsonl.gz | 480 | grid | report, check |

## hopfield/capacity: `scripts/hopfield_capacity.py` (Appendix E.4)

| file | records | written by | read by |
|---|---|---|---|
| select.jsonl.gz | 2190 | select | replay, check |
| picks.json | | select | heldout, traj, report, figures, replay, check |
| heldout.jsonl.gz | 210 | heldout | report, figures, check |
| baselines.jsonl.gz | 420 | baselines | report, figures, check |
| hull.json | | hull | report, figures, check |
| traj.jsonl.gz | 12 | traj | report, figures, check |
| summary.json | | summary (from the files above) | `hopfield_fixed.py report, figures` |

## hopfield/hub, loop, windows, fixed, color: `scripts/hopfield_<name>.py` (Appendix E.5)

| file | records | written by | read by |
|---|---|---|---|
| hub/heldout.jsonl.gz | 60 | heldout | report, figures, check |
| loop/select.jsonl.gz | 102 | select | report, figures, check |
| loop/heldout.jsonl.gz | 30 | heldout | report, figures, check |
| windows/rank.jsonl.gz | 50 | rank | report, figures, check |
| windows/heldout.jsonl.gz | 90 | heldout | report, figures, check |
| fixed/candidates.json | 45 cells | (the candidate grid, an input) | select, report, check |
| fixed/selection.jsonl.gz | 330 | select | report, check |
| fixed/heldout.jsonl.gz | 210 | heldout | report, figures, check |
| color/records.jsonl.gz | 173 | select | report, figures, check |
| color/figure.json | 4 rows | (the paper figure's rows: cue, source, pixel error, phase-2 steps) | check |
