# CPWA sheaves

Code for *Navigating the CPWA Sheaf* (Vicente Bosca and Robert Ghrist). A cellular sheaf is
CPWA when its restriction maps are continuous piecewise affine; here every such map is a small
ReLU network. This repository holds:

- `sheaf/`, a small library to build CPWA sheaves, run flows on them (heat flow, Momentum,
  RMSProp, Adam) and train their restriction maps by joint diffusion;
- `notebook.ipynb`, which builds every sheaf of the main text and draws all of its figures;
- `scripts/`, one script per appendix experiment: the tuning protocols, the held-out runs, and
  every table, figure and number of the appendices;
- `data/`, the recorded results of those runs (8 MB), so every table and figure can be rebuilt
  in seconds without re-running anything.

## Installation

Python 3.12. The results were recorded with the versions in `requirements.txt` (PyTorch 2.13.0
CPU build, NumPy 2.5.1, Matplotlib 3.11.1); the `check` stages below compare re-runs with the
records bit for bit, which needs those versions.

```bash
python3.12 -m venv .venv
.venv/bin/pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
```

A GPU build of PyTorch also works with the library (nothing in it fixes the device), but the
recorded numbers were produced on the CPU.

## Quick start

```bash
.venv/bin/jupyter lab notebook.ipynb
```

The notebook runs in about five minutes on one core and writes the main-text figures to
`figures/`. A first sheaf, the one-edge trap sheaf of the paper:

```python
from sheaf import CellularSheaf, Graph, infer
from support import toy

trap = CellularSheaf(Graph(2, [(0, 1)]), vertex_dim=1, edge_dim=3, hidden_dims=[2])
toy.set_weights(trap.source_maps[0], W0=[[2.], [-2.]], b0=[1., 1.],
                W1=[[1/2, -1/2], [-1., -1.], [0., 0.]], b1=[0., 0., 0.])
toy.set_weights(trap.target_maps[0], W0=[[12.], [-12.]], b0=[1., 1.],
                W1=[[0., 0.], [-1/66, -2/11], [3/110, 3/110]], b1=[0., -119/66, -39/110])

x0 = toy.points([(-1., 0.), (-1., 1.)])                  # two 0-cochains, shape (2, 2, 1)
heat = infer(trap, x0, optimizer="gd", lr=0.03, steps=20000)
adam = infer(trap, x0, optimizer="adam_nobc", lr=0.03, steps=20000)
```

## The library

| module | what it holds |
|---|---|
| `graph` | `Graph`: an oriented graph whose vertices are free or stubborn (pinned) |
| `maps` | `RestrictionMap`: a ReLU network, an affine map, or a fixed multiple of the identity |
| `potentials` | the edge potentials, squared (the Dirichlet energy) and L1, and the output-edge losses |
| `sheaf` | `CellularSheaf`: coboundary, energy, its explicit gradient, the Laplacian |
| `dynamics` | the optimizers: `gd`, `momentum`, `rmsprop`, `adam`, `adam_nobc` (Adam without bias correction) |
| `infer` | `infer`: run a flow on the free vertices, the rest held at their values |
| `joint` | `train_joint`: relax the hidden vertices and learn the maps together (sequential or simultaneous update) |
| `network` | the layered sheaf of a ReLU network, trained by joint diffusion or by backpropagation |
| `hopfield` | the central-unit sheaf, an associative memory for +-1 patterns |

PyTorch's Momentum step is `b <- beta b + g, x <- x - lr b`, the paper's moving average with
`eta = lr / (1 - beta)`. `support/` holds what is specific to the paper: the toy sheaves, the
tasks, the protocols, batched versions of the Hopfield flows with their gradients written out
(each tested against the library), and the figure code.

## Reproducing the paper

Every script runs from the repository root and takes stages:

```bash
.venv/bin/python scripts/nn_sweep.py tables figures        # from the records in data/, seconds
.venv/bin/python scripts/nn_sweep.py check                 # re-run a subset, compare with the records
.venv/bin/python scripts/nn_sweep.py rank screen report    # the protocol itself, from scratch
```

- **Run stages** (`rank`, `screen`, `select`, `heldout`, ..., and `report` in `nn_sweep.py` and
  `nn_beyond.py`, which trains the held-out runs) train and record. They append one JSONL line
  per run to `out/<script>/`, skip any run already recorded, and so resume after an
  interruption. `--workers N` runs N processes with one thread each. `fields` (in `nn_sweep.py`
  and `nn_beyond.py`) retrains the runs behind fig:nn-boundaries and saves their decision fields.
- **Report stages** (`report` in the other scripts, `tables`, `table`, `figures`) read the
  records in `data/` by default, or a run directory with `--records out/<script>`. Figures go
  to `figures/`.
- **`check`** re-runs a small subset from scratch (minutes) and compares it with the records in
  `data/`; it exits with status 1 on any difference. Where a script has a `replay` stage (or its
  `check` includes one), the selection is re-derived from the records by the same code that made
  it, and must land on the recorded picks without training anything. `trap.py` has no `check`:
  it runs in full in minutes.

| paper | script | check | full re-run |
|---|---|---|---|
| main text: fig:trap-sheaf, fig:optimizer-trajectories, fig:nn-regression, fig:two-pattern, fig:hopfield-retrieval | `notebook.ipynb` | 5 min | — |
| App. A: tab:trap-optimizers, Δt/4 and Δt/10 | `scripts/trap.py` | — | 8 min |
| App. D.1-D.3: tab:nn-hyper, tab:nn-results, fig:nn-regression, fig:nn-bands, fig:nn-boundaries | `scripts/nn_sweep.py` | 3 min | 38 CPU-h |
| App. D.2: bias correction, update order, relaxation gap, relaxed runs | `scripts/nn_numerics.py` | 3 min | 94 CPU-h |
| App. D.4: tab:nn-beyond | `scripts/nn_beyond.py` | 1.5 min | 75 CPU-h |
| ssec:hopfield and App. E.2: the choice of omega and c, held-out recall, the quoted numbers | `scripts/hopfield_digits.py` | 15 s | 0.6 CPU-h |
| main text tab:hopfield-dynamics; App. E.3: tab:hopfield-steps, tab:hopfield-phase-grid | `scripts/hopfield_dynamics.py` | 1.5 min | 5.2 CPU-h |
| App. E.4: fig:hopfield-capacity, the convex-hull condition | `scripts/hopfield_capacity.py` | 10 s | 12.5 CPU-h |
| App. E.5: distributed-hub sheaf | `scripts/hopfield_hub.py` | 1.5 min | 0.9 CPU-h |
| App. E.5: window sheaf | `scripts/hopfield_windows.py` | 30 s | 0.5 CPU-h |
| App. E.5: loop sheaf | `scripts/hopfield_loop.py` | 40 s | 1.5 CPU-h |
| App. E.5: fixed-stalk sheaf | `scripts/hopfield_fixed.py` | 20 s | 17 CPU-h |
| App. E.5: grayscale and color images | `scripts/hopfield_color.py` | 70 s | 11 CPU-h |

Each script's docstring states its protocol as the code applies it: seed bands, grids, how a
grid is extended, and the rules a candidate has to pass. `--help` lists the stages.

## Verifying

```bash
.venv/bin/python -m pytest                     # library, engines, and every paper number (2 min)
```

The test suite covers the library, checks each batched engine against the library's own flow
(identical read-outs, states equal to rounding), and rebuilds every table and quoted number of
the paper from `data/` and compares it with the printed value.

Reproducing the numbers bit for bit needs the recorded versions and one thread per run (every
script sets it). The trap and two-pattern figures in the paper were rendered with Matplotlib
3.10.8; with 3.11.1 the same data gives panels about four pixels larger.

## Data

`data/` holds the records of every run behind the appendices, filtered to what the reports,
figures and selection replays read. `data/README.md` lists each file with its number of
records and the stages that write and read it; `data/SHA256SUMS` holds their checksums. The
MNIST and CIFAR-10 test sets used by `scripts/hopfield_color.py` are downloaded on first use
into `data/raw/` and checked against their published MD5 sums.

## License

MIT; see `LICENSE`.
