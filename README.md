# Centered convex Q-formulations for robust MDPs

This repository reproduces the numerical experiments in the paper and its appendix.
The fastest way to check the reported results is to regenerate the tables and plots
from the included case records. Each experiment can also be run from its model
generator. All inputs are local. No dataset downloads, accounts or solver keys are needed.

## Quick start

Run these commands from the repository root in a POSIX shell. Use Python 3.13.
The pinned environment was tested on macOS with Apple silicon. Some drivers use
POSIX file locks. On Windows use a Linux environment such as WSL.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --results-only --out runs/paper
python -m unittest discover -v
```

Open `runs/paper/figures/` for the plots. Table bodies in LaTeX and numerical
summaries in CSV or JSON are in `runs/paper/`. The first run may build a font
cache. Keep Python assertions enabled. The tests check KL solutions, transitions,
policy invariance, sample pairing, parameter selection, pilot feasibility,
archived handoffs, timing coverage and the rebuilt exhibits.

To exercise all five pipelines on a reduced case set, run

```sh
python reproduce.py --smoke --workers 4
```

The smoke test and fresh timing runs compile the native kernels in their output
directory. Install a C++17 compiler and an SDK on macOS. Set `CXX` to a compiler
executable if `c++` is unavailable. The table and plot rebuild needs no compiler.
The smoke test writes individual results and skips full-sample summaries.

## From each exhibit to the underlying cases

| Paper result | Experiment name | Input records under `results/` | Main generated files |
| --- | --- | --- | --- |
| Table 1, Figure 1 and appendix refinement gains | `recentering` | `refinement_points.csv`, `workload.csv` | `environments.tex`, `warm_start_summary.csv`, `warm_start_curves.csv`, `warm_start_average.pdf`, `warm_start_mp_policy.pdf`, `refinement_gains.pdf` |
| Value spread and appendix details | `value_spread` | `value_spread.csv`, `spread_handoffs.zip` | `value_spread.tex`, `value_spread_counts.tex`, `value_spread_summary.csv` |
| Figure 2, Garnet refinement time | `timing` | `timing.csv` | `Garnet_refinement.pdf`, `Garnet_summary.csv`, `Garnet_centers.csv` |
| Figure 3, sampled Garnet and appendix connectivity | `sampled_garnet` | `sampled_garnet.csv` | `structured_garnet.pdf`, `sampled_key.pdf`, `sampled_connectivity.pdf`, `sampled_curves.csv` |
| Figure 3, maintenance with a crew constraint | `maintenance` | `maintenance.csv`, `reference.json`, `start_audit.json`, `refinement_start.npz` | `constrained_maintenance.pdf`, `maintenance_summary.csv`, `crew_constraint.json` |

The PDF files are in the `figures/` subdirectory of each output. The LaTeX
tables contain the numerical entries without manuscript captions and labels.
See [PROTOCOL.md](PROTOCOL.md) for seed lists, workload accounting, reference
numbers and a documented sensitivity of the value-spread comparison to the Phase I solution.

## Fresh runs

Select one or more commands below. Each one writes into a new timestamped
directory under `runs/`. To choose another destination, supply `--out` with
a path that does not exist. Partial runs render only the selected experiment.
The supplied data in `results/` stay intact.

```sh
python reproduce.py --experiment recentering
python reproduce.py --experiment value_spread
python reproduce.py --experiment timing
python reproduce.py --experiment sampled_garnet
python reproduce.py --experiment maintenance
```

To recompute all five experiments in sequence, run
`python reproduce.py --experiment all`. This uses the selected settings in
`configs/`. Add `--calibrate` to an experiment command to rerun its development
search first. For example, `python reproduce.py --experiment sampled_garnet --calibrate`
selects the steps on independent development data and evaluates the winners.
The search leaves the experimental design, candidate sets and empirical fallback
rules fixed. The drivers default to six workers with one numerical thread each.
Use `--workers 2` on a smaller machine.

For a separate check of the value-spread comparison, run

```sh
python reproduce.py --replay-spread --out runs/replay
```

This regenerates the shifted models, restores all 180 archived Phase I points,
and reruns the conic solves, robust value iteration (RVI), operator extrapolation
(OE) and Mirror-Prox (MP). Compare the resulting summary with
`runs/paper/value_spread_summary.csv`. The command `--experiment value_spread`
also recomputes Phase I and can give different centers and certificates.

### Resource planning

On the validation machine the archived rebuild took a few seconds with a warm
font cache. The smoke test took about a minute. Sampled maintenance took about a
minute, and sampled Garnet and value spread each took roughly ten minutes with
three or four workers. Allow hours and several GB of scratch space for the larger
runs, especially recentering, fresh timing and optional calibration. These are
planning estimates. Machine load affects elapsed time and time-limited cases.

### Code map

- `experiments/` contains one driver per experiment and the record writers.
- `src/rmdp/` contains shared robust Bellman and KL routines, saddle operators,
  solvers and model generators.
- `src/recentering/`, `src/value_spread/`, `src/centered/` and `src/conic/`
  implement the first two experiments. The suffix averages are in `src/centered/suffix.py`.
- `src/timing/` contains the C++17 implementation, development search, budget
  discovery, replay, checks and benchmark plots.
- `src/sampled/` and `src/policy_constraints/` implement the sampling methods,
  the maintenance model and constrained projections.
- `figures/report.py` and `figures/panels.py` compute the summaries and figures
  from case records. `validation/` contains a separate check of the spread experiment.
- `runs/` is ignored by Git. It can contain machine-specific paths, compiled
  libraries and diagnostics. Keep it outside any copy shared for anonymous review.
