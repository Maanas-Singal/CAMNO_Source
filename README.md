# CAMNO_Source

Source code accompanying the study of **CAMNO**, an enhanced re-design of the Mycelium Network Optimization (MNO) metaheuristic for task scheduling on heterogeneous cloud virtual machines (VMs). The repository contains the scheduling environment, the proposed algorithm, the original MNO and all comparison baselines, the experimental protocol, and the scripts that turn the raw results into the statistics, LaTeX tables and figures of the manuscript.

## Authors

Maanas Singal, Sanchit, Shaharyar Alam Ansari

School of Computer Science Engineering and Technology, Bennett University, Greater Noida, India

## Overview

Independent tasks are assigned to heterogeneous VMs. A candidate solution is an assignment vector `x` in `{0, ..., M-1}^N` (task `i` runs on VM `x_i`), and the scalarised objective (lower is better) combines

| Term | Weight | Description |
|------|--------|-------------|
| Makespan | 0.5 | Largest VM finish time |
| Cost / makespan | 0.2 | VM usage cost, normalised by makespan |
| SLA violation rate | 0.2 (x 100) | Share of deadline-bearing tasks that finish late |
| Load imbalance | 0.1 (x 50) | Coefficient of variation of the VM loads |

All algorithms are compared at an **identical number of objective function evaluations (NFE)**. CAMNO keeps every mechanism of the original MNO but replaces it with a formally specified counterpart:

| MNO mechanism | CAMNO counterpart |
|---------------|-------------------|
| Random initial spores | (C1) Inoculation with heuristic schedules (MCT, Min-Min, Max-Min) |
| Random branching | (G1) Physarum translocation, (G5) Levy spore dispersal |
| (none) | (G3) Chemotropic tip growth, (G4) Deadline chemotaxis |
| Reinforcement (crossover) | (G2) Anastomosis: VM-block hyphal fusion |
| Nutrient diffusion | (C2) Physarum conductivity memory, (C4) Adaptive operator allocation |
| Pruning | (C5) Network contraction, (C6) Sclerotium regeneration |

## Repository contents

| File | Purpose |
|------|---------|
| `cloud_env.py` | Reference (sequential) scheduling environment, objective function and seeded workload generator |
| `fast_env.py` | Vectorised, budget-aware evaluator (`FastCloudEnv`, `BudgetedProblem`); verified against `cloud_env.py` by `verify_fast_env()` |
| `heuristics.py` | Constructive list schedulers: MCT, Min-Min, Max-Min, deadline-aware MCT, randomised MCT |
| `camno.py` | The proposed CAMNO algorithm and its configuration, including the component switches used for ablation |
| `mno.py` | Original MNO algorithm (reference method) |
| `baselines.py` | Classical baselines adapted to the discrete problem: PSO, GWO, WOA, GA |
| `sota_baselines.py` | Eight recent (2023-2025) metaheuristics: RIME, COA, HO, SBOA, EEFO, APO, SFOA, MSO |
| `benchmark.py` | Equal-NFE experiment runner (multi-process, resumable); writes the raw result files |
| `experiment_runner.py` | Fixed-iteration runner for the original-study algorithms (MNO, PSO, GWO, WOA, GA) with summary statistics and Wilcoxon rank-sum tests |
| `analysis.py` | Statistical analysis (Holm-corrected Wilcoxon tests, Vargha-Delaney A12, Friedman test) and LaTeX table / macro generation |
| `make_figures.py` | Publication figures (vector PDF and PNG preview) |

## Requirements

* Python 3.9 or newer is recommended (the code was tested with Python 3.13)
* NumPy, SciPy, pandas
* Matplotlib 3.10 or newer (the box plots use the `orientation` argument)

Versions used for testing: NumPy 2.5, SciPy 1.18, pandas 3.0, Matplotlib 3.11.

```bash
pip install numpy scipy pandas matplotlib
```

The generated LaTeX tables use the packages `booktabs`, `multirow`, `graphicx` (for `\rotatebox` and `\resizebox`) and `cleveref` (for `\cref`).

## Directory configuration

No machine-specific path is hard-coded. Input and output locations are read from the following environment variables; if a variable is not set, the default is a sub-directory next to the scripts.

| Variable | Used by | Default | Content |
|----------|---------|---------|---------|
| `CAMNO_RESULTS_DIR` | all runners, `analysis.py`, `make_figures.py` | `results/` | Raw runs (`*_runs.csv`), traces (`*_traces.jsonl`) and derived CSV files |
| `CAMNO_TABLES_DIR` | `analysis.py` | `tables/` | Generated LaTeX tables and macros (`*.tex`) |
| `CAMNO_FIGURES_DIR` | `make_figures.py` | `figures/` | Generated figures (`*.pdf`, `*.png`) |

```bash
# Linux / macOS
export CAMNO_RESULTS_DIR=<RESULTS_DIR>
export CAMNO_TABLES_DIR=<TABLES_DIR>
export CAMNO_FIGURES_DIR=<FIGURES_DIR>

# Windows (PowerShell)
$env:CAMNO_RESULTS_DIR = "<RESULTS_DIR>"
```

Replace the `<...>` placeholders with directories of your choice.

## Usage

Run all commands from the directory that contains the scripts.

### 1. Run the benchmark

```bash
python benchmark.py                 # all suites (default)
python benchmark.py main ablation   # selected suites only
```

| Suite | Content |
|-------|---------|
| `heuristic` | Deterministic list schedulers MCT / Min-Min / Max-Min, one run per workload |
| `main` | CAMNO vs MNO vs eight 2023-2025 metaheuristics; 4 workloads x 30 runs |
| `ablation` | CAMNO component knock-outs; medium and large workloads x 15 runs |
| `unseen` | All algorithms on four fresh instances (instance seeds 7 and 2024) x 10 runs |
| `seeded` | Baselines started from the same heuristic inoculum as CAMNO; medium and large x 15 runs |
| `extended` | Baselines with three times the NFE budget; medium and large x 15 runs |
| `legacy` | PSO / GWO / WOA / GA and random search under the same equal-NFE protocol; medium x 15 runs |

Results are appended to `<RESULTS_DIR>/<suite>_runs.csv`, convergence traces to `<RESULTS_DIR>/<suite>_traces.jsonl`. An interrupted run resumes automatically because completed `(workload, algorithm, run)` triples are skipped. The number of worker processes is the `workers` argument of `run_suite` (default 2).

| Workload | Tasks x VMs | NFE budget |
|----------|-------------|------------|
| small | 50 x 10 | 10,000 |
| medium | 200 x 20 | 20,000 |
| large | 500 x 40 | 30,000 |
| xlarge | 1000 x 60 | 40,000 |

The four main workloads use instance seed 42 (the `unseen` suite uses seeds 7 and 2024); independent runs use the seeds `1000 + r`.

### 2. Analyse the results

```bash
python analysis.py
```

`analysis.py` needs at least the `heuristic` and `main` suites. It writes the summary and test results to `<RESULTS_DIR>` (`summary_main.csv`, `stats_main.csv`, `friedman_posthoc.csv`, `friedman_ranks.csv`, `convergence_speed.csv`, `analysis_summary.json`) and the LaTeX tables and result macros to `<TABLES_DIR>` (`tab_*.tex`, `numbers.tex`). Tables for the supplementary suites are produced when the corresponding result files exist.

### 3. Create the figures

```bash
python make_figures.py              # all figures
python make_figures.py --no-ops     # skip the operator-probability figure
```

The operator figure re-runs CAMNO once on two instances, so it takes longer than the other figures. Run `analysis.py` before this script, because some figures read the files it produces.

### 4. Optional

```bash
# Check that the vectorised evaluator reproduces the reference implementation
python -c "from fast_env import verify_fast_env; print(verify_fast_env())"

# Fixed-iteration experiments of the original study (MNO, PSO, GWO, WOA, GA)
python experiment_runner.py
```

## Using CAMNO in your own code

```python
from cloud_env import generate_workload
from fast_env import FastCloudEnv, BudgetedProblem
from camno import CAMNO, CAMNOConfig

tasks, vms = generate_workload(n_tasks=200, n_vms=20, seed=42)
env = FastCloudEnv(tasks, vms)
problem = BudgetedProblem(env, max_nfe=20_000)

best_assignment, best_fitness = CAMNO(problem, CAMNOConfig(), seed=1).run()
print(best_fitness, env.metrics(best_assignment)["makespan"])
```

Individual mechanisms can be switched off through the `use_*` flags of `CAMNOConfig`, for example `CAMNOConfig(use_chemotaxis=False)`.

## Reproducibility notes

* Instances are fully determined by `(n_tasks, n_vms, seed)`; the random number generators of all algorithms are seeded per run.
* All comparisons are made at an equal number of function evaluations: every algorithm is run through `BudgetedProblem`, which counts evaluations and stops the optimiser when the budget is used up.
* Wall-clock times depend on the hardware and on the number of worker processes.

## Citation

If you use this code, please cite the accompanying manuscript:

```bibtex
@article{<CITATION_KEY>,
  author  = {Singal, Maanas and Sanchit and Ansari, Shaharyar Alam},
  title   = {<TITLE>},
  journal = {<JOURNAL>},
  year    = {<YEAR>}
}
```

## License

LICENSE: to be disclosed shortly.
