"""
Experiment Runner
=================

Runs the original-study algorithms (MNO, PSO, GWO, WOA, GA) on several workload
configurations with a fixed number of *iterations*, collects scheduling metrics,
computes summary statistics, performs Wilcoxon rank-sum tests of MNO against
each baseline and exports all results as CSV / JSON files.

For the equal-NFE comparison reported in the study, see ``benchmark.py``.

Output files are written to ``<RESULTS_DIR>``, which is taken from the
environment variable ``CAMNO_RESULTS_DIR`` (default: a ``results`` sub-directory
next to this script).

Authors
-------
Maanas Singal, Sanchit, Shaharyar Alam Ansari
SCSET, Bennett University, Greater Noida, India
"""

import os
import sys
import json
import time
import csv
import numpy as np
from typing import List, Dict, Any

# Make the sibling modules importable regardless of the working directory.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from cloud_env import CloudEnvironment, generate_workload, Task, VM
from mno import MNOAlgorithm, MNOConfig
from baselines import PSOAlgorithm, PSOConfig, GWOAlgorithm, GWOConfig, WOAAlgorithm, WOAConfig, GAAlgorithm, GAConfig


# ============================================================
# Directory configuration
# ============================================================

# No machine-specific location is hard-coded: the output directory is read from
# the environment variable CAMNO_RESULTS_DIR, with a "results" sub-directory
# next to this script as the fallback.
RESULTS_DIR = os.environ.get("CAMNO_RESULTS_DIR", os.path.join(SCRIPT_DIR, "results"))


# ============================================================
# Configuration
# ============================================================

N_RUNS = 5          # Independent runs per algorithm per workload
N_ITERATIONS = 200   # Iterations per run
POP_SIZE = 20        # Population size for all algorithms

# Workload definitions: number of tasks, number of VMs and instance seed.
WORKLOADS = {
    'small':  {'n_tasks': 50,  'n_vms': 10, 'seed': 42},
    'medium': {'n_tasks': 200, 'n_vms': 20, 'seed': 42},
    'large':  {'n_tasks': 500, 'n_vms': 40, 'seed': 42},
    'xlarge': {'n_tasks': 1000,'n_vms': 60, 'seed': 42},
}


def run_single(algorithm_name: str, fitness_fn, n_tasks: int, n_vms: int, seed: int) -> Dict[str, Any]:
    """Run a single algorithm and return its result record.

    Parameters
    ----------
    algorithm_name : {'MNO', 'PSO', 'GWO', 'WOA', 'GA'}
        Algorithm to run.
    fitness_fn : Callable
        Objective function (lower is better).
    n_tasks, n_vms : int
        Problem dimensions.
    seed : int
        Random seed of the run.

    Returns
    -------
    dict
        Best position / fitness, convergence history, wall-clock time and seed.
    """
    config_kwargs = {
        'max_iterations': N_ITERATIONS,
        'n_tasks': n_tasks,
        'n_vms': n_vms,
        'seed': seed,
    }

    start_time = time.time()

    if algorithm_name == 'MNO':
        cfg = MNOConfig(n_hyphae=POP_SIZE, **config_kwargs)
        algo = MNOAlgorithm(fitness_fn, cfg)
        best_pos, best_fit, history = algo.optimize()
    elif algorithm_name == 'PSO':
        cfg = PSOConfig(n_particles=POP_SIZE, **config_kwargs)
        algo = PSOAlgorithm(fitness_fn, cfg)
        best_pos, best_fit, history = algo.optimize()
    elif algorithm_name == 'GWO':
        cfg = GWOConfig(n_wolves=POP_SIZE, **config_kwargs)
        algo = GWOAlgorithm(fitness_fn, cfg)
        best_pos, best_fit, history = algo.optimize()
    elif algorithm_name == 'WOA':
        cfg = WOAConfig(n_whales=POP_SIZE, **config_kwargs)
        algo = WOAAlgorithm(fitness_fn, cfg)
        best_pos, best_fit, history = algo.optimize()
    elif algorithm_name == 'GA':
        cfg = GAConfig(pop_size=POP_SIZE, **config_kwargs)
        algo = GAAlgorithm(fitness_fn, cfg)
        best_pos, best_fit, history = algo.optimize()
    else:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")

    total_time = time.time() - start_time

    return {
        'algorithm': algorithm_name,
        'best_position': best_pos,
        'best_fitness': best_fit,
        'history': history,
        'total_time': total_time,
        'seed': seed,
    }


def collect_metrics(env: CloudEnvironment, result: Dict[str, Any]) -> Dict[str, Any]:
    """Re-evaluate the best schedule of a run and collect all scheduling metrics."""
    eval_result = env.evaluate(result['best_position'])
    return {
        'algorithm': result['algorithm'],
        'seed': result['seed'],
        'makespan': eval_result.makespan,
        'resource_utilization': eval_result.resource_utilization,
        'deadline_satisfaction': eval_result.deadline_satisfaction,
        'sla_violation_rate': eval_result.sla_violation_rate,
        'throughput': eval_result.throughput,
        'execution_time': result['total_time'],
        'load_balance': eval_result.load_balance,
        'cost': eval_result.cost,
        'fitness': result['best_fitness'],
    }


def run_experiments():
    """Run all experiments and save per-workload results, the pooled results and the histories.

    Returns
    -------
    tuple
        ``(all_results, all_histories)``: a list of metric records and a nested
        dictionary ``histories[workload][algorithm] -> list of per-run histories``.
    """
    results_dir = RESULTS_DIR
    os.makedirs(results_dir, exist_ok=True)

    all_results = []
    all_histories = {}

    for wl_name, wl_config in WORKLOADS.items():
        print(f"\n{'='*60}")
        print(f"Running experiments for workload: {wl_name}")
        print(f"  Tasks: {wl_config['n_tasks']}, VMs: {wl_config['n_vms']}")
        print(f"{'='*60}")

        # Generate workload
        tasks, vms = generate_workload(
            n_tasks=wl_config['n_tasks'],
            n_vms=wl_config['n_vms'],
            seed=wl_config['seed']
        )
        env = CloudEnvironment(tasks, vms)
        fitness_fn = env.fitness

        wl_results = []
        wl_histories = {}

        algorithms = ['MNO', 'PSO', 'GWO', 'WOA', 'GA']

        for algo_name in algorithms:
            print(f"\n  Running {algo_name}...")
            algo_metrics = []
            algo_histories = []

            # Use fewer runs for larger workloads to reduce the computation time
            n_runs = N_RUNS if wl_name in ['small', 'medium'] else 3

            for run in range(n_runs):
                seed = wl_config['seed'] + run * 100
                result = run_single(algo_name, fitness_fn, wl_config['n_tasks'], wl_config['n_vms'], seed)
                metrics = collect_metrics(env, result)
                metrics['workload'] = wl_name
                algo_metrics.append(metrics)
                algo_histories.append(result['history'])

                print(f"    Run {run+1}/{N_RUNS}: fitness={metrics['fitness']:.4f}, "
                      f"makespan={metrics['makespan']:.4f}, time={metrics['execution_time']:.2f}s")

            wl_results.extend(algo_metrics)
            wl_histories[algo_name] = algo_histories

            # Print summary
            fitnesses = [m['fitness'] for m in algo_metrics]
            print(f"  {algo_name} Summary: mean={np.mean(fitnesses):.4f} ± {np.std(fitnesses):.4f}")

        all_results.extend(wl_results)
        all_histories[wl_name] = wl_histories

        # Save workload results
        wl_file = os.path.join(results_dir, f'results_{wl_name}.csv')
        save_results_csv(wl_results, wl_file)
        print(f"\n  Results saved to: {wl_file}")

    # Save all results
    all_file = os.path.join(results_dir, 'results_all.csv')
    save_results_csv(all_results, all_file)

    # Save histories for convergence plots
    histories_file = os.path.join(results_dir, 'histories.json')
    serializable_histories = {}
    for wl_name, wl_hist in all_histories.items():
        serializable_histories[wl_name] = {}
        for algo_name, algo_runs in wl_hist.items():
            serializable_histories[wl_name][algo_name] = algo_runs
    with open(histories_file, 'w') as f:
        json.dump(serializable_histories, f, indent=2)

    print(f"\nAll results saved to: {all_file}")
    print(f"Histories saved to: {histories_file}")

    return all_results, all_histories


def save_results_csv(results: List[Dict], filepath: str):
    """Write a list of metric records to a CSV file with a fixed column order."""
    if not results:
        return
    fieldnames = ['algorithm', 'workload', 'seed', 'makespan', 'resource_utilization',
                  'deadline_satisfaction', 'sla_violation_rate', 'throughput',
                  'execution_time', 'load_balance', 'cost', 'fitness']
    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({k: row[k] for k in fieldnames})


def compute_statistics(all_results: List[Dict]):
    """Compute descriptive statistics (mean, std, min, max, median) per workload,
    algorithm and metric, and save them as ``summary_statistics.csv``."""
    results_dir = RESULTS_DIR

    from collections import defaultdict
    grouped = defaultdict(lambda: defaultdict(list))

    # Group the records by (workload, algorithm) using the 'workload' field of each record.
    for r in all_results:
        grouped[r['workload']][r['algorithm']].append(r)

    # Generate summary statistics CSV
    summary_rows = []
    for wl_name in WORKLOADS:
        for algo_name in ['MNO', 'PSO', 'GWO', 'WOA', 'GA']:
            metrics_list = grouped[wl_name][algo_name]
            if not metrics_list:
                continue

            for metric in ['fitness', 'makespan', 'resource_utilization', 'deadline_satisfaction',
                          'sla_violation_rate', 'throughput', 'execution_time', 'load_balance', 'cost']:
                values = [m[metric] for m in metrics_list]
                summary_rows.append({
                    'workload': wl_name,
                    'algorithm': algo_name,
                    'metric': metric,
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'median': np.median(values),
                })

    summary_file = os.path.join(results_dir, 'summary_statistics.csv')
    if summary_rows:
        fieldnames = ['workload', 'algorithm', 'metric', 'mean', 'std', 'min', 'max', 'median']
        with open(summary_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in summary_rows:
                writer.writerow(row)
        print(f"Summary statistics saved to: {summary_file}")

    return summary_rows


def run_statistical_tests(all_results: List[Dict]):
    """Run Wilcoxon rank-sum tests comparing MNO against each baseline.

    For fitness and makespan, the test statistic, the two-sided p-value
    (significance level 0.05) and the relative improvement of the mean are
    stored in ``statistical_tests.csv``.
    """
    from collections import defaultdict
    from scipy import stats

    results_dir = RESULTS_DIR

    grouped = defaultdict(lambda: defaultdict(list))
    # Group the records by (workload, algorithm) using the 'workload' field of each record.
    for r in all_results:
        grouped[r['workload']][r['algorithm']].append(r)

    test_rows = []

    for wl_name in WORKLOADS:
        mno_fitnesses = [m['fitness'] for m in grouped[wl_name]['MNO']]
        mno_makespans = [m['makespan'] for m in grouped[wl_name]['MNO']]

        for baseline in ['PSO', 'GWO', 'WOA', 'GA']:
            baseline_fitnesses = [m['fitness'] for m in grouped[wl_name][baseline]]
            baseline_makespans = [m['makespan'] for m in grouped[wl_name][baseline]]

            if len(mno_fitnesses) < 2 or len(baseline_fitnesses) < 2:
                continue

            # Wilcoxon rank-sum test for fitness
            try:
                stat_f, p_f = stats.ranksums(mno_fitnesses, baseline_fitnesses)
            except Exception:
                stat_f, p_f = 0, 1.0

            # Wilcoxon rank-sum test for makespan
            try:
                stat_m, p_m = stats.ranksums(mno_makespans, baseline_makespans)
            except Exception:
                stat_m, p_m = 0, 1.0

            # Relative improvement of the mean (positive = MNO is better, lower is better)
            improvement_f = (np.mean(baseline_fitnesses) - np.mean(mno_fitnesses)) / np.mean(baseline_fitnesses) * 100
            improvement_m = (np.mean(baseline_makespans) - np.mean(mno_makespans)) / np.mean(baseline_makespans) * 100

            test_rows.append({
                'workload': wl_name,
                'baseline': baseline,
                'metric': 'fitness',
                'mno_mean': np.mean(mno_fitnesses),
                'baseline_mean': np.mean(baseline_fitnesses),
                'test_statistic': stat_f,
                'p_value': p_f,
                'significant_005': 'Yes' if p_f < 0.05 else 'No',
                'improvement_pct': improvement_f,
            })
            test_rows.append({
                'workload': wl_name,
                'baseline': baseline,
                'metric': 'makespan',
                'mno_mean': np.mean(mno_makespans),
                'baseline_mean': np.mean(baseline_makespans),
                'test_statistic': stat_m,
                'p_value': p_m,
                'significant_005': 'Yes' if p_m < 0.05 else 'No',
                'improvement_pct': improvement_m,
            })

    test_file = os.path.join(results_dir, 'statistical_tests.csv')
    if test_rows:
        fieldnames = ['workload', 'baseline', 'metric', 'mno_mean', 'baseline_mean',
                      'test_statistic', 'p_value', 'significant_005', 'improvement_pct']
        with open(test_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in test_rows:
                writer.writerow(row)
        print(f"Statistical tests saved to: {test_file}")

    return test_rows


def run_improvement_pct(all_results: List[Dict]):
    """Compute the percentage improvement of MNO over each baseline for every metric.

    The sign convention is such that a positive value always means that MNO is
    better: for "lower is better" metrics the improvement is
    ``(baseline - MNO) / baseline``, for "higher is better" metrics it is
    ``(MNO - baseline) / baseline``.  Results are saved to
    ``improvement_percentages.csv``.
    """
    from collections import defaultdict

    results_dir = RESULTS_DIR

    grouped = defaultdict(lambda: defaultdict(list))
    # Group the records by (workload, algorithm) using the 'workload' field of each record.
    for r in all_results:
        grouped[r['workload']][r['algorithm']].append(r)

    rows = []
    for wl_name in WORKLOADS:
        for metric in ['fitness', 'makespan', 'resource_utilization', 'deadline_satisfaction',
                       'sla_violation_rate', 'throughput', 'load_balance', 'cost']:
            mno_val = np.mean([m[metric] for m in grouped[wl_name]['MNO']])
            for baseline in ['PSO', 'GWO', 'WOA', 'GA']:
                bl_val = np.mean([m[metric] for m in grouped[wl_name][baseline]])
                if bl_val != 0:
                    if metric in ['sla_violation_rate', 'cost']:  # Lower is better
                        imp = (bl_val - mno_val) / bl_val * 100
                    elif metric in ['resource_utilization', 'deadline_satisfaction', 'throughput', 'load_balance']:
                        imp = (mno_val - bl_val) / bl_val * 100 if bl_val != 0 else 0
                    else:  # fitness, makespan - lower is better
                        imp = (bl_val - mno_val) / bl_val * 100
                else:
                    imp = 0

                rows.append({
                    'workload': wl_name,
                    'baseline': baseline,
                    'metric': metric,
                    'mno_value': mno_val,
                    'baseline_value': bl_val,
                    'improvement_pct': imp,
                })

    imp_file = os.path.join(results_dir, 'improvement_percentages.csv')
    if rows:
        fieldnames = ['workload', 'baseline', 'metric', 'mno_value', 'baseline_value', 'improvement_pct']
        with open(imp_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        print(f"Improvement percentages saved to: {imp_file}")

    return rows


if __name__ == '__main__':
    print("=" * 60)
    print("MNO Cloud Scheduling Experiments")
    print("=" * 60)

    all_results, all_histories = run_experiments()

    print("\n" + "=" * 60)
    print("Computing Statistics")
    print("=" * 60)
    compute_statistics(all_results)

    print("\n" + "=" * 60)
    print("Running Statistical Tests")
    print("=" * 60)
    run_statistical_tests(all_results)

    print("\n" + "=" * 60)
    print("Computing Improvement Percentages")
    print("=" * 60)
    run_improvement_pct(all_results)

    print("\n" + "=" * 60)
    print("All experiments completed!")
    print("=" * 60)
