"""
Cloud Scheduling Simulation Environment
=======================================

Reference (sequential) implementation of the independent-task scheduling
problem on heterogeneous cloud virtual machines (VMs).  The module defines

* tasks with heterogeneous computational demands, data sizes and deadlines,
* VMs with heterogeneous speeds, capacities, bandwidths and usage costs,
* a scalarised multi-objective fitness (lower is better) combining makespan,
  monetary cost, SLA violations and load imbalance, and
* a seeded synthetic workload generator.

The vectorised, budget-aware evaluator used in the large-scale experiments
(``fast_env.py``) is verified against this reference implementation.

Authors
-------
Maanas Singal, Sanchit, Shaharyar Alam Ansari
SCSET, Bennett University, Greater Noida, India
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class Task:
    """A single independent task (cloudlet) to be scheduled."""
    id: int
    length: float          # in MI (Million Instructions)
    cpu_req: float         # CPU cores required
    mem_req: float         # Memory in GB required
    deadline: float        # in seconds (-1 means no deadline)
    data_size: float       # Input data size in MB


@dataclass
class VM:
    """A virtual machine on which tasks can be executed."""
    id: int
    mips: float            # Million Instructions Per Second
    cpu_cap: float         # CPU cores available
    mem_cap: float         # Memory in GB available
    cost_per_sec: float    # Cost per second of usage
    bw: float              # Bandwidth in MB/s


@dataclass
class SchedulingResult:
    """Container for all quality metrics of one evaluated schedule."""
    makespan: float
    resource_utilization: float
    deadline_satisfaction: float
    sla_violation_rate: float
    throughput: float
    execution_time: float
    load_balance: float
    cost: float
    task_assignments: List[int]  # vm_id for each task
    vm_finish_times: List[float]
    per_task_finish_times: List[float]


class CloudEnvironment:
    """Cloud scheduling simulation environment.

    Tasks assigned to the same VM are executed sequentially in index order
    (first-come-first-served); the processing time of a task on a VM is the
    sum of its execution time (``length / mips``) and its data-transfer time
    (``data_size / bw``).

    Parameters
    ----------
    tasks : list of Task
        Tasks to be scheduled.
    vms : list of VM
        Available virtual machines.
    transfer_cost_rate : float, default 0.01
        Cost rate for data transfer (retained for API completeness; it does
        not enter the objective used in the study).
    """

    def __init__(self, tasks: List[Task], vms: List[VM], transfer_cost_rate: float = 0.01):
        self.tasks = tasks
        self.vms = vms
        self.n_tasks = len(tasks)
        self.n_vms = len(vms)
        self.transfer_cost_rate = transfer_cost_rate

    def evaluate(self, assignment: np.ndarray) -> SchedulingResult:
        """Evaluate a scheduling assignment.

        Parameters
        ----------
        assignment : np.ndarray, shape (n_tasks,)
            ``assignment[i] = j`` means that task ``i`` is assigned to VM ``j``.
            Out-of-range indices are clipped to the valid VM range.

        Returns
        -------
        SchedulingResult
            All scheduling metrics (makespan, utilisation, SLA statistics,
            throughput, load balance, cost, and per-task finish times).
        """
        import time as _time
        start = _time.time()

        assignment = np.array(assignment, dtype=int)
        # Clamp to valid VM indices
        assignment = np.clip(assignment, 0, self.n_vms - 1)

        # Calculate finish time for each task on its assigned VM
        task_finish_times = np.zeros(self.n_tasks)
        vm_loads = [0.0] * self.n_vms
        vm_task_counts = [0] * self.n_vms

        for i in range(self.n_tasks):
            vm_idx = assignment[i]
            vm = self.vms[vm_idx]
            task = self.tasks[i]

            # Execution time = task_length / vm_mips
            exec_time = task.length / vm.mips
            # Data transfer time
            transfer_time = task.data_size / vm.bw if vm.bw > 0 else 0
            # Total time for this task
            task_time = exec_time + transfer_time

            # Finish time = VM's current load + task time
            task_finish_times[i] = vm_loads[vm_idx] + task_time
            vm_loads[vm_idx] += task_time
            vm_task_counts[vm_idx] += 1

        # Makespan = max finish time across all VMs
        makespan = max(vm_loads) if vm_loads else 0.0

        # Resource utilization (average across VMs)
        max_possible = makespan * self.n_vms
        total_busy = sum(vm_loads)
        resource_utilization = total_busy / max_possible if max_possible > 0 else 0.0

        # Deadline satisfaction: fraction of deadline-bearing tasks finishing in time
        met_deadline = 0
        has_deadline = 0
        for i in range(self.n_tasks):
            if self.tasks[i].deadline > 0:
                has_deadline += 1
                if task_finish_times[i] <= self.tasks[i].deadline:
                    met_deadline += 1
        deadline_satisfaction = met_deadline / has_deadline if has_deadline > 0 else 1.0

        # SLA violation rate = 1 - deadline_satisfaction
        sla_violation = 1.0 - deadline_satisfaction

        # Throughput = tasks completed per unit makespan
        throughput = self.n_tasks / makespan if makespan > 0 else 0.0

        # Execution time (of evaluation)
        exec_time = _time.time() - start

        # Load balancing: 1 - coefficient of variation of the VM loads
        if self.n_vms > 1 and makespan > 0:
            loads = np.array(vm_loads)
            load_balance = 1.0 - (np.std(loads) / np.mean(loads)) if np.mean(loads) > 0 else 1.0
        else:
            load_balance = 1.0

        # Total monetary cost: busy time of each VM times its price per second
        total_cost = 0.0
        for vm_idx in range(self.n_vms):
            total_cost += vm_loads[vm_idx] * self.vms[vm_idx].cost_per_sec

        return SchedulingResult(
            makespan=makespan,
            resource_utilization=resource_utilization,
            deadline_satisfaction=deadline_satisfaction,
            sla_violation_rate=sla_violation,
            throughput=throughput,
            execution_time=exec_time,
            load_balance=load_balance,
            cost=total_cost,
            task_assignments=assignment.tolist(),
            vm_finish_times=vm_loads,
            per_task_finish_times=task_finish_times.tolist(),
        )

    def fitness(self, assignment: np.ndarray) -> float:
        """Scalar fitness for optimisation (lower is better).

        The objective is the weighted sum

            f = 0.5 * makespan + 0.2 * cost / makespan
                + 0.2 * 100 * SLA_violation_rate + 0.1 * 50 * (1 - load_balance),

        where the constant factors 100 and 50 bring the penalty terms to a
        scale comparable to the makespan.

        Parameters
        ----------
        assignment : np.ndarray, shape (n_tasks,)
            Task-to-VM assignment vector.

        Returns
        -------
        float
            Scalarised fitness value.
        """
        result = self.evaluate(assignment)
        # Weighted combination: primary = makespan, secondary = cost, penalties
        w_makespan = 0.5
        w_cost = 0.2
        w_sla = 0.2
        w_balance = 0.1

        # Normalize cost relative to makespan to keep scales comparable
        norm_cost = result.cost / (result.makespan + 1e-10) if result.makespan > 0 else 0

        fitness_val = (
            w_makespan * result.makespan +
            w_cost * norm_cost +
            w_sla * result.sla_violation_rate * 100 +  # penalty scale
            w_balance * (1.0 - result.load_balance) * 50  # penalty scale
        )
        return fitness_val


def generate_workload(n_tasks: int = 200, n_vms: int = 20, seed: int = 42) -> Tuple[List[Task], List[VM]]:
    """Generate a synthetic, heterogeneous cloud workload.

    Tasks are drawn from four profiles (compute-, memory- and I/O-intensive,
    and balanced) with profile-specific length, resource and data-size ranges;
    about 70 % of the tasks carry a deadline proportional to their length.
    VMs are drawn from four size classes (small to xlarge) with increasing
    speed, capacity and price.

    Parameters
    ----------
    n_tasks : int, default 200
        Number of tasks.
    n_vms : int, default 20
        Number of VMs.
    seed : int, default 42
        Seed of the instance generator (fixes the instance completely).

    Returns
    -------
    tuple of (list of Task, list of VM)
        The generated tasks and VMs.
    """
    rng = np.random.RandomState(seed)

    tasks = []
    for i in range(n_tasks):
        task_type = rng.choice(['compute', 'memory', 'io', 'balanced'], p=[0.3, 0.25, 0.2, 0.25])
        if task_type == 'compute':
            length = rng.uniform(5000, 50000)
            cpu_req = rng.uniform(1.0, 4.0)
            mem_req = rng.uniform(0.5, 2.0)
            data_size = rng.uniform(10, 200)
        elif task_type == 'memory':
            length = rng.uniform(2000, 20000)
            cpu_req = rng.uniform(0.5, 2.0)
            mem_req = rng.uniform(2.0, 8.0)
            data_size = rng.uniform(50, 500)
        elif task_type == 'io':
            length = rng.uniform(1000, 10000)
            cpu_req = rng.uniform(0.5, 2.0)
            mem_req = rng.uniform(0.5, 2.0)
            data_size = rng.uniform(200, 1000)
        else:  # balanced
            length = rng.uniform(3000, 30000)
            cpu_req = rng.uniform(1.0, 3.0)
            mem_req = rng.uniform(1.0, 4.0)
            data_size = rng.uniform(50, 300)

        # Deadline: some tasks have deadlines, some don't
        has_deadline = rng.random() < 0.7
        if has_deadline:
            # Deadline is proportional to task length, with some slack
            base_time = length / rng.uniform(500, 2000)
            deadline = base_time * rng.uniform(1.2, 3.0)
        else:
            deadline = -1.0

        tasks.append(Task(
            id=i,
            length=length,
            cpu_req=cpu_req,
            mem_req=mem_req,
            deadline=deadline,
            data_size=data_size,
        ))

    vms = []
    for j in range(n_vms):
        vm_type = rng.choice(['small', 'medium', 'large', 'xlarge'], p=[0.25, 0.35, 0.25, 0.15])
        if vm_type == 'small':
            mips = rng.uniform(1000, 2000)
            cpu_cap = rng.uniform(1, 2)
            mem_cap = rng.uniform(1, 4)
            cost_per_sec = rng.uniform(0.001, 0.005)
        elif vm_type == 'medium':
            mips = rng.uniform(2000, 4000)
            cpu_cap = rng.uniform(2, 4)
            mem_cap = rng.uniform(4, 8)
            cost_per_sec = rng.uniform(0.005, 0.015)
        elif vm_type == 'large':
            mips = rng.uniform(4000, 8000)
            cpu_cap = rng.uniform(4, 8)
            mem_cap = rng.uniform(8, 16)
            cost_per_sec = rng.uniform(0.015, 0.04)
        else:  # xlarge
            mips = rng.uniform(8000, 16000)
            cpu_cap = rng.uniform(8, 16)
            mem_cap = rng.uniform(16, 32)
            cost_per_sec = rng.uniform(0.04, 0.1)

        bw = rng.uniform(50, 500)

        vms.append(VM(
            id=j,
            mips=mips,
            cpu_cap=cpu_cap,
            mem_cap=mem_cap,
            cost_per_sec=cost_per_sec,
            bw=bw,
        ))

    return tasks, vms
