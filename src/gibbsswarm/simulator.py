"""Paired discrete-time multi-agent swarm benchmark across four coordination policies."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import numpy as np

from .crn_model import DEFAULT_POOLS, PoolParams, boltzmann_weights, hill_inhibition


@dataclass
class Task:
    """Single incoming agent task."""

    task_id: int
    arrival_t: float
    difficulty: float
    retries: int = 0
    ready_t: float = 0.0


@dataclass
class InFlight:
    """Task currently bound to a worker pool."""

    task: Task
    pool_idx: int
    finish_t: float
    will_fail: bool
    cost_units: float
    is_redundant: bool = False


@dataclass(frozen=True)
class RunMetrics:
    """Quantitative metrics from one simulation run."""

    policy: str
    seed: int
    arrived: int
    completed: int
    completion_rate_pct: float
    throughput: float
    total_cost: float
    wasted_cost: float
    waste_ratio_pct: float
    mean_latency: float
    p95_latency: float
    oscillation_index: float
    peak_queue_shock: int
    recovery_time_s: float

    def to_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


POLICIES = ("greedy_rr", "backoff_vote", "pid_controller", "gibbsswarm_crn")


def _generate_arrivals(
    seed: int,
    t_end: float,
    base_rate: float,
    shock_start: float,
    shock_end: float,
    burst_mult: float,
) -> list[Task]:
    """Generate deterministic non-homogeneous Poisson task arrivals via thinning."""
    rng = np.random.Generator(np.random.PCG64(seed))
    max_rate = base_rate * burst_mult
    t = 0.0
    tid = 0
    tasks: list[Task] = []
    while t < t_end:
        t += rng.exponential(1.0 / max_rate)
        if t >= t_end:
            break
        cur_rate = base_rate * (burst_mult if shock_start <= t < shock_end else 1.0)
        if rng.random() <= cur_rate / max_rate:
            diff = float(np.clip(rng.beta(2.0, 3.0), 0.1, 0.95))
            tasks.append(Task(task_id=tid, arrival_t=t, difficulty=diff, ready_t=t))
            tid += 1
    return tasks


def run_single_simulation(
    policy: str,
    seed: int = 0,
    t_end: float = 90.0,
    dt: float = 0.1,
    base_rate: float = 11.0,
    shock_start: float = 40.0,
    shock_end: float = 60.0,
    burst_mult: float = 2.6,
    crash_fraction: float = 0.40,
    temperature: float = 1.0,
    hill_n: float = 2.0,
    pools: tuple[PoolParams, ...] = DEFAULT_POOLS,
    return_trace: bool = False,
) -> RunMetrics | tuple[RunMetrics, dict[str, np.ndarray]]:
    """Simulate a 90s multi-agent workload under a given coordination policy."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy: {policy}")

    tasks = _generate_arrivals(seed, t_end, base_rate, shock_start, shock_end, burst_mult)
    rng = np.random.Generator(np.random.PCG64(seed + 10_000))
    n_pools = len(pools)
    base_caps = np.array([p.capacity for p in pools], dtype=int)
    weights = boltzmann_weights(pools, temperature)

    queue: list[Task] = []
    in_flight: list[InFlight] = []
    inhibitors = np.zeros(n_pools, dtype=float)
    rr_cursor = 0

    # PID controller state
    pid_integral = 0.0
    pid_prev_err = 0.0
    pid_target_q = 6.0

    completed_latencies: list[float] = []
    total_cost = 0.0
    wasted_cost = 0.0

    arr_idx = 0
    n_steps = int(round(t_end / dt))
    q_trace = np.zeros(n_steps, dtype=float)
    t_trace = np.arange(n_steps, dtype=float) * dt
    waste_trace = np.zeros(n_steps, dtype=float)
    inh_trace = np.zeros(n_steps, dtype=float)

    for step in range(n_steps):
        t = step * dt
        in_shock = shock_start <= t < shock_end
        caps = base_caps.copy()
        if in_shock:
            caps[0] = max(1, int(round(base_caps[0] * (1.0 - crash_fraction))))

        # 1. Enqueue newly arrived tasks
        while arr_idx < len(tasks) and tasks[arr_idx].arrival_t <= t:
            queue.append(tasks[arr_idx])
            arr_idx += 1

        # 2. Complete finished in-flight executions
        still_running: list[InFlight] = []
        active_per_pool = np.zeros(n_pools, dtype=int)
        for job in in_flight:
            if job.finish_t <= t:
                total_cost += job.cost_units
                if job.will_fail:
                    wasted_cost += job.cost_units
                    inhibitors[job.pool_idx] += pools[job.pool_idx].k_inh_gen * 2.2
                    job.task.retries += 1
                    if policy == "backoff_vote":
                        delay = min(4.0, 0.25 * (2.0 ** min(job.task.retries, 4)))
                    elif policy == "gibbsswarm_crn":
                        delay = 0.15 * (1.0 + 0.5 * inhibitors[job.pool_idx])
                    elif policy == "pid_controller":
                        delay = 0.35
                    else:  # greedy_rr retries immediately -> contention storm
                        delay = 0.0
                    job.task.ready_t = t + delay
                    queue.append(job.task)
                else:
                    if job.is_redundant:
                        wasted_cost += job.cost_units
                    else:
                        completed_latencies.append(t - job.task.arrival_t)
            else:
                still_running.append(job)
                active_per_pool[job.pool_idx] += 1
        in_flight = still_running

        # 3. Inhibitor dynamics (decay + slight accumulation under saturation)
        for k in range(n_pools):
            util = active_per_pool[k] / max(1, caps[k])
            if util > 0.75:
                inhibitors[k] += pools[k].k_inh_gen * (util - 0.75) * dt * 4.0
            inhibitors[k] = max(0.0, inhibitors[k] * math.exp(-pools[k].k_inh_decay * dt))

        # 4. Dispatch ready tasks according to policy
        ready_tasks = [tk for tk in queue if tk.ready_t <= t]
        not_ready = [tk for tk in queue if tk.ready_t > t]
        dispatched_ids: set[int] = set()

        # PID admission rate limit
        pid_limit = len(ready_tasks)
        if policy == "pid_controller":
            err = len(queue) - pid_target_q
            pid_integral = float(np.clip(pid_integral + err * dt, -30.0, 30.0))
            deriv = (err - pid_prev_err) / dt
            pid_prev_err = err
            # Higher queue error throttles aggressive retries onto Pool 0
            u = 0.8 * err + 0.25 * pid_integral + 0.1 * deriv
            pid_limit = max(1, int(round(max(1.0, sum(caps) - sum(active_per_pool) - 0.25 * u))))

        for tk in ready_tasks:
            if policy == "pid_controller" and len(dispatched_ids) >= pid_limit:
                break

            free_slots = caps - active_per_pool
            if np.sum(free_slots) <= 0:
                break

            chosen_pool: int | None = None
            if policy == "greedy_rr":
                for off in range(n_pools):
                    cand = (rr_cursor + off) % n_pools
                    if free_slots[cand] > 0:
                        chosen_pool = cand
                        rr_cursor = (cand + 1) % n_pools
                        break
            elif policy == "backoff_vote":
                # Pick least loaded pool; hard tasks trigger 2-worker quorum redundancy
                best_ratio = 2.0
                for k in range(n_pools):
                    if free_slots[k] > 0:
                        r = active_per_pool[k] / caps[k]
                        if r < best_ratio:
                            best_ratio = r
                            chosen_pool = k
            elif policy == "pid_controller":
                # Prefer cheaper pools if free, otherwise spill over
                for k in range(n_pools):
                    if free_slots[k] > 0:
                        chosen_pool = k
                        break
            elif policy == "gibbsswarm_crn":
                # Mass-action propensity with Boltzmann weights + Hill contention inhibition
                props = np.zeros(n_pools, dtype=float)
                for k in range(n_pools):
                    if free_slots[k] > 0:
                        hill = hill_inhibition(inhibitors[k], pools[k].k_inh_half, hill_n)
                        # Difficulty affinity: complex tasks softly prefer reasoning/verifier pools
                        aff = 1.0 + (0.6 if (k > 0 and tk.difficulty > 0.55) else 0.0)
                        props[k] = pools[k].k_bind * weights[k] * hill * free_slots[k] * aff
                p_sum = float(np.sum(props))
                if p_sum > 1e-9:
                    # Probabilistic / thermodynamic admission gated by substrate pressure
                    admit_prob = 1.0 - math.exp(-0.45 * p_sum)
                    if rng.random() <= admit_prob or len(ready_tasks) > 18:
                        chosen_pool = int(rng.choice(n_pools, p=props / p_sum))

            if chosen_pool is None:
                continue

            dispatched_ids.add(tk.task_id)
            pool = pools[chosen_pool]
            active_per_pool[chosen_pool] += 1
            util_now = active_per_pool[chosen_pool] / max(1, caps[chosen_pool])
            # Contention failure probability rises sharply near/above saturation
            fail_prob = 0.02 + 0.36 * (max(0.0, util_now - 0.65) / 0.35) ** 2
            if chosen_pool == 0 and tk.difficulty > 0.68:
                fail_prob += 0.16
            will_fail = bool(rng.random() < min(0.85, fail_prob))
            dur = float(rng.gamma(shape=3.0, scale=1.0 / (3.0 * pool.k_cat)))
            in_flight.append(
                InFlight(
                    task=tk,
                    pool_idx=chosen_pool,
                    finish_t=t + dur,
                    will_fail=will_fail,
                    cost_units=pool.enthalpy_cost * (0.65 if will_fail else 1.0),
                    is_redundant=False,
                )
            )

            # Majority-vote quorum launches a redundant verifier task on difficult tasks
            if policy == "backoff_vote" and tk.difficulty > 0.55:
                alt_pools = [k for k in range(n_pools) if k != chosen_pool and caps[k] - active_per_pool[k] > 0]
                if alt_pools:
                    alt = alt_pools[0]
                    active_per_pool[alt] += 1
                    alt_pool = pools[alt]
                    alt_dur = float(rng.gamma(shape=3.0, scale=1.0 / (3.0 * alt_pool.k_cat)))
                    in_flight.append(
                        InFlight(
                            task=tk,
                            pool_idx=alt,
                            finish_t=t + alt_dur,
                            will_fail=False,
                            cost_units=alt_pool.enthalpy_cost * 0.85,
                            is_redundant=True,
                        )
                    )

        queue = not_ready + [tk for tk in ready_tasks if tk.task_id not in dispatched_ids]
        q_trace[step] = len(queue)
        waste_trace[step] = (wasted_cost / total_cost * 100.0) if total_cost > 0 else 0.0
        inh_trace[step] = float(np.sum(inhibitors))

    arrived = len(tasks)
    completed = len(completed_latencies)
    completion_rate_pct = (completed / arrived * 100.0) if arrived else 0.0
    throughput = completed / t_end
    waste_ratio_pct = (wasted_cost / total_cost * 100.0) if total_cost > 0 else 0.0
    mean_lat = float(np.mean(completed_latencies)) if completed_latencies else t_end
    p95_lat = float(np.percentile(completed_latencies, 95)) if completed_latencies else t_end
    osc_idx = float(np.mean(np.abs(np.diff(q_trace))))

    shock_idx_start = int(round(shock_start / dt))
    shock_idx_end = int(round(shock_end / dt))
    peak_q_shock = int(np.max(q_trace[shock_idx_start:shock_idx_end]))

    # Baseline pre-shock queue mean (t in [15s, 38s])
    pre_mean = float(np.mean(q_trace[int(15 / dt) : int(38 / dt)]))
    thresh = max(pre_mean + 3.0, pre_mean * 1.35)
    post_q = q_trace[shock_idx_end:]
    rec_time = float(t_end - shock_end)
    for idx in range(len(post_q) - 10):
        if np.all(post_q[idx : idx + 10] <= thresh):
            rec_time = idx * dt
            break

    metrics = RunMetrics(
        policy=policy,
        seed=seed,
        arrived=arrived,
        completed=completed,
        completion_rate_pct=completion_rate_pct,
        throughput=throughput,
        total_cost=total_cost,
        wasted_cost=wasted_cost,
        waste_ratio_pct=waste_ratio_pct,
        mean_latency=mean_lat,
        p95_latency=p95_lat,
        oscillation_index=osc_idx,
        peak_queue_shock=peak_q_shock,
        recovery_time_s=rec_time,
    )
    if return_trace:
        return metrics, {
            "t": t_trace,
            "queue": q_trace,
            "waste_pct": waste_trace,
            "inhibitor": inh_trace,
        }
    return metrics


def run_comparison_suite(n_seeds: int = 30) -> list[RunMetrics]:
    """Run paired Monte Carlo comparison across all four policies."""
    results: list[RunMetrics] = []
    for policy in POLICIES:
        for seed in range(n_seeds):
            m = run_single_simulation(policy=policy, seed=seed)
            assert isinstance(m, RunMetrics)
            results.append(m)
    return results


def sweep_hill_temperature(
    hill_values: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0, 4.0),
    temp_values: tuple[float, ...] = (0.3, 0.6, 1.0, 2.0, 4.0),
    n_seeds: int = 12,
) -> list[dict[str, float]]:
    """Sweep Hill exponent n_H and thermodynamic temperature T."""
    rows: list[dict[str, float]] = []
    for hill_n in hill_values:
        for temp in temp_values:
            runs = [
                run_single_simulation(
                    policy="gibbsswarm_crn",
                    seed=s,
                    hill_n=hill_n,
                    temperature=temp,
                )
                for s in range(n_seeds)
            ]
            typed = [r for r in runs if isinstance(r, RunMetrics)]
            rows.append(
                {
                    "hill_n": hill_n,
                    "temperature": temp,
                    "throughput_mean": float(np.mean([r.throughput for r in typed])),
                    "waste_pct_mean": float(np.mean([r.waste_ratio_pct for r in typed])),
                    "p95_latency_mean": float(np.mean([r.p95_latency for r in typed])),
                    "recovery_s_mean": float(np.mean([r.recovery_time_s for r in typed])),
                }
            )
    return rows
