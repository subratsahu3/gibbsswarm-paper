"""Automated physical, mathematical, and simulation invariant tests for GibbsSwarm."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gibbsswarm import (
    DEFAULT_POOLS,
    boltzmann_weights,
    gillespie_crn_trajectory,
    hill_inhibition,
    lyapunov_free_energy,
    run_single_simulation,
    solve_closed_detailed_balance,
)


def test_boltzmann_partition_properties() -> None:
    w_cold = boltzmann_weights(DEFAULT_POOLS, temperature=0.25)
    w_hot = boltzmann_weights(DEFAULT_POOLS, temperature=50.0)
    assert np.isclose(np.sum(w_cold), 1.0)
    assert np.isclose(np.sum(w_hot), 1.0)
    # Lowest enthalpy pool gets highest weight at low T
    assert w_cold[0] > w_cold[1] > w_cold[2]
    # High T flattens toward uniform
    assert np.std(w_hot) < np.std(w_cold)


def test_hill_inhibition_monotonicity() -> None:
    vals = [hill_inhibition(x, k_half=5.0, hill_n=2.0) for x in (0.0, 2.5, 5.0, 10.0, 25.0)]
    assert vals[0] == 1.0
    assert np.isclose(vals[2], 0.5)
    assert all(0.0 < b < a <= 1.0 for a, b in zip(vals, vals[1:]))


def test_lyapunov_free_energy_monotonic_and_conserved() -> None:
    res = solve_closed_detailed_balance(k_f=0.35, k_r=0.25, s0=18.0, a0=12.0, c0=2.0, t_end=12.0)
    assert res["max_dF"] <= 1e-10
    assert res["final_F"] < res["F"][0]
    assert res["final_F"] < 1e-4
    # Mass conservation S + C and A + C
    assert np.allclose(res["S"] + res["C"], 20.0, atol=1e-6)
    assert np.allclose(res["A"] + res["C"], 14.0, atol=1e-6)
    # Detailed balance at equilibrium
    s_eq, a_eq, c_eq = res["x_eq"]
    assert np.isclose(0.35 * s_eq * a_eq, 0.25 * c_eq, rtol=1e-6)
    assert lyapunov_free_energy(res["x_eq"], res["x_eq"]) == 0.0


def test_gillespie_ssa_non_negative_and_productive() -> None:
    traj = gillespie_crn_trajectory(seed=7, t_end=60.0)
    assert np.all(traj["S"] >= 0)
    assert np.all(traj["C"] >= 0)
    assert np.all(traj["I"] >= 0)
    assert np.all(np.diff(traj["P"]) >= 0)
    assert traj["P"][-1] > 100


def test_paired_policies_identical_arrivals_and_stability() -> None:
    runs = {
        p: run_single_simulation(policy=p, seed=3, t_end=90.0)
        for p in ("greedy_rr", "backoff_vote", "pid_controller", "gibbsswarm_crn")
    }
    arrived_counts = {r.arrived for r in runs.values()}
    assert len(arrived_counts) == 1
    assert runs["gibbsswarm_crn"].waste_ratio_pct < runs["backoff_vote"].waste_ratio_pct
    assert runs["gibbsswarm_crn"].completion_rate_pct > 90.0
