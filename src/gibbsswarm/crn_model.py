"""Thermodynamic Chemical Reaction Network (CRN) formulation and Gillespie SSA solver."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class PoolParams:
    """Kinetic and thermodynamic parameters for an agent pool."""

    name: str
    capacity: int
    enthalpy_cost: float  # Normalized token/compute enthalpy H_k
    k_bind: float         # Base forward complexation rate
    k_off: float          # Unbinding / release rate
    k_cat: float          # Task completion rate
    k_inh_gen: float      # Contention inhibitor generation per failed/busy step
    k_inh_decay: float    # Inhibitor clearance rate
    k_inh_half: float     # Hill half-saturation constant K_I


DEFAULT_POOLS: tuple[PoolParams, ...] = (
    PoolParams(
        name="FastSpecialist",
        capacity=12,
        enthalpy_cost=1.0,
        k_bind=1.8,
        k_off=0.25,
        k_cat=2.4,
        k_inh_gen=0.45,
        k_inh_decay=0.65,
        k_inh_half=6.0,
    ),
    PoolParams(
        name="ReasoningGeneralist",
        capacity=8,
        enthalpy_cost=2.6,
        k_bind=1.1,
        k_off=0.18,
        k_cat=1.6,
        k_inh_gen=0.30,
        k_inh_decay=0.60,
        k_inh_half=5.0,
    ),
    PoolParams(
        name="ReserveVerifier",
        capacity=6,
        enthalpy_cost=3.4,
        k_bind=0.75,
        k_off=0.12,
        k_cat=1.35,
        k_inh_gen=0.20,
        k_inh_decay=0.55,
        k_inh_half=4.5,
    ),
)


def boltzmann_weights(pools: tuple[PoolParams, ...], temperature: float) -> np.ndarray:
    """Compute Boltzmann partition weights w_k(T) = exp(-H_k / T) / Z."""
    t_eff = max(float(temperature), 1e-4)
    energies = np.array([p.enthalpy_cost for p in pools], dtype=float)
    shifted = -(energies - np.min(energies)) / t_eff
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def hill_inhibition(inhibitor: float, k_half: float, hill_n: float) -> float:
    """Allosteric Hill-type contention inhibition factor in (0, 1]."""
    inh = max(0.0, float(inhibitor))
    return 1.0 / (1.0 + (inh / max(k_half, 1e-6)) ** hill_n)


def lyapunov_free_energy(x: np.ndarray, x_eq: np.ndarray) -> float:
    """Compute Feinberg-Horn-Jackson pseudo-Helmholtz Lyapunov functional F(x)."""
    x_safe = np.maximum(x, 1e-12)
    eq_safe = np.maximum(x_eq, 1e-12)
    return float(np.sum(x_safe * (np.log(x_safe / eq_safe) - 1.0) + eq_safe))


def solve_closed_detailed_balance(
    k_f: float = 0.35,
    k_r: float = 0.25,
    s0: float = 18.0,
    a0: float = 12.0,
    c0: float = 2.0,
    t_end: float = 12.0,
    n_points: int = 240,
) -> dict[str, np.ndarray]:
    """Integrate closed reversible S + A <-> C CRN and verify dF/dt <= 0."""
    # Conserved totals: T_S = S + C, T_A = A + C
    total_s = s0 + c0
    total_a = a0 + c0

    # Equilibrium satisfies k_f * (T_S - C*) * (T_A - C*) = k_r * C*
    # k_f * C*^2 - (k_f*(T_S + T_A) + k_r)*C* + k_f*T_S*T_A = 0
    a_coef = k_f
    b_coef = -(k_f * (total_s + total_a) + k_r)
    c_coef = k_f * total_s * total_a
    disc = math.sqrt(b_coef * b_coef - 4.0 * a_coef * c_coef)
    c_eq = (-b_coef - disc) / (2.0 * a_coef)
    s_eq = total_s - c_eq
    a_eq = total_a - c_eq
    x_eq = np.array([s_eq, a_eq, c_eq], dtype=float)

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        s, a, c = np.maximum(y, 0.0)
        flux = k_f * s * a - k_r * c
        return np.array([-flux, -flux, flux], dtype=float)

    t_eval = np.linspace(0.0, t_end, n_points)
    sol = solve_ivp(rhs, (0.0, t_end), [s0, a0, c0], t_eval=t_eval, method="RK45", rtol=1e-9, atol=1e-11)
    traj = sol.y.T
    f_vals = np.array([lyapunov_free_energy(row, x_eq) for row in traj], dtype=float)
    df = np.diff(f_vals)
    return {
        "t": sol.t,
        "S": traj[:, 0],
        "A": traj[:, 1],
        "C": traj[:, 2],
        "F": f_vals,
        "x_eq": x_eq,
        "max_dF": float(np.max(df)),
        "final_F": float(f_vals[-1]),
    }


def gillespie_crn_trajectory(
    seed: int = 42,
    t_end: float = 90.0,
    base_arrival: float = 14.0,
    shock_time: float = 40.0,
    shock_end: float = 65.0,
    burst_mult: float = 3.0,
    crash_fraction: float = 0.40,
    temperature: float = 1.0,
    hill_n: float = 2.0,
    pools: tuple[PoolParams, ...] = DEFAULT_POOLS,
) -> dict[str, np.ndarray]:
    """Run exact Gillespie SSA on the open 3-pool multi-agent CRN with mid-run shock."""
    rng = np.random.Generator(np.random.PCG64(seed))
    k_pools = len(pools)
    weights = boltzmann_weights(pools, temperature)

    # State: S (substrate tasks), C[k] (bound complexes), I[k] (inhibitors), P (completed)
    s_count = 6
    c_counts = np.zeros(k_pools, dtype=int)
    inh_counts = np.zeros(k_pools, dtype=int)
    p_count = 0
    cap_base = np.array([p.capacity for p in pools], dtype=int)

    t = 0.0
    times = [0.0]
    s_hist = [s_count]
    c_hist = [int(np.sum(c_counts))]
    i_hist = [int(np.sum(inh_counts))]
    p_hist = [p_count]

    sample_dt = 0.25
    next_sample = sample_dt

    while t < t_end:
        in_shock = shock_time <= t < shock_end
        arrival_rate = base_arrival * (burst_mult if in_shock else 1.0)
        active_caps = cap_base.copy()
        if in_shock:
            active_caps[0] = max(1, int(round(cap_base[0] * (1.0 - crash_fraction))))

        # Propensities: 1 arrival + 4*k_pools (bind, unbind, cat, inh_decay)
        props = np.zeros(1 + 4 * k_pools, dtype=float)
        props[0] = arrival_rate
        for k, pool in enumerate(pools):
            free_agents = max(0, active_caps[k] - c_counts[k])
            hill = hill_inhibition(inh_counts[k], pool.k_inh_half, hill_n)
            props[1 + 4 * k] = pool.k_bind * weights[k] * hill * s_count * free_agents
            props[2 + 4 * k] = pool.k_off * c_counts[k]
            props[3 + 4 * k] = pool.k_cat * c_counts[k]
            props[4 + 4 * k] = pool.k_inh_decay * inh_counts[k]

        a0 = float(np.sum(props))
        if a0 <= 1e-12:
            break

        r1 = max(rng.random(), 1e-15)
        tau = -math.log(r1) / a0
        t += tau

        while next_sample <= min(t, t_end):
            times.append(next_sample)
            s_hist.append(s_count)
            c_hist.append(int(np.sum(c_counts)))
            i_hist.append(int(np.sum(inh_counts)))
            p_hist.append(p_count)
            next_sample += sample_dt

        if t >= t_end:
            break

        r2 = rng.random() * a0
        rxn = int(np.searchsorted(np.cumsum(props), r2, side="right"))
        rxn = min(rxn, len(props) - 1)

        if rxn == 0:
            s_count += 1
        else:
            k = (rxn - 1) // 4
            kind = (rxn - 1) % 4
            if kind == 0 and s_count > 0:
                s_count -= 1
                c_counts[k] += 1
                if c_counts[k] > active_caps[k] * 0.7:
                    inh_counts[k] += 1
            elif kind == 1 and c_counts[k] > 0:
                c_counts[k] -= 1
                s_count += 1
                inh_counts[k] += 1
            elif kind == 2 and c_counts[k] > 0:
                c_counts[k] -= 1
                p_count += 1
            elif kind == 3 and inh_counts[k] > 0:
                inh_counts[k] -= 1

    return {
        "t": np.array(times, dtype=float),
        "S": np.array(s_hist, dtype=float),
        "C": np.array(c_hist, dtype=float),
        "I": np.array(i_hist, dtype=float),
        "P": np.array(p_hist, dtype=float),
    }
