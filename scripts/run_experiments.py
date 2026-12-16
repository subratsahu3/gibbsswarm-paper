"""Run all GibbsSwarm experiments, export CSV/JSON artifacts, and generate SVG+PNG figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gibbsswarm import (
    POLICIES,
    RunMetrics,
    gillespie_crn_trajectory,
    run_comparison_suite,
    run_single_simulation,
    solve_closed_detailed_balance,
    sweep_hill_temperature,
)

RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

LABELS = {
    "greedy_rr": "Greedy Round-Robin",
    "backoff_vote": "Quorum + Exp. Backoff",
    "pid_controller": "PID Queue Controller",
    "gibbsswarm_crn": "GibbsSwarm (T=1, n=2)",
    "gibbsswarm_tuned": "GibbsSwarm* (T=4, n=4)",
}
COLORS = {
    "greedy_rr": "#EF4444",
    "backoff_vote": "#F59E0B",
    "pid_controller": "#3B82F6",
    "gibbsswarm_crn": "#06B6D4",
    "gibbsswarm_tuned": "#10B981",
}


def setup_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FAFAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
        }
    )


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGURES_DIR / f"{stem}.svg", format="svg", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{stem}.png", format="png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_lyapunov(closed_res: dict[str, np.ndarray], ssa_res: dict[str, np.ndarray]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3))
    t = closed_res["t"]
    l1 = ax1.plot(t, closed_res["F"], color="#0891B2", lw=2.3, label=r"$\mathcal{F}(x(t))$ Lyapunov Free Energy")
    ax1.fill_between(t, 0, closed_res["F"], color="#06B6D4", alpha=0.14)
    ax1.set_title("A. Closed CRN Free-Energy Monotonic Decay")
    ax1.set_xlabel("Time $t$ (s)")
    ax1.set_ylabel(r"Pseudo-Helmholtz $\mathcal{F}(x)$")
    ax1.grid(True)

    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(t, closed_res["C"], color="#7C3AED", ls="--", lw=1.9, label=r"Bound Complex $C(t)$")
    ax1_r.set_ylabel(r"Complex Concentration $C(t)$", color="#7C3AED")
    ax1_r.tick_params(axis="y", colors="#7C3AED")
    lines = l1 + l2
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="center right", fontsize=8.6)

    ts = ssa_res["t"]
    ax2.axvspan(40.0, 65.0, color="#FEE2E2", alpha=0.55, label="2.6x Burst + 40% Pool-0 Crash")
    ax2.plot(ts, ssa_res["S"], color="#0284C7", lw=1.8, label=r"Unbound Tasks $S(t)$")
    ax2.plot(ts, ssa_res["C"], color="#10B981", lw=1.8, label=r"Active Complexes $\sum C_k(t)$")
    ax2.plot(ts, ssa_res["I"], color="#EA580C", lw=1.8, label=r"Allosteric Inhibitor $\sum I_k(t)$")
    ax2.set_title("B. Exact Gillespie SSA Under Shock (Seed=42)")
    ax2.set_xlabel("Time $t$ (s)")
    ax2.set_ylabel("Molecular / Agent Copy Count")
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=8.3)

    fig.tight_layout()
    save_fig(fig, "fig1_lyapunov_and_ssa")


def plot_fig2_shock_response(traces: dict[str, dict[str, np.ndarray]]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3))
    for ax in (ax1, ax2):
        ax.axvspan(40.0, 60.0, color="#FEE2E2", alpha=0.55, label="Shock Window (40–60 s)")

    for policy in ("greedy_rr", "backoff_vote", "pid_controller", "gibbsswarm_crn", "gibbsswarm_tuned"):
        tr = traces[policy]
        ax1.plot(tr["t"], tr["queue"], color=COLORS[policy], lw=1.9, label=LABELS[policy])
        ax2.plot(tr["t"], tr["waste_pct"], color=COLORS[policy], lw=1.9, label=LABELS[policy])

    ax1.set_title("A. Le Chatelier Queue Backlog Under 2.6x Burst & Crash")
    ax1.set_xlabel("Simulation Time $t$ (s)")
    ax1.set_ylabel("Queued Tasks $Q(t)$")
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=8.0)

    ax2.set_title("B. Cumulative Compute / Token Waste Ratio")
    ax2.set_xlabel("Simulation Time $t$ (s)")
    ax2.set_ylabel("Wasted Compute (%)")
    ax2.grid(True)
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    save_fig(fig, "fig2_shock_response")


def plot_fig3_policy_bars(summary: dict[str, dict[str, float]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1))
    order = ["greedy_rr", "backoff_vote", "pid_controller", "gibbsswarm_crn", "gibbsswarm_tuned"]
    short = ["Greedy\nRR", "Quorum+\nBackoff", "PID\nControl", "Gibbs\n(T=1)", "Gibbs*\n(T=4)"]
    cols = [COLORS[p] for p in order]

    specs = [
        ("waste_ratio_pct_mean", "waste_ratio_pct_std", "Compute Waste (%)", "A. Compute / Token Waste (Lower Better)"),
        ("p95_latency_mean", "p95_latency_std", "p95 Latency (s)", "B. Tail p95 Latency (Lower Better)"),
        ("recovery_time_s_mean", "recovery_time_s_std", "Recovery Time (s)", "C. Post-Shock Recovery (Lower Better)"),
    ]
    for ax, (mk, sk, ylab, title) in zip(axes, specs):
        means = [summary[p][mk] for p in order]
        stds = [summary[p][sk] for p in order]
        top_max = max(m + s for m, s in zip(means, stds))
        ax.set_ylim(0, top_max * 1.18)
        bars = ax.bar(short, means, yerr=stds, capsize=4, color=cols, alpha=0.9, edgecolor="#0F172A", linewidth=0.7)
        ax.set_title(title, fontsize=10.3, pad=10)
        ax.set_ylabel(ylab)
        ax.grid(True, axis="y")
        for b, val, sd in zip(bars, means, stds):
            ax.text(
                b.get_x() + b.get_width() / 2,
                val + sd + top_max * 0.025,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
            )

    fig.tight_layout()
    save_fig(fig, "fig3_policy_comparison")


def plot_fig4_sweep(sweep_rows: list[dict[str, float]]) -> None:
    hills = sorted({r["hill_n"] for r in sweep_rows})
    temps = sorted({r["temperature"] for r in sweep_rows})
    waste_grid = np.zeros((len(hills), len(temps)))
    for r in sweep_rows:
        i = hills.index(r["hill_n"])
        j = temps.index(r["temperature"])
        waste_grid[i, j] = r["waste_pct_mean"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2))
    im1 = ax1.imshow(waste_grid, cmap="YlGnBu_r", aspect="auto")
    ax1.set_xticks(range(len(temps)), [str(t) for t in temps])
    ax1.set_yticks(range(len(hills)), [str(h) for h in hills])
    ax1.set_xlabel("Thermodynamic Temperature $T$")
    ax1.set_ylabel("Hill Cooperativity Exponent $n_H$")
    ax1.set_title("A. Compute Waste (%) Across $(n_H, T)$")
    for i in range(len(hills)):
        for j in range(len(temps)):
            val = waste_grid[i, j]
            txt_col = "#FFFFFF" if val < 12.1 else "#0F172A"
            ax1.text(j, i, f"{val:.1f}%", ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    for i, h in enumerate(hills):
        sub = [r for r in sweep_rows if r["hill_n"] == h]
        sub.sort(key=lambda x: x["temperature"])
        ax2.plot(
            [r["waste_pct_mean"] for r in sub],
            [r["p95_latency_mean"] for r in sub],
            marker="o",
            lw=1.8,
            label=f"$n_H={h}$",
        )
    ax2.set_title("B. Pareto Trade-Off: Compute Waste vs. p95 Latency")
    ax2.set_xlabel("Compute / Token Waste (%)")
    ax2.set_ylabel("Mean p95 Latency (s)")
    ax2.grid(True)
    ax2.legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    save_fig(fig, "fig4_pareto_sweep")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    setup_plot_style()

    t0 = time.perf_counter()
    closed_res = solve_closed_detailed_balance()
    ssa_res = gillespie_crn_trajectory(seed=42, t_end=90.0)
    runs = run_comparison_suite(n_seeds=40)
    for seed in range(40):
        m = run_single_simulation(policy="gibbsswarm_crn", seed=seed, temperature=4.0, hill_n=4.0)
        assert isinstance(m, RunMetrics)
        runs.append(
            RunMetrics(
                policy="gibbsswarm_tuned",
                seed=m.seed,
                arrived=m.arrived,
                completed=m.completed,
                completion_rate_pct=m.completion_rate_pct,
                throughput=m.throughput,
                total_cost=m.total_cost,
                wasted_cost=m.wasted_cost,
                waste_ratio_pct=m.waste_ratio_pct,
                mean_latency=m.mean_latency,
                p95_latency=m.p95_latency,
                oscillation_index=m.oscillation_index,
                peak_queue_shock=m.peak_queue_shock,
                recovery_time_s=m.recovery_time_s,
            )
        )
    sweep_rows = sweep_hill_temperature(n_seeds=15)

    traces: dict[str, dict[str, np.ndarray]] = {}
    for policy in ("greedy_rr", "backoff_vote", "pid_controller", "gibbsswarm_crn"):
        _, tr = run_single_simulation(policy=policy, seed=7, return_trace=True)
        traces[policy] = tr
    _, tr_tuned = run_single_simulation(policy="gibbsswarm_crn", seed=7, temperature=4.0, hill_n=4.0, return_trace=True)
    traces["gibbsswarm_tuned"] = tr_tuned

    # Export paired runs CSV
    with open(RESULTS_DIR / "paired_runs.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(runs[0].to_dict().keys()))
        writer.writeheader()
        for r in runs:
            writer.writerow(r.to_dict())

    # Export sweep CSV
    with open(RESULTS_DIR / "sweep.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_rows)

    # Aggregate summary
    summary: dict[str, dict[str, float]] = {}
    metric_keys = [
        "completion_rate_pct",
        "throughput",
        "waste_ratio_pct",
        "mean_latency",
        "p95_latency",
        "oscillation_index",
        "peak_queue_shock",
        "recovery_time_s",
    ]
    for policy in ("greedy_rr", "backoff_vote", "pid_controller", "gibbsswarm_crn", "gibbsswarm_tuned"):
        sub = [r for r in runs if r.policy == policy]
        agg: dict[str, float] = {"n_seeds": float(len(sub))}
        for k in metric_keys:
            vals = np.array([float(getattr(r, k)) for r in sub], dtype=float)
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_std"] = float(np.std(vals, ddof=1))
        summary[policy] = agg

    meta = {
        "n_seeds": 40,
        "closed_crn_max_dF": float(closed_res["max_dF"]),
        "closed_crn_F0": float(closed_res["F"][0]),
        "closed_crn_F_end": float(closed_res["final_F"]),
        "closed_crn_equilibrium": [float(v) for v in closed_res["x_eq"]],
        "ssa_seed42_final_completed": int(ssa_res["P"][-1]),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "policies": summary,
        "sweep": sweep_rows,
    }
    (RESULTS_DIR / "benchmark_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    plot_fig1_lyapunov(closed_res, ssa_res)
    plot_fig2_shock_response(traces)
    plot_fig3_policy_bars(summary)
    plot_fig4_sweep(sweep_rows)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
