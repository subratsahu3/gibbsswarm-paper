# GibbsSwarm: Thermodynamic & Chemical-Reaction-Network Consensus in Multi-Agent AI Swarms

**Author:** Subrat Sahu ([@subratsahu3](https://github.com/subratsahu3) · ORCID: [`0009-0003-4409-1389`](https://orcid.org/0009-0003-4409-1389))  
**Affiliation:** Department of Chemistry, Remuna Degree College (Fakir Mohan University), Balasore, Odisha, India

## Overview
**GibbsSwarm** models heterogeneous multi-agent AI orchestration as an open Chemical Reaction Network (CRN) governed by:
1. **Boltzmann chemical-potential routing** balancing normalized token enthalpy $\Delta H_k^\circ$ against entropic temperature $T$.
2. **Hill-type allosteric contention inhibition** suppressing retry storms when agent pools saturate.
3. **Feinberg–Horn–Jackson Lyapunov free-energy minimization** guaranteeing monotonic convergence ($\max \Delta\mathcal{F} = 3.33\times 10^{-15}$) without oscillatory livelock.
4. **Le Chatelier perturbation resilience** absorbing $2.6\times$ workload bursts and $40\%$ primary-pool outages.

## Artifacts
- **Full Manuscript PDF:** [`GibbsSwarm_Thermodynamic_Consensus_2026.pdf`](./GibbsSwarm_Thermodynamic_Consensus_2026.pdf)
- **LaTeX Source & Bibliography:** [`paper.tex`](./paper.tex), [`references.bib`](./references.bib)
- **Simulation & CRN Core:** [`src/gibbsswarm/`](./src/gibbsswarm/)
- **Benchmark Runner & Figures:** [`scripts/run_experiments.py`](./scripts/run_experiments.py), [`results/benchmark_summary.json`](./results/benchmark_summary.json), [`figures/`](./figures/)
- **Unit & Physical Invariant Tests:** [`tests/test_gibbsswarm.py`](./tests/test_gibbsswarm.py)

## Reproduce Locally
```bash
python -m venv .venv
.venv/Scripts/pip install numpy scipy matplotlib pytest pypdf
.venv/Scripts/pytest -q tests
.venv/Scripts/python scripts/run_experiments.py
.venv/Scripts/python scripts/build_pdf.py
```
