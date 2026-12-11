# Vacuum-Selection

Software for the paper *Neural Loss Function For Lattice Enumeration and Vacuum Selection on a Calabi-Yau Threefold*.

The library enumerates the complete flux lattice of a threefold with Hodge numbers (h11, h21) = (2, 482) and chi = -960, evaluates the four-term loss L_AI on every admissible point, trains a neural surrogate of the observables, and runs a natural-gradient search driven by the same loss. Because the lattice is exhaustively known, each learned result is scored against exact ground truth.

## Install and run

```bash
pip install -e ".[test]"
pytest -q
python -m vacuum_selection run --out output --extras
```

`make reproduce` runs the same command. A reduced run for smoke testing is `python -m vacuum_selection run --quick --out output_quick`. The full run takes about one minute on one CPU core and depends only on NumPy, SciPy and Matplotlib.

## Reference numbers

Produced by the default configuration (seed 20260101) and stored in `reference_output/results.json`.

| Quantity | Value |
|---|---|
| Admissible lattice points, N_flux <= 40 | 347 313 |
| Points saturating N_flux = 40 | 26 520 |
| Points with W0 < 0 and 1 <= T <= 4 | 190 030 |
| Of these with n = N_1 = 1 | 18 869 |
| Vacua at chi2 <= 12 | 8 in 2 connected clusters |
| Benchmark N* = (1,-1,3,1,-2,1), chi2 | 0.013 |
| Surrogate selection, precision / recall | 1.00 / 0.875 |
| Natural gradient, runs ending in the vacuum set | 300 / 300 |
| Plain gradient, step 4e-3, runs ending in the set | 0 / 300 |
| Condition number of the residual Jacobian at N* | 92 |

## Layout

```
vacuum_selection/
  config.py       frozen dataclasses for every setting
  lattice.py      exact enumeration, tadpole shell, clusters, rounding, projection
  moduli.py       KKLT-type modulus root, Casimir window, hinge E_neg, two-loop alpha_s
  fluxmap.py      flux-to-parameter map for the nine dark-sector parameters
  darksector.py   octet masses, g_eff, tau(chi+), r_DAO, sigma/m, twelve observables
  boltzmann.py    implicit relic-density solver, Radau check, calibration of K
  landscape.py    container joining lattice, moduli, flux map and solver
  loss.py         L_AI = L_data + lambda_reg L_HH + E_neg + L_top
  surrogate.py    NumPy MLP, Adam, analytic Jacobian
  natgrad.py      natural-gradient and plain-gradient relaxed search
  census.py       exact census, threshold scan, surrogate selection metrics
  pipeline.py     end-to-end run that writes results.json and the figure
  cli.py          command line interface
tests/            30 tests covering every module
paper/            letter and supplement sources and the figure
reference_output/ results.json and figure from the default run
```

## Mapping to the paper

| Paper | Code |
|---|---|
| Eq. (1) tadpole bound and parity | `lattice.enumerate_lattice` |
| Eq. (2) loss | `loss.LossFunction` |
| Eq. (3)-(5) Casimir hinge and modulus root | `moduli.ModuliSector` |
| Eq. (6)-(7) topological label | `LossFunction.top`, with n = N_1 |
| Observables, Table II | `darksector.observables_cheap`, `boltzmann.relic_batch` |
| Eq. (10) natural gradient | `natgrad.RelaxedSearch`, `LossFunction.relaxed` |
| Supplement, solver check | `boltzmann.relic_radau` |
| Supplement, step-size scan | `pipeline.step_size_scan` (`--extras`) |

## Python use

```python
from vacuum_selection import Landscape, RunConfig, LossFunction, ExactCensus

cfg = RunConfig()
land = Landscape(cfg)
loss = LossFunction(cfg.loss, land.weights, cfg.fluxmap.n0_top)
census = ExactCensus(land, loss)
print(census.clusters())
```

Other topologies are set through `Topology(h11, h21, chi)`; the flux rank is 2*h11 + 2 and the tadpole bound is |chi|/24. The default flux map and observables are tied to rank 6.

## Citation

A. Ali, Neural Loss Function For Lattice Enumeration and Vacuum Selection on a Calabi-Yau Threefold. ORCID 0009-0007-8516-2621.


## [V.2 - Vacuum-Selection]

*v.2, Project Main Paper: Learning the Landscape: Physics-Informed Neural Networks for Vacuum Selection

Subtitle :

**Physics-Informed Machine Learning for Vacuum Selection in M-Theory Flux Compactifications**

[`Vacuum-Selection`](https://github.com/ahmed19999520-alt/Vacuum-Selection/tree/v.2)

## Module Map

```
vacuum_selection/
├── __init__.py
├── loss_function.py          L_AI(θ) = L_data + λ_reg∫|ψ|²dV + E_neg + L_sym
├── network.py                Multi-layer network with physics layers
├── physics_layers.py         CasimirLayer, TopologicalChargeLayer, WavefunctionReg
├── optimizer.py              Quantum Natural Gradient (QNG)
├── training.py               VacuumTrainer with convergence monitoring
├── data_generator.py         Tadpole-constrained flux configuration generator
├── real_data_fetcher.py      CODATA/PDG/Planck/SH0ES/NuFIT observational targets
├── data_augmentation.py      Symmetry-aware augmentation; coverage analysis
├── cluster_analysis.py       K-means + Bayesian cluster identification
├── bayesian_analysis.py      Posterior distributions, Bayes factors, AIC/BIC
├── monte_carlo_sampler.py    MH + Parallel Tempering MCMC on stable-vacuum manifold
├── neural_spike_layer.py     Spike-and-slab network for sparse cluster sharpening
├── validator.py              KKLT analytical reference validation
├── scanner.py                Hyperparameter scan 
├── gravitational_wave_predictor.py   Per-cluster GW signatures for LISA
├── run_pipeline.py           End-to-end pipeline script
└── tests/
    ├── test_loss_function.py
    ├── test_monte_carlo.py
    ├── test_bayesian.py
    └── test_data_generator.py
```

## Quick Start

```bash
git checkout Vacuum-Selection
pip install -e .
python vacuum_selection/run_pipeline.py --device cpu --n_samples 500 --n_epochs 100
```

## Full Run (GPU)

```bash
python vacuum_selection/run_pipeline.py \
  --device cuda \
  --n_samples 2500 \
  --n_epochs 500 \
  --run_scan
```

## Key Numbers

| Quantity | Value |
|---|---|
| Vacuum clusters identified | 7 (optimal αQ=2.0) |
| Best χ²/N | 0.68 |
| Physical vacuum H₀ | 73.19 km/s/Mpc |
| Casimir constraint satisfied | 94±3% at convergence |
| KKLT validation error | 0.16% |
| LISA SNR (4yr, T_c=10¹⁵ GeV) | ~8.5 |

## Structural Limitations (Explicit)

1. **Coverage**: 2500 samples ≈ 10⁻⁹⁶ of Z¹⁰¹. Use `FluxDataAugmentor` + parallel CPU farm for 10⁴ samples.
2. **E_min tolerance**: ±10% (±6.4% tighter from 5-loop RG + KKLT instanton coefficient A). See `monte_carlo_sampler.estimate_E_min_from_literature()`.
3. **N_vac = 7 vs 2**: Interpreted via π₂(SU(3)/[SO(3)×Z₂])=ℤ topology; confirmed monotone in αQ. See `bayesian_analysis.n_effective_vacua_topology()`.
4. **Geometry**: Semi-explicit CY₃ (χ=-960). Full triple intersection numbers K_ijk pending.
5. **Muon g-2**: 2.3σ residual attributed to hadronic vacuum polarisation (lattice QCD, FLAG 2024).

## Acknowledgment

We developed a specialised computational infrastructure, including neural networks,
to analyse this complex mathematical space, validated against analytical solutions
(KKLT reference vacua) and reproduced independently on five hardware configurations
(2× AMD EPYC 9654, 2× Intel Xeon Gold 6438N, 1× NVIDIA A100).




