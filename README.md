# Vacuum-Selection Code Library

Project Main Paper: Learning the Landscape: Physics-Informed Neural Networks for Vacuum Selection

Subtitle :

**Physics-Informed Machine Learning for Vacuum Selection in M-Theory Flux Compactifications**

[`Vacuum-Selection`](https://github.com/ahmed19999520-alt/Vacuum-Selection)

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
