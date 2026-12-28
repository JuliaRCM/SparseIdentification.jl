- **Add Ensemble-SINDy (`ensemble_identify` and `EnsembleResult`).**
  Subsamples `SINDyData`, `TrajectoryData`, and `WeakData` across `nmodels` draws from a seeded
  `rng` (without replacement in sorted order for `fraction < 1` or `WeakData`, and bootstrap with
  replacement for `fraction == 1` on `SINDyData`/`TrajectoryData`), aggregating term inclusion
  probabilities, element-wise medians, means, standard deviations, and thresholded consensus
  coefficients for both `SINDy` and `HamiltonianSINDy` in `Float32` and `Float64`.

- **Add Pareto and information-criterion model selection (`pareto_sweep` and `ParetoSweepResult`).**
  Sweeps candidate sparsity thresholds `λs` while preserving all method options (`normalize_columns`,
  STRidge `γ`, `nloops`, `stepper`, `structure`, and forwarded `constraints`/`test_basis`),
  scoring each model by `:aicc`, `:bic`, or held-out RK4 trajectory `:rollout` error (assigning
  `+Inf` to diverging or saturated models) and selecting `best_index` with sparser-model
  tie-breaking.
