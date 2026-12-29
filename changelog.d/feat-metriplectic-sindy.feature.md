- **Add `MetriplecticSINDy` for coupled GENERIC and purely dissipative gradient-flow identification.**
  Adds `AbstractMetricStructure`, `ConstantMetric`, and `MetricStructure` (with symmetry and
  positive semidefiniteness validation), `MetriplecticFunctions` and `metriplectic_functions`,
  and `MetriplecticSINDy`, `MetriplecticSINDyResult`, and `MetriplecticSINDyVectorField`
  supporting `SINDyData`, `WeakData`, and `TrajectoryData` (with `Float32`/`Float64` precision
  preservation, optional `enforce_degeneracy = true` via QR-SVD active-support nullspace
  constraints, column normalisation, STRidge `γ`, and `LinearConstraints`).

- **Add `GeometricEquations` `PoissonODEProblem`, `MetriplecticODEProblem`, and `ODEProblem` builders.**
  Adds `GeometricEquations.PoissonODEProblem(::HamiltonianSINDyResult, ...)` (supporting canonical,
  constant noncanonical, and state-dependent Poisson structures),
  `GeometricEquations.MetriplecticODEProblem(::MetriplecticSINDyResult, ...)` (coupled and purely
  dissipative), and `GeometricEquations.ODEProblem(::MetriplecticSINDyResult, ...)`, raising the
  `GeometricEquations` compatibility floor to `"0.21.11"`.
