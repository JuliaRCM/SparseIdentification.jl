- **Add `MetriplecticSINDy` for coupled GENERIC and purely dissipative gradient-flow identification.**
  Adds `AbstractMetricStructure`, `ConstantMetric`, and `MetricStructure` (with symmetry and
  positive semidefiniteness validation), `MetriplecticFunctions` and `metriplectic_functions`,
  and `MetriplecticSINDy`, `MetriplecticSINDyResult`, and `MetriplecticSINDyVectorField`
  supporting `SINDyData`, `WeakData`, `TrajectoryData`, and `ensemble_identify` (with
  `Float32`/`Float64` precision preservation, optional `enforce_degeneracy = true` via
  column-equilibrated QR-SVD active-support nullspace constraints, column normalisation,
  STRidge `γ`, `LinearConstraints`, and
  `SparseIdentification.isenergypreserving(::MetriplecticSINDy) == false`).

- **Add `GeometricEquations` `PoissonODEProblem`, `MetriplecticODEProblem`, and `ODEProblem` builders.**
  Adds `GeometricEquations.PoissonODEProblem(::HamiltonianSINDyResult, ...)` (supporting canonical,
  constant noncanonical, and state-dependent Poisson structures),
  `GeometricEquations.MetriplecticODEProblem(::MetriplecticSINDyResult, ...)` (coupled and purely
  dissipative), and `GeometricEquations.ODEProblem(::MetriplecticSINDyResult, ...)`, raising the
  `GeometricEquations` compatibility floor to `"0.21.11"`. The `MetriplecticSINDyResult`
  builders default `invariants` to `GeometricEquations.NullInvariants()` because sampled
  degeneracy enforcement does not guarantee global energy conservation by construction; callers
  may supply `invariants` explicitly.
