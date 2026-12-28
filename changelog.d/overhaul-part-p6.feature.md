- **Replace the fixed Picard loop in `HamiltonianSINDy` with converged symplectic Runge–Kutta flow-map steppers (`AbstractFlowMapStepper`, `ImplicitMidpointStep`, `Gauss2Step`).**
  `HamiltonianSINDy` now takes a `stepper` keyword defaulting to `ImplicitMidpointStep()` (order 2)
  and supporting `Gauss2Step()` (2-stage, order 4 Gauss–Legendre), retiring `picard_iterations`
  and `DEFAULT_PICARD_ITERATIONS`. Both steppers validate `nsubsteps ≥ 1`, finite `abstol > 0`,
  `maxiter ≥ 1`, and a `GeometricSolvers.NonlinearMethod` supported by dense implicit
  differentiation (`Picard` with a line-search globalization, or `Newton` with `LUFactorization`,
  `QRFactorization`, or `SVDFactorization` in `Float32`/`Float64`/default precision). Inner stage
  solves use `GeometricSolvers.NonlinearProblem` with `tol_eff = max(R(abstol), 16 * eps(R))`
  (throwing an `ArgumentError` if `abstol` overflows working precision `R`), propagate exact
  parameter derivatives via `GeometricSolvers.solve` implicit differentiation, fill `NaN` residuals
  on any non-`SUCCESS` inner solve, avoid intermediate overflow in `Gauss2Step` increments, and
  preserve `Float32` working precision under default tolerances.

- **Normalise `TrajectoryData` flow-map residuals and column norms by `1 / √nsamples(problem)` and eliminate per-snapshot primal allocations.**
  `sparsify(::HamiltonianSINDy, ..., ::TrajectoryData, ...)` scales both the flow-map residual
  and `col_norms` (via overflow-safe rescaling) by `1 / √N` so the objective is the `1 / N`
  mean-squared error and STRidge regularisation `γ` and column normalisation are invariant to
  sample count. Primal residual evaluation reuses a single preallocated
  `GeometricSolvers.NonlinearSolver` cache and closure-cached dual scratch buffers across all
  snapshots, achieving `0 B` primal `flow_residual!` allocations on compiled
  `@RuntimeGeneratedFunction` vector fields (`CanonicalSymplectic`, real `ConstantStructure`, and
  symbolic `PoissonStructure`).
