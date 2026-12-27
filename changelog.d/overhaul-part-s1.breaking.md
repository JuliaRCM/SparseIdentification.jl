- **Raise the minimum Julia version to 1.13 and replace `SimpleSolvers` and
  `GeometricOptimizers` with `CommonSolve` and `GeometricSolvers`.** `SparseIdentification` now
  requires Julia 1.13, depends on `CommonSolve` (`>= 0.2.9`) and `GeometricSolvers` (`>= 0.1.10`),
  extends and re-exports `CommonSolve.solve` instead of `SimpleSolvers.solve`, and drops
  `SimpleSolvers` and `GeometricOptimizers` from `[deps]`.

- **Remove `OptimizerSolver` and `minimize`.** Both are replaced by
  `NonlinearLeastSquaresSolver` and `LinearLeastSquaresSolver` dispatching on `CommonSolve.solve`.
  `identify(::TrajectoryData, ::HamiltonianSINDy)` now defaults to
  `NonlinearLeastSquaresSolver()` and rejects underdetermined trajectories with fewer residual
  entries (`2d * nsamples`) than Hamiltonian basis parameters via `DimensionMismatch`.
