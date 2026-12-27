- **Add `LinearLeastSquaresSolver` backed by `GeometricSolvers.LinearProblem`.** Supports
  `QRFactorization` and `SVDFactorization` (without precision markers) across overdetermined,
  square, underdetermined, rank-deficient, real, complex, non-concrete, and empty systems,
  factorising `Θ` once per multi-column solve without aliasing the solver buffer.

- **Add `NonlinearLeastSquaresSolver` backed by `GeometricSolvers.LeastSquaresProblem`.**
  Defaults to `GaussNewton(; globalization = LevenbergMarquardt())` with `options = nothing`
  (automatically selecting `Options(eltype(x₀))` to preserve `Float32` and `Float64` precision)
  and `check_convergence = true` (throwing `ErrorException` naming the `ReturnCode`, iteration
  count, and residual norm when `status.code != SUCCESS`), and drives the `2d * nsamples`
  vector-residual flow-map regression in `HamiltonianSINDy`.
