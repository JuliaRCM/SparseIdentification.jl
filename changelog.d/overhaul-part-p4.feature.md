- **Add linear vector-field `HamiltonianSINDy` (`identify(::SINDyData, ::HamiltonianSINDy)`).**
  Assembles the coupled symplectic-gradient design matrix `Θ_H` over measured states and
  derivatives and solves the linear sparse regression directly (defaulting to
  `JuliaLeastSquare()` and ignoring `integrator_timestep`), with full support for
  `normalize_columns`, STRidge `γ`, `LinearConstraints`, `LinearLeastSquaresSolver`, `Float32`
  and `Float64` precision preservation, and non-concrete array inputs.

- **Add `WeakData`, `WeakTestBasis`, Weak `SINDy`, and Weak `HamiltonianSINDy`.**
  `WeakData(t, x)` (plus `WeakData(::GeometricSolution)` and
  `WeakData(::ReducedComplexityModeling.TrainingData)`) represents state trajectories on uniform
  or non-uniform strictly increasing time grids. `WeakTestBasis` builds compactly supported
  polynomial test functions `ψ_m(τ) = (1 - τ²)^p` with composite trapezoidal quadrature over local
  panel widths, enabling derivative-free weak-form identification via `identify(::WeakData, ::SINDy)`
  and `identify(::WeakData, ::HamiltonianSINDy)` with robustness to 5%–10% state noise and
  support for `normalize_columns`, STRidge `γ`, and `LinearConstraints`.
