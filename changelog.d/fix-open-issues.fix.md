- **Accept floating-point stationarity-floor stalls in flow-map `HamiltonianSINDy`.** When
  `NonlinearLeastSquaresSolver` returns `STALLED` on nonzero-residual trajectory data (such as
  continuous-flow snapshots with an `O(Δt³)` or `O(Δt⁵)` discretisation residual under
  `ImplicitMidpointStep` or `Gauss2Step`), `_solve_hamiltonian_pass` now checks whether the
  steepest-descent predicted norm reduction `½ · gradratio² · ‖r‖` lies below the `4 ε · max(Δx_rms, ‖r‖)`
  cancellation noise floor of `Δx_model - (x₁ - x₀)`, while continuing to reject genuine stalls.
- **Support trigonometric and hyperbolic `DictionaryLayer` ops in `equations` for complex
  parametric `Chain` results.** `_sindy_equations` evaluates complex parametric chains through an
  internal branch-free symbolic complex number type, avoiding `Base` boolean guards on
  `Complex{Num}` for `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, `log`, and `sqrt`.
- **Raise `[compat]` floors for `GeometricSolvers` (`0.1.11`) and `Symbolics` (`7.56`).** Requiring
  `GeometricSolvers >= 0.1.11` enables `BigFloat` `VariableProjection` solves with
  `SVDFactorization()`, and requiring `Symbolics >= 7.56` avoids the `Symbolics 7.0.0`
  cross-precision hashconsing collision on `ExponentialBasis` rates.
