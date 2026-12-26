- **Complex `SINDy` identification no longer conjugates derivatives.** `sparsify(::SINDy, ...)`
  now passes `transpose(ẋ)` rather than `ẋ'` to the initial least-squares solve, so complex
  systems recover `transpose(A)` without flipping the sign of imaginary parts.

- **`JuliaLeastSquare`, `OptimizerSolver`, and `HamiltonianSINDy` preserve input floating-point
  precision.** `OptimizerSolver` and `HamiltonianSINDy` now initialise coefficient vectors with
  the promoted floating-point type of their inputs (`Float32` stays `Float32`, `Float64` stays
  `Float64`, and integer or non-concrete `Real` containers promote via `float(...)`) rather than
  hardcoding `Float64`, and `JuliaLeastSquare` concretizes non-concrete array operands before
  calling `\`.

- **Basis, method, and training-data constructors validate their inputs at construction.**
  Negative orders or iteration counts in `PolynomialBasis`, `TrigonometricBasis`, `CompoundBasis`,
  `hamiltonian_poly`, `SINDy`, and `HamiltonianSINDy`, negative or non-finite `λ`, non-positive or
  non-finite `integrator_timestep` or `Δt`, empty, zero-dimensional, or ragged snapshots in
  `SINDyData` and `TrajectoryData`, and non-uniformly spaced `GeometricSolution` times in
  `TrajectoryData(solution)` now throw `ArgumentError` or `DimensionMismatch` naming the offending
  argument.

- **Explicit imports are enforced and vector-field docstrings match their calling order.**
  `src/SparseIdentification.jl` uses explicit imports so `test/quality/explicit_imports.jl` passes
  with `no_implicit_imports = true`, `HamiltonianSINDyVectorField` drops the non-public
  `Base.Callable` constraint and no longer shadows `GeometricBase.vectorfield`, both
  `SINDyVectorField` and `HamiltonianSINDyVectorField` document `(dy, y)` / `(dy, t, y, params)`
  and `(dz, z)` / `(dz, t, z, params)`, and `hamiltonian_poly` uses `Base.prod` in place of the
  removed `_prod` helper.
