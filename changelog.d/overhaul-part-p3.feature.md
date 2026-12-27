- **Add column normalisation (`normalize_columns`) and STRidge ℓ² regularisation (`γ`) to
  `SINDy` and `HamiltonianSINDy`.** Setting `normalize_columns = true` equilibrates nonzero
  library columns (and symplectic-gradient columns in `HamiltonianSINDy`) by their Euclidean norms
  using overflow-safe `LinearAlgebra.norm`, thresholds in normalised coordinates, un-rescales
  returned coefficients, and keeps unconstrained zero-norm columns exact zero without `NaN` or
  `Inf` (in constrained fits, `LinearConstraints` equality constraints take precedence and keep
  constrained zero-norm columns active, e.g. `fixed(n, k => 1.0)`). Setting `γ > 0` applies
  sequentially thresholded ridge regression via stacked `[Θ; √γ I]` augmentation in `SINDy` and an
  augmented residual vector `[r(a); √γ a]` in `HamiltonianSINDy`, preserving `Float32` and
  `Float64` precision (and `ComplexF32` and `ComplexF64` in `SINDy`).

- **Add structural linear equality constraints (`LinearConstraints`, `fixed`, `exclude`).**
  `LinearConstraints(C, d)` (combinable with `vcat`) and the convenience builders `fixed(n, pairs...)`
  and `exclude(n, inds...)` enforce `C * a = d` via row-equilibrated SVD nullspace parameterisation
  on every thresholding pass of `identify` and `sparsify` in both `SINDy` (accepting a single
  `LinearConstraints` or a per-component vector) and `HamiltonianSINDy`, protecting support indices
  required to keep `C * a = d` consistent.
