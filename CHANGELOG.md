# Release Notes

All notable changes to SparseIdentification.jl.

This package is pre-1.0, so *every* minor release is potentially breaking in the sense of
[SemVer](https://semver.org) for `0.x` versions. The sections below name what actually
changed, so that a compat-only bump can be told apart from a rename or a change in results.

This file was started on 2026-08-31 and deliberately holds no entries for development commits
before that date; earlier history is in `git log` alone.

## [0.1.0] — 2026-12-30

First registered release of `SparseIdentification.jl` (Julia `>= 1.13`), providing classical
SINDy, Hamiltonian and Poisson SINDy, Metriplectic/GENERIC SINDy, Weak SINDy, Ensemble-SINDy,
and Pareto/information-criterion model selection on top of `AbstractNeuralNetworks`,
`GeometricBase`, `GeometricEquations`, `GeometricSolvers`, `ReducedComplexityModeling`, and
`Symbolics`.

### New Features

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

- **Migrate `AbstractBasis` to `AbstractNeuralNetworks` layers.**
  Backs `PolynomialBasis`, `TrigonometricBasis`, `ExponentialBasis`, `LogarithmicBasis`,
  `RationalBasis`, `Differences`, and `CompoundBasis` (`⊕`) with parameterless
  `AbstractNeuralNetworks` (`>= 0.11.2`) layers (`PolynomialLayer`, `DictionaryLayer`,
  `FixedLinear`, `ConcatLayer`, `NestedSymbolicChain`), making `evaluate` `@inferred` on concrete
  numeric inputs, isolating `PolynomialBasis(0)` from `NaN`, promoting output element types across
  all columns of heterogeneous `Matrix{Number}` inputs, supporting zero-term bases cleanly, and
  validating empty, zero-dimensional, and offset inputs.

- **Add direct `Chain` / `NestedSymbolicChain` support, 3D inverse norms, and `VariableProjection`.**
  Extends `SINDy` (on `SINDyData` and `WeakData`) and `HamiltonianSINDy` (on `SINDyData`,
  `WeakData`, and `TrajectoryData`) to accept parameterless and parametric
  `AbstractNeuralNetworks.Chain` models directly, including 3D gravitational inverse-norm
  feature libraries `1 / ‖qᵢ - qⱼ‖₂`. Parametric chains partition parameters with
  `parameter_partition` and couple separable nonlinear/linear models to
  `GeometricSolvers.VariableProjection` (via a new
  `solve(::VariableProjection, ::AbstractVector, ::NonlinearLeastSquaresSolver)` method) with
  sequential thresholding on linear readout weights.

- **Add `symbolic_chain`, zero-allocation `SINDyVectorField`, and `GeometricBase.equations`.**
  Exports `symbolic_chain(result::SINDyResult)` returning `(chain, ps)` — appending a sparse
  `MaskedAffine` readout for `AbstractBasis` and parameterless `Chain` results, and returning the
  original `Chain` with unflattened fitted parameters for parametric `Chain` results — compiles
  `SINDyVectorField` over active nonzero terms for `0 B` in-place evaluation on disjoint `Vector`
  and `GeometricBase.StateVariable` arguments in `Float32` and `Float64`, and implements
  `GeometricBase.equations` for `SINDyResult`, `SINDyVectorField`, `HamiltonianSINDyResult`, and
  `HamiltonianSINDyVectorField`.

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

- **Add noncanonical and state-dependent Poisson structure matrices (`AbstractSymplecticStructure`,
  `CanonicalSymplectic`, `ConstantStructure`, `PoissonStructure`).**
  `HamiltonianSINDy` and `hamiltonian_functions` accept a `structure` keyword defaulting to
  `CanonicalSymplectic()` and supporting constant skew-symmetric matrices (`ConstantStructure(B)`
  or a bare `AbstractMatrix`) as well as state-dependent Poisson brackets (`PoissonStructure(B)`,
  for both symbolically traceable and numeric-only callables) across `SINDyData`, `WeakData`, and
  `TrajectoryData`, including odd-dimensional phase spaces such as the 3D free rigid body on
  `so(3)*` and noncanonical charged-particle coordinates. Skew-symmetry (`B + transpose(B) ≈ 0`),
  finiteness, 1-based indexing, and dimensions are validated at construction and at runtime on
  data snapshots.

- **Add `statedimension` for `HamiltonianFunctions` and `HamiltonianSINDyResult`,
  `ODEProblem(::HamiltonianSINDyResult, ...)`, and canonical-only guards.**
  `GeometricEquations.ODEProblem(::HamiltonianSINDyResult, ...)` wraps
  `HamiltonianSINDyVectorField` and attaches the identified Hamiltonian `H(t, z, params)` as an
  invariant for both canonical and noncanonical results. `issymplectic(::HamiltonianSINDy)`
  returns `true` only for `CanonicalSymplectic` while `isenergypreserving` remains `true` for all
  skew-symmetric structures; `degreesoffreedom(::HamiltonianSINDyResult)`,
  `GeometricEquations.HODEProblem(::HamiltonianSINDyResult, ...)`, and
  `identify(::ReducedComplexityModeling.TrainingData{<:IntrinsicSpace, StateData, CanonicalHamiltonianSystem}, ::HamiltonianSINDy)`
  reject noncanonical structures with `ArgumentError`.

- **Replace the fixed Picard loop in `HamiltonianSINDy` with converged symplectic Runge–Kutta
  flow-map steppers (`AbstractFlowMapStepper`, `ImplicitMidpointStep`, `Gauss2Step`).**
  `HamiltonianSINDy` takes a `stepper` keyword defaulting to `ImplicitMidpointStep()` (order 2)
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

- **Normalise `TrajectoryData` flow-map residuals and column norms by `1 / √nsamples(problem)` and
  eliminate per-snapshot primal allocations.**
  `sparsify(::HamiltonianSINDy, ..., ::TrajectoryData, ...)` scales both the flow-map residual
  and `col_norms` (via overflow-safe rescaling) by `1 / √N` so the objective is the `1 / N`
  mean-squared error and STRidge regularisation `γ` and column normalisation are invariant to
  sample count. Primal residual evaluation reuses a single preallocated
  `GeometricSolvers.NonlinearSolver` cache and closure-cached dual scratch buffers across all
  snapshots, achieving `0 B` primal `flow_residual!` allocations on compiled
  `@RuntimeGeneratedFunction` vector fields (`CanonicalSymplectic`, real `ConstantStructure`, and
  symbolic `PoissonStructure`).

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

- **Exponential, logarithmic and rational bases, applied to differences of state components.**
  Every univariate basis takes an argument selection, `StateComponents()` or
  `Differences(indices; consecutive)`:

  ```julia
  ExponentialBasis(Differences(1:4; consecutive = true); rates = (-1.0,))   # Toda
  LogarithmicBasis(Differences(1:3))                                        # point vortex
  RationalBasis(Differences(1:3))                                           # N-body, 1-D
  ```

  Bases compose with `⊕`, and `HamiltonianSINDy` takes one directly rather than only a
  `polyorder`/`trigonometric` pair.

- **A basis is defined once, symbolically.** `basis_functions(basis, z)` returns `Symbolics`
  expressions, and everything derives from it: `evaluate` evaluates the underlying
  `AbstractNeuralNetworks` layer, and the Hamiltonian and metriplectic methods differentiate the
  same expressions to build `B(z)∇φₖ` and `M(z)∇ψₖ`.

- **Constant terms are stripped from a Hamiltonian ansatz.** A constant contributes an
  identically-zero column to `J∇H`, so it cannot be identified and only makes the fit singular.
  `strip_constants` filters on the gradient rather than on the type of the term, catching every
  such case whatever basis it came from.

- **`HamiltonianSINDy` accepts `ReducedComplexityModeling.TrainingData` on `IntrinsicSpace` with
  `StateData` and `CanonicalHamiltonianSystem`.** A `d×N` matrix forms one trajectory whose
  consecutive columns are paired, a `d×M×N` ensemble pairs consecutive times within each member,
  and mismatched timesteps or non-canonical/observable inputs throw descriptive `ArgumentError`s.
  `ReducedComplexityModeling` enters `[deps]` at `>= 0.6.2`.

- **Comprehensive test suite and verification script (`scripts/verify_thesis_examples.jl`).**
  Covers basis evaluation against closed forms, `SINDyData`/`TrajectoryData`/`WeakData` validation,
  solvers, classical/Hamiltonian/Poisson/Metriplectic/Weak/Ensemble/Pareto recovery, `Aqua`,
  `ExplicitImports`, `GeometricBase` interface conformance, and seeded regression checks.

### Breaking Changes

- **Raise the minimum Julia version to 1.13 and replace `SimpleSolvers` and
  `GeometricOptimizers` with `CommonSolve` and `GeometricSolvers`.** `SparseIdentification`
  requires Julia 1.13, depends on `CommonSolve` (`>= 0.2.9`) and `GeometricSolvers` (`>= 0.1.11`),
  extends and re-exports `CommonSolve.solve` instead of `SimpleSolvers.solve`, and drops
  `SimpleSolvers` and `GeometricOptimizers` from `[deps]`.

- **Remove `OptimizerSolver` and `minimize`.** Both are replaced by
  `NonlinearLeastSquaresSolver` and `LinearLeastSquaresSolver` dispatching on `CommonSolve.solve`.
  `identify(::TrajectoryData, ::HamiltonianSINDy)` defaults to `NonlinearLeastSquaresSolver()` and
  rejects underdetermined trajectories with fewer residual entries (`2d * nsamples`) than
  Hamiltonian basis parameters via `DimensionMismatch`.

- **Remove retired legacy basis helpers and global evaluator cache.**
  Removes `calculate_nparams`, `hamiltonian_poly`, `EVALUATOR_CACHE`, `EVALUATOR_CACHE_LOCK`, and
  `hamilGrad_func_builder` from `SparseIdentification`. Use `nterms(basis, d)` and
  `hamiltonian_functions` instead.

- **Follow the JuliaGNI API.** Identification mirrors integration (`identify(problem, method)`
  replacing `VectorField(method, basis, data)`). `SINDyData`, `TrajectoryData`, and `WeakData` are
  `GeometricBase.AbstractProblem`s and `SINDy`, `HamiltonianSINDy`, and `MetriplecticSINDy` are
  `GeometricBase.AbstractMethod`s. Results are typed (`SINDyResult`, `HamiltonianSINDyResult`,
  `MetriplecticSINDyResult`) and convert directly to `GeometricEquations` problems (`ODEProblem`,
  `HODEProblem`, `PoissonODEProblem`, `MetriplecticODEProblem`).

- **Drop legacy SciML/plotting dependencies and dead files.** Removes `DifferentialEquations`,
  `ODE`, `Optim`, `Plots`, `Distributions`, `Zygote`, `ThreadsX`, `ParallelUtilities`,
  `Distances`, and `DelimitedFiles` from `[deps]` (moving `Symbolics` from 5 to `7.56`). Removes
  `src/lorenz.jl`, `poolDataLIST`, `hamiltonian_basis_maker.jl`, `hamiltonianGenerator.jl`,
  `sparsify_dynamics.jl`, `autoencoder.jl`, `hamiltonian`, `hamil_trig`, `states`, and legacy
  notebooks.

- **Rename and tighten types and constructors.** `TrainingData` is renamed to `SINDyData` (avoiding
  collision with `ReducedComplexityModeling.TrainingData`) and split from `TrajectoryData(x, y, Δt)`.
  `SINDy(λ = ...)` drops `noise_level`; `HamiltonianSINDy` drops the mandatory analytical vector
  field argument; `SINDyResult(method, coefficients)` drops the duplicate basis field;
  `AbstractSolver` aliases `GeometricBase.AbstractSolver`.

### Bug Fixes

- **Accept floating-point stationarity-floor stalls in flow-map `HamiltonianSINDy`.** When
  `NonlinearLeastSquaresSolver` returns `STALLED` on nonzero-residual trajectory data (such as
  continuous-flow snapshots with an `O(Δt³)` or `O(Δt⁵)` discretisation residual under
  `ImplicitMidpointStep` or `Gauss2Step`), `_solve_hamiltonian_pass` checks whether the
  steepest-descent predicted norm reduction `½ · gradratio² · ‖r‖` lies below the
  `4 ε · max(Δx_rms, ‖r‖)` cancellation noise floor of `Δx_model - (x₁ - x₀)`, while continuing to
  reject genuine stalls.

- **Support trigonometric and hyperbolic `DictionaryLayer` ops in `equations` for complex
  parametric `Chain` results.** `_sindy_equations` evaluates complex parametric chains through an
  internal branch-free symbolic complex number type, avoiding `Base` boolean guards on
  `Complex{Num}` for `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, `log`, and `sqrt`.

- **Raise `[compat]` floors for `GeometricSolvers` (`0.1.11`) and `Symbolics` (`7.56`).** Requiring
  `GeometricSolvers >= 0.1.11` enables `BigFloat` `VariableProjection` solves with
  `SVDFactorization()`, and requiring `Symbolics >= 7.56` avoids the `Symbolics 7.0.0`
  cross-precision hashconsing collision on `ExponentialBasis` rates.

- **`LinearConstraints` supports non-BLAS floating-point types in `identify` and `sparsify`.**
  `_nullspace_parametrization` routes types outside BLAS `svd` (`Float16`, `Complex{Float16}`,
  `BigFloat`, `Complex{BigFloat}`) through a generic column-pivoted QR factorisation instead of
  failing in `svd`.

- **Constrained column-normalised solves guard against `ForwardDiff.Dual` partial overflow in
  `_map_constrained_to_phys`.** The subnormal pre-scale branch triggers only when
  `col_norms[j] > 1` and `abs(wj) < col_norms[j] * floatmin(R)`, falling back to dividing first if
  scaling up overflows, so extreme `Dual` partials stay finite while subnormal entries retain
  precision.

- **`solve(::AbstractMatrix, _, ::JuliaLeastSquare)` adds lossless power-of-two equilibration,
  structured-matrix fast paths, and consistent `NaN` propagation.** Extreme-scale systems are
  equilibrated per matrix and per RHS column only as far as small nonzero entries stay above
  `floatmin(real(T))`, `Diagonal`, `Bidiagonal`, `Tridiagonal`, and `SymTridiagonal` matrices
  (including `Adjoint` and `Transpose` wrappers) preserve `O(n)` cost without densifying, and
  non-finite square or rectangular design matrices return `NaN` of the promoted element type
  instead of raising LAPACK errors.

- **`HamiltonianSINDy` preserves `Float32` working precision on `Float32` `TrajectoryData` when
  default `Float64` hyperparameters (`λ`, `γ = 0`, `integrator_timestep`) are used.** Both
  `sparsify` and parametric-`Chain` trajectory identification promote to
  `typeof(method.integrator_timestep)` only when `method.integrator_timestep` would overflow or
  underflow below `floatmin(real(T))` in `T`, matching `Float32` preservation on `SINDyData` and
  `WeakData`.

- **The `HamiltonianSINDy` timestep-mismatch `ArgumentError` includes the types of `Δt` and
  `method.integrator_timestep`.** Precision mismatches such as `0.01::Float64` against
  `0.01f0::Float32` are named directly in the error message.

- **Empty abstract-eltype `SINDy` problems preserve `Float32` ridge and constraint precision.**
  `_sindy_work_type` defers the `Union{} -> Float64` fallback until after promoting with nonzero
  ridge penalties `γ` and `constraints` via the shared `_concrete_numeric_float_type` helper.

- **Alias detection in `SINDyVectorField` delegates to `Base.mightalias` after unwrapping
  `GeometricBase.StateVariable`.** Disjoint `SubArray` views of arrays and `StateVariable`s
  evaluate with `0 B` allocation, while overlapping reshaped or wrapped views (including
  `PermutedDimsArray` and `Diagonal`) are detected conservatively.

- **`equations(::SINDyResult)` handles complex values in abstract-eltype containers cleanly.**
  Empty abstract `Complex` containers and heterogeneous abstract-eltype arrays holding complex
  entries select `Complex{Num}` consistently without throwing `InexactError`.

- **Scale inner flow-map stepper residual tolerances by stage magnitude and disable premature
  step-test stalls.** `ImplicitMidpointStep` and `Gauss2Step` set
  `f_abstol = max(R(abstol), 16 * eps(R) * k_scale)` per substep from the initial stage magnitude
  `k_scale` and set `x_abstol = zero(R)`, `x_reltol = zero(R)` on the inner
  `GeometricSolvers.Options`. Damped `Picard` inner solves in `Float32` and `Float64` converge
  cleanly at large state norms (`‖x₀‖ ≥ 100`) and small-norm states (`‖x₀‖ ≈ 1e-6`).

- **Validate symplectic and Poisson structures during `pareto_sweep` residual evaluation and
  deduplicate weak Hamiltonian assembly.** `pareto_sweep` reuses the shared weak Hamiltonian
  assembly helper and validates `HamiltonianSINDy` structure matrices on held-out `SINDyData`,
  `WeakData`, and `TrajectoryData` evaluation sets under `:aicc` and `:bic`.

- **Complex `SINDy` identification no longer conjugates derivatives.** `sparsify(::SINDy, ...)`
  passes `transpose(ẋ)` rather than `ẋ'` to the initial least-squares solve.

- **`JuliaLeastSquare` and `HamiltonianSINDy` preserve input floating-point precision**,
  concretizing non-concrete array operands cleanly.

- **Basis, method, and training-data constructors validate their inputs at construction**,
  rejecting negative orders/iteration counts, non-finite or non-positive timesteps, empty or
  ragged snapshots, and non-uniformly spaced `TrajectoryData(solution)` times with descriptive
  `ArgumentError` or `DimensionMismatch`.

- **Explicit imports are enforced and vector-field docstrings match their calling order.**
  `src/SparseIdentification.jl` uses explicit imports so `test/quality/explicit_imports.jl` passes
  with `no_implicit_imports = true`; `HamiltonianSINDyVectorField` drops the non-public
  `Base.Callable` constraint and no longer shadows `GeometricBase.vectorfield`.

- **Fix pre-release defects from the initial development tree:** `scripts/` drivers run against
  the current API with `CairoMakie`; `ODEProblem(::SINDyResult, ...)` works (`VectorField <:
  Function`); `evaluate` preallocates linearly rather than allocating quadratically; `identify`
  accepts vector-of-states `SINDyData`; STLSQ refits write back to `coeffs[biginds]`;
  `TrigonometricBasis`, `RationalBasis` (`1/|u|`), `Differences` bounds/equality, deterministic
  `sparsify`, empty-support termination, and Hamiltonian coefficient recovery tests are all fixed.

### Changed

- **Overhaul documentation monograph, user manual, API reference, and plotting helpers.**
  Rewrites `docs/src/index.md` and the Mathematical Foundations pages
  (`theory/hamiltonian_systems.md`, `theory/sindy.md`, `theory/hamiltonian_sindy.md`,
  `theory/metriplectic_sindy.md`, `theory/limitations.md`) in scientific-monograph style with
  formal Definitions, Propositions, Proofs, and Remarks; replaces `docs/src/usage/` and bare
  `@autodocs` with `docs/src/manual/` featuring seeded `@example` blocks, live `CairoMakie`
  figures via `docs/plot_helpers.jl`, and explicit grouped `@docs` under strict
  `checkdocs = :exports`; centralises doctest setup in `docs/doctestsetup.jl`; and updates
  `docs/src/references.md` with verified identifiers (including `Morrison1986`).

- **Rework documentation example benchmarks with live `CairoMakie` figures and executed
  `GeometricProblems` suite.** Reorganises `Examples` into Classical SINDy, Hamiltonian and
  Poisson SINDy, and Metriplectic SINDy subsections covering the linear 2D oscillator, Lorenz-63,
  cylinder wake, hyperbolic slow manifold, damped cubic oscillator, Van der Pol oscillator,
  parametric Hopf bifurcation, conservative and damped double-well Duffing oscillator, ideal
  mass–spring oscillator, ideal nonlinear pendulum, nonlinear oscillator, Toda lattice (2-particle
  and 4-particle periodic), charged particle in graded magnetic and crossed electric fields
  (canonical and noncanonical), three-vortex planar point-vortex Poisson system, gravitational
  Kepler problem, and metriplectic damped nonlinear oscillator. Removes interrogative headlines,
  thesis-correction callout boxes, and stale legacy solver references.

- **Documentation, docstring, and verification-script clean-up.** Adds a docstring to exported
  `VectorField` and lists it in the API reference `@docs` block; updates
  `GeometricBase.description(::HamiltonianSINDy)` and `WeakData(::TrainingData)` docstrings for
  noncanonical/Poisson structures; and updates the point-vortex prefactor comment in
  `scripts/verify_thesis_examples.jl`.

- **Require `RuntimeGeneratedFunctions` `0.5.21`** (first release declaring
  `RuntimeGeneratedFunctions.init` public) and raise `[compat]` floors to match the current
  ecosystem (`AbstractNeuralNetworks = "0.11.2"`, `CommonSolve = "0.2.9"`,
  `GeometricBase = "0.15.5"`, `GeometricEquations = "0.21.11"`,
  `GeometricSolutions = "0.6.6, 0.7, 0.8"`, `GeometricSolvers = "0.1.11"`,
  `NeuralNetworkParameters = "0.5"`, `ReducedComplexityModeling = "0.6.2"`,
  `Symbolics = "7.56"`, `julia = "1.13"`).

- **Standardise test layout and quality checks.** Organises `test/` into `core`, `slow`, and
  `doctests` groups with `test/Project.toml` (`Aqua`, `ExplicitImports`, `GeometricBase`
  interface conformance, and `Doctests` in CI), keeping shared dependency `[compat]` bounds solely
  in the root `Project.toml`.
