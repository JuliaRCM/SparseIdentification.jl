# Release Notes

All notable changes to SparseIdentification.jl.

This package is pre-1.0, so *every* minor release is potentially breaking in the sense of
[SemVer](https://semver.org) for `0.x` versions. The sections below name what actually
changed, so that a compat-only bump can be told apart from a rename or a change in results.

This file was started on 2026-08-31 and deliberately holds no entries for anything before it.
Nothing has been released yet — there are no tags, and `Project.toml` stands at `0.1.0` — so the
development history that predates this file is in `git log` alone. It is named as a gap rather
than reconstructed, because a changelog assembled after the fact loses exactly the reasoning that
makes it worth keeping.

## [Unreleased] — targeting 0.1.0

### Changed

- **The test suite now checks explicit imports with `ExplicitImports.jl`.**
  `test/quality/explicit_imports.jl` runs `test_explicit_imports(SparseIdentification; ...)` in the
  `core` group, adding `ExplicitImports` (`1.15`) to `test/Project.toml`. Three unused
  `GeometricBase` imports (`issymmetric`, `isstifflyaccurate`, `order`) are removed from
  `src/SparseIdentification.jl`, and the four extended trait methods (`isexplicit`, `isimplicit`,
  `issymplectic`, `isenergypreserving`) use the imported bindings unqualified so
  `no_stale_explicit_imports` passes with no ignores.

- `Pkg.test()` no longer runs the doctests. `test/quality/doctests.jl` is now the group
  `doctests`, which an empty `ARGS` does not run; `Pkg.test(test_args = ["doctests"])` runs it.
  In CI the Doctests job stays their runner, so the test matrix no longer runs them a second time.

- `test/basis_extended.jl` is now `test/integration/basis_extended.jl`. The test convention keeps
  a test file at the top level of `test/` only where it mirrors `src/<name>.jl`, and there is no
  `src/basis_extended.jl`. The file tests `src/basis.jl` together with `src/methods/hamiltonian.jl`,
  `src/methods/hamiltonian_sindy.jl`, `src/methods/method.jl` and `src/trainingdata.jl`, whose
  deepest common directory is `src/` itself, so it goes under `test/integration/`. Its label,
  group and content are unchanged.

- **Minimum Julia is now 1.12** (`[compat] julia = "1.12"`). A breaking change under this
  package's pre-1.0 convention: a caller on Julia 1.11 or earlier can no longer install this
  version. `GeometricOptimizers` 0.10 requires Julia 1.12, and so does `ReducedComplexityModeling`
  0.6. Nothing in the package's code or tests changes for 1.12; no workaround existed for an older
  floor.

- **`[compat]` now admits `GeometricOptimizers` 0.10 and `ReducedComplexityModeling` 0.6 only**, in
  place of `"0.7, 0.8"` and `"0.3"`. A caller held on an older version of either can no longer
  install this version. The two bounds move together: both releases move to `KernelAbstractions`
  0.10, and `GeometricOptimizers` 0.9 requires `KernelAbstractions` 0.9, so no environment holds an
  older version of one beside the newer version of the other. On `KernelAbstractions` 0.10 the
  `CPU()` backend is PoCL, and `GeometricOptimizers` 0.10 refuses a non-`isbits` element type in its
  kernel-backed structured-matrix operations; the package uses none of those operations. Nothing in
  the package's code or tests changes: the package uses `Optimizer`, `OptimizerState`, `BFGS` and
  `Backtracking` from `GeometricOptimizers`, and `TrainingData` and `IntrinsicSpace` from
  `ReducedComplexityModeling`; the tests also use `ObservableSpace`. Both releases keep these names.

  Four floors rise with them. `GeometricBase` rises from `"0.14.9, 0.15"` to `"0.15"`, and
  `SimpleSolvers` from `"0.13.2, 0.14"` to `"0.14.2"`. `GeometricOptimizers` 0.10 requires
  `GeometricBase` 0.15 and `SimpleSolvers` 0.14.2–0.14, so the old floors can no longer
  resolve beside it. With `GeometricBase` at 0.15, `GeometricEquations` rises from `"0.21"` to
  `"0.21.5"` and `GeometricSolutions` from `"0.6.5"` to `"0.6.6"`: `GeometricEquations`
  0.21.0–0.21.4 and `GeometricSolutions` 0.6.0–0.6.5 require `GeometricBase` 0.14.

- **Three test-only floors in `test/Project.toml` are raised**, so that the Downgrade CI job, which
  resolves `Project.toml` and `test/Project.toml` together at their lower bounds, resolves and
  passes. `GeometricIntegrators` rises from `"0.18"` to `"0.18.6"` and `GeometricProblems` from
  `"0.8, 0.9"` to `"0.9.1"`: `GeometricIntegrators` 0.18.0–0.18.5 and `GeometricProblems`
  0.6.19–0.9.0 require `GeometricBase` 0.14, and the package requires 0.15. `Aqua` rises from
  `"0.8"` to `"0.8.14"`: on Julia 1.12, `Aqua.test_piracies` in 0.8.0–0.8.13 reads the field
  `Core.TypeName.mt`, which Julia 1.12 removes, and 0.8.14 is the first release that reads
  `Core.methodtable` instead. The package's code and its own `[compat]` do not change.

- **`[compat]` admits `GeometricSolutions` 0.7**: `"0.6.6"` becomes `"0.6.6, 0.7"`. The one
  breaking change of 0.7, a fifth type parameter `tsType` of `EnsembleSolution`, does not reach the
  package: nothing here names `EnsembleSolution`, and the package does not re-export
  `GeometricSolutions`. `ReducedComplexityModeling = "0.6"` already admits
  `ReducedComplexityModeling` 0.6.1, the first release that allows `GeometricSolutions` 0.7.

- **The tests and the docs accept the releases that admit `GeometricSolutions` 0.7**
  (`GeometricIntegrators` 0.19.1 and `GeometricProblems` 0.10.1). In `test/Project.toml`,
  `GeometricIntegrators` goes from `"0.18.6"` to `"0.18.6, 0.19"` and `GeometricProblems` from
  `"0.9.1"` to `"0.9.1, 0.10"`; in `docs/Project.toml`, `GeometricIntegrators` goes from `"0.18"`
  to `"0.18, 0.19"` and `GeometricProblems` from `"0.8, 0.9"` to `"0.8, 0.9, 0.10"`. Nothing here
  uses the symplectic Euler methods, whose letters `GeometricIntegrators` 0.19 exchanges, or
  `LinearWave`, the one breaking change of `GeometricProblems` 0.10.

- **The docs floors match the test floors**: in `docs/Project.toml`, `GeometricIntegrators` rises
  from `"0.18, 0.19"` to `"0.18.6, 0.19"` and `GeometricProblems` from `"0.8, 0.9, 0.10"` to
  `"0.9.1, 0.10"`. The docs environment holds the package, which requires `GeometricBase` 0.15,
  and `GeometricIntegrators` 0.18.0–0.18.5 and `GeometricProblems` 0.6.19–0.9.0 require
  `GeometricBase` 0.14, so the old floors could not resolve.

- **The tests check the `GeometricBase.AbstractMethod` contract.** `test/quality/interface.jl`
  asserts that `GeometricBase.interface_violations` is empty for an instance of `SINDy` and of
  `HamiltonianSINDy`, including `HamiltonianSINDy()`, and fails when a concrete method type of the
  package has no instance there. `GeometricBase` rises from `"0.15"` to `"0.15.5"`, the release
  that the ecosystem's conformance tests share. `interface_violations` first appears in 0.15.4;
  0.15.5 changes only its rule for an `order` on the type of a method, and this package leaves
  `order` at `missing`, so the check gives the same result on both. `test/Project.toml` gains
  `InteractiveUtils` for `subtypes`. The package's code does not change.

- **The package allows GeometricSolutions 0.8**: `GeometricSolutions = "0.6.6, 0.7"` becomes
  `"0.6.6, 0.7, 0.8"`. The one breaking change of 0.8 is that `TimeSeries` loses the type parameter
  `N`, its number of steps. This package does not name `TimeSeries`, so its code does not change.

### Bug Fixes

- **The scripts in `scripts/` run against the current API (K7).** Ten of the eleven stopped at
  `Package DifferentialEquations not found in current path`; `verify_thesis_examples.jl` ran and is
  unchanged. `scripts/Project.toml` is new and holds their environment, with CairoMakie in place of
  `Plots`. Seven of the ten repeated one workflow for different systems and samplings, and are
  now two drivers, each of which prints the identified coefficients beside the exact ones and saves
  a figure per system in `results/`, or in the directory that `--results-dir` names:

  | driver, `--system` | replaces |
  |:--|:--|
  | `sindy.jl`, `linear` | `non-hamil_examples/linear2d.jl` |
  | `sindy.jl`, `lorenz` | `non-hamil_examples/ex2_lorenz.jl` |
  | `hamiltonian_sindy.jl`, `pendulum` | `uniform_sample_ham_1d.jl` |
  | `hamiltonian_sindy.jl`, `pendulums` | `uniSamHam2d_ver3.jl` |
  | `hamiltonian_sindy.jl`, `oscillators` | `multi_traj_trig_2D.jl`, `multi_traj_trig_1D.jl` |
  | `hamiltonian_sindy.jl`, `saddle_centre` | `uniSam_PCR3BP.jl` |

  The Hamiltonian fits use state pairs without noise, and the `linear` fit derivatives without
  noise; the old scripts asked for noise of `0.05` on them. The second degree of freedom of
  `multi_traj_trig_1D.jl` was always zero, so its terms could not be identified. The field of
  `uniSam_PCR3BP.jl` was a linear saddle and centre and not the three-body problem, which the new
  name says. The other three are deleted, because none could identify its system:

  - `non-hamil_examples/ex3_Cylinder.jl` read four CSV files that are not in the repository.
  - `3bodyProb_2dim.jl` had misplaced parentheses in its force, so its field was not Hamiltonian,
    and the field was not finite on 2560 of the 4096 points of its grid, where two bodies coincide.
    Its library was polynomial, which cannot represent the potential.
  - `uniHam2d_doublependulum.jl` had a sign error in `ṗ₂`, so its field was not Hamiltonian, and its
    library had no `p₁p₂cos(q₁ - q₂)`, the term that couples the two pendulums.

- **`ODEProblem(result, timespan, timestep, x₀)` of a `SINDyResult` works.** It threw a `TypeError`,
  because `GeometricEquations` accepts only a `Function` or a `Type` as a vector field;
  `VectorField` is now a subtype of `Function`. Integrating the problem would then have failed in
  `evaluate`, whose compiled evaluator could not allocate its output for the state variable that
  `GeometricIntegrators` passes; `evaluate` now converts any state snapshot that is neither a
  `Vector` nor a view into an `Array` across all overloads (single state, vector of states, and
  state matrix). Tests integrate an identified damped rotation against the exact flow and check
  `evaluate` on `StateVariable` across all three shapes.

- **The package loads again.** The blocker was not what was recorded here previously: the
  `PreallocationTools`/`ForwardDiff` extension and `LinearSolve`'s `MKL_jll` reach are real
  upstream bugs, but the load actually aborted on `SimpleNonlinearSolve` 2.7.0 failing to
  precompile on Julia 1.13. All of it arrived through `DifferentialEquations`, which is no longer
  a dependency, so the whole class of failure is gone rather than worked around.

- **`evaluate` allocated quadratically in the number of snapshots.** It built one row per
  snapshot and folded them with `reduce(vcat, <generator>)`, which has no array fast path and so
  copies the whole accumulated block each time. Measured at 2000 snapshots of a ten-term basis:
  **174 MB and 8.17 ms to produce a 160 kB matrix** — about 1090× the output it was building. The
  result is now preallocated and filled in place: **452 kB and 0.036 ms**, 386× fewer bytes and
  227× faster, and linear rather than quadratic. Verified bitwise identical (`===`, not `≈`) to
  the previous expression across six bases, four sizes and both entry points.

- **`identify` threw on training data given as vectors of states** — which is exactly the shape
  `SINDyData(solution)` produces, so the documented `integrate → identify` round trip did not
  work for `SINDy` at all. The derivatives are now normalised to a matrix before the regression,
  and a test asserts both shapes give identical coefficients.

- **`hamilGrad_func_builder` could never have run.** It wrapped `build_function` in
  `Symbolics.inject_registered_module_functions`, a name that exists in *no* released Symbolics —
  not in the pinned 5.36.0 and not in 7.x. Every Hamiltonian identification would have hit an
  `UndefVarError` the moment it was reached. The wrapper is gone; the builder is now exercised by
  the test suite.

- **Sequentially thresholded regression discarded every refit after the first.**
  `coeffs[biginds]` is a copy, so `b .= result.minimizer` wrote into the copy and the coefficient
  vector never saw it. The loop therefore only zeroed small coefficients and kept the values from
  the initial dense fit — precisely what the thresholding loop exists to correct.

- **The Hamiltonian basis and the optimiser disagreed on how many coefficients there are.**
  `calculate_nparams` takes the number of degrees of freedom `d` and works in `2d` phase-space
  variables; the regression passed it the full state dimension instead. For two degrees of freedom
  with cubic and trigonometric terms the optimiser searched **212** coefficients for a basis that
  reads **58**, so 154 of them were inert and the thresholding statistics were computed over them.

- **`TrigonometricBasis` could not be evaluated.** It built a two-element `Vector` of matrices and
  `hcat`ed it onto a matrix, and it read its input in the opposite orientation to
  `PolynomialBasis`, so it could neither run alone nor be combined with polynomials.

- **`SINDyData` had no constructor.** A third field had been added without one, so all but one
  of the scripts in `scripts/` were calling a two-argument form that no longer existed. Shapes are
  now validated at construction.

- **Identification is deterministic.** `sparsify` added fresh `randn` noise to its own targets on
  every call, so two identical calls disagreed and the noise could not be switched off. Noise is a
  property of the data, not of the estimator.

- **The evaluator cache never hit for a basis built on `Differences`.** Bases are the cache key,
  and Julia's default `==` on an immutable struct is `===`, which compares fields by identity.
  `Differences` holds a `Vector{Int}`, so two separately constructed `Differences(1:3)` — and the
  bases holding them — compared unequal. Five `evaluate` calls with a freshly built
  `ExponentialBasis(Differences(…))` therefore added **five** cache entries and recompiled the
  generated evaluator five times, where a polynomial basis added none. Exactly the bases needed
  for the Toda lattice, the point vortex and the N-body problem were the affected ones. `==` and
  `hash` are now defined on `Differences` and on `AbstractBasis`, so the same parameters give the
  same key: the five calls now add nothing. The cache is also locked, since a `get!` that compiles
  a new evaluator must not race another.

- **`hamiltonian_poly(z, 0)` returned no terms at all**, rather than the constant its docstring
  describes, because the base case discarded the value it computed. `PolynomialBasis` compensated
  with its own degree-0 special case — a second definition of the same thing, which is what this
  function exists to prevent. The base case now returns the constant and the special case is gone.

- **`Differences` accepted indices below 1**, which failed later as a `BoundsError` from inside
  `basis_arguments` instead of naming the problem. It now rejects them at construction, as it
  already did for the upper bound, for duplicates and for fewer than two indices.

- **The Hamiltonian thresholding loop called the optimiser with an empty parameter vector** when
  `λ` exceeded every coefficient, so that nothing survived the threshold. That case now ends the
  loop, since there is no reduced problem left to regress.

- The front page listed the exponential, logarithmic and rational bases as "not yet implemented"
  while shipping them.

- `sparsify_hamiltonian_dynamics` was exported but never defined anywhere.

- **`RationalBasis` produced `1/u` where its docstring and the documentation promised `1/|u|`.**
  The terms were therefore odd in their argument, so a basis meant to carry a reciprocal
  *distance* changed sign when two coordinates crossed. `abs` is now applied inside the power, as
  it already was inside `LogarithmicBasis`'s logarithm, and the test asserts positivity and
  invariance under reordering instead of taking the absolute value of what it is checking. This
  changes results for any fit using `RationalBasis` on data where a difference is negative.

- **Seven method ambiguities against `SimpleSolvers.solve`.** The three `solve` methods left `Θ`
  untyped, which made them ambiguous with `SimpleSolvers`' own `LinearSolver`, `Linesearch` and
  `LinesearchProblem` methods. No call could reach one, but `test/aqua_tests.jl` was suppressing
  `test_ambiguities` with a justification — LinearAlgebra pairs — that no longer described what
  was being hidden. `Θ` is now `AbstractMatrix`, the count is zero, and the Aqua check is on.

- **`hamiltonian_poly` returned `Vector{Any}`** and accumulated with `vcat` in a loop. It now
  builds a `Vector{Num}` with `append!`, which is concrete and linear in the term count.

- **The documentation claimed a test that did not exist.** `theory/sindy.md` said both of the
  first two STLSQ guarantees were asserted in the test suite; only the termination bound was.
  The monotone decrease of `F(x) = ‖Θx - ẋ‖² + λ²‖x‖₀` now has a testset of its own, which
  recovers the iterates through `nloops` and checks `F` along them, and the front page no longer
  presents the thesis's Toda figures as though they had been recomputed here.

- **The Hamiltonian recovery test could not see a wrong symplectic structure (K8).** The
  harmonic-oscillator testset compared the identified *vector field* with the exact `(p, -q)`, and
  the two mutants K8 records — `f_expr = -∇H[1:d]` → `f_expr = ∇H[1:d]` and a swapped
  `vcat(v_expr, f_expr)` in `src/methods/hamiltonian.jl` — each fit that field with a different
  Hamiltonian drawn from the same basis, `(p² - q²)/2` and `-qp`, so neither comparison failed.
  The harmonic-oscillator testset in `test/methods/hamiltonian.jl` now asserts the identified
  *coefficients* — `½` on `q²` and on `p²`, zero on the other three terms of the order-2 polynomial
  basis — and both mutants change them, so that testset alone catches both. K8 leaves
  `KNOWN_ISSUES.md`.

### Breaking Changes

- **The package now follows the JuliaGNI API.** Identification mirrors integration:

  ```julia
  result = identify(problem, method)      # was: VectorField(method, basis, data)
  ```

  `SINDyData` and `TrajectoryData` are `GeometricBase.AbstractProblem`s and the methods are
  `GeometricBase.AbstractMethod`s, so the ecosystem's accessors work on them — `nsamples`,
  `timestep`, `datatype`, `arrtype`, `parameters`, `functions`, `basis`, `name`, `description`,
  `reference`. The basis moved into the method, `SINDy(basis; λ)`, which is what the source's own
  `# TODO: Add basis as field of SINDy method` asked for. Results are typed (`SINDyResult`,
  `HamiltonianSINDyResult`) rather than bare coefficient arrays.

- **The loop closes.** An identified system converts to a `GeometricEquations` problem —
  `ODEProblem(result, timespan, timestep, ics...)` and
  `HODEProblem(result, timespan, timestep, q₀, p₀)` — so it integrates with `GeometricIntegrators`.
  Conversely `SINDyData(solution)` and `TrajectoryData(solution)` build training data from a
  `GeometricSolution`. These extend the ecosystem's own constructors rather than inventing names,
  as `EulerLagrange` does. The Hamiltonian side generates `v = ∂H/∂p` and `f = -∂H/∂q` separately,
  which is what a `HODEProblem` needs, alongside the combined field the regression uses.

- **`issymplectic` and `isenergypreserving` now state the difference between the methods** as a
  property rather than as prose: both are `true` for `HamiltonianSINDy` and `false` for `SINDy`.
  Those two and `isexplicit`/`isimplicit` are the four traits this package answers; `issymmetric`,
  `isstifflyaccurate` and `order` describe a Runge–Kutta tableau, have no meaning for a regression,
  and are left at `GeometricBase`'s `missing`.

  None of the seven names is **exported** — `GeometricIntegratorsBase` defines its own generics of
  six of them instead of extending `GeometricBase`'s stubs, so exporting them would make
  `using SparseIdentification` alongside `using GeometricIntegrators` resolve the name to neither.
  Reach them qualified.

- **`src/lorenz.jl` is gone.** `GeometricProblems.LorenzAttractor` covers it; a package in this
  ecosystem should not carry its own copy of a standard test problem.

- **`DifferentialEquations`, `ODE`, `Optim`, `Plots`, `Distributions`, `Zygote`, `ThreadsX`,
  `ParallelUtilities`, `Distances` and `DelimitedFiles` are no longer dependencies.** Optimisation
  moves to `GeometricOptimizers` and `SimpleSolvers`; `Symbolics` goes from 5 to 7. Six of those
  ten were never used by any code that ran, and three existed only for a `pmapreduce` call that
  was commented out. Loading the package went from pulling the entire SciML stack to about eleven
  seconds.

- **`OptimSolver` is now `OptimizerSolver`**, since "Optim" no longer names anything the package
  uses. `solve` is now a method on `SimpleSolvers.solve` rather than a separate function.

- **`SINDy(lambda = …, noise_level = …)` is now `SINDy(λ = …)`.** The noise level is gone with the
  noise injection.

- **`HamiltonianSINDy` no longer takes the analytical vector field**, which was a mandatory
  positional argument — the method required the very thing it was supposed to identify. It takes
  `TrajectoryData`, and the regression targets come from data.

- **`SINDyData` is split by meaning**: `SINDyData(x, ẋ)` for matching a vector field,
  `TrajectoryData(x, y, Δt)` for matching a flow map. One struct previously served both with a
  field whose meaning depended on the method and which nothing validated.

- **`AbstractSolver` is now `GeometricBase.AbstractSolver`** rather than a second abstract type of
  the same name declared here. Both were exported, so `using GeometricBase` alongside
  `using SparseIdentification` resolved the name to neither of them and `AbstractSolver` was an
  `UndefVarError` — the same collision the trait functions are deliberately held back for.
  `JuliaLeastSquare` and `OptimizerSolver` are subtypes of the ecosystem's type, which also makes
  `GeometricBase.isAbstractSolver` answer correctly for them.

- **Removed**: `poolDataLIST` (built equation labels by string concatenation and wrote to `stdout`;
  symbolic printing replaces it), `hamiltonian_basis_maker.jl` (duplicated `hamiltonian_poly` and
  hardcoded a size formula valid only at order 3), `hamiltonianGenerator.jl` and
  `sparsify_dynamics.jl` (dead), `autoencoder.jl` (syntactically invalid, and using a Flux API
  removed in 2019), and two notebooks duplicating the same code.

- **Removed**: `hamiltonian` and `hamil_trig`, which were exported but called from nowhere in the
  package, its tests, its documentation or `scripts/`. `hamiltonian_functions` builds the
  parametrised Hamiltonian from a basis and supersedes both. `states` is likewise gone: it had no
  caller, and defining it here shadowed `GeometricSolutions.states`, which is exported.

- **`SINDyResult` no longer stores the basis separately from the method.** It held both, and the
  only constructor passed `method.basis` for both, so the two could never differ. The constructor
  now takes `SINDyResult(method, coefficients)`; `basis(result)` is unchanged and is the supported
  way to reach it.

- **`TrainingData` is now `SINDyData`.** The type holding states and their derivatives was named
  `TrainingData`, which is also the name of `ReducedComplexityModeling`'s type for data on a
  solution space, so a session that used both packages resolved the name to neither. `SINDyData` is
  the only name that changed: the constructors are `SINDyData(x, ẋ)` and `SINDyData(solution)`, and
  nothing else about the type moved. The package has never been registered, so no released code is
  affected.

### New Features

- **Exponential, logarithmic and rational bases, applied to differences of state components.**
  This is what makes the systems the thesis treats expressible at all. Applying `exp` to individual
  components gives `e^{q₁}, e^{q₂}, …`, which is useless for a lattice — a Toda chain interacts
  through `e^{-(qₙ₊₁ - qₙ)}`, an exponential of a *difference*. Every univariate basis therefore
  takes an argument selection, `StateComponents()` or `Differences(indices; consecutive)`:

  ```julia
  ExponentialBasis(Differences(1:4; consecutive = true); rates = (-1.0,))   # Toda
  LogarithmicBasis(Differences(1:3))                                        # point vortex
  RationalBasis(Differences(1:3))                                           # N-body, 1-D
  ```

  Bases compose with `⊕`, and `HamiltonianSINDy` now takes one directly rather than only a
  `polyorder`/`trigonometric` pair. A `scripts`-level check confirms the compiled `J∇H` reproduces
  the exact two-particle Toda field to `0.0`.

  Still out of reach: a **norm** of a difference of position *vectors*,
  `1/‖qᵢ - qⱼ‖`, so a genuinely three-dimensional N-body problem is not yet expressible.

- **A basis is now defined once, symbolically.** `basis_functions(basis, z)` returns `Symbolics`
  expressions, and everything derives from it: `evaluate` compiles them into a numerical evaluator
  (cached per basis and dimension), and the Hamiltonian methods differentiate the same expressions
  to build `J∇φₖ`. The previous hand-written numeric evaluator and the separate symbolic
  Hamiltonian construction were two definitions of one thing that could drift apart; a test asserts
  the polynomial column order is unchanged by the unification.

- **Constant terms are stripped from a Hamiltonian ansatz.** A constant contributes an
  identically-zero column to `J∇H`, so it cannot be identified and only makes the fit singular.
  `strip_constants` filters on the gradient rather than on the type of the term, which catches
  every such case whatever basis it came from.

- **Documentation.** Theory (Hamiltonian mechanics and the symplectic form, the SINDy formulation
  and what STLSQ actually guarantees, the Hamiltonian extension), usage (getting started, basis
  libraries, choosing `λ`), four worked examples, and a page on failure modes. Every code block in
  it executes during the build, so an example that stops working fails the docs job.

- **`scripts/verify_thesis_examples.jl`.** Claims taken from Khan's thesis are checked rather than
  transcribed. It confirms five and finds three that do not hold as printed:

  - **Eq. (4.2)**, the nonlinear oscillator, prints `½p₁² + ½p₁²` — the same term twice, with `p₂`
    absent. As printed `q̇₂ = ∂H/∂p₂ = 0`, so the second degree of freedom of a system the text
    describes as two-dimensional never moves. It must read `½p₁² + ½p₂²`.
  - **Eq. (4.4)**, the point vortex, sums over all `i` and `j` including `i = j`, where
    `log|qᵢ - qⱼ| = log 0`. Worse, it identifies `p` with the vortex strength, which makes
    `ṗ = -∂H/∂q ≠ 0` — vortex strengths are constants of the motion. The conjugate pair is the two
    spatial coordinates of each vortex, with the strengths as fixed parameters.
  - The **magnitudes quoted for the N-body conditioning argument** are `1e-24` and `1e37`;
    recomputed they are `1e-25` and `1e45`. The argument survives — it rests on the ratio, which is
    70 orders of magnitude and larger than claimed — but the numbers as printed do not reproduce.

  It also confirms the two facts the package's design rests on: `J∇H` is exactly linear in the
  coefficients, and the identified field is Hamiltonian for *any* coefficients, fitted or not.

- **A test suite.** It previously checked `A \ y` two ways and nothing else — no basis, no SINDy,
  no Hamiltonian path — which is why none of the defects above were caught. It now covers basis
  evaluation against closed forms, `SINDyData` validation, both solvers, and Aqua. Each bug
  above has a regression test.

- **Recovery tests against known coefficients**: the linear 2D oscillator
  (`ẋ = -0.1x + 2y`, `ẏ = -2x - 0.1y`) and Lorenz-63 (`σ = 10`, `ρ = 28`, `β = 8/3`) from Brunton,
  Proctor & Kutz (2016), both recovered to `1e-10` on clean data with every other coefficient
  exactly zero; and the harmonic oscillator recovered through the Hamiltonian path.

  These compare against the truth at `1e-12` and `1e-10`, which clean data earns only for a
  well-conditioned draw, so **every test file now seeds its RNG**. Repeated runs on one Julia
  version therefore agree, and a failure means the estimator changed rather than that the sample
  was unlucky. The stream is not guaranteed across Julia versions, so what is pinned is the
  tolerance, not the matrix.

  The `integrate → identify → integrate` round trip also **asserts the identified field**, not
  merely that it is finite and the right shape. The pairing in `TrajectoryData(solution)` is what
  decides the recovered field, and an off-by-one there — which its own comment warns about — passed
  the previous version of that test.

- **`HamiltonianSINDy` takes a `ReducedComplexityModeling` `TrainingData` whose states are
  canonical `(q, p)`.** A `TrainingData` tagged `IntrinsicSpace` with `StateData` on a
  `CanonicalHamiltonianSystem` describes the same thing `TrajectoryData` does, so `identify`
  builds the state pairs from it: a `d×N` matrix is one trajectory whose consecutive columns are
  paired, RCM's `d×M×N` ensemble pairs consecutive times *within* each member, and any other
  layout, fewer than two times, or an ensemble with no member, is an `ArgumentError`.

  For `HamiltonianSINDy`, every other `TrainingData` — on an `ObservableSpace`, or on another data
  or system type — is refused rather than fitted, with an `ArgumentError` that names the method, the
  space, the data type and the system type and says to map the data to canonical `(q, p)` and tag
  it `IntrinsicSpace`. `SINDy`, which fits a vector field, refuses any `TrainingData` with the
  package's generic `ArgumentError`, which names both types and points to the documentation. The
  fit takes its states to be canonically conjugate and cannot check, so the space parameter is what
  records which coordinates they are in, and the check is at the entry point rather than several
  layers down.

  The data's step must be the method's `integrator_timestep`, to `√eps` of its own type. The
  flow-map loss integrates at the method's step and never reads the data's, so a fit at another
  step would describe the wrong interval. `identify` makes this check for every `TrajectoryData`,
  and a `TrainingData` reaches it through its conversion; a step that differs is an `ArgumentError`
  that names both steps. **This is a behaviour change for existing `TrajectoryData` callers**: one
  at another step was fitted silently before and is refused now. It fixes K10, which leaves
  `KNOWN_ISSUES.md`: the `Δt` of a `TrajectoryData` was not the step the fit integrates with. Times
  that accumulated round-off are at the step and fit, and a `TrainingData` whose times are not
  evenly spaced is refused before the fit.

  `ReducedComplexityModeling` becomes a dependency, at `"0.5"` in this release; the entry on the
  bounds of `GeometricOptimizers` and `ReducedComplexityModeling` says why. It entered at `"0.3"`, because
  version 0.2.0 could not be held beside any `GeometricOptimizers` this package then admitted: it
  required `AbstractNeuralNetworks = "0.6"` while `GeometricOptimizers` 0.7.0 and 0.8.0 both
  declare a weak dependency on `"0.8"`, so no environment held both. 0.3.0 narrowed that to `"0.8"`
  and raised its own floor to Julia 1.11, which this package's floor covers. Nothing is re-exported
  and no name is added to either package: `TrainingData` stays RCM's, `TrajectoryData` stays ours,
  and the conversion between them is private.

### Changed

- CI uploads coverage from the `Julia 1 - ubuntu-latest` job instead of `Julia min`, and a test
  job saves the Julia cache only when it succeeds.

- `test/Project.toml` and `docs/Project.toml` no longer carry a `[compat]` entry for a dependency
  of the root `Project.toml`. Removed: `GeometricBase`, `GeometricEquations` and `Symbolics` from
  `test/Project.toml`, and `Symbolics` from `docs/Project.toml`. Both environments contain the
  package, so the resolver applies the root's bounds to every shared dependency; an entry there
  could only duplicate or narrow them, and the tests and docs would then run on narrower bounds
  than the package claims. Test-only and docs-only bounds are unchanged.

- The test suite follows the JuliaGNI test convention. Each test file is named after the source
  file it tests: `test/basis.jl`, `test/trainingdata.jl`, `test/solvers.jl`,
  `test/methods/sindy.jl` and `test/methods/hamiltonian.jl`; `test/basis_extended.jl` keeps its
  own file, the conformance tests are `test/integration/conformance.jl`, and the Aqua checks are
  `test/quality/aqua.jl`. `test/runtests.jl` runs them in the `core` group. The new
  `test/quality/doctests.jl`, in the `slow` group, runs the docstring doctests as the `Doctests`
  CI job does. A plain `Pkg.test()` runs both groups, so every CI test job now runs the doctests
  too; `Pkg.test(test_args = ["core"])` leaves them out. The test dependencies moved from
  `[extras]` and `[targets]` to `test/Project.toml`, with their bounds unchanged.
  `test/Project.toml` also lists GeometricBase, GeometricEquations and Symbolics, which the tests
  load directly, with the root's bounds, and Documenter, a new test dependency. No test changed:
  the same 217 assertions pass, plus the doctest run.

- **Four floors in `[compat]` are raised**: `GeometricBase` from `"0.14"` to `"0.14.9"`,
  `RuntimeGeneratedFunctions` from `"0.5"` to `"0.5.12"`, `SimpleSolvers` from `"0.13, 0.14"` to
  `"0.13.2, 0.14"`, and `GeometricSolutions` from `"0.6"` to `"0.6.5"`. The Downgrade CI job resolves
  every dependency to its lowest bound, and under the old floors it could not install the first
  three: it resolved them to 0.14.9, 0.5.12 and 0.13.2.
  `ReducedComplexityModeling` 0.3.0 alone needs `GeometricBase` 0.14.6 or later. An environment on
  `GeometricBase` 0.14.0–0.14.8, `RuntimeGeneratedFunctions` 0.5.0–0.5.11 or `SimpleSolvers`
  0.13.0–0.13.1 cannot resolve this version until it moves those packages up. The entry on the
  bounds of `GeometricOptimizers` and `ReducedComplexityModeling` raises the `GeometricBase`,
  `SimpleSolvers` and `GeometricSolutions` floors again, to `"0.15"`, `"0.14.2"` and `"0.6.6"`.

  The fourth floor is needed by the test environment, not by the package's code. The test-only
  `GeometricIntegrators` 0.18, beside `SimpleSolvers` 0.13.2, can only be 0.18.4 or 0.18.5, and both
  need `GeometricSolutions` 0.6.5 or later. At the old floor of 0.6.0, `Pkg.test` cannot resolve the
  test environment, so an environment on `GeometricSolutions` 0.6.0–0.6.4 cannot resolve it either.
  The package's own code does not need 0.6.5; the floor is raised so that the tests can run at the
  package's floors.
