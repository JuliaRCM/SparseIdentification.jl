- **Add noncanonical and state-dependent Poisson structure matrices (`AbstractSymplecticStructure`, `CanonicalSymplectic`, `ConstantStructure`, `PoissonStructure`).**
  `HamiltonianSINDy` and `hamiltonian_functions` accept a `structure` keyword defaulting to
  `CanonicalSymplectic()` and supporting constant skew-symmetric matrices (`ConstantStructure(B)`
  or a bare `AbstractMatrix`) as well as state-dependent Poisson brackets (`PoissonStructure(B)`,
  for both symbolically traceable and numeric-only callables) across `SINDyData`, `WeakData`, and
  `TrajectoryData`, including odd-dimensional phase spaces such as the 3D free rigid body on
  `so(3)*` and noncanonical charged-particle coordinates. Skew-symmetry (`B + transpose(B) ≈ 0`),
  finiteness, 1-based indexing, and dimensions are validated at construction and at runtime on
  data snapshots.

- **Add `statedimension` for `HamiltonianFunctions` and `HamiltonianSINDyResult`, `ODEProblem(::HamiltonianSINDyResult, ...)`, and canonical-only guards.**
  `GeometricEquations.ODEProblem(::HamiltonianSINDyResult, ...)` wraps
  `HamiltonianSINDyVectorField` and attaches the identified Hamiltonian `H(t, z, params)` as an
  invariant for both canonical and noncanonical results. `issymplectic(::HamiltonianSINDy)`
  returns `true` only for `CanonicalSymplectic` while `isenergypreserving` remains `true` for all
  skew-symmetric structures; `degreesoffreedom(::HamiltonianSINDyResult)`,
  `GeometricEquations.HODEProblem(::HamiltonianSINDyResult, ...)`, and
  `identify(::ReducedComplexityModeling.TrainingData{<:IntrinsicSpace, StateData, CanonicalHamiltonianSystem}, ::HamiltonianSINDy)`
  reject noncanonical structures with `ArgumentError`.
