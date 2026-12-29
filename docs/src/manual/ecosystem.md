```@meta
CurrentModule = SparseIdentification
```

# JuliaGNI Integration

`SparseIdentification.jl` composes bidirectionally with the JuliaGNI and JuliaRCM ecosystems:
integrated solutions from `GeometricIntegrators` and training datasets from
`ReducedComplexityModeling` convert into identification problems, and identified models convert
back into `GeometricEquations` problems and `AbstractNeuralNetworks` chains.

## Ecosystem Verb and Accessor Symmetry

Identification mirrors numerical integration across `GeometricBase`:

```julia
solution = integrate(problem, method)   # GeometricIntegrators
result   = identify(problem, method)    # SparseIdentification
```

[`SINDyData`](@ref), [`TrajectoryData`](@ref), and [`WeakData`](@ref) subtype
[`IdentificationProblem`](@ref) ``<:`` `GeometricBase.AbstractProblem`, and [`SINDy`](@ref) and
[`HamiltonianSINDy`](@ref) subtype [`SparsificationMethod`](@ref) ``<:``
`GeometricBase.AbstractMethod`. Standard `GeometricBase` accessors follow the same ecosystem
conventions by role: problems expose `nsamples`, `datatype`, and `arrtype`, with `timestep` on
[`TrajectoryData`](@ref) (plus `SparseIdentification`'s own [`statedimension`](@ref) accessor);
methods expose `basis`, `name`, `description`, and `reference`; and results expose `parameters`
and `datatype`, with `basis` on [`SINDyResult`](@ref) and [`EnsembleResult`](@ref), `functions`
on [`HamiltonianSINDyResult`](@ref), and `equations` on [`SINDyResult`](@ref),
[`HamiltonianSINDyResult`](@ref), and their compiled vector fields.

## Closing the Integrate–Identify–Integrate Loop

A reference Hamiltonian problem from `GeometricProblems` can be integrated, converted directly
into training data, identified, and converted back into a `GeometricEquations.HODEProblem` for
structure-preserving integration:

```@example gni
using SparseIdentification
using GeometricEquations: HODEProblem, ODEProblem, invariants
using GeometricIntegrators
using GeometricProblems.HarmonicOscillator

# 1. Integrate the reference canonical Hamiltonian system
ref_prob = hodeproblem()
ref_sol = integrate(ref_prob, ImplicitMidpoint())

# 2. Extract training data directly from the GeometricSolution
data = TrajectoryData(ref_sol)
(nsamples(data), statedimension(data), timestep(data))
```

```@example gni
# 3. Identify the Hamiltonian
method = HamiltonianSINDy(λ = 0.01, integrator_timestep = timestep(data), polyorder = 2)
result = identify(data, method)
equations(result)
```

```@example gni
# 4. Convert back to an HODEProblem and integrate with a symplectic method
id_prob = HODEProblem(result, (0.0, 2.0), 0.01, [0.5], [0.0])
id_sol = integrate(id_prob, ImplicitMidpoint())

typeof(id_sol).name.name
```

Because `HODEProblem(result, ...)` attaches the identified scalar Hamiltonian `H` as the problem's
invariant, energy conservation along `id_sol` can be audited directly with
`GeometricSolutions.compute_invariant_error`. The constructors `SINDyData(solution)` and
`WeakData(solution)` support the same round trip for vector-field and weak-form workflows.

## Noncanonical and Poisson Problems via `ODEProblem`

`GeometricEquations.ODEProblem(result, timespan, timestep, z₀; ...)` accepts both
[`SINDyResult`](@ref) and [`HamiltonianSINDyResult`](@ref), including noncanonical
[`ConstantStructure`](@ref) and state-dependent [`PoissonStructure`](@ref) results on
odd-dimensional phase spaces. For a [`HamiltonianSINDyResult`](@ref), `ODEProblem` wraps
[`HamiltonianSINDyVectorField`](@ref) and automatically attaches the identified Hamiltonian
`H(t, z, params)` in `invariants`:

```@example gni
using Random

rng = MersenneTwister(314)
# Free rigid body on ℝ³ with inertia moments I₁ = 1, I₂ = 2, I₃ = 3
B_rb(z) = [0 -z[3] z[2]; z[3] 0 -z[1]; -z[2] z[1] 0]
I_inv = [1.0, 0.5, 1.0 / 3.0]

Z = randn(rng, 3, 200)
dZ = reduce(hcat, [B_rb(Z[:, j]) * (I_inv .* Z[:, j]) for j in axes(Z, 2)])

rb_method = HamiltonianSINDy(polyorder = 2; λ = 0.05, structure = PoissonStructure(B_rb))
rb_res = identify(SINDyData(Z, dZ), rb_method)
rb_prob = ODEProblem(rb_res, (0.0, 1.0), 0.01, [1.0, 0.5, 0.2])

(equations(rb_res), haskey(invariants(rb_prob), :H))
```

## Integration with `ReducedComplexityModeling`

`SparseIdentification.jl` accepts `ReducedComplexityModeling.TrainingData` in two ways:

- `identify(::TrainingData{<:IntrinsicSpace, StateData, CanonicalHamiltonianSystem}, ::HamiltonianSINDy)`:
  validates uniform time spacing against `method.integrator_timestep` and requires
  [`CanonicalSymplectic`](@ref). Both single-trajectory (`d × N`) and multi-trajectory
  (`d × M × N`) arrays are supported, pairing consecutive steps strictly within each trajectory
  member. Any other space or system tag (such as `ObservableSpace`) raises an `ArgumentError`.
- `WeakData(::TrainingData{<:Any, StateData})`: extracts `(t, x)` from single-trajectory
  (`d × N` or `d × 1 × N`) state data for weak-form identification with either [`SINDy`](@ref) or
  [`HamiltonianSINDy`](@ref).

## Method Traits

`SparseIdentification.jl` extends `GeometricBase`'s method traits where they carry semantic
meaning for sparse regression:

```@example gni
using SparseIdentification: issymplectic, isenergypreserving, isexplicit, isimplicit

m_sindy = SINDy(CompoundBasis(polyorder = 2); λ = 0.05)
m_canon = HamiltonianSINDy(polyorder = 2; λ = 0.05)
m_poiss = HamiltonianSINDy(polyorder = 2; λ = 0.05, structure = PoissonStructure(B_rb))

(
    sindy = (symplectic = issymplectic(m_sindy), energy = isenergypreserving(m_sindy)),
    canonical = (symplectic = issymplectic(m_canon), energy = isenergypreserving(m_canon)),
    poisson = (symplectic = issymplectic(m_poiss), energy = isenergypreserving(m_poiss))
)
```

!!! note "Qualified access to method traits"
    The four traits `isexplicit`, `isimplicit`, `issymplectic`, and `isenergypreserving` are
    extended from `GeometricBase` and reached qualified (`SparseIdentification.issymplectic(...)`)
    rather than exported. `GeometricIntegratorsBase` exports its own generics of those names;
    leaving them unexported avoids name collisions in sessions loading both packages, following
    the same convention `GeometricSolvers` uses for `isconverged` and `isstalled`.

Runge–Kutta tableau traits (`issymmetric`, `isstifflyaccurate`, `order`) remain `missing`, so
`GeometricBase.isAbstractMethod` returns `false` (as expected for non-integrator methods).

## Design Choice on `GeometricBase.GeometricData`

`SINDyData`, [`TrajectoryData`](@ref), and [`WeakData`](@ref) are concrete subtypes of
[`IdentificationProblem`](@ref) rather than wrappers around `GeometricBase.GeometricData`.
They enforce shape, dimension, and time-grid invariants at construction and provide typed dispatch
across linear vector-field, weak Galerkin, and symplectic flow-map formulations without committing
type piracy on `GeometricBase`.
