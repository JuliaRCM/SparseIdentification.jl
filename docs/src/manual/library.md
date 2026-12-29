```@meta
CurrentModule = SparseIdentification
```

# API Reference

```@index
```

## Data Containers and Problems

```@docs
IdentificationProblem
SINDyData
TrajectoryData
WeakData
WeakTestBasis
statedimension
nsamples
```

## Basis Libraries and Arguments

```@docs
AbstractBasis
PolynomialBasis
TrigonometricBasis
ExponentialBasis
LogarithmicBasis
RationalBasis
CompoundBasis
BasisArguments
StateComponents
Differences
basis_functions
evaluate
⊕
hamiltonian_basis
strip_constants
```

## Identification Methods and Results

```@docs
SparsificationMethod
identify
sparsify
nterms
SINDy
SINDyResult
HamiltonianSINDy
HamiltonianSINDyResult
MetriplecticSINDy
MetriplecticSINDyResult
degreesoffreedom
```

## Vector Fields and Symbolic Representation

Symbolic governing expressions are extracted from [`SINDyResult`](@ref),
[`SINDyVectorField`](@ref), [`HamiltonianSINDyResult`](@ref),
[`HamiltonianSINDyVectorField`](@ref), [`MetriplecticSINDyResult`](@ref), and
[`MetriplecticSINDyVectorField`](@ref) via `GeometricBase.equations` (re-exported by
`SparseIdentification`), returning `Vector{Num}` (or `Vector{Complex{Num}}` for complex-valued
[`SINDyResult`](@ref) and [`SINDyVectorField`](@ref)) for vector fields, a scalar `Num` for
[`HamiltonianSINDyResult`](@ref), and a `(H = ..., S = ...)` named tuple (with `H = nothing` in
purely dissipative mode) for [`MetriplecticSINDyResult`](@ref). For a numeric-only
[`PoissonStructure`](@ref) or [`MetricStructure`](@ref) whose callable does not admit symbolic
`Num` evaluation (or a complex-valued [`ConstantStructure`](@ref)),
`equations(HamiltonianSINDyVectorField(result))` and
`equations(MetriplecticSINDyVectorField(result))` throw an `ArgumentError`, whereas
`equations(result)` still returns the scalar potential expression(s) when constructed via
[`hamiltonian_functions`](@ref) or [`metriplectic_functions`](@ref). For a result backed by
manually constructed [`HamiltonianFunctions`](@ref) or [`MetriplecticFunctions`](@ref) whose
symbolic fields are `nothing`, both `equations(result)` and the vector-field `equations` call
throw an `ArgumentError`.

```@docs
VectorField
SINDyVectorField
HamiltonianSINDyVectorField
MetriplecticSINDyVectorField
symbolic_chain
```

## Solvers and Structural Constraints

All solvers subtype `GeometricBase.AbstractSolver` (re-exported by `SparseIdentification`) and
dispatch through `CommonSolve.solve` (also re-exported).

```@docs
JuliaLeastSquare
LinearLeastSquaresSolver
NonlinearLeastSquaresSolver
solve
LinearConstraints
fixed
exclude
```

## Symplectic, Metric, and Flow-Map Structures

```@docs
AbstractSymplecticStructure
CanonicalSymplectic
ConstantStructure
PoissonStructure
HamiltonianFunctions
hamiltonian_functions
AbstractMetricStructure
ConstantMetric
MetricStructure
MetriplecticFunctions
metriplectic_functions
AbstractFlowMapStepper
ImplicitMidpointStep
Gauss2Step
```

## Ensembles and Model Selection

```@docs
EnsembleResult
ensemble_identify
ParetoSweepResult
pareto_sweep
```

## Ecosystem Accessors and Problem Constructors

```@docs
basis
GeometricEquations.ODEProblem
GeometricEquations.HODEProblem
GeometricEquations.PoissonODEProblem
GeometricEquations.MetriplecticODEProblem
```

### Re-Exported `GeometricBase` Accessors and Qualified Traits

`SparseIdentification` re-exports the following `GeometricBase` generics and abstract type,
extending them on its problem, method, result, and solver types:

| Symbol | Role |
|:--|:--|
| `parameters` | Coefficient array of `SINDyResult`, `HamiltonianSINDyResult`, `MetriplecticSINDyResult`, `EnsembleResult`, `ParetoSweepResult` |
| `functions` | Compiled [`HamiltonianFunctions`](@ref) of a [`HamiltonianSINDyResult`](@ref) or [`MetriplecticFunctions`](@ref) of a [`MetriplecticSINDyResult`](@ref) |
| `equations` | Symbolic `Vector{Num}` (or `Vector{Complex{Num}}` for complex-valued [`SINDyResult`](@ref) and [`SINDyVectorField`](@ref)) for vector fields, scalar `Num` `H(z)` for [`HamiltonianSINDyResult`](@ref), or `(H, S)` named tuple for [`MetriplecticSINDyResult`](@ref) |
| `timestep` | Uniform step `Δt` of [`TrajectoryData`](@ref) |
| `datatype` | Element type of problem states or fitted coefficients |
| `arrtype` | Storage array type of problem states |
| `name`, `description`, `reference` | Method metadata for [`SINDy`](@ref), [`HamiltonianSINDy`](@ref), and [`MetriplecticSINDy`](@ref) |
| `AbstractSolver` | Supertype of [`JuliaLeastSquare`](@ref), [`LinearLeastSquaresSolver`](@ref), [`NonlinearLeastSquaresSolver`](@ref) |

The method traits `SparseIdentification.issymplectic`, `SparseIdentification.isenergypreserving`,
`SparseIdentification.isexplicit`, and `SparseIdentification.isimplicit` are extended from
`GeometricBase` and accessed qualified to avoid binding conflicts with `GeometricIntegratorsBase`.
