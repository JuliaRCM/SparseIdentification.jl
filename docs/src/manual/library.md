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
degreesoffreedom
```

## Vector Fields and Symbolic Representation

`VectorField <: Function` is the abstract supertype of compiled identified vector fields.
Symbolic governing expressions are extracted from [`SINDyResult`](@ref),
[`SINDyVectorField`](@ref), [`HamiltonianSINDyResult`](@ref), and
[`HamiltonianSINDyVectorField`](@ref) via `GeometricBase.equations` (re-exported by
`SparseIdentification`), returning `Vector{Num}` (or `Vector{Complex{Num}}` for complex-valued
[`SINDyResult`](@ref) and [`SINDyVectorField`](@ref)) for vector fields and a scalar `Num` for
[`HamiltonianSINDyResult`](@ref). For a numeric-only [`PoissonStructure`](@ref) whose callable
`B(z)` does not admit symbolic `Num` evaluation (or a complex-valued [`ConstantStructure`](@ref)),
`equations(HamiltonianSINDyVectorField(result))` throws an `ArgumentError`, whereas
`equations(result)` still returns the scalar Hamiltonian when constructed via
[`hamiltonian_functions`](@ref). For a result backed by manually constructed
[`HamiltonianFunctions`](@ref) whose symbolic fields are `nothing`, both `equations(result)` and
`equations(HamiltonianSINDyVectorField(result))` throw an `ArgumentError`.

```@docs
SINDyVectorField
HamiltonianSINDyVectorField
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

## Symplectic Structures and Flow-Map Steppers

```@docs
AbstractSymplecticStructure
CanonicalSymplectic
ConstantStructure
PoissonStructure
HamiltonianFunctions
hamiltonian_functions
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
```

### Re-Exported `GeometricBase` Accessors and Qualified Traits

`SparseIdentification` re-exports the following `GeometricBase` generics and abstract type,
extending them on its problem, method, result, and solver types:

| Symbol | Role |
|:--|:--|
| `parameters` | Coefficient array of `SINDyResult`, `HamiltonianSINDyResult`, `EnsembleResult`, `ParetoSweepResult` |
| `functions` | Compiled [`HamiltonianFunctions`](@ref) of a [`HamiltonianSINDyResult`](@ref) |
| `equations` | Symbolic `Vector{Num}` (or `Vector{Complex{Num}}` for complex-valued [`SINDyResult`](@ref) and [`SINDyVectorField`](@ref)) for vector fields, or scalar `Num` `H(z)` for [`HamiltonianSINDyResult`](@ref) |
| `timestep` | Uniform step `Δt` of [`TrajectoryData`](@ref) |
| `datatype` | Element type of problem states or fitted coefficients |
| `arrtype` | Storage array type of problem states |
| `name`, `description`, `reference` | Method metadata for [`SINDy`](@ref) and [`HamiltonianSINDy`](@ref) |
| `AbstractSolver` | Supertype of [`JuliaLeastSquare`](@ref), [`LinearLeastSquaresSolver`](@ref), [`NonlinearLeastSquaresSolver`](@ref) |

The method traits `SparseIdentification.issymplectic`, `SparseIdentification.isenergypreserving`,
`SparseIdentification.isexplicit`, and `SparseIdentification.isimplicit` are extended from
`GeometricBase` and accessed qualified to avoid binding conflicts with `GeometricIntegratorsBase`.
