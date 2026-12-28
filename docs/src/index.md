```@meta
CurrentModule = SparseIdentification
```

# SparseIdentification.jl

Data-driven discovery of governing equations for dynamical systems, with a structure-preserving
formulation for canonical Hamiltonian and general Poisson systems.

Given measurements of a dynamical system's state, `SparseIdentification.jl` recovers compact
governing equations by selecting active terms from a symbolic library of candidate functions or
an `AbstractNeuralNetworks.Chain`. For Hamiltonian and Poisson systems, the package identifies
the scalar **Hamiltonian** ``H(z)`` and derives the vector field ``\dot{z} = B(z)\nabla H(z)``
directly from it, so energy conservation holds by construction for every candidate model rather
than by soft penalisation.

## Structure Preservation by Construction

Unconstrained vector-field regression imposes no physical invariants on its candidate space.
When applied to conservative data, classical SINDy produces models whose Jacobian violates
Hamiltonian symmetry at the level of the fitting error and whose energy drifts under long-time
integration.

Identifying a scalar Hamiltonian ``H(z; a) = \sum_k a_k \varphi_k(z)`` and forming
``\dot{z} = B(z)\nabla H(z; a)`` with a skew-symmetric structure matrix ``B(z)^\top = -B(z)``
confines the search space to conservative vector fields. For canonical coordinates
``z = (q, p)`` with ``B(z) = J``, every candidate flow is symplectic and conserves ``H``
identically. Across the Toda lattice benchmark reported in [Khan2023](@ref), this structural
constraint reduces the maximum coefficient residual by roughly two orders of magnitude relative
to unconstrained regression on the same data; see [Toda Lattice](@ref) for details.

## Quick Start

The example below recovers the damped linear oscillator ``\dot{x} = A x`` with [`SINDy`](@ref)
and inspects both its coefficient matrix and symbolic equations:

```@example index
using Random
using SparseIdentification

rng = MersenneTwister(1234)
A = [-0.1 2.0; -2.0 -0.1]
x = randn(rng, 2, 500)
ẋ = A * x

result = identify(SINDyData(x, ẋ), SINDy(CompoundBasis(polyorder = 3); λ = 0.05))
(coefficients = parameters(result), equations = equations(result))
```

For conservative dynamics, [`HamiltonianSINDy`](@ref) identifies the scalar Hamiltonian directly
from derivatives ([`SINDyData`](@ref)), noisy trajectories ([`WeakData`](@ref)), or discrete
state pairs ([`TrajectoryData`](@ref)):

```@example index
# Harmonic oscillator H(q, p) = 0.5 q² + 0.5 p²
z = randn(rng, 2, 200)
ż = vcat(z[2:2, :], -z[1:1, :])

hres = identify(SINDyData(z, ż), HamiltonianSINDy(polyorder = 2; λ = 0.05))
equations(hres)
```

## Documentation Guide

| Section | Coverage |
|:--|:--|
| **[Hamiltonian and Poisson Systems](@ref)** | Canonical symplectic geometry, Poisson brackets, invariants, and structural constraints |
| **[Sparse Identification](@ref)** | Classical SINDy, STLSQ and STRidge convergence, column normalisation, weak Galerkin forms, variable projection, and ensembles |
| **[Hamiltonian SINDy](@ref)** | Linear vector-field, weak-form, and symplectic flow-map formulations; modified-Hamiltonian bias; noncanonical structures |
| **[Failure Modes and Scope](@ref)** | Scale separation, library expressiveness, coordinate dependence, flow-map costs, and modelling assumptions |
| **[Getting Started](@ref)** | Installation, data containers, and end-to-end runs for every formulation |
| **[Basis Libraries and Layers](@ref)** | Symbolic bases, component differences, `AbstractNeuralNetworks` layers, and parametric chains |
| **[Regularisation, Threshold Selection, and Ensembles](@ref)** | Column normalisation, STRidge, linear constraints, Pareto threshold sweeps, and Ensemble-SINDy |
| **[JuliaGNI Integration](@ref)** | Interoperability with `GeometricEquations`, `GeometricIntegrators`, `GeometricSolutions`, and `ReducedComplexityModeling` |
| **[API Reference](@ref)** | Complete reference for exported types, methods, solvers, and ecosystem accessors |

## Provenance and Scope

The Hamiltonian SINDy formulation originates in Nigel Bruce Khan's master's thesis at the
Technische Universität München, supervised by Michael Kraus [Khan2023](@ref), building on the
sparse identification framework of Brunton, Proctor, and Kutz [BruntonProctorKutz2016](@ref).
Claims drawn from [Khan2023](@ref) are checked programmatically in
`scripts/verify_thesis_examples.jl`; three printed equations in the thesis require correction,
and those corrections are documented in [Nonlinear Oscillator](@ref) and
[Failure Modes and Scope](@ref).

The package provides:

- Classical [`SINDy`](@ref) and structure-preserving [`HamiltonianSINDy`](@ref) with sequential
  thresholding, optional column normalisation, STRidge ``\ell^2`` regularisation, and linear
  equality constraints ([`LinearConstraints`](@ref), [`fixed`](@ref), [`exclude`](@ref)).
- Three data formulations: measured derivatives ([`SINDyData`](@ref)), Galerkin weak integration
  on uniform or non-uniform trajectories ([`WeakData`](@ref), [`WeakTestBasis`](@ref)), and
  converged symplectic flow-map matching ([`TrajectoryData`](@ref),
  [`ImplicitMidpointStep`](@ref), [`Gauss2Step`](@ref)).
- Canonical ([`CanonicalSymplectic`](@ref)), constant skew ([`ConstantStructure`](@ref)), and
  state-dependent ([`PoissonStructure`](@ref)) Hamiltonian brackets.
- Symbolic bases backed by `AbstractNeuralNetworks` layers, direct support for parameterless and
  parametric `Chain` libraries via `GeometricSolvers.VariableProjection`, and symbolic equation
  export via `equations` and [`symbolic_chain`](@ref).
- Bagging/subsampling uncertainty quantification ([`ensemble_identify`](@ref)) and automated
  Pareto threshold selection ([`pareto_sweep`](@ref)).

Joint discovery of unknown canonical coordinate transformations via neural autoencoders
[Champion2019](@ref) and learning an unknown state-dependent Poisson tensor ``B(z)`` alongside
``H(z)`` lie outside the scope of this package; see [Failure Modes and Scope](@ref).
