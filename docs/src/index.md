```@meta
CurrentModule = SparseIdentification
```

# SparseIdentification.jl

Data-driven discovery of governing equations for dynamical systems, with structure-preserving
formulations for canonical Hamiltonian, general Poisson, metriplectic (GENERIC), and purely
dissipative gradient-flow systems.

Given measurements of a dynamical system's state, `SparseIdentification.jl` recovers compact
governing equations by selecting active terms from a symbolic library of candidate functions or
an `AbstractNeuralNetworks.Chain`. For conservative systems, [`HamiltonianSINDy`](@ref) identifies
the scalar **Hamiltonian** ``H(z)`` and derives the vector field ``\dot{z} = B(z)\nabla H(z)``
directly from it, so energy conservation holds by construction for every candidate model rather
than by soft penalisation. For coupled conservative–dissipative systems and gradient flows,
[`MetriplecticSINDy`](@ref) jointly identifies scalar energy ``H(z)`` and entropy ``S(z)``
potentials generating ``\dot{z} = P(z)\nabla H(z) + G(z)\nabla S(z)`` with optional active-support
degeneracy enforcement.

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
| **[Metriplectic SINDy](@ref)** | Metriplectic / GENERIC brackets in Morrison's convention, thermodynamic consistency, purely dissipative gradient flows, and active-support QR–SVD degeneracy enforcement |
| **[Failure Modes and Scope](@ref)** | Scale separation, library expressiveness, coordinate dependence, flow-map costs, and modelling assumptions |
| **[Getting Started](@ref)** | Installation, data containers, and end-to-end runs for every formulation |
| **[Basis Libraries and Layers](@ref)** | Symbolic bases, component differences, `AbstractNeuralNetworks` layers, and parametric chains |
| **[Regularisation, Threshold Selection, and Ensembles](@ref)** | Column normalisation, STRidge, linear constraints, Pareto threshold sweeps, and Ensemble-SINDy |
| **[JuliaGNI Integration](@ref)** | Interoperability with `GeometricEquations` (`ODEProblem`, `HODEProblem`, `PoissonODEProblem`, `MetriplecticODEProblem`), `GeometricIntegrators`, `GeometricSolutions`, and `ReducedComplexityModeling` |
| **[API Reference](@ref)** | Complete reference for exported types, methods, solvers, and ecosystem accessors |

Executed benchmarks in the **Examples** section are grouped into **Classical SINDy**
([Linear 2D Oscillator](@ref), [Lorenz Attractor](@ref), [Cylinder Wake](@ref),
[Hyperbolic Slow-Manifold System](@ref), [Damped Cubic Oscillator](@ref),
[Van der Pol Oscillator](@ref), [Parametric Hopf Bifurcation](@ref)),
**Hamiltonian and Poisson SINDy** ([Ideal Mass–Spring](@ref), [Ideal Pendulum](@ref),
[Nonlinear Oscillator](@ref), [Duffing Oscillator](@ref), [Toda Lattice](@ref),
[Planar Point Vortices](@ref), [Gravitational Kepler Problem](@ref),
[Charged Particle in Electromagnetic Fields](@ref)), and **Metriplectic SINDy**
([Damped Nonlinear Oscillator (Metriplectic)](@ref)).

## Provenance and Scope

The Hamiltonian SINDy formulation originates in Nigel Bruce Khan's master's thesis at the
Technische Universität München, supervised by Michael Kraus [Khan2023](@ref), building on the
sparse identification framework of Brunton, Proctor, and Kutz [BruntonProctorKutz2016](@ref).

The package provides:

- Classical [`SINDy`](@ref), conservative [`HamiltonianSINDy`](@ref), and metriplectic /
  gradient-flow [`MetriplecticSINDy`](@ref) with sequential thresholding, optional column
  normalisation, STRidge ``\ell^2`` regularisation, linear equality constraints
  ([`LinearConstraints`](@ref), [`fixed`](@ref), [`exclude`](@ref)), and active-support QR–SVD
  degeneracy enforcement.
- Three data formulations: measured derivatives ([`SINDyData`](@ref)), Galerkin weak integration
  on uniform or non-uniform trajectories ([`WeakData`](@ref), [`WeakTestBasis`](@ref)), and
  converged implicit Runge–Kutta flow-map matching ([`TrajectoryData`](@ref),
  [`ImplicitMidpointStep`](@ref), [`Gauss2Step`](@ref)).
- Canonical ([`CanonicalSymplectic`](@ref)), constant skew ([`ConstantStructure`](@ref)), and
  state-dependent ([`PoissonStructure`](@ref)) Poisson brackets, paired with constant
  ([`ConstantMetric`](@ref)) and state-dependent ([`MetricStructure`](@ref)) symmetric positive
  semidefinite metric tensors.
- Symbolic bases backed by `AbstractNeuralNetworks` layers, direct support for parameterless and
  parametric `Chain` libraries via `GeometricSolvers.VariableProjection`, and symbolic equation
  export via `equations` and [`symbolic_chain`](@ref).
- Bagging/subsampling uncertainty quantification ([`ensemble_identify`](@ref)) and automated
  Pareto threshold selection ([`pareto_sweep`](@ref)).

Joint discovery of unknown canonical coordinate transformations via neural autoencoders
[Champion2019](@ref) and learning an unknown state-dependent Poisson tensor ``B(z)`` alongside
``H(z)`` lie outside the scope of this package; see [Failure Modes and Scope](@ref).
