```@meta
CurrentModule = SparseIdentification
```

# Getting Started

## Installation

Install `SparseIdentification.jl` with Julia's package manager:

```julia
using Pkg
Pkg.add(url = "https://github.com/JuliaRCM/SparseIdentification.jl")
```

The package requires Julia 1.13 or later.

## Anatomy of an Identification Run

Every workflow combines four components:

1. **Data container** ([`IdentificationProblem`](@ref)) — [`SINDyData`](@ref) for state-derivative
   pairs, [`WeakData`](@ref) for time-stamped trajectories, or [`TrajectoryData`](@ref) for
   uniformly spaced consecutive state pairs.
2. **Candidate library** — an [`AbstractBasis`](@ref) or an `AbstractNeuralNetworks.Chain`.
3. **Method** ([`SparsificationMethod`](@ref)) — [`SINDy`](@ref) for general vector fields or
   [`HamiltonianSINDy`](@ref) for canonical Hamiltonian and Poisson systems.
4. **Identified model** — a [`SINDyResult`](@ref) or [`HamiltonianSINDyResult`](@ref) exposing
   numeric `parameters`, symbolic `equations`, compiled in-place vector fields
   ([`SINDyVectorField`](@ref), [`HamiltonianSINDyVectorField`](@ref)), and `GeometricEquations`
   problem constructors.

## Classical SINDy

The two-dimensional damped linear oscillator

```math
\dot{x}_1 = -0.1\,x_1 + 2\,x_2 , \qquad \dot{x}_2 = -2\,x_1 - 0.1\,x_2
```

serves as a clean baseline because the exact support consists of four linear terms:

```@example started
using Random
using SparseIdentification

rng = MersenneTwister(1234)
A = [-0.1  2.0
     -2.0 -0.1]

x = randn(rng, 2, 500)
ẋ = A * x

basis = CompoundBasis(polyorder = 3, trigonometric = 0)
result = identify(SINDyData(x, ẋ), SINDy(basis; λ = 0.05))
parameters(result)[2:3, :]
```

Every inactive entry is thresholded to exact zero, and `equations(result)` formats the symbolic
governing equations directly:

```@example started
Ξ = parameters(result)
(all(iszero, Ξ[1, :]) && all(iszero, Ξ[4:end, :]), equations(result))
```

## Hamiltonian SINDy Across All Three Data Formulations

Consider the harmonic oscillator ``H(q, p) = \frac{1}{2}(q^2 + p^2)`` with vector field
``\dot{z} = (p, -q)`` and exact flow map
``\Phi_{\Delta t}(z) = \begin{pmatrix} \cos\Delta t & \sin\Delta t \\ -\sin\Delta t & \cos\Delta t \end{pmatrix} z``.

### Linear Vector-Field Identification (`SINDyData`)

When derivatives ``\dot{z}`` are available, [`HamiltonianSINDy`](@ref) solves a single coupled
linear least-squares problem deterministically:

```@example started
rng_h = MersenneTwister(2026)
z = randn(rng_h, 2, 200)
ż = vcat(z[2:2, :], -z[1:1, :])

hres_vf = identify(SINDyData(z, ż), HamiltonianSINDy(polyorder = 2; λ = 0.05))
(nterms(hres_vf), equations(hres_vf))
```

### Weak-Form Identification on Noisy Trajectories (`WeakData`)

When only a noisy trajectory ``z(t_1), \dots, z(t_N)`` is measured without derivatives,
[`WeakData`](@ref) integrates against smooth compactly supported test functions
([`WeakTestBasis`](@ref)) while keeping the regression strictly linear:

```@example started
t = collect(range(0.0, 20.0; length = 600))
z_clean = vcat(cos.(t)', -sin.(t)')
z_noisy = z_clean .+ 0.01 .* randn(rng_h, size(z_clean))

hres_weak = identify(WeakData(t, z_noisy),
    HamiltonianSINDy(polyorder = 2; λ = 0.05, normalize_columns = true))
equations(hres_weak)
```

### Symplectic Flow-Map Identification (`TrajectoryData`)

When data consist of discrete state pairs ``(z_j, z_{j+1})`` separated by a uniform step
``\Delta t``, [`TrajectoryData`](@ref) dispatches to converged symplectic flow-map matching
using [`ImplicitMidpointStep`](@ref) (default, order 2) or [`Gauss2Step`](@ref) (order 4):

```@example started
Δt = 0.01
R = [ cos(Δt) sin(Δt)
     -sin(Δt) cos(Δt)]

x_pairs = [randn(rng_h, 2) for _ in 1:60]
y_pairs = [R * xⱼ for xⱼ in x_pairs]

method_fm = HamiltonianSINDy(λ = 0.05, integrator_timestep = Δt,
    polyorder = 2, stepper = Gauss2Step())
hres_fm = identify(TrajectoryData(x_pairs, y_pairs, Δt), method_fm)
vf = HamiltonianSINDyVectorField(hres_fm)

dz = zeros(2)
vf(dz, [0.7, -0.3])
dz
```

Because the identified vector field is ``J\nabla H(z; a)``, energy conservation and symplecticity
hold identically at every point in phase space.

## Data Containers and Layouts

| Container | Construction | Layout | Typical use |
|:--|:--|:--|:--|
| [`SINDyData`](@ref) | `SINDyData(x, ẋ)` or `SINDyData(sol)` | `d × N` matrices or `Vector` of length-`d` vectors | Exact or measured derivatives |
| [`WeakData`](@ref) | `WeakData(t, x)` or `WeakData(sol)` | Strictly increasing time grid `t` and `d × N` (or vector-of-vectors) states | Noisy or non-uniformly sampled trajectories without derivatives |
| [`TrajectoryData`](@ref) | `TrajectoryData(x, y, Δt)` or `TrajectoryData(sol)` | Consecutive state pairs separated by uniform `Δt` | Flow-map matching via symplectic Runge–Kutta steppers |

All three containers validate snapshot counts and state dimensions at construction and support the
ecosystem accessors `nsamples`, [`statedimension`](@ref), `datatype`, and `arrtype` (plus
`timestep` for [`TrajectoryData`](@ref)).

## Reproducible Noise Injection

Identification routines are completely deterministic for fixed inputs and solver settings.
When testing noise robustness, inject perturbations into the training data using an explicit
seeded RNG:

```@example started
rng_n = MersenneTwister(99)
x_n = randn(rng_n, 2, 500)
ẋ_noisy = A * x_n .+ 0.05 .* randn(rng_n, 2, 500)

Ξ_noisy = parameters(identify(
    SINDyData(x_n, ẋ_noisy), SINDy(CompoundBasis(polyorder = 3); λ = 0.05)))
Ξ_noisy[2:3, :]
```
