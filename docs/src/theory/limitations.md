```@meta
CurrentModule = SparseIdentification
```

# Failure Modes and Scope

Understanding the boundaries of sparse identification prevents misinterpreting dense, biased, or
ill-conditioned models. This chapter documents the principal failure modes with concrete
quantitative evidence and clarifies the scope of `SparseIdentification.jl`.

## Extreme Coefficient Scale Separation

A single global threshold ``\lambda`` assumes that the active terms have comparable magnitude
(either in physical coordinates, or after column normalisation in signal contribution). When the
true coefficients span tens of orders of magnitude, thresholding breaks down.

Consider the gravitational ``N``-body Hamiltonian

```math
H(q, p) = \sum_{i} \frac{p_i^2}{2 m_i} - \sum_{i < j} \frac{G m_i m_j}{\|q_j - q_i\|_2} ,
```

whose kinetic coefficients are ``1 / (2 m_i)`` and whose potential coefficients are
``G m_i m_j``. For the Earth–Sun pair with ``G = 6.6743 \times 10^{-11}\,\mathrm{m^3\,kg^{-1}\,s^{-2}}``,
``m_\oplus = 5.972 \times 10^{24}\,\mathrm{kg}``, and ``m_\odot = 1.989 \times 10^{30}\,\mathrm{kg}``
(verified in `scripts/verify_thesis_examples.jl`):

```text
1 / (2 m_earth)    = 8.372e-26   (order 10^-25)
G m_earth m_sun    = 7.928e+44   (order 10^+45)
ratio              = 9.469e+69   (70 orders of magnitude)
```

In `SparseIdentification.jl`, enabling `normalize_columns = true` equilibrates the design columns
so that thresholding compares signal contributions ``\|\Theta_{:, k}\|_2 |a_k|`` rather than raw
coefficient magnitudes ``|a_k|``. When kinetic and potential forces are of comparable magnitude in
the trajectory data (as in non-dimensionalised units where ``\|p_i^2 / (2 m_i)\| \sim \|G m_i m_j / r\|``),
column normalisation restores balanced thresholding. However, column normalisation cannot rescue a
term whose total contribution to ``\dot{z}`` falls below the measurement noise floor or below
floating-point cancellation relative to dominant terms. For multi-scale astrophysical systems,
non-dimensionalising phase-space variables before identification remains essential.

## Library Expressiveness and Representability

Sparse regression selects from a prescribed candidate space; it does not invent operators absent
from the library. When a true governing term is omitted — such as ``\cos(q)`` from a purely
polynomial library — least squares approximates the missing function with a dense linear
combination of available terms, producing a poorly generalising model without raising an error.

Built-in [`AbstractBasis`](@ref) types cover monomials ([`PolynomialBasis`](@ref)), trigonometric
harmonics ([`TrigonometricBasis`](@ref)), exponentials ([`ExponentialBasis`](@ref)), logarithms
([`LogarithmicBasis`](@ref)), and inverse powers ([`RationalBasis`](@ref)) applied either to
individual coordinates ([`StateComponents`](@ref)) or to scalar component differences
([`Differences`](@ref)). Scalar differences directly represent one-dimensional lattice and
pairwise interactions (such as ``e^{-(q_{n+1} - q_n)}``, ``\log|q_i - q_j|``, and
``1/|q_i - q_j|``).

Multi-dimensional Euclidean pairwise norms such as ``1 / \|\mathbf{q}_i - \mathbf{q}_j\|_2``
combine differences across spatial blocks and are not constructed by [`Differences`](@ref) alone.
In `SparseIdentification.jl`, such composite features are supplied by passing a parameterless
`AbstractNeuralNetworks.Chain` directly to [`SINDy`](@ref) or [`HamiltonianSINDy`](@ref), where
custom layers map state vectors to the required radial invariants; see
[Basis Libraries and Layers](@ref).

## Coordinate Dependence and Scope Boundary

Sparsity is a coordinate-dependent property: a system with three terms in physical or canonical
coordinates can become dense after a smooth nonlinear coordinate transformation
[Champion2019](@ref).

`SparseIdentification.jl` identifies governing equations in the coordinates supplied by the data.
Untagged [`SINDyData`](@ref), [`TrajectoryData`](@ref), and [`WeakData`](@ref) inputs passed to
[`HamiltonianSINDy`](@ref) with [`CanonicalSymplectic`](@ref) are interpreted as canonical
``(q, p)`` coordinates with ``q`` first; supplying noncanonical coordinates produces an incorrect
Hamiltonian silently. When ingesting `ReducedComplexityModeling.TrainingData`, `identify` enforces
the `IntrinsicSpace` and `CanonicalHamiltonianSystem` tags and rejects untagged or observable-space
containers.

Joint discovery of an unknown coordinate transformation and sparse dynamics — such as the
autoencoder-coupled formulation examined in [Champion2019](@ref) and [Khan2023](@ref) — lies
outside the scope of this package.

## Prescribed Poisson Structure Matrix

[`HamiltonianSINDy`](@ref) supports canonical ([`CanonicalSymplectic`](@ref)), constant
noncanonical ([`ConstantStructure`](@ref)), and state-dependent ([`PoissonStructure`](@ref))
brackets, provided the skew-symmetric matrix ``B(z)`` is known and supplied by the caller.
Simultaneously discovering an unknown state-dependent Poisson tensor ``B(z)`` together with
``H(z)`` is outside the scope of the package.

## Flow-Map Truncation Bias, Cancellation Floor, and Solver Cost

Matching discrete state pairs via [`TrajectoryData`](@ref) solves a nonlinear least-squares
problem whose residual evaluates a converged symplectic Runge–Kutta step
([`ImplicitMidpointStep`](@ref) or [`Gauss2Step`](@ref)) at every sample, propagating parameter
sensitivities via implicit differentiation. Three practical trade-offs govern its use:

1. **Cost:** Every Gauss–Newton / Levenberg–Marquardt iteration solves ``N`` implicit stage
   systems per substep, making flow-map identification substantially more expensive than the
   linear solves of [`SINDyData`](@ref) and [`WeakData`](@ref).
2. **Modified-Hamiltonian bias:** On exact continuous-flow data, under flow-map identifiability
   at a local minimiser near ``a_{\mathrm{true}}``, the finite-step integrator introduces an
   ``\mathcal{O}((\Delta t / n_{\mathrm{sub}})^r)`` coefficient bias (Proposition 3.3). Use
   [`Gauss2Step`](@ref) (``r = 4``) or increase `nsubsteps` when ``\Delta t`` is large.
3. **Small-step cancellation:** When ``\Delta t`` is extremely small relative to ``\|z\|``,
   the discrete increment ``z_{j+1} - z_j`` suffers floating-point cancellation, creating a
   roundoff noise floor that can cause nonlinear least-squares solvers to stall near the optimum,
   especially in `Float32`. Prefer [`WeakData`](@ref) when a continuous time-stamped trajectory is
   available and derivatives are not measured.

## Sparsity as a Modelling Assumption

Every formulation in this package rests on the hypothesis that the governing equations (or
Hamiltonian) are sparse in the supplied basis. Systems with intrinsically dense dynamics — such
as unresolved turbulent closures or strongly coupled empirical phenomena without compact analytic
form — violate this premise, and thresholding returns a sparse approximation rather than signaling
model misspecification. Combining [`pareto_sweep`](@ref) with held-out `:rollout` validation and
[`ensemble_identify`](@ref) inclusion diagnostics exposes such underfitting or support instability.
