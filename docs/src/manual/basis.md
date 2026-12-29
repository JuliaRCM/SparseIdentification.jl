```@meta
CurrentModule = SparseIdentification
```

# Basis Libraries and Layers

The candidate library defines the hypothesis space of sparse regression. Every [`AbstractBasis`](@ref)
in `SparseIdentification.jl` compiles to parameterless `AbstractNeuralNetworks` layers
(`PolynomialLayer`, `DictionaryLayer`, `FixedLinear`, `ConcatLayer`, and `NestedSymbolicChain`),
providing a single definition shared by symbolic [`basis_functions`](@ref), numeric
[`evaluate`](@ref), and symbolic Hamiltonian differentiation [`hamiltonian_functions`](@ref).

## Built-In Basis Types

The package provides five elementary basis families and a composite container:

- [`PolynomialBasis`](@ref)`(p)`: homogeneous monomials of exact degree ``p`` in ``d`` variables
  (``\binom{d + p - 1}{p}`` terms; degree 0 is the constant `1`).
- [`TrigonometricBasis`](@ref)`(n, args = StateComponents())`: ``\sin(k u)`` and ``\cos(k u)``
  for ``1 \le k \le n``.
- [`ExponentialBasis`](@ref)`(args = StateComponents(); rates = (1.0,))`: ``\exp(\alpha u)``
  for each rate ``\alpha``.
- [`LogarithmicBasis`](@ref)`(args = StateComponents())`: ``\log|u|``.
- [`RationalBasis`](@ref)`(args = StateComponents(); powers = (1,))`: ``|u|^{-k}`` for each
  power ``k``.
- [`CompoundBasis`](@ref)`(; polyorder = 5, trigonometric = 0)` or `b₁ ⊕ b₂`: ordered
  concatenation of multiple bases via [`⊕`](@ref).

```@example basis
using Random
using SparseIdentification
using Symbolics

z = Symbolics.variables(:z, 1:2)
basis = CompoundBasis(polyorder = 2, trigonometric = 1)
basis_functions(basis, z)
```

Evaluating a basis on a `d × N` snapshot matrix (or vector of state vectors) returns an
`N × p` design matrix ``\Theta(X)`` preserving the working precision:

```@example basis
rng = MersenneTwister(101)
x = randn(rng, 2, 5)
Θ = evaluate(x, CompoundBasis(polyorder = 3))
(size(Θ), Θ[:, 1] ≈ ones(5), Θ[:, 2] ≈ x[1, :], Θ[:, 4] ≈ x[1, :] .^ 2)
```

For `d` state variables and maximum degree `p`, `CompoundBasis(polyorder = p)` contains
``\binom{d + p}{p}`` monomials ordered by degree (constant, linear, quadratic, and so on).

## Component Selections and Pairwise Differences

Interacting particle and lattice Hamiltonians depend on coordinate *differences* rather than
isolated coordinates — for instance ``e^{-(q_{n+1} - q_n)}`` in the Toda lattice,
``\log|q_i - q_j|`` in one-dimensional logarithmic interactions, and ``1/|q_i - q_j|`` in
one-dimensional ``N``-body potentials.

Every univariate basis accepts an argument selector ([`BasisArguments`](@ref)):

- [`StateComponents`](@ref)`()`: applies each function to ``z_1, \dots, z_d`` individually.
- [`Differences`](@ref)`(indices; consecutive = false)`: forms all pairwise differences
  ``z_i - z_j`` (``i > j``) among `indices`, or only nearest-neighbour differences
  ``z_{\text{indices}[k+1]} - z_{\text{indices}[k]}`` when `consecutive = true`.

```@example basis
z6 = Symbolics.variables(:z, 1:6)

# Three-particle Toda chain: nearest-neighbour differences over positions q₁, q₂, q₃
toda_exp = ExponentialBasis(Differences(1:3; consecutive = true); rates = (-1.0,))
basis_functions(toda_exp, z6)
```

```@example basis
# All-to-all pairwise rational interaction over positions q₁, q₂, q₃
nbody_rat = RationalBasis(Differences(1:3); powers = (1,))
basis_functions(nbody_rat, z6)
```

## Hamiltonian Libraries and Constant Stripping

In Hamiltonian SINDy, any term with identically zero gradient contributes a zero column to
``B(z)\nabla H`` and is unidentifiable. [`hamiltonian_basis`](@ref) constructs polynomial and
trigonometric libraries without the degree-0 constant, and [`strip_constants`](@ref) filters out
any candidate whose symbolic gradient vanishes identically across any [`AbstractBasis`](@ref) or
parameterless `Chain`:

```@example basis
hbasis = hamiltonian_basis(polyorder = 2) ⊕
         ExponentialBasis(Differences(1:2; consecutive = true); rates = (-1.0,))
nterms(hbasis, 4)
```

## Custom `AbstractNeuralNetworks.Chain` Libraries

Both [`SINDy`](@ref) and [`HamiltonianSINDy`](@ref) accept `AbstractNeuralNetworks.Chain` objects
directly in two modes.

### Parameterless Feature Chains

A parameterless `Chain` (`parameterlength(chain) == 0`) acts as an extensible candidate library
supporting [`basis_functions`](@ref), [`nterms`](@ref), [`evaluate`](@ref), and
[`hamiltonian_functions`](@ref). Because `DictionaryLayer`, `FixedLinear`, `ConcatLayer`, and
`NestedSymbolicChain` compose arbitrarily, custom composite features — including multi-dimensional
Euclidean pairwise norms ``\|\mathbf{q}_i - \mathbf{q}_j\|_2`` or problem-specific nonlinearities
— can be expressed directly:

```@example basis
using AbstractNeuralNetworks: ConcatLayer, DictionaryLayer, NestedSymbolicChain, PolynomialLayer

custom_chain = NestedSymbolicChain(
    ConcatLayer(
        PolynomialLayer(2, 2; include_constant = false),
        DictionaryLayer(2, (sin, cos); channels = (1, 1))
    )
)
basis_functions(custom_chain, z)
```

### Parametric Chains and Variable Projection

When `parameterlength(chain) > 0`, `identify` queries `AbstractNeuralNetworks.parameter_partition`
to split nonlinear feature parameters from linear readout weights. If both partitions are
non-empty, [`SINDy`](@ref) and [`HamiltonianSINDy`](@ref) on [`SINDyData`](@ref) and
[`WeakData`](@ref) solve the separable nonlinear least-squares problem through
`GeometricSolvers.VariableProjection` (with Kaufman's projected Jacobian and `SVDFactorization`)
and apply sequential hard thresholding to the linear readout weights; the
[`HamiltonianSINDy`](@ref) flow-map path on [`TrajectoryData`](@ref) is nonlinear in all
parameters and therefore solves a plain `GeometricSolvers.LeastSquaresProblem` with sequential
thresholding on the linear readout weights (`use_vp = false`). If all parameters are linear,
[`SINDyData`](@ref) and [`WeakData`](@ref) dispatch directly to linear sparse regression, while
[`TrajectoryData`](@ref) dispatches to the flow-map `sparsify` path.

### Exporting Identified Models as Symbolic Chains

For a [`SINDyResult`](@ref) fitted with an [`AbstractBasis`](@ref) or parameterless `Chain`,
[`symbolic_chain`](@ref) exports the sparse identified model as a `(chain, ps)` pair consisting
of a `NestedSymbolicChain` ending in `MaskedAffine(support; use_bias = false)` and a
`NetworkParameters` container whose flattened parameter vector has length equal to
`nterms(result)`. For a parametric `Chain` result, [`symbolic_chain`](@ref) returns
`(basis(result), ps)` with unflattened fitted parameters of length `parameterlength(chain)`:

```@example basis
A = [-0.1 2.0; -2.0 -0.1]
X = randn(rng, 2, 200)
res = identify(SINDyData(X, A * X), SINDy(CompoundBasis(polyorder = 2); λ = 0.05))
chain_out, ps_out = symbolic_chain(res)
(chain_out(X[:, 1], ps_out) ≈ A * X[:, 1], nterms(res))
```

## Conditioning and Domain Coverage

Library conditioning strongly affects support recovery:

- Prefer parsimonious libraries grounded in physical prior knowledge rather than indiscriminately
  mixing high-degree polynomials with exponentials or sinusoids over narrow domains.
- Sample states across a region where candidate basis functions are linearly distinguishable;
  trajectories confined near an equilibrium make high-degree monomials nearly collinear.
- Enable `normalize_columns = true` and a small ridge penalty `γ > 0` whenever candidate columns
  span multiple orders of magnitude or exhibit collinearity; see
  [Regularisation, Threshold Selection, and Ensembles](@ref).
