```@meta
CurrentModule = SparseIdentification
```

[](@id Choosing-λ)

# Regularisation, Threshold Selection, and Ensembles

The sparsity threshold ``\lambda``, ridge penalty ``\gamma``, column normalisation, structural
constraints, and ensemble aggregation control the trade-off between model parsimony and fitting
accuracy. This page documents how to configure and select these parameters systematically.

## Hard Thresholding Mechanics

On every pass of [`SINDy`](@ref) and [`HamiltonianSINDy`](@ref), coefficients satisfying
``|\Xi_{k,j}| < \lambda`` (or ``s_k |\Xi_{k,j}| < \lambda`` when `normalize_columns = true`) are
set to exact zero and excluded from subsequent refits. The parameter `nloops` caps the pass count;
when `nloops` permits enough passes, Proposition 2.1 guarantees that STLSQ and STRidge stabilise in
at most ``p`` passes and typically in two or three.

The failure behaviour around ``\lambda`` is asymmetric:

- **``\lambda`` too small:** noise-induced spurious terms survive, producing an overfitted dense
  model.
- **``\lambda`` too large:** genuine terms are pruned, and the refit distorts the remaining
  coefficients to compensate.

As a rule of thumb, ``\lambda`` should exceed the noise-induced coefficient floor while remaining
below half of the smallest expected true coefficient magnitude [Khan2023](@ref).

## Column Normalisation and STRidge

When library columns differ widely in scale (for example, ``x`` versus ``x^5`` on ``[-5, 5]``) or
are nearly collinear, enable `normalize_columns = true` and a positive ridge penalty `γ > 0`:

- `normalize_columns = true` rescales every nonzero column of the design matrix to unit Euclidean
  norm before solving and thresholding, then maps surviving coefficients back to physical units.
- `γ > 0` adds ``\gamma \|a\|_2^2`` via stacked ``\sqrt{\gamma} I`` augmentation on every refit
  (STRidge [ZhangSchaeffer2019](@ref)).

```@example sparsification
using Random
using SparseIdentification

rng = MersenneTwister(2026)
# Cubic Duffing-type vector field with broad state amplitude
x = 4.0 .* randn(rng, 2, 400)
ẋ = vcat(x[2:2, :], (-x[1, :] .- 0.2 .* x[1, :] .^ 3 .- 0.1 .* x[2, :])')
ẋ_noisy = ẋ .+ 0.05 .* randn(rng, size(ẋ))

basis = CompoundBasis(polyorder = 5)
res_stridge = identify(
    SINDyData(x, ẋ_noisy),
    SINDy(basis; λ = 0.5, γ = 1e-4, normalize_columns = true))
(nterms(res_stridge), equations(res_stridge))
```

## Structural Linear Equality Constraints

Known linear relations among coefficients — such as a fixed kinetic coefficient or forbidden
spurious terms — are enforced exactly on every thresholding pass via
[`LinearConstraints`](@ref)`(C, d)` (nullspace parameterisation ``a = a_p + Z w``), built directly
or through [`fixed`](@ref) and [`exclude`](@ref):

```@example sparsification
# Harmonic oscillator with known kinetic term 0.5 p² fixed and cross-term q p excluded
z_c = randn(rng, 2, 150)
ż_c = vcat(z_c[2:2, :], -z_c[1:1, :]) .+ 0.02 .* randn(rng, 2, 150)

hbasis = hamiltonian_basis(polyorder = 2)
# Basis order in (q, p): [q, p, q², q*p, p²] -> indices 1..5
c_fix = fixed(5, 5 => 0.5)
c_exc = exclude(5, 4)
constraints = vcat(c_fix, c_exc)

hres_c = identify(SINDyData(z_c, ż_c), HamiltonianSINDy(hbasis; λ = 0.05); constraints)
(parameters(hres_c)[4], parameters(hres_c)[5], equations(hres_c))
```

## Automated Threshold Selection with `pareto_sweep`

Rather than tuning ``\lambda`` by hand, [`pareto_sweep`](@ref) evaluates a grid of candidate
thresholds while preserving all method options (`normalize_columns`, `γ`, `stepper`, `structure`,
and forwarded `constraints`/`test_basis`) and scores every model using `:aicc`
[HurvichTsai1989](@ref), `:bic` [Schwarz1978](@ref), or held-out RK4 trajectory `:rollout` error.

The example below sweeps ``\lambda`` on a noisy damped linear oscillator and plots the active term
count, `:bic` score, and sparsity–accuracy Pareto frontier with the shared `CairoMakie` helper:

```@example sparsification
using CairoMakie
include(joinpath(pkgdir(SparseIdentification), "docs", "src", "plot_helpers.jl"))

rng_p = MersenneTwister(42)
A = [-0.1 2.0; -2.0 -0.1]
X_p = randn(rng_p, 2, 400)
dX_p = A * X_p .+ 0.03 .* randn(rng_p, 2, 400)

λ_grid = 10.0 .^ range(-3.0, 0.4; length = 25)
psr = pareto_sweep(
    SINDyData(X_p, dX_p),
    SINDy(CompoundBasis(polyorder = 3)),
    λ_grid;
    criterion = :bic)

fig = pareto_sweep_figure(psr; true_nterms = 4)
save_figure("pareto_sweep.png", fig)
(best_λ = psr.lambdas[psr.best_index], best_nterms = nterms(psr))
```

![Threshold sweep and sparsity–accuracy Pareto front selected by BIC](pareto_sweep.png)

In panel (a), the active term count ``k(\lambda)`` forms a broad plateau at the true support size
``k = 4`` over nearly two orders of magnitude of ``\lambda``, where `:bic` reaches its global
minimum. Panel (b) displays the corresponding sparsity–accuracy elbow: models with ``k > 4``
yield negligible MSE improvement at higher complexity, whereas dropping below ``k = 4`` causes the
residual error to jump sharply.

## Uncertainty Quantification with Ensemble-SINDy

Under stronger measurement noise, [`ensemble_identify`](@ref) [Fasel2022](@ref) fits `nmodels`
subsamples of the data from a seeded `rng`, reporting empirical term inclusion probabilities,
element-wise medians, means, standard deviations, and a consensus sparse model:

```@example sparsification
rng_e = MersenneTwister(77)
dX_hi = A * X_p .+ 0.15 .* randn(rng_e, 2, 400)

er = ensemble_identify(
    SINDyData(X_p, dX_hi),
    SINDy(CompoundBasis(polyorder = 3); λ = 0.05);
    nmodels = 50,
    fraction = 0.8,
    inclusion_threshold = 0.6,
    rng = MersenneTwister(78))

(nterms(er), round.(er.inclusion_probabilities[1:4, :]; digits = 2))
```

True linear terms appear with inclusion probability close to `1.0`, while spurious polynomial terms
are suppressed below `inclusion_threshold`.

## Solver Backends

All linear and nonlinear least-squares solvers subtype `GeometricBase.AbstractSolver` and operate
via `CommonSolve.solve`:

| Solver | Backend | Primary use |
|:--|:--|:--|
| [`JuliaLeastSquare`](@ref) | Direct `Θ \ ẋ` (concretised) | Default for [`SINDyData`](@ref) and [`WeakData`](@ref) |
| [`LinearLeastSquaresSolver`](@ref) | `GeometricSolvers.LinearProblem` (`QRFactorization()` or `SVDFactorization()`) | Factorisation reuse across columns or rank-deficient SVD solves |
| [`NonlinearLeastSquaresSolver`](@ref) | `GeometricSolvers.LeastSquaresProblem` / `VariableProjection` (`GaussNewton` with `LevenbergMarquardt` globalisation) | Default for [`TrajectoryData`](@ref) flow-map matching and parametric `Chain` models |

```@example sparsification
using GeometricSolvers: SVDFactorization

res_svd = identify(
    SINDyData(X_p, dX_p),
    SINDy(CompoundBasis(polyorder = 3); λ = 0.05);
    solver = LinearLeastSquaresSolver(; linsolve = SVDFactorization()))
nterms(res_svd)
```
