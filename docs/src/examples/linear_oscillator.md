```@meta
CurrentModule = SparseIdentification
```

# Linear 2D Oscillator

## Problem Statement

The two-dimensional damped linear oscillator is the introductory benchmark of classical sparse
identification [BruntonProctorKutz2016](@ref) and [Khan2023](@ref). Because energy decays
monotonically along every nontrivial trajectory, the system is dissipative rather than Hamiltonian
and serves as a baseline for [`SINDy`](@ref), automated threshold selection via
[`pareto_sweep`](@ref), and bagging uncertainty quantification via [`ensemble_identify`](@ref).

## Mathematical Formulation

The state ``x = (x_1, x_2)^\top \in \mathbb{R}^2`` evolves according to the autonomous linear
system

```math
\dot{x}_1 = -0.1\, x_1 + 2.0\, x_2, \qquad \dot{x}_2 = -2.0\, x_1 - 0.1\, x_2,
```

with system matrix

```math
A = \begin{pmatrix} -0.1 & 2.0 \\ -2.0 & -0.1 \end{pmatrix}.
```

The eigenvalues ``\mu_{\pm} = -0.1 \pm 2\,\mathrm{i}`` lie strictly in the left half-plane, so
every orbit is a stable inward spiral with angular frequency ``\omega = 2`` and exponential decay
rate ``0.1``. The exact governing equations contain four nonzero terms (two per state component).

## Identification Setup

Three experimental regimes are evaluated with deterministic seeded random number generators:

1. **Clean state-space sampling:** ``N = 400`` states drawn from ``\mathcal{N}(0, I_2)`` paired
   with exact derivatives ``\dot{x} = A x``, identified over a degree-3 polynomial library
   (``p = 10`` candidate terms per equation, ``20`` parameters total) using [`SINDy`](@ref) at
   ``\lambda = 0.05``.
2. **Broad-domain noisy state-space sampling:** ``N = 144`` states drawn uniformly from
   ``[-20, 20]^2`` with additive Gaussian derivative noise at ``10\,\%`` of the half-range
   (``\eta = 2.0``), identified over a degree-5 polynomial library (``p = 21`` terms per equation)
   at ``\lambda = 0.05``, reproducing the broad-domain conditioning test of [Khan2023](@ref).
3. **Model selection and ensemble aggregation under noise:** ``N = 300`` Gaussian states
   ``x \sim \mathcal{N}(0, 4 I_2)`` with additive derivative noise ``\eta = 0.25`` over the
   degree-3 library, analysed with [`pareto_sweep`](@ref) (``\lambda \in [10^{-3}, 10^{0.4}]``,
   `:bic` criterion) and [`ensemble_identify`](@ref) (``80`` subsamples at fraction ``0.8``,
   inclusion threshold ``0.6``).

Identified vector fields are converted back to `GeometricEquations.ODEProblem` instances and
integrated with `GeometricIntegrators.RK4()` from ``x_0 = (2, 0)^\top`` over ``t \in [0, 20]``
with ``\Delta t = 0.02``.

## Quantitative Results

### Clean and Noisy State-Space Recovery

```@example linear_osc
using CairoMakie
using GeometricEquations: ODEProblem
using GeometricIntegrators: RK4, integrate
using LinearAlgebra: norm
using Random
using SparseIdentification

include(joinpath(pkgdir(SparseIdentification), "docs", "plot_helpers.jl"))

A = [-0.1 2.0; -2.0 -0.1]
basis3 = CompoundBasis(polyorder = 3, trigonometric = 0)
basis5 = CompoundBasis(polyorder = 5, trigonometric = 0)

# 1. Clean exact recovery (degree-3 library)
rng_clean = MersenneTwister(101)
X_clean = randn(rng_clean, 2, 400)
dX_clean = A * X_clean

res_clean = identify(SINDyData(X_clean, dX_clean), SINDy(basis3; λ = 0.05))
Ξ_clean = parameters(res_clean)

clean_lin_err = maximum(abs, Ξ_clean[2:3, :] - A')
clean_spurious_zero = all(iszero, Ξ_clean[1, :]) && all(iszero, Ξ_clean[4:end, :])

# 2. Broad-domain 10% noise experiment (degree-5 library, 21 terms per component)
rng_broad = MersenneTwister(43)
X_broad = 40.0 .* rand(rng_broad, 2, 144) .- 20.0
dX_broad = A * X_broad .+ (0.10 * 20.0) .* randn(rng_broad, 2, 144)

res_broad = identify(SINDyData(X_broad, dX_broad), SINDy(basis5; λ = 0.05))
Ξ_broad = parameters(res_broad)

(
    clean_nterms = nterms(res_clean),
    clean_lin_err = clean_lin_err,
    clean_exact_zero_spurious = clean_spurious_zero,
    broad_nterms = nterms(res_broad),
    broad_lin_err = round(maximum(abs, Ξ_broad[2:3, :] - A'); digits = 4),
    clean_equations = equations(res_clean),
    broad_equations = equations(res_broad)
)
```

On clean data, [`SINDy`](@ref) recovers all four linear coefficients to machine precision
(``\sim 10^{-15}``) and sets every constant, quadratic, and cubic coefficient to exact zero.
On the broad-domain degree-5 dataset under ``10\,\%`` derivative noise, all four linear terms
are recovered within ``0.03`` of their true values, with one small spurious constant bias term
(``-0.1642`` in ``\dot{x}_2``) and every polynomial term of degree two through five eliminated.

### Pareto Threshold Sweep and Ensemble-SINDy

```@example linear_osc
rng_noisy = MersenneTwister(303)
X_noisy = 2.0 .* randn(rng_noisy, 2, 300)
dX_noisy = A * X_noisy .+ 0.25 .* randn(rng_noisy, 2, 300)
data_noisy = SINDyData(X_noisy, dX_noisy)

λ_grid = 10.0 .^ range(-3.0, 0.4; length = 25)
psr = pareto_sweep(data_noisy, SINDy(basis3), λ_grid; criterion = :bic)
res_bic = psr.results[psr.best_index]

er = ensemble_identify(
    data_noisy,
    SINDy(basis3; λ = 0.03);
    nmodels = 80,
    fraction = 0.8,
    inclusion_threshold = 0.6,
    rng = MersenneTwister(304))

(
    bic_lambda = round(psr.lambdas[psr.best_index]; sigdigits = 3),
    bic_nterms = nterms(psr),
    bic_lin_err = round(maximum(abs, parameters(res_bic)[2:3, :] - A'); digits = 4),
    ensemble_nterms = nterms(er),
    ensemble_lin_err = round(maximum(abs, parameters(er.result)[2:3, :] - A'); digits = 4)
)
```

### Phase Portraits, Time-Series Errors, and Support Curves

```@example linear_osc
function linear_v!(v, t, q, params)
    v[1] = -0.1 * q[1] + 2.0 * q[2]
    v[2] = -2.0 * q[1] - 0.1 * q[2]
    return v
end

x0 = [2.0, 0.0]
tspan = (0.0, 20.0)
Δt = 0.02

sol_ref = integrate(ODEProblem(linear_v!, tspan, Δt, x0), RK4())
sol_clean = integrate(ODEProblem(res_clean, tspan, Δt, x0), RK4())
sol_bic = integrate(ODEProblem(res_bic, tspan, Δt, x0), RK4())
sol_ens = integrate(ODEProblem(er.result, tspan, Δt, x0), RK4())

idx = collect(eachindex(sol_ref.q))
ts = Float64[sol_ref.t[n] for n in idx]
Z_ref = reduce(hcat, [collect(sol_ref.q[n]) for n in idx])
Z_bic = reduce(hcat, [collect(sol_bic.q[n]) for n in idx])
Z_ens = reduce(hcat, [collect(sol_ens.q[n]) for n in idx])

err_clean = [max(norm(collect(sol_clean.q[n]) - collect(sol_ref.q[n])), 1e-16) for n in idx]
err_bic = [max(norm(collect(sol_bic.q[n]) - collect(sol_ref.q[n])), 1e-16) for n in idx]
err_ens = [max(norm(collect(sol_ens.q[n]) - collect(sol_ref.q[n])), 1e-16) for n in idx]

apply_monograph_theme!()
fig_dyn = Figure(size = (880, 395))

ax1 = Axis(fig_dyn[1, 1];
    xlabel = L"$x_1$",
    ylabel = L"$x_2$",
    aspect = DataAspect(),
    title = "(a) Phase-space spiral")
lines!(ax1, vec(Z_ref[1, :]), vec(Z_ref[2, :]);
    color = MONOGRAPH_PALETTE.black, linewidth = 2.0, label = "Reference")
lines!(ax1, vec(Z_bic[1, :]), vec(Z_bic[2, :]);
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.6,
    label = "SINDy (BIC)")
lines!(ax1, vec(Z_ens[1, :]), vec(Z_ens[2, :]);
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dot, linewidth = 1.9,
    label = "Ensemble-SINDy")
Legend(fig_dyn[2, 1], ax1; orientation = :horizontal, tellheight = true, tellwidth = false)

ax2 = Axis(fig_dyn[1, 2];
    yscale = log10,
    xlabel = L"Time $t$",
    ylabel = L"$\|x_{\mathrm{id}}(t) - x_{\mathrm{ref}}(t)\|_2$",
    title = "(b) Trajectory state error")
lines!(ax2, ts, err_clean;
    color = MONOGRAPH_PALETTE.bluish_green, linewidth = 1.8, label = "Clean SINDy")
lines!(ax2, ts, err_bic;
    color = MONOGRAPH_PALETTE.blue, linewidth = 1.8, label = "Noisy SINDy (BIC)")
lines!(ax2, ts, err_ens;
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dash, linewidth = 1.8,
    label = "Ensemble-SINDy")
Legend(fig_dyn[2, 2], ax2; orientation = :horizontal, tellheight = true, tellwidth = false)

save_figure("linear_oscillator_dynamics.png", fig_dyn)

fig_pareto = pareto_sweep_figure(psr; true_nterms = 4)
save_figure("linear_oscillator_pareto.png", fig_pareto)

term_labels = ["1", "x₁", "x₂", "x₁²", "x₁x₂", "x₂²", "x₁³", "x₁²x₂", "x₁x₂²", "x₂³"]
max_probs = vec(maximum(er.inclusion_probabilities; dims = 2))
fig_ens = inclusion_bar_figure(term_labels, max_probs;
    threshold = 0.6,
    title = "Ensemble-SINDy Maximum Term Inclusion Probability",
    size = (720, 320))
save_figure("linear_oscillator_ensemble.png", fig_ens)
nothing # hide
```

![Phase-space spiral and time-series trajectory error for the linear 2D oscillator](linear_oscillator_dynamics.png)

![Threshold sweep and sparsity–accuracy Pareto frontier for the noisy linear 2D oscillator](linear_oscillator_pareto.png)

![Ensemble-SINDy empirical inclusion probabilities across degree-3 candidate terms](linear_oscillator_ensemble.png)

## Discussion

Two properties of sequentially thresholded regression stand out in the figures:

1. **Support recovery precedes coefficient precision.** In the threshold sweep, the active term
   count ``k(\lambda)`` forms a stable plateau at the exact support size ``k = 4`` across nearly
   an order of magnitude in ``\lambda``, where `:bic` selects the minimal sparse model. The
   ensemble inclusion chart confirms this separation quantitatively: the linear terms ``x_1`` and
   ``x_2`` achieve inclusion probability ``1.0``, whereas every constant, quadratic, and cubic
   candidate lies well below the ``0.6`` inclusion threshold.
2. **State-space coverage reduces low-order collinearity, while polynomial scaling remains wide.**
   A single trajectory of a stable spiral spends most of its integration window near the origin,
   where higher-degree monomials are nearly zero and low-order modes are weakly separated.
   Sampling states uniformly over a domain that spans the operating region reduces collinearity
   among low-order modes and enables accurate recovery of the linear dynamics even under
   ``10\,\%`` derivative noise, although scale disparity across unnormalized polynomial degrees
   remains large (which `normalize_columns = true` addresses when needed); see
   [Basis Libraries and Layers](@ref) and
   [Regularisation, Threshold Selection, and Ensembles](@ref).
