```@meta
CurrentModule = SparseIdentification
```

# Parametric Hopf Bifurcation

## Problem Statement

The augmented parametric supercritical Hopf normal form is benchmark L4 of
[LeeTraskStinis2021](@ref) and [BruntonProctorKutz2016](@ref). Treating the bifurcation parameter
``\mu`` as a third conserved state variable (``\dot{\mu} = 0``) turns parameter-dependent model
discovery into a single autonomous [`SINDy`](@ref) problem on ``\mathbb{R}^3``. When trained on
trajectories spanning both subcritical (``\mu < 0``) and supercritical (``\mu > 0``) regimes from
`GeometricProblems.HopfNormalForm`, [`SINDy`](@ref) recovers the exact parametric governing
equations and predicts the full bifurcation branch ``r^*(\mu) = \sqrt{\max(0, \mu / A)}`` across
unseen parameter values.

## Mathematical Formulation

On the augmented state ``z = (x, y, \mu)^\top \in \mathbb{R}^3``, `GeometricProblems.HopfNormalForm`
defines

```math
\begin{aligned}
\dot{x} &= \mu x - \omega y - A x \bigl(x^2 + y^2\bigr) , \\
\dot{y} &= \omega x + \mu y - A y \bigl(x^2 + y^2\bigr) , \\
\dot{\mu} &= 0 ,
\end{aligned}
```

with default parameters ``\omega = -1.0`` and ``A = 1.0``. In polar coordinates
``(r, \theta)`` with ``x = r \cos\theta``, ``y = r \sin\theta``, the system decouples into

```math
\dot{r} = r \bigl(\mu - A r^2\bigr) , \qquad \dot{\theta} = \omega .
```

For ``A > 0``:

- **Subcritical regime (``\mu \le 0``):** the origin ``r = 0`` is globally asymptotically stable
  (a stable spiral for ``\mu < 0``).
- **Supercritical regime (``\mu > 0``):** the origin loses stability via a supercritical Hopf
  bifurcation at ``\mu = 0``, giving birth to a unique stable limit cycle of radius
  ``r^*(\mu) = \sqrt{\mu / A}``.

The augmented vector field has ``8`` nonzero terms (``4`` in ``\dot{x}``, ``4`` in ``\dot{y}``,
and ``0`` in ``\dot{\mu}``) inside the ``20``-term degree-3 polynomial library in three variables
(``60`` candidate parameters in total).

## Identification Setup

Training snapshots are assembled across four bifurcation parameter values
``\mu \in \{-0.5, 0.25, 0.5, 1.0\}`` using `GeometricProblems.HopfNormalForm.odeproblem` with
`RK4()` over ``t \in [0, 12]`` at ``\Delta t = 0.02``. For each ``\mu``, two trajectories are
sampled — two decaying spirals for ``\mu = -0.5``, and one interior plus one exterior initial
condition bracketing the attracting circle ``r^* = \sqrt{\mu}`` for each ``\mu > 0`` — yielding
``4808`` state–derivative pairs in total.

[`SINDy`](@ref)`(CompoundBasis(polyorder = 3); λ = 0.1)` is evaluated on both clean exact
derivatives and derivatives corrupted by additive Gaussian noise ``\eta = 0.02`` (seeded RNG).

## Quantitative Results

### Augmented Parametric Identification

```@example hopf_bifurcation
using CairoMakie
using GeometricEquations: ODEProblem
using GeometricIntegrators: RK4, integrate
using GeometricProblems: HopfNormalForm
using LinearAlgebra: norm
using Random
using SparseIdentification

include(joinpath(pkgdir(SparseIdentification), "docs", "plot_helpers.jl"))

params_hnf = HopfNormalForm.default_parameters()
mus_train = [-0.5, 0.25, 0.5, 1.0]

X_cols = Vector{Vector{Float64}}()
dX_cols = Vector{Vector{Float64}}()
for μ in mus_train
    ics = μ < 0 ? ([1.2, 0.0, μ], [0.6, -0.8, μ]) : ([0.15, 0.0, μ], [1.4, 0.0, μ])
    for ic in ics
        prob_i = HopfNormalForm.odeproblem(ic;
            timespan = (0.0, 12.0), timestep = 0.02, parameters = params_hnf)
        sol_i = integrate(prob_i, RK4())
        sd_i = SINDyData(sol_i)
        for j in 1:nsamples(sd_i)
            push!(X_cols, sd_i.x[j])
            push!(dX_cols, sd_i.ẋ[j])
        end
    end
end
X_train = reduce(hcat, X_cols)
dX_train = reduce(hcat, dX_cols)
dX_noisy = dX_train .+ 0.02 .* randn(MersenneTwister(701), size(dX_train))

basis = CompoundBasis(polyorder = 3)
method = SINDy(basis; λ = 0.1)

res_clean = identify(SINDyData(X_train, dX_train), method)
res_noisy = identify(SINDyData(X_train, dX_noisy), method)

(
    nsamples = size(X_train, 2),
    library_size = nterms(basis, 3),
    clean = (nterms = nterms(res_clean), eqs = equations(res_clean)),
    noisy = (nterms = nterms(res_noisy), eqs = equations(res_noisy))
)
```

Both clean and noisy runs recover the exact ``8``-term augmented normal form — including exact
zero dynamics ``\dot{\mu} = 0`` for the conserved bifurcation parameter — and eliminate all
``52`` distractor monomials (including constant, quadratic ``x^2, y^2, \mu^2``, and cubic
``\mu^3, \mu^2 x`` terms). Under ``\eta = 0.02`` derivative noise, every active coefficient lies
within ``2 \times 10^{-3}`` of its analytical value.

### Subcritical/Supercritical Phase Portraits and Bifurcation Diagram

```@example hopf_bifurcation
# Sweep μ across unseen parameter values to construct the identified bifurcation diagram r*(μ)
mu_sweep = range(-0.6, 1.2; length = 25)
r_id_sweep = Float64[]
for μ in mu_sweep
    # Probe stability of the origin over two oscillation periods (T ≈ 2π) to separate the
    # stationary branch (including slow algebraic decay at μ = 0) from the limit-cycle branch
    sol_p = integrate(ODEProblem(res_noisy, (0.0, 12.6), 0.02, [1e-3, 0.0, μ]), RK4())
    idx_p = collect(eachindex(sol_p.q))
    mid_p = length(idx_p) ÷ 2
    r_p1 = sum(hypot(sol_p.q[n][1], sol_p.q[n][2]) for n in idx_p[1:mid_p]) / mid_p
    r_p2 = sum(hypot(sol_p.q[n][1], sol_p.q[n][2]) for n in idx_p[(mid_p + 1):end]) /
           (length(idx_p) - mid_p)
    if r_p2 <= r_p1
        push!(r_id_sweep, 0.0)
        continue
    end
    # Extend rollout in segments until consecutive period-averaged tail windows converge
    state = [0.6, 0.0, μ]
    r_est = 0.6
    win = 314  # one oscillation period (≈ 2π / 0.02)
    for _ in 1:5
        sol_s = integrate(ODEProblem(res_noisy, (0.0, 40.0), 0.02, state), RK4())
        idx_s = collect(eachindex(sol_s.q))
        r_prev = sum(hypot(sol_s.q[n][1], sol_s.q[n][2])
            for n in idx_s[(end - 2 * win + 1):(end - win)]) / win
        r_curr = sum(hypot(sol_s.q[n][1], sol_s.q[n][2])
            for n in idx_s[(end - win + 1):end]) / win
        r_est = r_curr
        state = collect(sol_s.q[end])
        abs(r_curr - r_prev) < 1e-4 && break
    end
    push!(r_id_sweep, r_est)
end

# Phase portraits in subcritical (μ = -0.35) and supercritical (μ = 0.75, unseen!) regimes
tspan_p = (0.0, 20.0)
dt_p = 0.02

sol_sub_ref = integrate(HopfNormalForm.odeproblem([1.0, 0.0, -0.35];
    timespan = tspan_p, timestep = dt_p, parameters = params_hnf), RK4())
sol_sub_id = integrate(ODEProblem(res_noisy, tspan_p, dt_p, [1.0, 0.0, -0.35]), RK4())

sol_sup_in_ref = integrate(HopfNormalForm.odeproblem([0.15, 0.0, 0.75];
    timespan = tspan_p, timestep = dt_p, parameters = params_hnf), RK4())
sol_sup_in_id = integrate(ODEProblem(res_noisy, tspan_p, dt_p, [0.15, 0.0, 0.75]), RK4())

sol_sup_out_ref = integrate(HopfNormalForm.odeproblem([1.3, 0.0, 0.75];
    timespan = tspan_p, timestep = dt_p, parameters = params_hnf), RK4())
sol_sup_out_id = integrate(ODEProblem(res_noisy, tspan_p, dt_p, [1.3, 0.0, 0.75]), RK4())

idx_p = collect(eachindex(sol_sub_ref.q))

apply_monograph_theme!()
fig = Figure(size = (960, 400))

# Panel (a): Subcritical (μ = -0.35) and supercritical (μ = 0.75) phase portraits
ax_ph = Axis(fig[1, 1];
    xlabel = L"$x$",
    ylabel = L"$y$",
    aspect = DataAspect(),
    title = "(a) Unseen regimes: μ = −0.35 and μ = 0.75")
lines!(ax_ph, [sol_sub_ref.q[n][1] for n in idx_p], [sol_sub_ref.q[n][2] for n in idx_p];
    color = MONOGRAPH_PALETTE.grey, linewidth = 2.0, label = "Ref (μ = −0.35)")
lines!(ax_ph, [sol_sub_id.q[n][1] for n in idx_p], [sol_sub_id.q[n][2] for n in idx_p];
    color = MONOGRAPH_PALETTE.orange, linestyle = :dash, linewidth = 1.6, label = "SINDy (μ = −0.35)")
lines!(ax_ph, [sol_sup_in_ref.q[n][1] for n in idx_p], [sol_sup_in_ref.q[n][2] for n in idx_p];
    color = MONOGRAPH_PALETTE.black, linewidth = 2.0, label = "Ref (μ = 0.75)")
lines!(ax_ph, [sol_sup_out_ref.q[n][1] for n in idx_p], [sol_sup_out_ref.q[n][2] for n in idx_p];
    color = MONOGRAPH_PALETTE.black, linewidth = 2.0)
lines!(ax_ph, [sol_sup_in_id.q[n][1] for n in idx_p], [sol_sup_in_id.q[n][2] for n in idx_p];
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.6, label = "SINDy (μ = 0.75)")
lines!(ax_ph, [sol_sup_out_id.q[n][1] for n in idx_p], [sol_sup_out_id.q[n][2] for n in idx_p];
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.6)
Legend(fig[2, 1], ax_ph; orientation = :horizontal, nbanks = 2,
    tellheight = true, tellwidth = false)

# Panel (b): Bifurcation diagram r*(μ)
mu_dense = range(-0.6, 1.2; length = 250)
r_exact = [μ > 0 ? sqrt(μ / params_hnf.A) : 0.0 for μ in mu_dense]

ax_b = Axis(fig[1, 2];
    xlabel = L"Bifurcation parameter $\mu$",
    ylabel = L"Asymptotic radius $r^*(\mu)$",
    title = "(b) Supercritical Hopf bifurcation diagram")
lines!(ax_b, collect(mu_dense), r_exact;
    color = MONOGRAPH_PALETTE.black, linewidth = 2.2,
    label = L"Exact $r^*(\mu) = \sqrt{\max(0, \mu)}$")
scatter!(ax_b, collect(mu_sweep), r_id_sweep;
    color = MONOGRAPH_PALETTE.blue, markersize = 7, label = "Identified SINDy rollout")
vlines!(ax_b, [0.0];
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dot, linewidth = 1.5,
    label = L"Critical point $\mu_c = 0$")
scatter!(ax_b, mus_train, [μ > 0 ? sqrt(μ) : 0.0 for μ in mus_train];
    color = MONOGRAPH_PALETTE.bluish_green, marker = :diamond, markersize = 9,
    label = "Training μ values")
Legend(fig[2, 2], ax_b; orientation = :horizontal, nbanks = 2,
    tellheight = true, tellwidth = false)

save_figure("hopf_bifurcation.png", fig)
nothing # hide
```

![Phase portraits across subcritical and supercritical regimes and identified Hopf bifurcation diagram](hopf_bifurcation.png)

## Discussion

1. **Parameter augmentation requires multi-parameter excitation.** If training trajectories are
   collected at only a single value of ``\mu``, the column ``\mu x`` is an exact scalar multiple of
   ``x`` and the linear and bilinear terms cannot be separated. Pooling trajectories across both
   ``\mu < 0`` and ``\mu > 0`` breaks this collinearity and enables exact recovery of the
   parametric coupling ``(\mu x, \mu y)`` together with ``\dot{\mu} = 0``.
2. **Bracketing the limit cycle exposes cubic saturation.** For ``\mu > 0``, trajectories launched
   from both inside (``r_0 < r^*``) and outside (``r_0 > r^*``) the attracting circle traverse a
   broad radial range where ``\mu r`` and ``A r^3`` have opposite relative magnitudes, sharply
   conditioning the cubic terms ``-A x(x^2 + y^2)`` and ``-A y(x^2 + y^2)``.
3. **Interpolation and extrapolation of the bifurcation curve.** Because the symbolic normal form
   is identified globally over ``(x, y, \mu)``, rollouts at unseen parameter values — both
   subcritical (``\mu = -0.35``) and supercritical (``\mu = 0.75``, plus extrapolation to
   ``\mu = 1.2``) — reproduce the square-root branch ``r^*(\mu) = \sqrt{\mu}`` and the transition
   threshold ``\mu_c = 0`` accurately.
