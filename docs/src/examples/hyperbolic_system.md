```@meta
CurrentModule = SparseIdentification
```

# Hyperbolic Slow-Manifold System

## Problem Statement

The two-dimensional nonlinear hyperbolic system is benchmark L1 of [LeeTraskStinis2021](@ref).
It exhibits a two-timescale contraction onto a parabolic slow manifold ``y \approx x^2``, where
the fast transverse variable relaxes ``20\times`` faster than the slow coordinate decays. On a
single noisy trajectory, finite-difference differentiation amplifies measurement noise above the
slow ``\dot{x} = \mu x`` signal and causes classical derivative regression to threshold the slow
equation away completely. This benchmark tests clean recovery, multi-trajectory noisy derivative
regression, and single-trajectory [`WeakData`](@ref) identification against `GeometricProblems.HyperbolicSystem`.

## Mathematical Formulation

On state space ``q = (x, y)^\top \in \mathbb{R}^2``, `GeometricProblems.HyperbolicSystem` defines

```math
\begin{aligned}
\dot{x} &= \mu x , \\
\dot{y} &= \lambda \bigl(y - x^2\bigr) ,
\end{aligned}
```

with default eigenvalues ``\mu = -0.05`` (slow decay along ``x``) and ``\lambda = -1.0`` (fast
contraction of ``y`` toward the nullcline ``y = x^2``). For ``\lambda \neq 2\mu``, the exact
invariant parabolic slow manifold is

```math
y = \frac{\lambda}{\lambda - 2\mu}\,x^2 = \frac{10}{9}\,x^2 ,
```

and `GeometricProblems.HyperbolicSystem.exact_solution` provides the closed-form solution

```math
x(t) = x_0 \mathrm{e}^{\mu t}, \qquad
y(t) = \left(y_0 - \frac{\lambda}{\lambda - 2\mu} x_0^2\right) \mathrm{e}^{\lambda t}
     + \frac{\lambda}{\lambda - 2\mu} x_0^2 \mathrm{e}^{2\mu t} .
```

The governing vector field contains ``3`` nonzero terms within the ``6``-term degree-2 polynomial
library ``[1,\, x,\, y,\, x^2,\, xy,\, y^2]`` per state component.

## Identification Setup

Three identification regimes are evaluated using `CompoundBasis(polyorder = 2)` and threshold
``\lambda_{\mathrm{thresh}} = 0.02`` (below half of the small slow rate ``|\mu| = 0.05``):

1. **Clean single trajectory (`SINDyData`):** `HyperbolicSystem.odeproblem([2.5, 0.0])` integrated
   with `RK4()` over ``t \in [0, 30]`` at ``\Delta t = 0.01`` (``3001`` samples).
2. **Noisy single trajectory (`SINDyData` FD versus `WeakData`):** the same trajectory corrupted by
   additive Gaussian state noise ``\eta = 0.005`` (seeded RNG). Central finite differences
   ``(q_{k+1} - q_{k-1}) / (2\Delta t)`` are compared against [`WeakData`](@ref) using
   `WeakTestBasis(order = 4, nsubdomains = 150, points_per_subdomain = 41)`.
3. **Noisy multi-trajectory derivative snapshots (`SINDyData`):** four off-manifold trajectories
   from ``(1.5, 3.0), (-1.5, 0.5), (1.0, -1.0), (-0.8, 2.0)`` over ``t \in [0, 5]`` at
   ``\Delta t = 0.02`` with derivative noise ``\eta_{\mathrm{der}} = 0.03``.

## Quantitative Results

### Clean, Finite-Difference, Weak, and Multi-Trajectory Recovery

```@example hyperbolic_system
using CairoMakie
using GeometricEquations: ODEProblem
using GeometricIntegrators: RK4, integrate
using GeometricProblems: HyperbolicSystem
using LinearAlgebra: norm
using Random
using SparseIdentification

include(joinpath(pkgdir(SparseIdentification), "docs", "plot_helpers.jl"))

params_hs = HyperbolicSystem.default_parameters()
q0 = [2.5, 0.0]
tspan = (0.0, 30.0)
dt = 0.01

sol_ref = integrate(HyperbolicSystem.odeproblem(q0;
    timespan = tspan, timestep = dt, parameters = params_hs), RK4())
idx = collect(eachindex(sol_ref.q))
ts = Float64[sol_ref.t[n] for n in idx]
X_clean = reduce(hcat, [collect(sol_ref.q[n]) for n in idx])

basis = CompoundBasis(polyorder = 2)
method = SINDy(basis; λ = 0.02)

# 1. Clean single-trajectory recovery
res_clean = identify(SINDyData(sol_ref), method)

# 2. Noisy single trajectory (η = 0.005): FD-SINDy vs WeakData
X_noisy = X_clean .+ 0.005 .* randn(MersenneTwister(405), size(X_clean))
dX_fd = (X_noisy[:, 3:end] .- X_noisy[:, 1:(end - 2)]) ./ (2 * dt)
res_fd = identify(SINDyData(X_noisy[:, 2:(end - 1)], dX_fd), method)

tb = WeakTestBasis(order = 4, nsubdomains = 150, points_per_subdomain = 41)
res_wk = identify(WeakData(ts, X_noisy), method; test_basis = tb)

# 3. Multi-trajectory off-manifold noisy derivative snapshots
Z_m_cols = Vector{Vector{Float64}}()
dZ_m_cols = Vector{Vector{Float64}}()
for ic in ([1.5, 3.0], [-1.5, 0.5], [1.0, -1.0], [-0.8, 2.0])
    s = integrate(HyperbolicSystem.odeproblem(ic;
        timespan = (0.0, 5.0), timestep = 0.02, parameters = params_hs), RK4())
    sd = SINDyData(s)
    for j in 1:nsamples(sd)
        push!(Z_m_cols, sd.x[j])
        push!(dZ_m_cols, sd.ẋ[j])
    end
end
Z_multi = reduce(hcat, Z_m_cols)
dZ_multi = reduce(hcat, dZ_m_cols) .+ 0.03 .* randn(MersenneTwister(402), size(Z_m_cols, 1) > 0 ? (2, length(Z_m_cols)) : (2, 0))
res_multi = identify(SINDyData(Z_multi, dZ_multi), method)

Ξ_true = zeros(6, 2)
Ξ_true[2, 1] = params_hs.μ
Ξ_true[3, 2] = params_hs.λ
Ξ_true[4, 2] = -params_hs.λ

(
    clean = (nterms = nterms(res_clean), max_err = maximum(abs, parameters(res_clean) - Ξ_true)),
    fd = (nterms = nterms(res_fd), eqs = equations(res_fd)),
    weak = (nterms = nterms(res_wk), max_err = round(maximum(abs, parameters(res_wk) - Ξ_true); digits = 4),
            eqs = equations(res_wk)),
    multi = (nterms = nterms(res_multi), max_err = round(maximum(abs, parameters(res_multi) - Ξ_true); digits = 4))
)
```

On clean data, all ``3`` coefficients are recovered to ``\sim 10^{-15}``. On the noisy single
trajectory (``\eta = 0.005`` at ``\Delta t = 0.01``), central differences inflate state noise to
derivative standard deviation ``\eta / (\sqrt{2}\,\Delta t) \approx 0.35`` — seven times larger
than the slow rate ``|\mu| = 0.05`` — causing `FD-SINDy` to drop ``\dot{x} = \mu x`` completely
(``\dot{x} = 0``). [`WeakData`](@ref) integrates out the high-frequency noise on the identical
trajectory and recovers all ``3`` terms to within ``5 \times 10^{-4}``.

### Slow-Manifold Phase Portrait and Trajectory Comparison

```@example hyperbolic_system
q0_test = [1.4, 3.0]
tspan_t = (0.0, 20.0)
dt_t = 0.02

sol_t_ref = integrate(HyperbolicSystem.odeproblem(q0_test;
    timespan = tspan_t, timestep = dt_t, parameters = params_hs), RK4())
sol_t_fd = integrate(ODEProblem(res_fd, tspan_t, dt_t, q0_test), RK4())
sol_t_wk = integrate(ODEProblem(res_wk, tspan_t, dt_t, q0_test), RK4())

idx_t = collect(eachindex(sol_t_ref.q))
ts_t = Float64[sol_t_ref.t[n] for n in idx_t]
X_t_ref = reduce(hcat, [collect(sol_t_ref.q[n]) for n in idx_t])
X_t_fd = reduce(hcat, [collect(sol_t_fd.q[n]) for n in idx_t])
X_t_wk = reduce(hcat, [collect(sol_t_wk.q[n]) for n in idx_t])

# Verify RK4 reference against closed-form exact_solution
exact_err = maximum(norm(X_t_ref[:, k] - HyperbolicSystem.exact_solution(ts_t[k], q0_test, params_hs))
                    for k in eachindex(ts_t))
@assert exact_err < 1e-9

apply_monograph_theme!()
fig = Figure(size = (920, 410))

# Panel (a): Phase-space attraction onto the slow manifold
x_grid = range(-1.6, 1.6; length = 200)
c_sm = params_hs.λ / (params_hs.λ - 2 * params_hs.μ)

ax_p = Axis(fig[1, 1];
    xlabel = L"Slow coordinate $x$",
    ylabel = L"Fast coordinate $y$",
    title = "(a) Phase-space attraction to slow manifold")
lines!(ax_p, collect(x_grid), collect(x_grid) .^ 2;
    color = (MONOGRAPH_PALETTE.grey, 0.75), linestyle = :dot, linewidth = 1.5,
    label = L"$y$-nullcline $y = x^2$")
lines!(ax_p, collect(x_grid), c_sm .* (collect(x_grid) .^ 2);
    color = MONOGRAPH_PALETTE.bluish_green, linestyle = :dashdot, linewidth = 1.5,
    label = L"Slow manifold $y = \frac{10}{9} x^2$")
for ic_bg in ([-1.4, 3.0], [-1.3, -0.5], [1.3, -0.5])
    s_bg = integrate(HyperbolicSystem.odeproblem(ic_bg;
        timespan = tspan_t, timestep = 0.05, parameters = params_hs), RK4())
    idx_b = collect(eachindex(s_bg.q))
    lines!(ax_p, [s_bg.q[n][1] for n in idx_b], [s_bg.q[n][2] for n in idx_b];
        color = (MONOGRAPH_PALETTE.grey, 0.35), linewidth = 1.0)
end
lines!(ax_p, vec(X_t_ref[1, :]), vec(X_t_ref[2, :]);
    color = MONOGRAPH_PALETTE.black, linewidth = 2.2, label = "Reference")
lines!(ax_p, vec(X_t_wk[1, :]), vec(X_t_wk[2, :]);
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.8,
    label = "Weak SINDy (3 terms)")
lines!(ax_p, vec(X_t_fd[1, :]), vec(X_t_fd[2, :]);
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dot, linewidth = 2.0,
    label = "FD-SINDy (2 terms, slow mode lost)")
Legend(fig[2, 1], ax_p; orientation = :horizontal, nbanks = 3,
    tellheight = true, tellwidth = false)

# Panel (b): Time traces x(t) and y(t)
ax_t = Axis(fig[1, 2];
    xlabel = L"Time $t$",
    ylabel = L"State components $x(t),\, y(t)$",
    title = "(b) Slow and fast coordinate evolution")
lines!(ax_t, ts_t, vec(X_t_ref[1, :]);
    color = MONOGRAPH_PALETTE.black, linewidth = 2.0, label = "Reference (x, y)")
lines!(ax_t, ts_t, vec(X_t_ref[2, :]);
    color = MONOGRAPH_PALETTE.black, linewidth = 2.0)
lines!(ax_t, ts_t, vec(X_t_wk[1, :]);
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.7,
    label = "Weak SINDy (x, y)")
lines!(ax_t, ts_t, vec(X_t_wk[2, :]);
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.7)
lines!(ax_t, ts_t, vec(X_t_fd[1, :]);
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dot, linewidth = 1.9,
    label = "FD-SINDy (stalled at x(t) = x₀)")
lines!(ax_t, ts_t, vec(X_t_fd[2, :]);
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dot, linewidth = 1.9)
Legend(fig[2, 2], ax_t; orientation = :horizontal, nbanks = 2,
    tellheight = true, tellwidth = false)

save_figure("hyperbolic_system_orbits.png", fig)
nothing # hide
```

![Phase-space attraction onto the parabolic slow manifold and coordinate evolution for the hyperbolic system](hyperbolic_system_orbits.png)

## Discussion

1. **Scale separation defeats finite-difference thresholding.** With ``|\lambda / \mu| = 20``,
   even modest state noise ``\eta = 0.005`` at ``\Delta t = 0.01`` overwhelms the small slow
   drift ``\dot{x} = -0.05 x`` after numerical differentiation. `FD-SINDy` prunes ``\dot{x}`` to
   exact zero, causing the identified trajectory to contract vertically onto ``(x_0, x_0^2)`` and
   stall there indefinitely rather than sliding down the slow manifold toward the origin.
2. **Weak integration resolves both timescales on one trajectory.** Because [`WeakData`](@ref)
   transfers the time derivative onto smooth compactly supported test functions ``\chi_m'``,
   high-frequency observation noise averages out over ``41``-point windows while the slow decay
   accumulates cleanly across the ``[0, 30]`` horizon. Both ``\mu = -0.05`` and ``\lambda = -1.0``
   are recovered to better than ``1\%`` relative error, reproducing both the fast transverse
   transient and the slow drift along ``y = \frac{10}{9} x^2``.
3. **Nullcline versus invariant slow manifold.** The fast nullcline ``y = x^2`` where
   ``\dot{y} = 0`` lies slightly below the true invariant slow manifold
   ``y = \frac{\lambda}{\lambda - 2\mu} x^2 = \frac{10}{9} x^2`` because ``x(t)`` continues to
   decay while ``y`` relaxes toward ``x(t)^2``. Accurate recovery of both ``\mu`` and ``\lambda``
   is essential to reproduce this invariant offset; see [Failure Modes and Scope](@ref) for a
   broader discussion of scale separation in sparse regression.
