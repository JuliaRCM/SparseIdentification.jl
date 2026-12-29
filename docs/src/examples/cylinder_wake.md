```@meta
CurrentModule = SparseIdentification
```

# Cylinder Wake

## Problem Statement

The three-dimensional mean-field cylinder wake model is benchmark K3 of [Khan2023](@ref),
originally introduced to describe the supercritical transition from steady flow past a circular
cylinder to periodic vortex shedding on a parabolic slow manifold. Trajectories starting off the
slow manifold relax rapidly onto the paraboloid ``z \approx x^2 + y^2`` and spiral outward to an
attracting limit cycle. This benchmark evaluates [`SINDy`](@ref) on clean derivative snapshots and
compares finite-difference [`SINDyData`](@ref) against Galerkin weak integration
([`WeakData`](@ref), [`WeakTestBasis`](@ref)) [MessengerBortz2021](@ref) under additive state
observation noise using `GeometricProblems.CylinderWake`.

## Mathematical Formulation

On state space ``q = (x, y, z)^\top \in \mathbb{R}^3``, `GeometricProblems.CylinderWake` defines
the quadratic autonomous ODE

```math
\begin{aligned}
\dot{x} &= \mu x - \omega y + A x z , \\
\dot{y} &= \omega x + \mu y + A y z , \\
\dot{z} &= -\lambda \bigl(z - x^2 - y^2\bigr) ,
\end{aligned}
```

with default parameters ``\mu = 0.1`` (linear growth rate), ``\omega = 1.0`` (shedding frequency),
``A = -0.1`` (nonlinear saturation), and ``\lambda = 1.0`` (relaxation rate onto the ``\dot{z} = 0``
nullcline ``z = x^2 + y^2``). The vector field contains ``9`` nonzero terms inside the ``10``-term
degree-2 polynomial library per state component (``30`` candidate parameters in total).

For ``\mu > 0``, ``A < 0``, and ``\lambda > 0``, the origin is an unstable focus whose unstable
manifold approaches the paraboloid ``z \approx x^2 + y^2`` in the fast-relaxation regime
``\lambda \gg \mu``. Every orbit with nonzero initial radial amplitude (``x_0^2 + y_0^2 > 0``)
converges onto the planar limit cycle of radius ``r^* = \sqrt{-\mu / A} = 1`` in the plane
``z^* = -\mu / A = 1`` (while initial states on the invariant ``z``-axis ``x = y = 0`` decay
monotonically to the origin).

## Identification Setup

A reference trajectory is integrated from the off-manifold initial condition
``q_0 = (0.2, 0.0, 1.5)^\top`` over ``t \in [0, 60]`` at ``\Delta t = 0.02`` (``3001`` samples)
using `GeometricProblems.CylinderWake.odeproblem` and `GeometricIntegrators.RK4()`. Starting above
the paraboloid excites the transverse ``z - x^2 - y^2`` relaxation mode before the orbit settles
onto the slow manifold and limit cycle, avoiding collinearity between ``z`` and ``x^2 + y^2``.

Three identification runs share the degree-2 polynomial basis `CompoundBasis(polyorder = 2)` and
sparsity threshold ``\lambda_{\mathrm{thresh}} = 0.05``:

1. **Clean derivative regression (`SINDyData`):** exact states and derivatives from `SINDyData(sol)`.
2. **Noisy finite-difference regression (`SINDyData`):** trajectory corrupted by additive Gaussian
   state noise ``\eta = 0.03`` (seeded RNG), differentiated with central differences
   ``(q_{k+1} - q_{k-1}) / (2\Delta t)``.
3. **Noisy Galerkin weak form (`WeakData`):** identical noisy trajectory passed directly to
   [`WeakData`](@ref) with `WeakTestBasis(order = 4, nsubdomains = 180, points_per_subdomain = 41)`.

## Quantitative Results

### Clean, Finite-Difference, and Weak Identification

```@example cylinder_wake
using CairoMakie
using GeometricEquations: ODEProblem
using GeometricIntegrators: RK4, integrate
using GeometricProblems: CylinderWake
using LinearAlgebra: norm
using Random
using SparseIdentification

include(joinpath(pkgdir(SparseIdentification), "docs", "plot_helpers.jl"))

params_cw = CylinderWake.default_parameters()
q0 = [0.2, 0.0, 1.5]
tspan = (0.0, 60.0)
dt = 0.02

prob_ref = CylinderWake.odeproblem(q0; timespan = tspan, timestep = dt, parameters = params_cw)
sol_ref = integrate(prob_ref, RK4())
idx = collect(eachindex(sol_ref.q))
ts = Float64[sol_ref.t[n] for n in idx]
X_clean = reduce(hcat, [collect(sol_ref.q[n]) for n in idx])

basis = CompoundBasis(polyorder = 2)
method = SINDy(basis; λ = 0.05)

# 1. Clean exact derivative regression
res_clean = identify(SINDyData(sol_ref), method)

# 2. Noisy observations (η = 0.03) with central finite differences
X_noisy = X_clean .+ 0.03 .* randn(MersenneTwister(301), size(X_clean))
dX_fd = (X_noisy[:, 3:end] .- X_noisy[:, 1:(end - 2)]) ./ (2 * dt)
res_fd = identify(SINDyData(X_noisy[:, 2:(end - 1)], dX_fd), method)

# 3. Noisy observations with Galerkin weak integration
tb = WeakTestBasis(order = 4, nsubdomains = 180, points_per_subdomain = 41)
res_wk = identify(WeakData(ts, X_noisy), method; test_basis = tb)

# Exact ground-truth coefficient matrix in basis order [1, x, y, z, x², xy, xz, y², yz, z²]
Ξ_true = zeros(10, 3)
Ξ_true[2, 1] = params_cw.μ;  Ξ_true[3, 1] = -params_cw.ω;  Ξ_true[7, 1] = params_cw.A
Ξ_true[2, 2] = params_cw.ω;  Ξ_true[3, 2] = params_cw.μ;   Ξ_true[9, 2] = params_cw.A
Ξ_true[4, 3] = -params_cw.λ; Ξ_true[5, 3] = params_cw.λ;   Ξ_true[8, 3] = params_cw.λ

(
    clean = (nterms = nterms(res_clean), max_err = maximum(abs, parameters(res_clean) - Ξ_true)),
    fd = (nterms = nterms(res_fd), max_err = round(maximum(abs, parameters(res_fd) - Ξ_true); digits = 4)),
    weak = (nterms = nterms(res_wk), max_err = round(maximum(abs, parameters(res_wk) - Ξ_true); digits = 4)),
    weak_equations = equations(res_wk)
)
```

On clean data, [`SINDy`](@ref) recovers all ``9`` terms to ``\sim 10^{-14}``. Under
``\eta = 0.03`` state noise, central finite differences amplify the noise standard deviation by
``(\sqrt{2}\,\Delta t)^{-1} = \sqrt{2}/(2\Delta t) \approx 35.4`` (to ``\approx 1.06``) and suffer
errors-in-variables attenuation: `FD-SINDy` retains ``3``
spurious quadratic terms in ``\dot{y}`` (``12`` active terms) and biases the fast relaxation rate
``\lambda = 1.0`` downward by roughly ``17\%``. [`WeakData`](@ref) eliminates differentiation
entirely, recovering the exact ``9``-term support with maximum coefficient error below ``0.02``
and ``\hat{\lambda} \approx 0.99``.

### Slow-Manifold Trajectory and State-Error Comparison

```@example cylinder_wake
# Roll out on a held-out off-manifold initial condition q₀_test = [0.3, -0.2, 1.4]
q0_test = [0.3, -0.2, 1.4]
sol_t_ref = integrate(CylinderWake.odeproblem(q0_test;
    timespan = tspan, timestep = dt, parameters = params_cw), RK4())
sol_t_fd = integrate(ODEProblem(res_fd, tspan, dt, q0_test), RK4())
sol_t_wk = integrate(ODEProblem(res_wk, tspan, dt, q0_test), RK4())

X_t_ref = reduce(hcat, [collect(sol_t_ref.q[n]) for n in idx])
X_t_fd = reduce(hcat, [collect(sol_t_fd.q[n]) for n in idx])
X_t_wk = reduce(hcat, [collect(sol_t_wk.q[n]) for n in idx])

r_ref = [hypot(X_t_ref[1, j], X_t_ref[2, j]) for j in axes(X_t_ref, 2)]
r_fd = [hypot(X_t_fd[1, j], X_t_fd[2, j]) for j in axes(X_t_fd, 2)]
r_wk = [hypot(X_t_wk[1, j], X_t_wk[2, j]) for j in axes(X_t_wk, 2)]

err_fd = [max(norm(X_t_fd[:, j] - X_t_ref[:, j]), 1e-16) for j in axes(X_t_ref, 2)]
err_wk = [max(norm(X_t_wk[:, j] - X_t_ref[:, j]), 1e-16) for j in axes(X_t_ref, 2)]

apply_monograph_theme!()
fig = Figure(size = (920, 410))

# Panel (a): Projection onto radial amplitude r = √(x² + y²) versus z showing the fast nullcline z = r²
r_grid = range(0.0, 1.25; length = 150)
ax_m = Axis(fig[1, 1];
    xlabel = L"Radial amplitude $r = \sqrt{x^2 + y^2}$",
    ylabel = L"Mean-field mode $z$",
    title = "(a) Attraction near fast nullcline z = r²")
lines!(ax_m, collect(r_grid), collect(r_grid) .^ 2;
    color = (MONOGRAPH_PALETTE.grey, 0.7), linestyle = :dot, linewidth = 1.6,
    label = L"Fast nullcline $z = r^2$")
lines!(ax_m, r_ref, vec(X_t_ref[3, :]);
    color = MONOGRAPH_PALETTE.black, linewidth = 2.2, label = "Reference")
lines!(ax_m, r_wk, vec(X_t_wk[3, :]);
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.7,
    label = "Weak SINDy (9 terms)")
lines!(ax_m, r_fd, vec(X_t_fd[3, :]);
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dashdot, linewidth = 1.7,
    label = "FD-SINDy (12 terms)")
scatter!(ax_m, [1.0], [1.0];
    color = MONOGRAPH_PALETTE.bluish_green, markersize = 9, label = "Limit cycle (r* = 1, z* = 1)")
Legend(fig[2, 1], ax_m; orientation = :horizontal, nbanks = 2,
    tellheight = true, tellwidth = false)

# Panel (b): Trajectory state error ‖q_id(t) - q_ref(t)‖₂
ax_e = Axis(fig[1, 2];
    yscale = log10,
    xlabel = L"Time $t$",
    ylabel = L"$\|q_{\mathrm{id}}(t) - q_{\mathrm{ref}}(t)\|_2$",
    title = "(b) Held-out trajectory state error")
lines!(ax_e, ts, err_fd;
    color = MONOGRAPH_PALETTE.vermilion, linewidth = 1.8, label = "FD-SINDy (η = 0.03)")
lines!(ax_e, ts, err_wk;
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.8,
    label = "Weak SINDy (η = 0.03)")
Legend(fig[2, 2], ax_e; orientation = :horizontal, tellheight = true, tellwidth = false)

save_figure("cylinder_wake_orbits.png", fig)
nothing # hide
```

![Slow-manifold attraction and held-out state error for the cylinder wake model](cylinder_wake_orbits.png)

## Discussion

1. **Off-manifold excitation breaks slow-manifold collinearity.** Once a cylinder-wake trajectory
   relaxes onto the slow manifold approximated by the fast ``\dot{z} = 0`` nullcline
   ``z = x^2 + y^2`` and settles onto the limit cycle ``r^* = 1``, the quadratic monomials
   ``x^2 + y^2`` and the linear state ``z`` become strongly correlated, and the quadratic
   saturation product ``x z`` becomes nearly collinear with ``x``. Initialising the
   training trajectory off the paraboloid (``z_0 = 1.5 \neq x_0^2 + y_0^2``) excites the fast
   relaxation ``\dot{z} = -\lambda(z - x^2 - y^2)`` directly, making all ``9`` governing terms
   well-conditioned.
2. **Weak integration preserves the fast relaxation rate under noise.** In the noisy finite-difference
   fit, the fast decay rate ``\lambda`` is attenuated from ``1.0`` to ``\approx 0.83`` and three
   spurious quadratic terms enter ``\dot{y}``, shifting both the transient approach to ``z = r^2``
   and the final limit-cycle radius. [`WeakData`](@ref) averages state noise over ``41``-point
   compactly supported subdomains, restoring the exact ``9``-term support and cutting the held-out
   rollout error substantially across ``t \in [0, 60]``.
3. **Asymptotic limit-cycle geometry.** Both noisy models capture the qualitative spiral onto the
   shedding attractor, but accurate estimation of the ratio ``-\mu / A`` is required to place the
   limit cycle at ``r^* = z^* = 1`` without secular phase drift along the oscillation.
