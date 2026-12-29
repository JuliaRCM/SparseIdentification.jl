```@meta
CurrentModule = SparseIdentification
```

# Van der Pol Oscillator

## Problem Statement

The Van der Pol oscillator is benchmark L3 of [LeeTraskStinis2021](@ref), modelling a
self-excited electrical circuit with amplitude-dependent nonlinear damping. Energy is injected at
small amplitudes (``|x| < 1``) and dissipated at large amplitudes (``|x| > 1``), driving every
nontrivial initial state onto a unique attracting relaxation limit cycle. This benchmark evaluates
[`SINDy`](@ref) over `CompoundBasis(polyorder = 3)` on clean data and compares noisy
finite-difference [`SINDyData`](@ref) against Galerkin [`WeakData`](@ref) using
`GeometricProblems.VanDerPolOscillator`.

## Mathematical Formulation

On state space ``q = (x, y)^\top \in \mathbb{R}^2``, `GeometricProblems.VanDerPolOscillator`
defines

```math
\begin{aligned}
\dot{x} &= y , \\
\dot{y} &= -x + \mu \bigl(1 - x^2\bigr) y = -x + \mu y - \mu x^2 y ,
\end{aligned}
```

with default nonlinear damping strength ``\mu = 2.0``. The origin is an unstable equilibrium for
all ``\mu > 0`` (an unstable focus for ``0 < \mu < 2``, a degenerate unstable node with repeated
positive real eigenvalue ``\lambda = 1`` at ``\mu = 2``, and an unstable node with two distinct
positive real eigenvalues for ``\mu > 2``), and the flow admits a unique stable limit cycle
characterised by alternating slow drift segments (near the ``\dot{y} = 0`` nullcline
``y = x / (\mu(1 - x^2))``) and rapid relaxation jumps across ``|x| \approx 1``. The exact
governing equations contain ``4`` nonzero terms in total across both equations (``1`` in
``\dot{x}`` and ``3`` in ``\dot{y}``) inside the ``10``-term degree-3 polynomial library per state
component (``20`` candidate parameters in total).

## Identification Setup

A reference trajectory is integrated from the default initial state ``q_0 = (2.0, 0.0)^\top`` over
``t \in [0, 20]`` with ``\Delta t = 0.01`` (``2001`` samples, spanning roughly three full
limit-cycle periods) using `GeometricProblems.VanDerPolOscillator.odeproblem` and
`GeometricIntegrators.RK4()`.

Three identification runs share `SINDy(CompoundBasis(polyorder = 3); λ = 0.15)`:

1. **Clean derivative regression (`SINDyData`):** exact states and derivatives from `SINDyData(sol)`.
2. **Noisy finite-difference regression (`SINDyData`):** additive Gaussian observation noise
   ``\eta = 0.10`` (seeded RNG) differentiated by central finite differences.
3. **Noisy Galerkin weak form (`WeakData`):** identical noisy trajectory integrated against
   `WeakTestBasis(order = 4, nsubdomains = 200, points_per_subdomain = 25)`, using a compact
   ``25``-point window (width ``0.24``) so the test functions resolve the sharp relaxation jumps
   of ``y(t)`` accurately.

## Quantitative Results

### Clean, Finite-Difference, and Weak Recovery

```@example van_der_pol
using CairoMakie
using GeometricEquations: ODEProblem
using GeometricIntegrators: RK4, integrate
using GeometricProblems: VanDerPolOscillator
using LinearAlgebra: norm
using Random
using SparseIdentification

include(joinpath(pkgdir(SparseIdentification), "docs", "plot_helpers.jl"))

params_vdp = VanDerPolOscillator.default_parameters()
q0 = [2.0, 0.0]
tspan = (0.0, 20.0)
dt = 0.01

sol_ref = integrate(VanDerPolOscillator.odeproblem(q0;
    timespan = tspan, timestep = dt, parameters = params_vdp), RK4())
idx = collect(eachindex(sol_ref.q))
ts = Float64[sol_ref.t[n] for n in idx]
X_clean = reduce(hcat, [collect(sol_ref.q[n]) for n in idx])

basis = CompoundBasis(polyorder = 3)
method = SINDy(basis; λ = 0.15)

# 1. Clean exact derivative regression
res_clean = identify(SINDyData(sol_ref), method)

# 2. Noisy observations (η = 0.10) with central finite differences
X_noisy = X_clean .+ 0.10 .* randn(MersenneTwister(601), size(X_clean))
dX_fd = (X_noisy[:, 3:end] .- X_noisy[:, 1:(end - 2)]) ./ (2 * dt)
res_fd = identify(SINDyData(X_noisy[:, 2:(end - 1)], dX_fd), method)

# 3. Noisy observations with Galerkin weak form
tb = WeakTestBasis(order = 4, nsubdomains = 200, points_per_subdomain = 25)
res_wk = identify(WeakData(ts, X_noisy), method; test_basis = tb)

# Exact ground truth in basis order [1, x, y, x², xy, y², x³, x²y, xy², y³]
Ξ_true = zeros(10, 2)
Ξ_true[3, 1] = 1.0
Ξ_true[2, 2] = -1.0
Ξ_true[3, 2] = params_vdp.μ
Ξ_true[8, 2] = -params_vdp.μ

(
    clean = (nterms = nterms(res_clean), max_err = maximum(abs, parameters(res_clean) - Ξ_true)),
    fd = (nterms = nterms(res_fd), max_err = round(maximum(abs, parameters(res_fd) - Ξ_true); digits = 4),
          eqs = equations(res_fd)),
    weak = (nterms = nterms(res_wk), max_err = round(maximum(abs, parameters(res_wk) - Ξ_true); digits = 4),
            eqs = equations(res_wk))
)
```

On clean data, [`SINDy`](@ref) recovers all ``4`` terms to ``\sim 10^{-15}``. At ``\eta = 0.10``
state noise, both finite-difference and weak formulations recover the exact ``4``-term support
``(y; -x, y, x^2 y)``; [`WeakData`](@ref) keeps the nonlinear damping pair ``(\mu, -\mu)`` tightly
balanced around ``\pm 2.0`` and reduces errors-in-variables attenuation on the mixed cubic term
``x^2 y``.

### Limit-Cycle Phase Portrait and Relaxation Waveforms

```@example van_der_pol
# Held-out interior initial condition q₀_test = [0.4, 0.2] spiralling outward onto the limit cycle
q0_test = [0.4, 0.2]
sol_t_ref = integrate(VanDerPolOscillator.odeproblem(q0_test;
    timespan = tspan, timestep = dt, parameters = params_vdp), RK4())
sol_t_fd = integrate(ODEProblem(res_fd, tspan, dt, q0_test), RK4())
sol_t_wk = integrate(ODEProblem(res_wk, tspan, dt, q0_test), RK4())

X_t_ref = reduce(hcat, [collect(sol_t_ref.q[n]) for n in idx])
X_t_fd = reduce(hcat, [collect(sol_t_fd.q[n]) for n in idx])
X_t_wk = reduce(hcat, [collect(sol_t_wk.q[n]) for n in idx])

apply_monograph_theme!()
fig = Figure(size = (920, 410))

# Panel (a): Phase portrait showing outward spiral onto the relaxation limit cycle
ax_p = Axis(fig[1, 1];
    xlabel = L"$x$",
    ylabel = L"$y$",
    title = "(a) Limit-cycle phase portrait (q₀ = [0.4, 0.2])")
scatter!(ax_p, vec(X_noisy[1, 1:4:end]), vec(X_noisy[2, 1:4:end]);
    color = (MONOGRAPH_PALETTE.grey, 0.25), markersize = 4, label = "Noisy training data")
lines!(ax_p, vec(X_t_ref[1, :]), vec(X_t_ref[2, :]);
    color = MONOGRAPH_PALETTE.black, linewidth = 2.2, label = "Reference")
lines!(ax_p, vec(X_t_wk[1, :]), vec(X_t_wk[2, :]);
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.7,
    label = "Weak SINDy")
lines!(ax_p, vec(X_t_fd[1, :]), vec(X_t_fd[2, :]);
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dot, linewidth = 1.9,
    label = "FD-SINDy")
Legend(fig[2, 1], ax_p; orientation = :horizontal, nbanks = 2,
    tellheight = true, tellwidth = false)

# Panel (b): Relaxation oscillation waveforms x(t) and y(t)
ax_w = Axis(fig[1, 2];
    xlabel = L"Time $t$",
    ylabel = L"State $x(t),\, y(t)$",
    title = "(b) Relaxation oscillation waveforms")
lines!(ax_w, ts, vec(X_t_ref[1, :]);
    color = MONOGRAPH_PALETTE.black, linewidth = 2.0, label = L"Reference $x(t)$")
lines!(ax_w, ts, vec(X_t_ref[2, :]);
    color = (MONOGRAPH_PALETTE.grey, 0.85), linewidth = 1.6, label = L"Reference $y(t)$")
lines!(ax_w, ts, vec(X_t_wk[1, :]);
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.7,
    label = L"Weak SINDy $x(t)$")
lines!(ax_w, ts, vec(X_t_wk[2, :]);
    color = MONOGRAPH_PALETTE.bluish_green, linestyle = :dash, linewidth = 1.5,
    label = L"Weak SINDy $y(t)$")
lines!(ax_w, ts, vec(X_t_fd[1, :]);
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dot, linewidth = 1.8,
    label = L"FD-SINDy $x(t)$")
Legend(fig[2, 2], ax_w; orientation = :horizontal, nbanks = 3,
    tellheight = true, tellwidth = false)

save_figure("van_der_pol.png", fig)
nothing # hide
```

![Limit-cycle phase portrait and relaxation oscillation waveforms for the Van der Pol oscillator](van_der_pol.png)

## Discussion

1. **Test-window width versus relaxation stiffness.** Because the Van der Pol limit cycle at
   ``\mu = 2.0`` contains sharp velocity spikes where ``|y|`` exceeds ``4`` within a short interval
   ``\Delta t_{\mathrm{jump}} \approx 0.5``, the Galerkin subdomain width must remain shorter than
   the jump timescale so the polynomial test weights integrate the nonlinear product ``x^2 y``
   faithfully. Choosing `points_per_subdomain = 25` (window width ``0.24`` at ``\Delta t = 0.01``)
   balances noise smoothing against temporal resolution.
2. **Generalisation off the attracting cycle.** Although the training trajectory begins near,
   rather than on, the limit cycle at ``(2, 0)`` (approaching the periodic orbit whose positive
   turning point lies at ``x \approx 2.020`` for ``\mu = 2``), the identified model generalises
   accurately to the held-out interior
   initial condition ``(0.4, 0.2)`` near the unstable origin, matching both the outward spiralling
   transient and the exact limit-cycle amplitude and period.
3. **Coefficient balance determines oscillation period.** For the Van der Pol oscillator, the
   limit-cycle period scales monotonically with ``\mu``; small attenuation of the cubic damping
   coefficient ``-\mu`` relative to ``+\mu`` slightly alters the relaxation timing, visible as a
   subtle phase offset on late cycles in the finite-difference rollout.
