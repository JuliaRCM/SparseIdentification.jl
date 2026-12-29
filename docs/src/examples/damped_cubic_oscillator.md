```@meta
CurrentModule = SparseIdentification
```

# Damped Cubic Oscillator

## Problem Statement

The two-dimensional damped cubic oscillator is benchmark L2 of [LeeTraskStinis2021](@ref) and
[BruntonProctorKutz2016](@ref). Unlike the damped linear oscillator, all linear and quadratic terms
vanish identically and the dynamics are governed solely by four cubic monomials ``x^3`` and
``y^3``. Near the origin the vector field decays as ``\mathcal{O}(\|q\|^3)``, which creates a wide
dynamic range across polynomial degrees and tests support separation inside a degree-3 library
under observation noise using `GeometricProblems.DampedCubicOscillator`.

## Mathematical Formulation

On state space ``q = (x, y)^\top \in \mathbb{R}^2``, `GeometricProblems.DampedCubicOscillator`
defines

```math
\begin{aligned}
\dot{x} &= \alpha x^3 + \omega y^3 , \\
\dot{y} &= -\omega x^3 + \alpha y^3 ,
\end{aligned}
```

with default parameters ``\alpha = -0.1`` (cubic damping) and ``\omega = 2.0`` (cubic rotation
frequency). Defining the quartic Lyapunov function ``V(x, y) = \frac{1}{4}(x^4 + y^4)``, its
time derivative along solutions is

```math
\dot{V}(x, y) = \alpha \bigl(x^6 + y^6\bigr) \le 0 .
```

Hence the system is conservative for ``\alpha = 0`` and spirals algebraically toward the origin
for ``\alpha < 0``, with an instantaneous oscillation frequency that decreases as the amplitude
shrinks. The true model has ``4`` nonzero terms out of ``20`` scalar parameters in
`CompoundBasis(polyorder = 3)` (``10`` monomials per component).

## Identification Setup

A reference trajectory is integrated from the default initial state ``q_0 = (2.0, 0.0)^\top`` over
``t \in [0, 25]`` with ``\Delta t = 0.01`` (``2501`` samples) using
`GeometricProblems.DampedCubicOscillator.odeproblem` and `GeometricIntegrators.RK4()`.

Three identification runs share `SINDy(CompoundBasis(polyorder = 3); λ = 0.05)`:

1. **Clean derivative regression (`SINDyData`):** exact states and derivatives via `SINDyData(sol)`.
2. **Noisy finite-difference regression (`SINDyData`):** additive Gaussian observation noise
   ``\eta = 0.05`` (seeded RNG) differentiated by central finite differences.
3. **Noisy Galerkin weak form (`WeakData`):** identical noisy trajectory integrated directly with
   `WeakTestBasis(order = 4, nsubdomains = 220, points_per_subdomain = 25)`.

## Quantitative Results

### Clean, Finite-Difference, and Weak Recovery

```@example damped_cubic
using CairoMakie
using GeometricEquations: ODEProblem
using GeometricIntegrators: RK4, integrate
using GeometricProblems: DampedCubicOscillator
using LinearAlgebra: norm
using Random
using SparseIdentification

include(joinpath(pkgdir(SparseIdentification), "docs", "plot_helpers.jl"))

params_dco = DampedCubicOscillator.default_parameters()
q0 = [2.0, 0.0]
tspan = (0.0, 25.0)
dt = 0.01

sol_ref = integrate(DampedCubicOscillator.odeproblem(q0;
    timespan = tspan, timestep = dt, parameters = params_dco), RK4())
idx = collect(eachindex(sol_ref.q))
ts = Float64[sol_ref.t[n] for n in idx]
X_clean = reduce(hcat, [collect(sol_ref.q[n]) for n in idx])

basis = CompoundBasis(polyorder = 3)
method = SINDy(basis; λ = 0.05)

# 1. Clean recovery
res_clean = identify(SINDyData(sol_ref), method)

# 2. Noisy observations (η = 0.05) with central finite differences
X_noisy = X_clean .+ 0.05 .* randn(MersenneTwister(501), size(X_clean))
dX_fd = (X_noisy[:, 3:end] .- X_noisy[:, 1:(end - 2)]) ./ (2 * dt)
res_fd = identify(SINDyData(X_noisy[:, 2:(end - 1)], dX_fd), method)

# 3. Noisy observations with Galerkin weak form
tb = WeakTestBasis(order = 4, nsubdomains = 220, points_per_subdomain = 25)
res_wk = identify(WeakData(ts, X_noisy), method; test_basis = tb)

# Exact ground truth in basis order [1, x, y, x², xy, y², x³, x²y, xy², y³]
Ξ_true = zeros(10, 2)
Ξ_true[7, 1] = params_dco.α;  Ξ_true[10, 1] = params_dco.ω
Ξ_true[7, 2] = -params_dco.ω; Ξ_true[10, 2] = params_dco.α

(
    clean = (nterms = nterms(res_clean), max_err = maximum(abs, parameters(res_clean) - Ξ_true)),
    fd = (nterms = nterms(res_fd), max_err = round(maximum(abs, parameters(res_fd) - Ξ_true); digits = 4),
          eqs = equations(res_fd)),
    weak = (nterms = nterms(res_wk), max_err = round(maximum(abs, parameters(res_wk) - Ξ_true); digits = 4),
            eqs = equations(res_wk))
)
```

On clean data, all ``4`` cubic coefficients are recovered to ``\sim 10^{-15}``. Under
``\eta = 0.05`` state noise, central finite differences introduce a spurious linear term
``-0.078 x`` into ``\dot{y}`` (``5`` active terms) and bias the cubic coupling ``-\omega = -2.0``
by roughly ``5\%``. [`WeakData`](@ref) recovers the exact ``4``-term cubic support with all
constant, linear, quadratic, and mixed cubic terms zeroed out and maximum coefficient error below
``0.02``.

### Phase-Space Spiral and Coordinate Time Traces

```@example damped_cubic
# Held-out lower-amplitude rollout q₀_test = [1.0, 0.0] where spurious linear terms stand out
q0_test = [1.0, 0.0]
sol_t_ref = integrate(DampedCubicOscillator.odeproblem(q0_test;
    timespan = tspan, timestep = dt, parameters = params_dco), RK4())
sol_fd = integrate(ODEProblem(res_fd, tspan, dt, q0_test), RK4())
sol_wk = integrate(ODEProblem(res_wk, tspan, dt, q0_test), RK4())

X_t_ref = reduce(hcat, [collect(sol_t_ref.q[n]) for n in idx])
X_fd = reduce(hcat, [collect(sol_fd.q[n]) for n in idx])
X_wk = reduce(hcat, [collect(sol_wk.q[n]) for n in idx])

apply_monograph_theme!()
fig = Figure(size = (920, 410))

# Panel (a): Phase-space spiral on held-out initial condition
ax_p = Axis(fig[1, 1];
    xlabel = L"$x$",
    ylabel = L"$y$",
    aspect = DataAspect(),
    title = "(a) Damped cubic phase spiral (q₀ = [1.0, 0.0])")
lines!(ax_p, vec(X_t_ref[1, :]), vec(X_t_ref[2, :]);
    color = MONOGRAPH_PALETTE.black, linewidth = 2.2, label = "Reference")
lines!(ax_p, vec(X_wk[1, :]), vec(X_wk[2, :]);
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.7,
    label = "Weak SINDy (4 terms)")
lines!(ax_p, vec(X_fd[1, :]), vec(X_fd[2, :]);
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dot, linewidth = 1.9,
    label = "FD-SINDy (5 terms)")
Legend(fig[2, 1], ax_p; orientation = :horizontal, nbanks = 2,
    tellheight = true, tellwidth = false)

# Panel (b): Coordinate waveform x(t)
ax_t = Axis(fig[1, 2];
    xlabel = L"Time $t$",
    ylabel = L"$x(t)$",
    title = "(b) Held-out waveform x(t)")
lines!(ax_t, ts, vec(X_t_ref[1, :]);
    color = MONOGRAPH_PALETTE.black, linewidth = 2.2, label = "Reference")
lines!(ax_t, ts, vec(X_wk[1, :]);
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.7,
    label = "Weak SINDy")
lines!(ax_t, ts, vec(X_fd[1, :]);
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dot, linewidth = 1.9,
    label = "FD-SINDy")
Legend(fig[2, 2], ax_t; orientation = :horizontal, tellheight = true, tellwidth = false)

save_figure("damped_cubic_oscillator.png", fig)
nothing # hide
```

![Phase-space spiral and waveform comparison for the damped cubic oscillator](damped_cubic_oscillator.png)

## Discussion

1. **Errors-in-variables leakage from cubic to linear terms.** When cubic regressors ``x^3`` are
   evaluated on noisy states ``\tilde{x} = x + \epsilon``, the expectation
   ``\mathbb{E}[\tilde{x}^3] = x^3 + 3 \sigma_\epsilon^2 x`` injects a systematic linear component
   proportional to the noise variance. Combined with differentiation noise in `FD-SINDy`, this
   leakage activates the spurious linear term ``-0.078 x`` in ``\dot{y}`` and shifts the
   oscillation period visibly at late times (``t > 12``) where the amplitude is small and a linear
   restoring force dominates over the cubic term.
2. **Weak-form suppression of spurious low-order terms.** Integrating against smooth test
   functions averages out differentiation noise across compact ``25``-point windows, keeping all
   linear and quadratic coefficients below threshold and preserving the true amplitude-dependent
   frequency slowdown across the held-out lower-amplitude rollout ``q_0 = (1, 0)^\top``.
3. **Nonlinear Lyapunov decay.** Because ``\dot{V} = \alpha (x^6 + y^6)``, the damping rate
   diminishes rapidly as the orbit contracts, producing long-lived slow oscillations near the
   origin that distinguish a purely cubic oscillator from a linearly damped spiral.
