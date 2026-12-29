```@meta
CurrentModule = SparseIdentification
```

# Ideal Pendulum

## Problem Statement

The ideal nonlinear pendulum is benchmark L8 of [LeeTraskStinis2021](@ref). Its phase space
partitions into closed librating orbits, unbound rotating orbits, and the homoclinic separatrix
connecting the upright hyperbolic equilibria. Small non-conservative perturbations distort phase
portraits and drive secular energy drift, especially near the separatrix. This benchmark compares
[`HamiltonianSINDy`](@ref) against unconstrained classical [`SINDy`](@ref) using a mixed
polynomial–trigonometric library on noisy multi-trajectory data from `GeometricProblems.Pendulum`.

## Mathematical Formulation

On canonical phase space ``z = (q, p)^\top \in \mathbb{R}^2``, `GeometricProblems.Pendulum`
parametrises the mathematical pendulum with length ``l``, mass ``m``, and gravitational
acceleration ``g`` by

```math
H(q, p) = \frac{p^2}{2 m l^2} + m g l \cos(q) ,
```

yielding the canonical equations

```math
\dot{q} = \frac{p}{m l^2} , \qquad \dot{p} = m g l \sin(q) .
```

Setting `parameters = (l = 1.0, m = 1.0, g = 6.0)` matches the squared small-oscillation frequency
``\omega^2 = g / l = 6`` of [LeeTraskStinis2021](@ref):

```math
H(q, p) = \frac{1}{2} p^2 + 6 \cos(q) ,
```

which differs from ``\frac{1}{2} p^2 + \omega^2 (1 - \cos \theta)`` only by the coordinate shift
``\theta = q - \pi`` (placing the stable hanging centre at ``q = \pi`` with ``H = -6`` and the
upright hyperbolic saddles at ``q = 0, 2\pi``) and the additive gauge constant ``6``. The
homoclinic separatrix lies on the level set ``H(q, p) = 6``, i.e.
``p = \pm 2\sqrt{6}\,\sin(q / 2)`` for ``q \in [0, 2\pi]``.

## Identification Setup

Training data are collected from three trajectories integrated with `Gauss(2)` via
`GeometricProblems.Pendulum.hodeproblem` over ``t \in [0, 5]`` at ``\Delta t = 0.1``
(``153`` samples in total) spanning moderate libration ``(q_0, p_0) = (\pi + 0.9, 0)``,
large-amplitude libration ``(\pi + 2.0, 0)``, and near-separatrix motion ``(0.35, 0)``, with
additive Gaussian derivative noise ``\eta = 0.35``.

Both methods use a mixed polynomial–trigonometric library up to quadratic monomials and second
trigonometric harmonics:

- [`HamiltonianSINDy`](@ref): `hamiltonian_basis(polyorder = 2, trigonometric = 2)` (``13`` scalar
  candidates) at ``\lambda = 0.08``.
- Classical [`SINDy`](@ref): `CompoundBasis(polyorder = 2, trigonometric = 2)` (``14`` terms per
  equation, ``28`` parameters) on the identical noisy dataset and threshold ``\lambda = 0.08``.

## Quantitative Results

### Mixed Polynomial–Trigonometric Recovery

```@example ideal_pendulum
using CairoMakie
using GeometricEquations: HODEProblem, ODEProblem
using GeometricIntegrators: Gauss, ImplicitMidpoint, RK4, integrate
using GeometricProblems: Pendulum
using Random
using SparseIdentification

include(joinpath(pkgdir(SparseIdentification), "docs", "plot_helpers.jl"))

params_pend = (l = 1.0, m = 1.0, g = 6.0)
ics_train = [
    ([Float64(π) + 0.9], [0.0]),
    ([Float64(π) + 2.0], [0.0]),
    ([0.35], [0.0])
]

Z_cols = Vector{Vector{Float64}}()
dZ_cols = Vector{Vector{Float64}}()
for (q0_i, p0_i) in ics_train
    prob_i = Pendulum.hodeproblem(q0_i, p0_i;
        timespan = (0.0, 5.0), timestep = 0.1, parameters = params_pend)
    sol_i = integrate(prob_i, Gauss(2))
    sd_i = SINDyData(sol_i)
    for j in 1:nsamples(sd_i)
        push!(Z_cols, sd_i.x[j])
        push!(dZ_cols, sd_i.ẋ[j])
    end
end
Z_train = reduce(hcat, Z_cols)
dZ_train = reduce(hcat, dZ_cols)
dZ_noisy = dZ_train .+ 0.35 .* randn(MersenneTwister(805), size(dZ_train))

hbasis = hamiltonian_basis(polyorder = 2, trigonometric = 2)
sbasis = CompoundBasis(polyorder = 2, trigonometric = 2)

res_h = identify(SINDyData(Z_train, dZ_noisy), HamiltonianSINDy(hbasis; λ = 0.08))
res_s = identify(SINDyData(Z_train, dZ_noisy), SINDy(sbasis; λ = 0.08))

(
    nsamples = size(Z_train, 2),
    h_library = nterms(hbasis, 2),
    hamiltonian_sindy = (nterms = nterms(res_h), H = equations(res_h)),
    classical_sindy = (nterms = nterms(res_s), eqs = equations(res_s))
)
```

[`HamiltonianSINDy`](@ref) recovers the exact two-term Hamiltonian support
``H_{\mathrm{id}}(q, p) \approx 0.5092\,p^2 + 6.0079\,\cos(q)`` with zero spurious terms.
Classical [`SINDy`](@ref) fits ``\dot{q}`` and ``\dot{p}`` independently and retains ``10`` terms
(``8`` spurious terms across both equations, including non-conservative polynomial and harmonic
terms in ``\dot{q}`` and ``\cos(p)`` in ``\dot{p}``).

### Librating and Near-Separatrix Phase Orbits and Long-Time Energy Conservation

```@example ideal_pendulum
tspan = (0.0, 30.0)
dt = 0.02

# Held-out test orbits: librating and near-separatrix (H₀ = 6 cos(0.22) ≈ 5.855 < 6.0)
q0_lib, p0_lib = [Float64(π) + 1.2], [0.0]
q0_sep, p0_sep = [0.22], [0.0]

sol_ref_lib = integrate(Pendulum.hodeproblem(q0_lib, p0_lib;
    timespan = tspan, timestep = dt, parameters = params_pend), ImplicitMidpoint())
sol_h_lib = integrate(HODEProblem(res_h, tspan, dt, q0_lib, p0_lib), ImplicitMidpoint())
sol_s_lib = integrate(ODEProblem(res_s, tspan, dt, vcat(q0_lib, p0_lib)), RK4())

sol_ref_sep = integrate(Pendulum.hodeproblem(q0_sep, p0_sep;
    timespan = tspan, timestep = dt, parameters = params_pend), ImplicitMidpoint())
sol_h_sep = integrate(HODEProblem(res_h, tspan, dt, q0_sep, p0_sep), ImplicitMidpoint())
sol_s_sep = integrate(ODEProblem(res_s, tspan, dt, vcat(q0_sep, p0_sep)), RK4())

idx = collect(eachindex(sol_ref_lib.q))
ts = Float64[sol_ref_lib.t[n] for n in idx]
H_true(q, p) = Pendulum.hamiltonian(0.0, q, p, params_pend)
a_h = (a = parameters(res_h),)
H_id(q, p) = res_h.hamiltonian.H(0.0, q, p, a_h)

H0_lib = H_true(q0_lib, p0_lib)
H0_sep = H_true(q0_sep, p0_sep)
Hid0_sep = H_id(q0_sep, p0_sep)

dH_ref_lib = [max(abs(H_true(collect(sol_ref_lib.q[n]), collect(sol_ref_lib.p[n])) - H0_lib), 1e-16) for n in idx]
dH_h_lib = [max(abs(H_true(collect(sol_h_lib.q[n]), collect(sol_h_lib.p[n])) - H0_lib), 1e-16) for n in idx]
dH_s_lib = [max(abs(H_true([sol_s_lib.q[n][1]], [sol_s_lib.q[n][2]]) - H0_lib), 1e-16) for n in idx]

dH_ref_sep = [max(abs(H_true(collect(sol_ref_sep.q[n]), collect(sol_ref_sep.p[n])) - H0_sep), 1e-16) for n in idx]
dH_h_sep = [max(abs(H_true(collect(sol_h_sep.q[n]), collect(sol_h_sep.p[n])) - H0_sep), 1e-16) for n in idx]
dHid_h_sep = [max(abs(H_id(collect(sol_h_sep.q[n]), collect(sol_h_sep.p[n])) - Hid0_sep), 1e-16) for n in idx]
dH_s_sep = [max(abs(H_true([sol_s_sep.q[n][1]], [sol_s_sep.q[n][2]]) - H0_sep), 1e-16) for n in idx]

apply_monograph_theme!()
fig_ph = Figure(size = (920, 420))

q_sep_curve = range(0.0, 2π; length = 300)
p_sep_upper = [2 * sqrt(6.0) * sin(q / 2) for q in q_sep_curve]
p_sep_lower = -p_sep_upper

# Panel (a): Librating orbit
ax_lib = Axis(fig_ph[1, 1];
    xlabel = L"Angle $q$",
    ylabel = L"Momentum $p$",
    title = "(a) Librating orbit (q₀ = π + 1.2, p₀ = 0)")
lines!(ax_lib, collect(q_sep_curve), p_sep_upper;
    color = (MONOGRAPH_PALETTE.grey, 0.5), linestyle = :dot, linewidth = 1.2, label = "True separatrix")
lines!(ax_lib, collect(q_sep_curve), p_sep_lower;
    color = (MONOGRAPH_PALETTE.grey, 0.5), linestyle = :dot, linewidth = 1.2)
lines!(ax_lib, [sol_s_lib.q[n][1] for n in idx], [sol_s_lib.q[n][2] for n in idx];
    color = MONOGRAPH_PALETTE.vermilion, linewidth = 1.3, label = "Classical SINDy")
lines!(ax_lib, [sol_ref_lib.q[n][1] for n in idx], [sol_ref_lib.p[n][1] for n in idx];
    color = MONOGRAPH_PALETTE.black, linewidth = 2.0, label = "Reference")
lines!(ax_lib, [sol_h_lib.q[n][1] for n in idx], [sol_h_lib.p[n][1] for n in idx];
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.7, label = "HamiltonianSINDy")
Legend(fig_ph[2, 1], ax_lib;
    orientation = :horizontal, nbanks = 2, tellheight = true, tellwidth = false)

# Panel (b): Near-separatrix orbit
ax_sep = Axis(fig_ph[1, 2];
    xlabel = L"Angle $q$",
    ylabel = L"Momentum $p$",
    title = "(b) Near-separatrix orbit (q₀ = 0.22, p₀ = 0)")
lines!(ax_sep, collect(q_sep_curve), p_sep_upper;
    color = (MONOGRAPH_PALETTE.grey, 0.5), linestyle = :dot, linewidth = 1.2, label = "True separatrix")
lines!(ax_sep, collect(q_sep_curve), p_sep_lower;
    color = (MONOGRAPH_PALETTE.grey, 0.5), linestyle = :dot, linewidth = 1.2)
lines!(ax_sep, [sol_s_sep.q[n][1] for n in idx], [sol_s_sep.q[n][2] for n in idx];
    color = MONOGRAPH_PALETTE.vermilion, linewidth = 1.3, label = "Classical SINDy")
lines!(ax_sep, [sol_ref_sep.q[n][1] for n in idx], [sol_ref_sep.p[n][1] for n in idx];
    color = MONOGRAPH_PALETTE.black, linewidth = 2.0, label = "Reference")
lines!(ax_sep, [sol_h_sep.q[n][1] for n in idx], [sol_h_sep.p[n][1] for n in idx];
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.7, label = "HamiltonianSINDy")
Legend(fig_ph[2, 2], ax_sep;
    orientation = :horizontal, nbanks = 2, tellheight = true, tellwidth = false)

save_figure("ideal_pendulum_phase_orbits.png", fig_ph)

# Figure 2: Long-time energy conservation on both test orbits
fig_en = Figure(size = (920, 400))

ax_el = Axis(fig_en[1, 1];
    yscale = log10,
    xlabel = L"Time $t$",
    ylabel = L"$|H(z(t)) - H(z(0))|$",
    title = "(a) Librating orbit energy error")
lines!(ax_el, ts, dH_s_lib;
    color = MONOGRAPH_PALETTE.vermilion, linewidth = 1.8, label = "Classical SINDy (true H)")
lines!(ax_el, ts, dH_h_lib;
    color = MONOGRAPH_PALETTE.blue, linewidth = 1.7, label = "H-SINDy (true H)")
lines!(ax_el, ts, dH_ref_lib;
    color = MONOGRAPH_PALETTE.black, linestyle = :dot, linewidth = 1.6, label = "Reference (ImplicitMidpoint)")
Legend(fig_en[2, 1], ax_el;
    orientation = :horizontal, nbanks = 2, tellheight = true, tellwidth = false)

ax_es = Axis(fig_en[1, 2];
    yscale = log10,
    xlabel = L"Time $t$",
    ylabel = L"$|H(z(t)) - H(z(0))|$",
    title = "(b) Near-separatrix energy error")
lines!(ax_es, ts, dH_s_sep;
    color = MONOGRAPH_PALETTE.vermilion, linewidth = 1.8, label = "Classical SINDy (true H)")
lines!(ax_es, ts, dH_h_sep;
    color = MONOGRAPH_PALETTE.blue, linewidth = 1.7, label = "H-SINDy (true H)")
lines!(ax_es, ts, dHid_h_sep;
    color = MONOGRAPH_PALETTE.bluish_green, linestyle = :dash, linewidth = 1.7, label = "H-SINDy (identified H)")
lines!(ax_es, ts, dH_ref_sep;
    color = MONOGRAPH_PALETTE.black, linestyle = :dot, linewidth = 1.6, label = "Reference (ImplicitMidpoint)")
Legend(fig_en[2, 2], ax_es;
    orientation = :horizontal, nbanks = 2, tellheight = true, tellwidth = false)

save_figure("ideal_pendulum_energy.png", fig_en)
nothing # hide
```

![Librating and near-separatrix phase-space orbits for the ideal nonlinear pendulum](ideal_pendulum_phase_orbits.png)

![Long-time energy conservation on librating and near-separatrix pendulum orbits](ideal_pendulum_energy.png)

## Discussion

1. **Exact phase-space topology near the separatrix.** Because [`HamiltonianSINDy`](@ref) derives
   both equations from a single scalar Hamiltonian ``H_{\mathrm{id}}(q, p)``, every level curve is
   closed inside the separatrix and `ImplicitMidpoint()` preserves ``H_{\mathrm{id}}`` to the
   ``\sim 2.4 \times 10^{-3}`` modified-Hamiltonian floor even on the near-separatrix trajectory
   (``H_0 = 6\cos(0.22) \approx 5.855`` versus ``H_{\mathrm{sep}} = 6.0``). The turning points
   ``q \in [0.22, 6.063185]`` match the reference turning points ``[0.22, 6.063183]`` to five
   decimal digits.
2. **Spurious non-Hamiltonian terms break energy conservation.** On the same noisy dataset,
   unconstrained classical [`SINDy`](@ref) retains ``8`` spurious terms across ``\dot{q}`` and
   ``\dot{p}`` whose asymmetric coupling violates symplectic structure. Over ``t \in [0, 30]``,
   the librating orbit expands dramatically in phase space with true-energy error reaching
   ``|\Delta H| \approx 6.6`` (two orders of magnitude above [`HamiltonianSINDy`](@ref)), and the
   near-separatrix orbit drifts visibly away from the closed homoclinic interior.
3. **Compact mixed basis representation.** Including both quadratic polynomials and trigonometric
   harmonics via `hamiltonian_basis(polyorder = 2, trigonometric = 2)` keeps the scalar library
   compact (``13`` terms) while remaining expressive enough to distinguish the true ``\cos(q)``
   potential from higher harmonics and polynomial approximations.
