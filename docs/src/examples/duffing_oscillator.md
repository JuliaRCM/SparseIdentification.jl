```@meta
CurrentModule = SparseIdentification
```

# Duffing Oscillator

## Problem Statement

The double-well Duffing oscillator is benchmark L9 of [LeeTraskStinis2021](@ref). In its
undamped, unforced form, a quartic double-well potential partitions phase space into two
symmetric potential wells separated by a figure-eight homoclinic separatrix passing through the
unstable saddle at the origin. Small non-conservative perturbations near the separatrix cause
spurious well-hopping and secular energy drift. Adding linear damping collapses orbits into one
of the stable well minima, while harmonic forcing induces nonlinear resonance and chaotic
switching across the barrier. This benchmark evaluates [`HamiltonianSINDy`](@ref) versus
classical [`SINDy`](@ref) on the conservative double-well system and identifies the autonomous
damped Duffing oscillator from noisy data using `GeometricProblems.DuffingOscillator`.

## Mathematical Formulation

On canonical phase space ``z = (q, p)^\top \in \mathbb{R}^2``, `GeometricProblems.DuffingOscillator`
defines the conservative Hamiltonian with mass ``m``, linear stiffness ``\alpha``, and cubic
nonlinearity ``\beta`` as

```math
H(q, p) = \frac{p^2}{2m} + \frac{\alpha}{2} q^2 + \frac{\beta}{4} q^4 ,
```

yielding the canonical equations ``\dot{q} = p / m``, ``\dot{p} = -\alpha q - \beta q^3``.
Choosing the double-well parameters ``(m, \alpha, \beta) = (1, -1, 1)`` gives

```math
H(q, p) = \frac{1}{2} p^2 - \frac{1}{2} q^2 + \frac{1}{4} q^4 ,
```

with stable potential minima at ``(q, p) = (\pm 1, 0)`` (``H = -\frac{1}{4}``), an unstable
hyperbolic saddle at ``(0, 0)`` (``H = 0``), and the figure-eight homoclinic separatrix
``p = \pm q\sqrt{1 - q^2 / 2}``.

With linear damping ``\delta`` and harmonic forcing ``\gamma \sin(\omega t)``,
`DuffingOscillator.odeproblem` defines the first-order ODE

```math
\begin{aligned}
\dot{q} &= \frac{p}{m} , \\
\dot{p} &= -\alpha q - \beta q^3 - \delta p + \gamma \sin(\omega t) .
\end{aligned}
```

Setting ``\delta = 0.2, \gamma = 0`` yields an autonomous dissipative double-well system whose
trajectories spiral into one of the stable equilibria ``(\pm 1, 0)``, whereas adding periodic
forcing (``\gamma = 0.3, \omega = 1.0``) produces a non-autonomous forced-damped oscillator.

## Identification Setup

Two identification experiments are performed with deterministic seeded RNGs:

1. **Conservative double-well oscillator (`DuffingOscillator.hodeproblem`):** Four trajectories
   spanning intra-well and cross-barrier energies — ``(0.2, 0), (1.6, 0), (-1.5, 0.8), (0, 1.2)``
   — are integrated over ``t \in [0, 6]`` with ``\Delta t = 0.05`` via `Gauss(2)` (``484``
   samples total) and corrupted with additive Gaussian derivative noise ``\eta = 0.35``.
   [`HamiltonianSINDy`](@ref)`(hamiltonian_basis(polyorder = 4); λ = 0.05)` (``14`` scalar
   candidates) is compared against classical [`SINDy`](@ref)`(CompoundBasis(polyorder = 3); λ = 0.05)`
   (``10`` terms per component, ``20`` parameters) on the identical noisy dataset.
2. **Damped autonomous double-well oscillator (`DuffingOscillator.odeproblem`):** A trajectory
   from ``(1.8, 0.5)`` with ``\delta = 0.2, \gamma = 0`` over ``t \in [0, 30]`` at
   ``\Delta t = 0.02`` (``1501`` samples) is identified via [`SINDy`](@ref) on clean `SINDyData`
   and on noisy observations (``\eta = 0.02``) via [`WeakData`](@ref) with
   `WeakTestBasis(order = 4, nsubdomains = 150, points_per_subdomain = 31)`. For reference, a
   harmonically forced damped trajectory (``\gamma = 0.3, \omega = 1.0``) is also integrated to
   contrast autonomous dissipation with non-autonomous forced dynamics.

## Quantitative Results

### Conservative Double-Well Recovery: `HamiltonianSINDy` versus Classical `SINDy`

```@example duffing
using CairoMakie
using GeometricEquations: HODEProblem, ODEProblem
using GeometricIntegrators: Gauss, ImplicitMidpoint, RK4, integrate
using GeometricProblems: DuffingOscillator
using Random
using SparseIdentification

include(joinpath(pkgdir(SparseIdentification), "docs", "plot_helpers.jl"))

params_c = (m = 1.0, α = -1.0, β = 1.0)
ics_c = [([0.2], [0.0]), ([1.6], [0.0]), ([-1.5], [0.8]), ([0.0], [1.2])]

Z_cols = Vector{Vector{Float64}}()
dZ_cols = Vector{Vector{Float64}}()
for (q0_i, p0_i) in ics_c
    sol_i = integrate(DuffingOscillator.hodeproblem(q0_i, p0_i;
        timespan = (0.0, 6.0), timestep = 0.05, parameters = params_c), Gauss(2))
    sd_i = SINDyData(sol_i)
    for j in 1:nsamples(sd_i)
        push!(Z_cols, sd_i.x[j])
        push!(dZ_cols, sd_i.ẋ[j])
    end
end
Z_c = reduce(hcat, Z_cols)
dZ_c = reduce(hcat, dZ_cols)
dZ_c_noisy = dZ_c .+ 0.35 .* randn(MersenneTwister(901), size(dZ_c))

res_h = identify(SINDyData(Z_c, dZ_c_noisy),
    HamiltonianSINDy(hamiltonian_basis(polyorder = 4); λ = 0.05))
res_s = identify(SINDyData(Z_c, dZ_c_noisy),
    SINDy(CompoundBasis(polyorder = 3); λ = 0.05))

(
    nsamples = size(Z_c, 2),
    hamiltonian_sindy = (nterms = nterms(res_h), H = equations(res_h)),
    classical_sindy = (nterms = nterms(res_s), eqs = equations(res_s))
)
```

Under ``\eta = 0.35`` derivative noise, [`HamiltonianSINDy`](@ref) recovers the exact three-term
quartic Hamiltonian ``H_{\mathrm{id}}(q, p) \approx 0.4958\,p^2 - 0.5040\,q^2 + 0.2489\,q^4``
with zero spurious monomials. Classical [`SINDy`](@ref) retains two spurious non-conservative
damping/anti-damping terms in ``\dot{p}`` (``-0.0674\,p + 0.0520\,p^3``), destroying Hamiltonian
structure.

```@example duffing
# Long-time rollout on a held-out cross-well orbit (q₀ = 1.45, p₀ = 0.35, H₀ > 0)
q0_t, p0_t = [1.45], [0.35]
tspan_c = (0.0, 60.0)
dt_c = 0.02

sol_c_ref = integrate(DuffingOscillator.hodeproblem(q0_t, p0_t;
    timespan = tspan_c, timestep = dt_c, parameters = params_c), ImplicitMidpoint())
sol_c_h = integrate(HODEProblem(res_h, tspan_c, dt_c, q0_t, p0_t), ImplicitMidpoint())
sol_c_s = integrate(ODEProblem(res_s, tspan_c, dt_c, vcat(q0_t, p0_t)), RK4())

idx_c = collect(eachindex(sol_c_ref.q))
ts_c = Float64[sol_c_ref.t[n] for n in idx_c]

H_true(q, p) = DuffingOscillator.hamiltonian(0.0, q, p, params_c)
a_h = (a = parameters(res_h),)
H_id(q, p) = res_h.hamiltonian.H(0.0, q, p, a_h)

H0_c = H_true(q0_t, p0_t)
Hid0_c = H_id(q0_t, p0_t)

dH_ref = [max(abs(H_true(collect(sol_c_ref.q[n]), collect(sol_c_ref.p[n])) - H0_c), 1e-16) for n in idx_c]
dH_h = [max(abs(H_true(collect(sol_c_h.q[n]), collect(sol_c_h.p[n])) - H0_c), 1e-16) for n in idx_c]
dHid_h = [max(abs(H_id(collect(sol_c_h.q[n]), collect(sol_c_h.p[n])) - Hid0_c), 1e-16) for n in idx_c]
dH_s = [max(abs(H_true([sol_c_s.q[n][1]], [sol_c_s.q[n][2]]) - H0_c), 1e-16) for n in idx_c]

apply_monograph_theme!()
fig_c = Figure(size = (940, 420))

# Panel (a): Double-well Hamiltonian contours and phase orbits
qg = range(-1.8, 1.8; length = 140)
pg = range(-1.4, 1.4; length = 140)
H_grid = [H_true([q], [p]) for q in qg, p in pg]

ax_ph = Axis(fig_c[1, 1];
    xlabel = L"Position $q$",
    ylabel = L"Momentum $p$",
    title = "(a) Conservative double-well contours and orbits")
contour!(ax_ph, collect(qg), collect(pg), H_grid;
    levels = [-0.15, 0.0, 0.35], color = (MONOGRAPH_PALETTE.grey, 0.5), linewidth = 1.1)
lines!(ax_ph, [sol_c_s.q[n][1] for n in idx_c], [sol_c_s.q[n][2] for n in idx_c];
    color = MONOGRAPH_PALETTE.vermilion, linewidth = 1.3, label = "Classical SINDy (5 terms)")
lines!(ax_ph, [sol_c_ref.q[n][1] for n in idx_c], [sol_c_ref.p[n][1] for n in idx_c];
    color = MONOGRAPH_PALETTE.black, linewidth = 2.0, label = "Reference")
lines!(ax_ph, [sol_c_h.q[n][1] for n in idx_c], [sol_c_h.p[n][1] for n in idx_c];
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.7,
    label = "HamiltonianSINDy (3 terms)")
Legend(fig_c[2, 1], ax_ph; orientation = :horizontal, nbanks = 2,
    tellheight = true, tellwidth = false)

# Panel (b): Long-time energy error over t ∈ [0, 60]
ax_en = Axis(fig_c[1, 2];
    yscale = log10,
    xlabel = L"Time $t$",
    ylabel = L"$|H(z(t)) - H(z(0))|$",
    title = "(b) Long-time energy conservation")
lines!(ax_en, ts_c, dH_s;
    color = MONOGRAPH_PALETTE.vermilion, linewidth = 1.8, label = "Classical SINDy (true H)")
lines!(ax_en, ts_c, dH_h;
    color = MONOGRAPH_PALETTE.blue, linewidth = 1.7, label = "H-SINDy (true H)")
lines!(ax_en, ts_c, dHid_h;
    color = MONOGRAPH_PALETTE.bluish_green, linestyle = :dash, linewidth = 1.7,
    label = "H-SINDy (identified H)")
lines!(ax_en, ts_c, dH_ref;
    color = MONOGRAPH_PALETTE.black, linestyle = :dot, linewidth = 1.6,
    label = "Reference (ImplicitMidpoint)")
Legend(fig_c[2, 2], ax_en; orientation = :horizontal, nbanks = 2,
    tellheight = true, tellwidth = false)

save_figure("duffing_conservative.png", fig_c)
nothing # hide
```

![Conservative double-well Duffing phase contours, orbits, and long-time energy conservation](duffing_conservative.png)

### Damped Autonomous Identification and Forced-Damped Trajectory

```@example duffing
params_d = (m = 1.0, α = -1.0, β = 1.0, δ = 0.2, γ = 0.0, ω = 0.0)
x0_d = [1.8, 0.5]
tspan_d = (0.0, 30.0)
dt_d = 0.02

sol_d_ref = integrate(DuffingOscillator.odeproblem(x0_d;
    timespan = tspan_d, timestep = dt_d, parameters = params_d), RK4())
idx_d = collect(eachindex(sol_d_ref.q))
ts_d = Float64[sol_d_ref.t[n] for n in idx_d]
X_d = reduce(hcat, [collect(sol_d_ref.q[n]) for n in idx_d])

# Clean and noisy weak identification of the autonomous damped double-well ODE
res_d_clean = identify(SINDyData(sol_d_ref), SINDy(CompoundBasis(polyorder = 3); λ = 0.05))
X_d_noisy = X_d .+ 0.02 .* randn(MersenneTwister(902), size(X_d))
tb_d = WeakTestBasis(order = 4, nsubdomains = 150, points_per_subdomain = 31)
res_d_wk = identify(WeakData(ts_d, X_d_noisy), SINDy(CompoundBasis(polyorder = 3); λ = 0.05);
    test_basis = tb_d)

sol_d_wk = integrate(ODEProblem(res_d_wk, tspan_d, dt_d, x0_d), RK4())

# Forced-damped reference trajectory (γ = 0.3, ω = 1.0, non-autonomous)
params_f = DuffingOscillator.default_ode_parameters()
sol_f = integrate(DuffingOscillator.odeproblem([0.5, 0.0];
    timespan = (0.0, 80.0), timestep = 0.02, parameters = params_f), RK4())
idx_f = collect(eachindex(sol_f.q))

apply_monograph_theme!()
fig_d = Figure(size = (940, 410))

# Panel (a): Autonomous damped spiral into potential well (q = 1, p = 0)
ax_da = Axis(fig_d[1, 1];
    xlabel = L"Position $q$",
    ylabel = L"Momentum $p$",
    title = "(a) Damped autonomous Duffing (δ = 0.2, γ = 0)")
scatter!(ax_da, vec(X_d_noisy[1, 1:5:end]), vec(X_d_noisy[2, 1:5:end]);
    color = (MONOGRAPH_PALETTE.grey, 0.3), markersize = 4, label = "Noisy observations (η = 0.02)")
lines!(ax_da, [sol_d_ref.q[n][1] for n in idx_d], [sol_d_ref.q[n][2] for n in idx_d];
    color = MONOGRAPH_PALETTE.black, linewidth = 2.2, label = "Reference")
lines!(ax_da, [sol_d_wk.q[n][1] for n in idx_d], [sol_d_wk.q[n][2] for n in idx_d];
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.7,
    label = "Weak SINDy (4 terms)")
scatter!(ax_da, [-1.0, 1.0], [0.0, 0.0];
    color = MONOGRAPH_PALETTE.bluish_green, marker = :star5, markersize = 11,
    label = "Stable wells (±1, 0)")
Legend(fig_d[2, 1], ax_da; orientation = :horizontal, nbanks = 2,
    tellheight = true, tellwidth = false)

# Panel (b): Forced-damped double-well trajectory (δ = 0.2, γ = 0.3, ω = 1.0)
ax_df = Axis(fig_d[1, 2];
    xlabel = L"Position $q$",
    ylabel = L"Momentum $p$",
    title = "(b) Forced-damped trajectory (δ = 0.2, γ = 0.3, ω = 1)")
lines!(ax_df, [sol_f.q[n][1] for n in idx_f], [sol_f.q[n][2] for n in idx_f];
    color = MONOGRAPH_PALETTE.vermilion, linewidth = 1.2,
    label = "Non-autonomous forced orbit (t ∈ [0, 80])")
scatter!(ax_df, [-1.0, 1.0], [0.0, 0.0];
    color = MONOGRAPH_PALETTE.bluish_green, marker = :star5, markersize = 11,
    label = "Unforced well minima (±1, 0)")
Legend(fig_d[2, 2], ax_df; orientation = :horizontal, nbanks = 2,
    tellheight = true, tellwidth = false)

save_figure("duffing_damped.png", fig_d)

(
    damped_clean = (nterms = nterms(res_d_clean), eqs = equations(res_d_clean)),
    damped_weak = (nterms = nterms(res_d_wk), eqs = equations(res_d_wk))
)
```

![Autonomous damped double-well identification and forced-damped Duffing trajectory](duffing_damped.png)

## Discussion

1. **Structural protection against spurious dissipation near a double-well barrier.** In the
   conservative double-well Duffing oscillator, classical [`SINDy`](@ref) retains spurious odd
   momentum terms ``-0.067\,p + 0.052\,p^3`` under ``\eta = 0.35`` derivative noise. Because the
   linear damping term removes energy at moderate velocities, the classical SINDy trajectory loses
   energy monotonically and falls across the homoclinic barrier ``H = 0`` into a single potential
   well (visible in panel (a) of the conservative figure), whereas [`HamiltonianSINDy`](@ref)
   closely preserves the closed cross-well orbit without secular energy drift, with
   `ImplicitMidpoint()` keeping ``|\Delta H_{\mathrm{id}}(t)| \lesssim 10^{-4}`` across
   ``t \in [0, 60]``.
2. **Damped autonomous recovery with `WeakData`.** When physical dissipation (``\delta = 0.2``)
   is present, [`SINDy`](@ref) with [`WeakData`](@ref) recovers all four autonomous terms
   ``(\dot{q} = p,\; \dot{p} = q - q^3 - 0.2 p)`` accurately from noisy observations, capturing
   both the cross-barrier loop and the damped spiral into the right-hand well ``(+1, 0)``.
3. **Autonomous versus forced-damped scope.** The forced Duffing oscillator
   (``\gamma = 0.3, \omega = 1.0``) is explicitly time-dependent (``\gamma \sin(\omega t)``);
   discovering non-autonomous forcing requires either augmenting the state with time/phase
   coordinates ``(\cos \omega t, \sin \omega t)`` or supplying the forcing as an external control
   input.
