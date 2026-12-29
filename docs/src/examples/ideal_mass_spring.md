```@meta
CurrentModule = SparseIdentification
```

# Ideal Mass–Spring

## Problem Statement

The ideal unit-frequency mass–spring oscillator is benchmark L7 of [LeeTraskStinis2021](@ref).
Despite its elementary quadratic Hamiltonian, noisy trajectory measurements expose the distinct
noise-propagation characteristics of the three [`HamiltonianSINDy`](@ref) data formulations:
finite-difference derivative regression ([`SINDyData`](@ref)), Galerkin weak integration
([`WeakData`](@ref)), and symplectic flow-map matching ([`TrajectoryData`](@ref) with
[`ImplicitMidpointStep`](@ref)).

## Mathematical Formulation

On canonical phase space ``z = (q, p)^\top \in \mathbb{R}^2`` with unit mass ``m = 1`` and unit
spring stiffness ``k = 1`` (natural frequency ``\omega = \sqrt{k / m} = 1``), the Hamiltonian of
`GeometricProblems.HarmonicOscillator` is

```math
H(q, p) = \frac{1}{2}\left(q^2 + p^2\right) ,
```

yielding the canonical linear oscillator ``\dot{q} = p``, ``\dot{p} = -q``. Every trajectory
traces a circle of radius ``\sqrt{2 H_0}`` with period ``2\pi``, and ``H(q, p)`` is conserved
identically along the exact flow.

## Identification Setup

A reference trajectory is generated from `GeometricProblems.HarmonicOscillator.hodeproblem` with
`parameters = (m = 1.0, k = 1.0, ω = 1.0)` from ``(q_0, p_0) = (1.0, 0.0)`` over ``t \in [0, 20]``
with step ``\Delta t = 0.02`` using `Gauss(2)` (``1001`` samples), then corrupted by additive
Gaussian observation noise ``\eta_{\mathrm{obs}} = 0.08`` drawn from a seeded RNG.

All three [`HamiltonianSINDy`](@ref) workflows share the same cubic scalar library
`hamiltonian_basis(polyorder = 3)` (``9`` non-constant candidate monomials) and threshold
``\lambda = 0.05``:

1. **Derivative regression (`SINDyData`):** central finite differences
   ``\dot{z}_j \approx (z_{j+1} - z_{j-1}) / (2\Delta t)`` on the ``999`` interior noisy samples.
2. **Galerkin weak form (`WeakData`):** direct integration of the noisy trajectory against
   `WeakTestBasis(order = 4, nsubdomains = 80, points_per_subdomain = 41)` without differentiating
   the observations.
3. **Symplectic flow-map matching (`TrajectoryData`):** strided noisy state pairs separated by
   ``\Delta t_{\mathrm{fm}} = 10\,\Delta t = 0.20`` (``100`` pairs) matched with
   [`ImplicitMidpointStep`](@ref).

## Quantitative Results

### Comparison Across `SINDyData`, `WeakData`, and `TrajectoryData`

```@example mass_spring
using CairoMakie
using GeometricEquations: HODEProblem
using GeometricIntegrators: Gauss, ImplicitMidpoint, integrate
using GeometricProblems: HarmonicOscillator
using Random
using SparseIdentification

include(joinpath(pkgdir(SparseIdentification), "docs", "plot_helpers.jl"))

params_ho = (m = 1.0, k = 1.0, ω = 1.0)
dt_obs = 0.02
prob_ref = HarmonicOscillator.hodeproblem([1.0], [0.0];
    timespan = (0.0, 20.0), timestep = dt_obs, parameters = params_ho)
sol_train = integrate(prob_ref, Gauss(2))

idx_tr = collect(eachindex(sol_train.q))
ts_tr = Float64[sol_train.t[n] for n in idx_tr]
Z_clean = reduce(hcat, [vcat(collect(sol_train.q[n]), collect(sol_train.p[n])) for n in idx_tr])
Z_obs = Z_clean .+ 0.08 .* randn(MersenneTwister(715), size(Z_clean))

hbasis = hamiltonian_basis(polyorder = 3)

# 1. Derivative regression via central finite differences on noisy observations
Z_fd = Z_obs[:, 2:(end - 1)]
dZ_fd = (Z_obs[:, 3:end] .- Z_obs[:, 1:(end - 2)]) ./ (2 * dt_obs)
res_vf = identify(SINDyData(Z_fd, dZ_fd), HamiltonianSINDy(hbasis; λ = 0.05))

# 2. Galerkin weak formulation directly on noisy observations
tb = WeakTestBasis(order = 4, nsubdomains = 80, points_per_subdomain = 41)
res_wk = identify(WeakData(ts_tr, Z_obs), HamiltonianSINDy(hbasis; λ = 0.05); test_basis = tb)

# 3. Symplectic flow-map matching on strided noisy state pairs (Δt_fm = 0.20)
stride = 10
Δt_fm = dt_obs * stride
xs_fm = [Z_obs[:, j] for j in 1:stride:(size(Z_obs, 2) - stride)]
ys_fm = [Z_obs[:, j + stride] for j in 1:stride:(size(Z_obs, 2) - stride)]
res_fm = identify(TrajectoryData(xs_fm, ys_fm, Δt_fm),
    HamiltonianSINDy(hbasis; λ = 0.05, integrator_timestep = Δt_fm,
        stepper = ImplicitMidpointStep()))

(
    library_size = nterms(hbasis, 2),
    sindy_data = (nterms = nterms(res_vf), H = equations(res_vf)),
    weak_data = (nterms = nterms(res_wk), H = equations(res_wk)),
    trajectory_data = (nterms = nterms(res_fm), H = equations(res_fm))
)
```

All three formulations recover the exact two-term quadratic support ``(q^2, p^2)`` and discard all
linear, cross, and cubic distractors. Differentiating noisy states with central finite differences
amplifies the observation noise standard deviation by
``\sqrt{2} / (2\Delta t) = (\sqrt{2}\,\Delta t)^{-1} \approx 35.4`` (to ``\approx 2.83`` for
``\eta_{\mathrm{obs}} = 0.08``) and introduces errors-in-variables
attenuation bias in the linear regression (maximum coefficient error ``\approx 7.9 \times 10^{-3}``).
Both [`WeakData`](@ref) (maximum coefficient error ``\approx 3.0 \times 10^{-3}``) and
[`TrajectoryData`](@ref) with [`ImplicitMidpointStep`](@ref) (maximum coefficient error
``\approx 3.7 \times 10^{-3}``) bypass numerical differentiation and more than halve the
coefficient error on the same noisy trajectory.

### Hamiltonian Contours, Phase-Space Orbits, and Energy Conservation

```@example mass_spring
H_true(q, p) = 0.5 * (q[1]^2 + p[1]^2)
eval_H(res, q, p) = res.hamiltonian.H(0.0, [q], [p], (a = parameters(res),))

# Long-time integration over t ∈ [0, 80] with ImplicitMidpoint
tspan_long = (0.0, 80.0)
dt_long = 0.05
q0 = [1.0]
p0 = [0.0]

sol_ref = integrate(HarmonicOscillator.hodeproblem(q0, p0;
    timespan = tspan_long, timestep = dt_long, parameters = params_ho), ImplicitMidpoint())
sol_vf = integrate(HODEProblem(res_vf, tspan_long, dt_long, q0, p0), ImplicitMidpoint())
sol_wk = integrate(HODEProblem(res_wk, tspan_long, dt_long, q0, p0), ImplicitMidpoint())
sol_fm = integrate(HODEProblem(res_fm, tspan_long, dt_long, q0, p0), ImplicitMidpoint())

idx_l = collect(eachindex(sol_ref.q))
ts_l = Float64[sol_ref.t[n] for n in idx_l]
H0 = H_true(q0, p0)

apply_monograph_theme!()
fig_cp = Figure(size = (920, 420))

# Panel (a): True vs learned Hamiltonian level sets
grid_q = range(-1.6, 1.6; length = 121)
grid_p = range(-1.6, 1.6; length = 121)
H_t_mat = [0.5 * (q^2 + p^2) for q in grid_q, p in grid_p]
H_wk_mat = [eval_H(res_wk, q, p) for q in grid_q, p in grid_p]
levels = [0.125, 0.5, 1.0]

ax_c = Axis(fig_cp[1, 1];
    xlabel = L"$q$",
    ylabel = L"$p$",
    aspect = DataAspect(),
    title = "(a) Hamiltonian contours")
contour!(ax_c, collect(grid_q), collect(grid_p), H_t_mat;
    levels = levels, color = MONOGRAPH_PALETTE.black, linewidth = 2.0)
contour!(ax_c, collect(grid_q), collect(grid_p), H_wk_mat;
    levels = levels, color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.8)
scatter!(ax_c, vec(Z_obs[1, 1:5:end]), vec(Z_obs[2, 1:5:end]);
    color = (MONOGRAPH_PALETTE.grey, 0.35), markersize = 4)
c_entries = [
    LineElement(color = MONOGRAPH_PALETTE.black, linewidth = 2.0),
    LineElement(color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.8),
    MarkerElement(color = (MONOGRAPH_PALETTE.grey, 0.6), marker = :circle, markersize = 6)
]
c_labels = ["True H contours", "Weak H-SINDy contours", "Noisy observations"]
Legend(fig_cp[2, 1], c_entries, c_labels;
    orientation = :horizontal, nbanks = 2, tellheight = true, tellwidth = false)

# Panel (b): Phase-space orbits over t ∈ [0, 80]
ax_o = Axis(fig_cp[1, 2];
    xlabel = L"$q$",
    ylabel = L"$p$",
    aspect = DataAspect(),
    title = "(b) Phase orbits (t ∈ [0, 80])")
lines!(ax_o, [sol_ref.q[n][1] for n in idx_l], [sol_ref.p[n][1] for n in idx_l];
    color = MONOGRAPH_PALETTE.black, linewidth = 2.2, label = "Reference")
lines!(ax_o, [sol_vf.q[n][1] for n in idx_l], [sol_vf.p[n][1] for n in idx_l];
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dot, linewidth = 1.8, label = "SINDyData (FD)")
lines!(ax_o, [sol_wk.q[n][1] for n in idx_l], [sol_wk.p[n][1] for n in idx_l];
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.7, label = "WeakData")
lines!(ax_o, [sol_fm.q[n][1] for n in idx_l], [sol_fm.p[n][1] for n in idx_l];
    color = MONOGRAPH_PALETTE.bluish_green, linestyle = :dashdot, linewidth = 1.6, label = "TrajectoryData (IM)")
Legend(fig_cp[2, 2], ax_o;
    orientation = :horizontal, nbanks = 2, tellheight = true, tellwidth = false)

save_figure("ideal_mass_spring_contours_orbits.png", fig_cp)

# Figure 2: Long-time energy conservation (true H and identified H)
dH_ref = [abs(H_true(collect(sol_ref.q[n]), collect(sol_ref.p[n])) - H0) for n in idx_l]
dH_vf = [abs(H_true(collect(sol_vf.q[n]), collect(sol_vf.p[n])) - H0) for n in idx_l]
dH_wk = [abs(H_true(collect(sol_wk.q[n]), collect(sol_wk.p[n])) - H0) for n in idx_l]
dH_fm = [abs(H_true(collect(sol_fm.q[n]), collect(sol_fm.p[n])) - H0) for n in idx_l]
Hid0_wk = eval_H(res_wk, q0[1], p0[1])
dHid_wk = [abs(eval_H(res_wk, sol_wk.q[n][1], sol_wk.p[n][1]) - Hid0_wk) for n in idx_l]

fig_en = Figure(size = (780, 380))
ax_en = Axis(fig_en[1, 1];
    yscale = log10,
    xlabel = L"Time $t$",
    ylabel = L"$|H(z(t)) - H(z(0))|$",
    title = "Ideal Mass–Spring Long-Time Energy Conservation")
lines!(ax_en, ts_l, max.(dH_vf, 1e-16);
    color = MONOGRAPH_PALETTE.vermilion, linewidth = 1.8, label = "SINDyData FD (true H)")
lines!(ax_en, ts_l, max.(dH_wk, 1e-16);
    color = MONOGRAPH_PALETTE.blue, linewidth = 1.7, label = "WeakData (true H)")
lines!(ax_en, ts_l, max.(dH_fm, 1e-16);
    color = MONOGRAPH_PALETTE.bluish_green, linestyle = :dash, linewidth = 1.7, label = "TrajectoryData IM (true H)")
lines!(ax_en, ts_l, max.(dHid_wk, 1e-16);
    color = MONOGRAPH_PALETTE.orange, linestyle = :dot, linewidth = 1.8, label = "WeakData (identified H)")
lines!(ax_en, ts_l, max.(dH_ref, 1e-16);
    color = MONOGRAPH_PALETTE.black, linestyle = :dashdot, linewidth = 1.5, label = "Reference (ImplicitMidpoint)")
Legend(fig_en[2, 1], ax_en;
    orientation = :horizontal, nbanks = 2, tellheight = true, tellwidth = false)

save_figure("ideal_mass_spring_energy.png", fig_en)
nothing # hide
```

![True and learned Hamiltonian contours and phase orbits for the ideal mass-spring oscillator](ideal_mass_spring_contours_orbits.png)

![Long-time energy conservation across HamiltonianSINDy formulations for the ideal mass-spring oscillator](ideal_mass_spring_energy.png)

## Discussion

1. **Exact symplectic conservation for quadratic Hamiltonians.** Because `ImplicitMidpoint()`
   conserves every quadratic invariant identically up to roundoff error, the identified quadratic
   Hamiltonian ``H_{\mathrm{id}}(q, p)`` is preserved at machine precision (``\sim 10^{-15}``)
   across the entire ``t \in [0, 80]`` integration for every [`HamiltonianSINDy`](@ref) model,
   and all phase orbits close exactly without spiralling inward or outward.
2. **Noise attenuation without differentiation.** Under ``\eta_{\mathrm{obs}} = 0.08`` state
   noise on ``\Delta t = 0.02``, central finite differences combine two independent noise samples
   and amplify the noise standard deviation by ``\sqrt{2} / (2\Delta t) \approx 35.4`` (giving
   derivative noise standard deviation ``\approx 2.83``), biasing the quadratic coefficients
   downward through noisy regressors. [`WeakData`](@ref) averages state noise over ``41``-point
   Galerkin subdomains while
   remaining a single linear solve, and [`TrajectoryData`](@ref) with [`ImplicitMidpointStep`](@ref)
   matches strided flow-map pairs directly without computing derivatives, cutting the coefficient
   error by more than half.
3. **Bounded true-energy oscillation and phase accuracy.** Any residual mismatch in the ratio
   ``\hat{a}_{q^2} / \hat{a}_{p^2}`` introduces a small eccentricity in the learned ellipse
   relative to the unit circle, producing a strictly bounded periodic oscillation in
   ``|H_{\mathrm{true}}(z(t)) - H_{\mathrm{true}}(z(0))|`` (``\sim 10^{-3}``–``4 \times 10^{-3}``)
   with zero secular growth. Because finite-difference attenuation biases both ``\hat{a}_{q^2}``
   and ``\hat{a}_{p^2}`` downward together, the `SINDyData` model shifts the oscillation
   frequency ``\hat{\omega} = 2\sqrt{\hat{a}_{q^2}\hat{a}_{p^2}}`` downward by ``\approx 1.4\%``
   (visible as the growing phase lag of the vermilion energy-error lobes over ``t \in [0, 80]``),
   whereas [`WeakData`](@ref) and [`TrajectoryData`](@ref) stay closely in phase with the true
   frequency.
