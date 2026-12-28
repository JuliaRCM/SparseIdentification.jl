```@meta
CurrentModule = SparseIdentification
```

# Nonlinear Oscillator

## Problem Statement

The two-degree-of-freedom nonlinear oscillator is the first canonical Hamiltonian benchmark of
[Khan2023](@ref). Its Hamiltonian combines quadratic kinetic energy with trigonometric potential
energy, requiring a mixed polynomial–trigonometric library rather than a pure monomial expansion.
This benchmark compares all three [`HamiltonianSINDy`](@ref) data formulations—linear
vector-field regression ([`SINDyData`](@ref)), Galerkin weak-form regression ([`WeakData`](@ref)),
and converged symplectic flow-map matching ([`TrajectoryData`](@ref) with
[`ImplicitMidpointStep`](@ref) and [`Gauss2Step`](@ref))—against unconstrained classical
[`SINDy`](@ref) on noisy data, Hamiltonian reconstruction accuracy, phase-space orbits, and
long-time energy conservation.

## Mathematical Formulation

On canonical phase space ``z = (q_1, q_2, p_1, p_2)^\top \in \mathbb{R}^4`` with canonical
symplectic matrix ``J = \begin{pmatrix} 0 & I_2 \\ -I_2 & 0 \end{pmatrix}``, the scalar
Hamiltonian is

```math
H(q, p) = \frac{1}{2} p_1^2 + \frac{1}{2} p_2^2 + \cos(q_1) + \cos(q_2).
```

The canonical equations ``\dot{z} = J \nabla H(z)`` are

```math
\dot{q}_1 = p_1, \qquad \dot{q}_2 = p_2, \qquad
\dot{p}_1 = \sin(q_1), \qquad \dot{p}_2 = \sin(q_2).
```

Because ``\dot{p}_i = -\partial H / \partial q_i = \sin(q_i)`` enters with a positive sign, the
origin ``(q_1, q_2) = (0, 0)`` is a hyperbolic equilibrium and ``(q_1, q_2) = (\pm \pi, \pm \pi)``
are elliptic centres.

!!! warning "Correction to Equation (4.2) of Khan (2023)"
    Equation (4.2) of [Khan2023](@ref) prints this Hamiltonian as
    ``H = \frac{1}{2}p_1^2 + \frac{1}{2}p_1^2 + \cos(q_1) + \cos(q_2)``, repeating
    ``\frac{1}{2}p_1^2`` and omitting ``p_2`` entirely. With that misprint,
    ``\dot{q}_2 = \partial H / \partial p_2 = 0``, freezing the second degree of freedom.
    `scripts/verify_thesis_examples.jl` verifies the intended form
    ``\frac{1}{2}p_1^2 + \frac{1}{2}p_2^2 + \cos(q_1) + \cos(q_2)`` used here.

## Identification Setup

The Hamiltonian library `hamiltonian_basis(polyorder = 2, trigonometric = 1)` holds ``22``
constant-free scalar basis functions in four variables (``14`` linear/quadratic monomials plus
``\sin`` and ``\cos`` at wavenumber ``1`` for each coordinate). Classical [`SINDy`](@ref) uses
the corresponding `CompoundBasis(polyorder = 2, trigonometric = 1)` (``23`` terms per equation,
``92`` parameters in total). Four identification pathways are run with seeded random number
generators:

1. **Linear vector-field `HamiltonianSINDy` (`SINDyData`):** ``N = 250`` states drawn from
   ``\mathcal{N}(0, 4 I_4)`` with additive Gaussian derivative noise ``\eta = 0.15`` at
   ``\lambda = 0.04``.
2. **Classical `SINDy` (`SINDyData`):** the identical noisy dataset and threshold
   ``\lambda = 0.04``.
3. **Weak `HamiltonianSINDy` (`WeakData`):** a reference `Gauss(2)` trajectory integrated from
   ``q_0 = (0.6, -1.1)^\top``, ``p_0 = (0.8, 0.5)^\top`` over ``t \in [0, 20]`` with
   ``\Delta t = 0.05``, corrupted by state measurement noise ``\eta = 0.005``, identified with
   `WeakTestBasis(order = 4, nsubdomains = 80, points_per_subdomain = 25)` at ``\lambda = 0.05``.
4. **Symplectic flow-map `HamiltonianSINDy` (`TrajectoryData`):** ``60`` random one-step state
   pairs integrated with `Gauss(2)` at step size ``\Delta t_{\mathrm{fm}} = 0.1``, identified with
   both [`ImplicitMidpointStep`](@ref) (order 2) and [`Gauss2Step`](@ref) (order 4) at
   ``\lambda = 0.05``.

## Quantitative Results

### Linear Vector-Field, Weak, and Symplectic Flow-Map Recovery

```@example nlosc
using CairoMakie
using GeometricEquations: HODEProblem, ODEProblem
using GeometricIntegrators: Gauss, ImplicitMidpoint, RK4, integrate
using Random
using SparseIdentification

include(joinpath(pkgdir(SparseIdentification), "docs", "src", "plot_helpers.jl"))

H_true(q, p) = 0.5 * (p[1]^2 + p[2]^2) + cos(q[1]) + cos(q[2])
H_nl(t, q, p, params) = H_true(q, p)
v_nl!(v, t, q, p, params) = (v[1] = p[1]; v[2] = p[2]; v)
f_nl!(f, t, q, p, params) = (f[1] = sin(q[1]); f[2] = sin(q[2]); f)

hbasis = hamiltonian_basis(polyorder = 2, trigonometric = 1)
sbasis = CompoundBasis(polyorder = 2, trigonometric = 1)

# 1. Noisy vector-field comparison: HamiltonianSINDy vs classical SINDy
rng_vf = MersenneTwister(610)
Z_vf = 2.0 .* randn(rng_vf, 4, 250)
dZ_vf = reduce(hcat, [[z[3], z[4], sin(z[1]), sin(z[2])] for z in eachcol(Z_vf)])
dZ_noisy = dZ_vf .+ 0.15 .* randn(rng_vf, size(dZ_vf))

res_h_vf = identify(SINDyData(Z_vf, dZ_noisy), HamiltonianSINDy(hbasis; λ = 0.04))
res_s_vf = identify(SINDyData(Z_vf, dZ_noisy), SINDy(sbasis; λ = 0.04))

# 2. Weak Hamiltonian SINDy on a noisy trajectory
q0 = [0.6, -1.1]
p0 = [0.8, 0.5]
sol_train = integrate(HODEProblem(v_nl!, f_nl!, H_nl, (0.0, 20.0), 0.05, q0, p0), Gauss(2))
idx_tr = collect(eachindex(sol_train.q))
ts_tr = Float64[sol_train.t[n] for n in idx_tr]
Z_tr = reduce(hcat, [vcat(collect(sol_train.q[n]), collect(sol_train.p[n])) for n in idx_tr])
Z_tr_noisy = Z_tr .+ 0.005 .* randn(MersenneTwister(602), size(Z_tr))

tb = WeakTestBasis(order = 4, nsubdomains = 80, points_per_subdomain = 25)
res_h_wk = identify(WeakData(ts_tr, Z_tr_noisy), HamiltonianSINDy(hbasis; λ = 0.05); test_basis = tb)

# 3. Symplectic flow-map matching: ImplicitMidpointStep (order 2) vs Gauss2Step (order 4)
Δt_fm = 0.1
rng_fm = MersenneTwister(603)
xs_fm = Vector{Vector{Float64}}(undef, 60)
ys_fm = Vector{Vector{Float64}}(undef, 60)
for j in 1:60
    z_j = 2.0 .* randn(rng_fm, 4)
    s_j = integrate(HODEProblem(v_nl!, f_nl!, H_nl, (0.0, Δt_fm), Δt_fm, z_j[1:2], z_j[3:4]), Gauss(2))
    xs_fm[j] = z_j
    ys_fm[j] = vcat(collect(s_j.q[end]), collect(s_j.p[end]))
end
td = TrajectoryData(xs_fm, ys_fm, Δt_fm)

res_h_im = identify(td, HamiltonianSINDy(hbasis; λ = 0.05, integrator_timestep = Δt_fm,
    stepper = ImplicitMidpointStep()))
res_h_g2 = identify(td, HamiltonianSINDy(hbasis; λ = 0.05, integrator_timestep = Δt_fm,
    stepper = Gauss2Step()))

(
    library_size = nterms(hbasis, 4),
    h_vf = (nterms = nterms(res_h_vf), H = equations(res_h_vf)),
    h_weak = (nterms = nterms(res_h_wk), H = equations(res_h_wk)),
    h_midpoint = (nterms = nterms(res_h_im), H = equations(res_h_im)),
    h_gauss2 = (nterms = nterms(res_h_g2), H = equations(res_h_g2)),
    sindy_vf = (nterms = nterms(res_s_vf), eqs = equations(res_s_vf))
)
```

Every [`HamiltonianSINDy`](@ref) formulation recovers the exact four-term Hamiltonian support
(``p_1^2, p_2^2, \cos(q_1), \cos(q_2)``). Because the training pairs are generated by `Gauss(2)`
at the same step size ``\Delta t = 0.1``, comparing the two flow-map steppers illustrates the
matched-integrator property from [Hamiltonian SINDy](@ref): [`Gauss2Step`](@ref) matches the
data-generating discrete map so the modified-Hamiltonian bias cancels identically (recovering all
four coefficients to ``11`` significant digits, limited by solver tolerance), whereas
[`ImplicitMidpointStep`](@ref) exposes the ``\mathcal{O}(\Delta t^2) \approx 2 \times 10^{-3}``
mismatch between the second- and fourth-order modified Hamiltonians. On the noisy vector-field
dataset, classical [`SINDy`](@ref) retains a small spurious non-Hamiltonian term
``0.042\,\sin(p_1)`` in ``\dot{p}_1``.

### Hamiltonian Error Landscape, Phase Orbits, and Long-Time Energy Drift

```@example nlosc
# Helper for gauge-shifted Hamiltonian evaluation
function eval_H_shifted(res, q, p, q_ref, p_ref)
    a = (a = parameters(res),)
    return res.hamiltonian.H(0.0, q, p, a) - res.hamiltonian.H(0.0, q_ref, p_ref, a)
end

# Figure 1: 2D gauge-shifted Hamiltonian error contour and 1D slice comparison
q_grid = range(-π, π; length = 81)
p_grid = range(-2.5, 2.5; length = 81)
q_ref0 = [0.0, 0.0]
p_ref0 = [0.0, 0.0]
H_ref0 = H_true(q_ref0, p_ref0)

err_2d = [max(abs(eval_H_shifted(res_h_vf, [q1, 0.0], [p1, 0.0], q_ref0, p_ref0) -
                  (H_true([q1, 0.0], [p1, 0.0]) - H_ref0)), 1e-16)
          for q1 in q_grid, p1 in p_grid]

p_slice = [1.0, 0.0]
q_slice_ref = [0.0, 0.0]
H_true_slice = [H_true([q1, 0.0], p_slice) - H_true(q_slice_ref, p_slice) for q1 in q_grid]

slice_err(res) = [max(abs(eval_H_shifted(res, [q1, 0.0], p_slice, q_slice_ref, p_slice) - ht), 1e-16)
                  for (q1, ht) in zip(q_grid, H_true_slice)]

apply_monograph_theme!()
fig_H = Figure(size = (900, 360))

ax_hm = Axis(fig_H[1, 1];
    xlabel = L"$q_1$",
    ylabel = L"$p_1$",
    title = "(a) Hamiltonian error log₁₀|ΔH| (noisy VF)")
hm = contourf!(ax_hm, collect(q_grid), collect(p_grid), log10.(err_2d);
    levels = range(-4.5, -1.5; length = 13), colormap = :viridis, extendlow = :auto, extendhigh = :auto)
Colorbar(fig_H[1, 2], hm; label = L"$\log_{10}|\Delta H|$")

ax_sl = Axis(fig_H[1, 3];
    yscale = log10,
    xlabel = L"$q_1$ ($z = (q_1, 0, 1, 0)$, $z_0 = (0, 0, 1, 0)$)",
    ylabel = L"$|[H_{\mathrm{id}}(z) - H_{\mathrm{id}}(z_0)] - [H_{\mathrm{true}}(z) - H_{\mathrm{true}}(z_0)]|$",
    title = "(b) Gauge-shifted 1D slice error")
lines!(ax_sl, collect(q_grid), slice_err(res_h_vf);
    color = MONOGRAPH_PALETTE.vermilion, linewidth = 1.8, label = "Linear VF (noisy)")
lines!(ax_sl, collect(q_grid), slice_err(res_h_im);
    color = MONOGRAPH_PALETTE.orange, linestyle = :dash, linewidth = 1.8, label = "ImplicitMidpointStep")
lines!(ax_sl, collect(q_grid), slice_err(res_h_wk);
    color = MONOGRAPH_PALETTE.bluish_green, linestyle = :dot, linewidth = 2.0, label = "Weak H-SINDy (noisy)")
lines!(ax_sl, collect(q_grid), slice_err(res_h_g2);
    color = MONOGRAPH_PALETTE.blue, linewidth = 1.8, label = "Gauss2Step")
axislegend(ax_sl; position = :rb)

save_figure("nonlinear_oscillator_hamiltonian.png", fig_H)

# Figure 2: Long-time phase orbits and true energy drift over t ∈ [0, 60]
tspan = (0.0, 60.0)
Δt_long = 0.05
z0 = vcat(q0, p0)

sol_ref = integrate(HODEProblem(v_nl!, f_nl!, H_nl, tspan, Δt_long, q0, p0), ImplicitMidpoint())
sol_h_vf = integrate(HODEProblem(res_h_vf, tspan, Δt_long, q0, p0), ImplicitMidpoint())
sol_h_wk = integrate(HODEProblem(res_h_wk, tspan, Δt_long, q0, p0), ImplicitMidpoint())
sol_h_g2 = integrate(HODEProblem(res_h_g2, tspan, Δt_long, q0, p0), ImplicitMidpoint())
sol_s_vf = integrate(ODEProblem(res_s_vf, tspan, Δt_long, z0), RK4())

idx_l = collect(eachindex(sol_ref.q))
ts_l = Float64[sol_ref.t[n] for n in idx_l]
H0 = H_true(q0, p0)

dH_ref = [max(abs(H_true(collect(sol_ref.q[n]), collect(sol_ref.p[n])) - H0), 1e-16) for n in idx_l]
dH_h_vf = [max(abs(H_true(collect(sol_h_vf.q[n]), collect(sol_h_vf.p[n])) - H0), 1e-16) for n in idx_l]
dH_h_wk = [max(abs(H_true(collect(sol_h_wk.q[n]), collect(sol_h_wk.p[n])) - H0), 1e-16) for n in idx_l]
dH_h_g2 = [max(abs(H_true(collect(sol_h_g2.q[n]), collect(sol_h_g2.p[n])) - H0), 1e-16) for n in idx_l]
dH_s_vf = [max(abs(H_true(collect(sol_s_vf.q[n])[1:2], collect(sol_s_vf.q[n])[3:4]) - H0), 1e-16) for n in idx_l]

fig_dyn = Figure(size = (900, 360))

ax_ph = Axis(fig_dyn[1, 1];
    xlabel = L"$q_1$",
    ylabel = L"$p_1$",
    title = "(a) Phase-space orbit (t ∈ [0, 60])")
lines!(ax_ph, [sol_s_vf.q[n][1] for n in idx_l], [sol_s_vf.q[n][3] for n in idx_l];
    color = MONOGRAPH_PALETTE.vermilion, linewidth = 1.1, label = "Classical SINDy")
lines!(ax_ph, [sol_ref.q[n][1] for n in idx_l], [sol_ref.p[n][1] for n in idx_l];
    color = MONOGRAPH_PALETTE.black, linewidth = 2.0, label = "Reference")
lines!(ax_ph, [sol_h_vf.q[n][1] for n in idx_l], [sol_h_vf.p[n][1] for n in idx_l];
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.6, label = "HamiltonianSINDy (VF)")
axislegend(ax_ph; position = :rb)

ax_en = Axis(fig_dyn[1, 2];
    yscale = log10,
    xlabel = L"Time $t$",
    ylabel = L"$|H_{\mathrm{true}}(z(t)) - H_{\mathrm{true}}(z(0))|$",
    title = "(b) Long-time energy error")
lines!(ax_en, ts_l, dH_s_vf;
    color = MONOGRAPH_PALETTE.vermilion, linewidth = 1.8, label = "Classical SINDy (noisy)")
lines!(ax_en, ts_l, dH_h_vf;
    color = MONOGRAPH_PALETTE.blue, linewidth = 1.6, label = "H-SINDy linear VF (noisy)")
lines!(ax_en, ts_l, dH_h_wk;
    color = MONOGRAPH_PALETTE.bluish_green, linewidth = 1.6, label = "H-SINDy Weak (noisy)")
lines!(ax_en, ts_l, dH_h_g2;
    color = MONOGRAPH_PALETTE.orange, linestyle = :dash, linewidth = 1.6, label = "H-SINDy Gauss2Step")
lines!(ax_en, ts_l, dH_ref;
    color = MONOGRAPH_PALETTE.black, linestyle = :dot, linewidth = 1.6, label = "Reference (ImplicitMidpoint)")
axislegend(ax_en; position = :rb, nbanks = 1)

save_figure("nonlinear_oscillator_dynamics.png", fig_dyn)
nothing # hide
```

![Gauge-shifted 2D Hamiltonian error contour and 1D slice errors across HamiltonianSINDy formulations](nonlinear_oscillator_hamiltonian.png)

![Long-time phase orbits and true energy error comparing HamiltonianSINDy and classical SINDy](nonlinear_oscillator_dynamics.png)

## Discussion

1. **Structure preservation conserves the learned Hamiltonian.** On the noisy vector-field
   dataset, classical [`SINDy`](@ref) fits each state equation independently and retains a single
   small non-Hamiltonian term ``+0.042\,\sin(p_1)`` in ``\dot{p}_1``. Over ``t \in [0, 60]``, that
   non-conservative perturbation pumps energy secularly into the first degree of freedom, driving
   the phase-space orbit away from the rotating reference orbit (closed on the cylinder
   ``\mathbb{S}^1 \times \mathbb{R}``) and raising the true-energy error to ``> 3``. Every
   [`HamiltonianSINDy`](@ref) model defines a strictly symplectic vector field
   ``J \nabla H_{\mathrm{id}}`` by construction, so symplectic integration with
   `ImplicitMidpoint()` preserves the identified Hamiltonian ``H_{\mathrm{id}}`` (up to bounded
   modified-Hamiltonian oscillations) and prevents numerical energy drift of the learned model.
   Symplectic structure alone does not guarantee bounded error in the *true* energy for an
   arbitrary representable ``H_{\mathrm{id}}``, but in this experiment the fitted models exhibit
   bounded, oscillatory true-energy error across the observed interval ``t \in [0, 60]``.
2. **Matched-integrator cancellation versus stepper-order mismatch.** Because the
   [`TrajectoryData`](@ref) pairs are generated with `Gauss(2)` at the same step size
   ``\Delta t = 0.1``, identifying them with [`Gauss2Step`](@ref) achieves the matched-integrator
   modified-Hamiltonian cancellation analysed in [Hamiltonian SINDy](@ref), reducing the 1D slice
   error to the solver-tolerance floor (``\sim 10^{-11}``). Identifying the same pairs with
   [`ImplicitMidpointStep`](@ref) exposes the ``\mathcal{O}(\Delta t^2) \sim 10^{-3}`` mismatch
   between the second- and fourth-order modified Hamiltonians; on exact continuous-flow data, by
   contrast, [`Gauss2Step`](@ref) exhibits an ``\mathcal{O}((\Delta t / n_{\mathrm{sub}})^4)``
   truncation bias rather than exact cancellation.
3. **Mixed libraries require explicit representability.** Neither a pure polynomial basis nor a
   pure trigonometric basis spans ``H``. Combining both via `hamiltonian_basis(polyorder = 2,
   trigonometric = 1)` keeps the library compact (``22`` scalar functions) and well conditioned.
