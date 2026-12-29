```@meta
CurrentModule = SparseIdentification
```

# Gravitational Kepler Problem

## Problem Statement

The planar gravitational two-body (Kepler) problem is benchmark K7 of [Khan2023](@ref). Its
singular central potential ``V(r) = -\mu / r`` produces eccentric closed ellipses that conserve
energy, orbital angular momentum, and the Laplace–Runge–Lenz vector. Because the gravitational
potential is non-polynomial in Cartesian coordinates ``(q_1, q_2)``, identifying it requires a
custom radial feature library with strong scale separation across inverse powers ``r^{-1}``,
``r^{-2}``, and ``r^{-3}`` near perihelion. This benchmark constructs a parameterless
`AbstractNeuralNetworks.Chain` combining quadratic monomials with radial inverse powers,
demonstrates column-normalised [`HamiltonianSINDy`](@ref) (`normalize_columns = true`), and
compares orbit fidelity, potential recovery, energy conservation, and angular momentum conservation
against classical [`SINDy`](@ref) using `GeometricProblems.KeplerProblem`.

## Mathematical Formulation

On canonical phase space ``z = (q_1, q_2, p_1, p_2)^\top \in \mathbb{R}^4`` with radial distance
``r = \|q\|_2 = \sqrt{q_1^2 + q_2^2}``, `GeometricProblems.KeplerProblem` defines the Hamiltonian

```math
H(q, p) = \frac{1}{2m}\bigl(p_1^2 + p_2^2\bigr) - \frac{\mu}{\sqrt{q_1^2 + q_2^2}} ,
```

with default reduced mass ``m = 1`` and gravitational parameter ``\mu = 1``. The canonical
equations ``\dot{z} = J \nabla H(z)`` are

```math
\dot{q}_1 = \frac{p_1}{m}, \qquad \dot{q}_2 = \frac{p_2}{m}, \qquad
\dot{p}_1 = -\mu \frac{q_1}{r^3}, \qquad \dot{p}_2 = -\mu \frac{q_2}{r^3} .
```

The default initial condition places the body at perihelion of an eccentric ellipse with
eccentricity ``e = 0.6`` and semi-major axis ``a = 1``:

```math
q_0 = (1 - e,\; 0) = (0.4,\; 0.0) , \qquad
p_0 = \left(0,\; \sqrt{\frac{1 + e}{1 - e}}\right) = (0.0,\; 2.0) ,
```

giving total energy ``H_0 = -0.5``, orbital angular momentum
``L_0 = q_1 p_2 - q_2 p_1 = 0.8``, Laplace–Runge–Lenz vector ``A_0 = (0.6, 0)``, and orbital
period ``T = 2\pi``. Along this orbit, ``r`` varies by a factor of four from perihelion
``r_{\min} = 0.4`` to aphelion ``r_{\max} = 1.6``, causing ``r^{-3}`` to vary by a factor of
``64`` and making column normalisation essential for balanced thresholding.

## Identification Setup

Training snapshots are collected from two Kepler ellipses with distinct orientations and
eccentricities — the default ``e = 0.6`` orbit from ``q_0 = (0.4, 0), p_0 = (0, 2)`` and a
rotated orbit from ``q_0 = (0, 0.55), p_0 = (-1.7, 0)`` — integrated over ``t \in [0, 12]`` at
``\Delta t = 0.04`` using `GeometricProblems.KeplerProblem.hodeproblem` and `Gauss(2)` (``602``
samples total), then corrupted by additive Gaussian derivative noise ``\eta = 0.20``. Sampling
two distinct ellipses breaks the exact conic relation ``1/r = (1 + e q_1 / r) / (a(1 - e^2))``
that would otherwise make radial and directional inverse powers collinear on a single orbit.

Two parameterless `AbstractNeuralNetworks.NestedSymbolicChain` libraries are compared under
identical column-normalised thresholding (`normalize_columns = true`, ``\lambda = 4.0``):

1. **[`HamiltonianSINDy`](@ref) scalar library (`17` terms):** `PolynomialLayer(4, 2; include_constant = false)`
   (``14`` linear and quadratic monomials in ``q, p``) concatenated with the radial inverse-power
   subchain ``(r^{-1}, r^{-2}, r^{-3})`` computed from ``r^2 = q_1^2 + q_2^2``.
2. **Classical [`SINDy`](@ref) vector-field library (`13` terms per component, `52` parameters):**
   linear coordinates ``(q_1, q_2, p_1, p_2)``, radial powers ``(r^{-1}, r^{-2}, r^{-3})``, and
   their pairwise products ``(q_1 r^{-k}, q_2 r^{-k})`` for ``k = 1, 2, 3`` formed via
   `ProductLayer`, so the exact inverse-square force ``-q_i / r^3`` is present in the classical
   library as well.

## Quantitative Results

### Column-Normalised Hamiltonian Recovery

```@example kepler
using AbstractNeuralNetworks: Chain, ConcatLayer, DictionaryLayer, FixedLinear,
                              NestedSymbolicChain, PolynomialLayer, ProductLayer
using CairoMakie
using GeometricEquations: HODEProblem, ODEProblem
using GeometricIntegrators: Gauss, RK4, integrate
using GeometricProblems: KeplerProblem
using Random
using SparseIdentification

include(joinpath(pkgdir(SparseIdentification), "docs", "plot_helpers.jl"))

params_kep = KeplerProblem.default_parameters()
ics_train = [([0.4, 0.0], [0.0, 2.0]), ([0.0, 0.55], [-1.7, 0.0])]

Z_cols = Vector{Vector{Float64}}()
dZ_cols = Vector{Vector{Float64}}()
for (q0_i, p0_i) in ics_train
    sol_i = integrate(KeplerProblem.hodeproblem(q0_i, p0_i;
        timespan = (0.0, 12.0), timestep = 0.04, parameters = params_kep), Gauss(2))
    sd_i = SINDyData(sol_i)
    for j in 1:nsamples(sd_i)
        push!(Z_cols, sd_i.x[j])
        push!(dZ_cols, sd_i.ẋ[j])
    end
end
Z_kep = reduce(hcat, Z_cols)
dZ_kep = reduce(hcat, dZ_cols)
dZ_kep_noisy = dZ_kep .+ 0.20 .* randn(MersenneTwister(710), size(dZ_kep))

# Radial subchain mapping (q₁, q₂, p₁, p₂) -> (r⁻¹, r⁻², r⁻³) via r² = q₁² + q₂²
W_q = [1.0 0.0 0.0 0.0; 0.0 1.0 0.0 0.0]
W_r2 = [1.0 1.0]
sq_fn(x) = x^2
inv_r1(s) = s^(-0.5)
inv_r2(s) = inv(s)
inv_r3(s) = s^(-1.5)

r_powers = Chain(
    FixedLinear(W_q),
    DictionaryLayer(2, (sq_fn, sq_fn); channels = (1, 2)),
    FixedLinear(W_r2),
    DictionaryLayer(1, (inv_r1, inv_r2, inv_r3); channels = (1, 1, 1))
)

kep_hchain = NestedSymbolicChain(
    ConcatLayer(PolynomialLayer(4, 2; include_constant = false), r_powers)
)
kep_schain = NestedSymbolicChain(
    ConcatLayer(PolynomialLayer(4, 1; include_constant = false), r_powers),
    ProductLayer(7; pairs = [(1, 5), (2, 5), (1, 6), (2, 6), (1, 7), (2, 7)])
)

# Clean and noisy HamiltonianSINDy vs noisy classical SINDy
res_h_clean = identify(SINDyData(Z_kep, dZ_kep),
    HamiltonianSINDy(kep_hchain; normalize_columns = true, λ = 0.5))
res_h_noisy = identify(SINDyData(Z_kep, dZ_kep_noisy),
    HamiltonianSINDy(kep_hchain; normalize_columns = true, λ = 4.0))
res_s_noisy = identify(SINDyData(Z_kep, dZ_kep_noisy),
    SINDy(kep_schain; normalize_columns = true, λ = 4.0))

(
    h_library = nterms(kep_hchain, 4),
    s_library = nterms(kep_schain, 4),
    h_clean = (nterms = nterms(res_h_clean), H = equations(res_h_clean)),
    h_noisy = (nterms = nterms(res_h_noisy), H = equations(res_h_noisy)),
    s_noisy_nterms = nterms(res_s_noisy)
)
```

On clean data, [`HamiltonianSINDy`](@ref) recovers ``\frac{1}{2}(p_1^2 + p_2^2) - r^{-1}`` to
machine precision (``\sim 10^{-15}``). Under ``\eta = 0.20`` derivative noise, column-normalised
[`HamiltonianSINDy`](@ref) recovers the exact three-term Kepler Hamiltonian and eliminates both
higher inverse powers ``r^{-2}, r^{-3}`` and all ``12`` extraneous linear/quadratic terms.
Classical [`SINDy`](@ref), even when supplied with the exact force terms ``q_i / r^3``, retains
``12`` active terms (including spurious radial forces in ``\dot{q}_1`` and ``\dot{q}_2``) because
each component equation is fitted independently without symplectic gradient coupling.

### Kepler Ellipse, Radial Potential, and Long-Time Invariant Conservation

```@example kepler
q0 = [0.4, 0.0]
p0 = [0.0, 2.0]
tspan = (0.0, 40.0)
dt = 0.01

sol_ref = integrate(KeplerProblem.hodeproblem(q0, p0;
    timespan = tspan, timestep = dt, parameters = params_kep), Gauss(2))
sol_h = integrate(HODEProblem(res_h_noisy, tspan, dt, q0, p0), Gauss(2))
sol_s = integrate(ODEProblem(res_s_noisy, tspan, dt, vcat(q0, p0)), RK4())

idx = collect(eachindex(sol_ref.q))
ts = Float64[sol_ref.t[n] for n in idx]

# Figure 1: Kepler ellipse (q₁, q₂) and radial gravitational potential V(r) = -μ / r
a_h = (a = parameters(res_h_noisy),)
H_id(q, p) = res_h_noisy.hamiltonian.H(0.0, q, p, a_h)

r_grid = range(0.38, 1.75; length = 200)
V_true = [-params_kep.μ / r for r in r_grid]
V_id = [H_id([r, 0.0], [0.0, 0.0]) for r in r_grid]

apply_monograph_theme!()
fig_op = Figure(size = (940, 420))

ax_o = Axis(fig_op[1, 1];
    xlabel = L"$q_1$",
    ylabel = L"$q_2$",
    aspect = DataAspect(),
    limits = ((-1.9, 0.65), (-1.05, 1.05)),
    title = "(a) Eccentric Kepler orbit (e = 0.6, t ∈ [0, 40])")
lines!(ax_o, [sol_s.q[n][1] for n in idx], [sol_s.q[n][2] for n in idx];
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dot, linewidth = 1.9,
    label = "Classical SINDy (escapes)")
lines!(ax_o, [sol_ref.q[n][1] for n in idx], [sol_ref.q[n][2] for n in idx];
    color = MONOGRAPH_PALETTE.black, linewidth = 2.2, label = "Reference ellipse")
lines!(ax_o, [sol_h.q[n][1] for n in idx], [sol_h.q[n][2] for n in idx];
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.6,
    label = "HamiltonianSINDy (3 terms)")
scatter!(ax_o, [0.0], [0.0];
    color = MONOGRAPH_PALETTE.orange, marker = :star5, markersize = 12, label = "Central mass")
Legend(fig_op[2, 1], ax_o; orientation = :horizontal, nbanks = 2,
    tellheight = true, tellwidth = false)

ax_v = Axis(fig_op[1, 2];
    xlabel = L"Radial distance $r = \|q\|_2$",
    ylabel = L"Potential $V(r)$",
    title = "(b) Radial gravitational potential")
lines!(ax_v, collect(r_grid), V_true;
    color = MONOGRAPH_PALETTE.black, linewidth = 2.2, label = L"True $V(r) = -1/r$")
lines!(ax_v, collect(r_grid), V_id;
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.8,
    label = L"Identified $V_{\mathrm{id}}(r)$ (noisy)")
vlines!(ax_v, [0.4, 1.6];
    color = (MONOGRAPH_PALETTE.grey, 0.6), linestyle = :dot, linewidth = 1.3,
    label = "Perihelion / aphelion")
Legend(fig_op[2, 2], ax_v; orientation = :horizontal, nbanks = 2,
    tellheight = true, tellwidth = false)

save_figure("kepler_orbit_potential.png", fig_op)

# Figure 2: Energy conservation |ΔH(t)| and angular momentum conservation |ΔL(t)|
H_true(q, p) = KeplerProblem.hamiltonian(0.0, q, p, params_kep)
L_true(q, p) = KeplerProblem.angular_momentum(0.0, q, p, params_kep)

H0 = H_true(q0, p0)
Hid0 = H_id(q0, p0)
L0 = L_true(q0, p0)

dH_ref = [max(abs(H_true(collect(sol_ref.q[n]), collect(sol_ref.p[n])) - H0), 1e-16) for n in idx]
dH_h = [max(abs(H_true(collect(sol_h.q[n]), collect(sol_h.p[n])) - H0), 1e-16) for n in idx]
dHid_h = [max(abs(H_id(collect(sol_h.q[n]), collect(sol_h.p[n])) - Hid0), 1e-16) for n in idx]
dH_s = [max(abs(H_true(collect(sol_s.q[n])[1:2], collect(sol_s.q[n])[3:4]) - H0), 1e-16) for n in idx]

dL_ref = [max(abs(L_true(collect(sol_ref.q[n]), collect(sol_ref.p[n])) - L0), 1e-16) for n in idx]
dL_h = [max(abs(L_true(collect(sol_h.q[n]), collect(sol_h.p[n])) - L0), 1e-16) for n in idx]
dL_s = [max(abs(L_true(collect(sol_s.q[n])[1:2], collect(sol_s.q[n])[3:4]) - L0), 1e-16) for n in idx]

fig_inv = Figure(size = (940, 410))

ax_e = Axis(fig_inv[1, 1];
    yscale = log10,
    xlabel = L"Time $t$",
    ylabel = L"$|\Delta H(t)|$",
    title = "(a) Energy conservation (t ∈ [0, 40])")
lines!(ax_e, ts, dH_s;
    color = MONOGRAPH_PALETTE.vermilion, linewidth = 1.8, label = "Classical SINDy (true H)")
lines!(ax_e, ts, dH_h;
    color = MONOGRAPH_PALETTE.blue, linewidth = 1.7, label = "H-SINDy (true H)")
lines!(ax_e, ts, dHid_h;
    color = MONOGRAPH_PALETTE.bluish_green, linestyle = :dash, linewidth = 1.7,
    label = "H-SINDy (identified H)")
lines!(ax_e, ts, dH_ref;
    color = MONOGRAPH_PALETTE.black, linestyle = :dot, linewidth = 1.6,
    label = "Reference (Gauss2)")
Legend(fig_inv[2, 1], ax_e; orientation = :horizontal, nbanks = 2,
    tellheight = true, tellwidth = false)

ax_l = Axis(fig_inv[1, 2];
    yscale = log10,
    xlabel = L"Time $t$",
    ylabel = L"$|L(t) - L(0)|$",
    title = "(b) Angular momentum conservation")
lines!(ax_l, ts, dL_s;
    color = MONOGRAPH_PALETTE.vermilion, linewidth = 1.8, label = "Classical SINDy")
lines!(ax_l, ts, dL_h;
    color = MONOGRAPH_PALETTE.blue, linewidth = 1.7, label = "HamiltonianSINDy")
lines!(ax_l, ts, dL_ref;
    color = MONOGRAPH_PALETTE.black, linestyle = :dot, linewidth = 1.6,
    label = "Reference (Gauss2)")
Legend(fig_inv[2, 2], ax_l; orientation = :horizontal, nbanks = 2,
    tellheight = true, tellwidth = false)

save_figure("kepler_invariants.png", fig_inv)
nothing # hide
```

![Kepler eccentric ellipse and radial gravitational potential comparing HamiltonianSINDy and classical SINDy](kepler_orbit_potential.png)

![Long-time energy and angular momentum conservation for the gravitational Kepler problem](kepler_invariants.png)

## Discussion

1. **Column normalisation handles singular inverse-power scaling.** At perihelion ``r = 0.4``, the
   gradient of ``r^{-3}`` has magnitude ``\|\nabla(r^{-3})\| = 3 r^{-4} \approx 117.2`` — a factor
   of ``18.75`` larger than the gradient of ``r^{-1}`` (``\|\nabla(r^{-1})\| = r^{-2} = 6.25``) and
   much larger than the linear momentum gradients.
   Enabling `normalize_columns = true` equalises all ``17`` columns of the Hamiltonian design
   matrix before thresholding, allowing [`HamiltonianSINDy`](@ref) to isolate the exact
   ``r^{-1}`` potential cleanly from ``r^{-2}`` and ``r^{-3}`` distractors.
2. **Symplectic structure keeps the orbit bound.** Under ``\eta = 0.20`` derivative noise,
   classical [`SINDy`](@ref) admits spurious radial perturbations into the kinematic equations
   ``\dot{q}_1, \dot{q}_2``; the trajectory breaks energy conservation within a single revolution
   and escapes the gravitational well entirely (with ``|\Delta L|`` exceeding ``10^2``).
   [`HamiltonianSINDy`](@ref) restricts the search space to canonical flows, so the identified
   body remains tightly bound on a closed orbit with `Gauss(2)` preserving ``H_{\mathrm{id}}`` to
   ``\sim 10^{-8}`` across more than six revolutions.
3. **Kinetic isotropy and angular momentum.** Because the identified potential
   ``V_{\mathrm{id}}(r) = -\hat{\mu}/r`` is strictly central, any residual oscillation in the
   angular momentum ``L(t) = q_1 p_2 - q_2 p_1`` arises solely from the small noise-induced
   anisotropy ``\hat{a}_{p_1^2} \neq \hat{a}_{p_2^2}`` between the two kinetic coefficients,
   staying strictly bounded at ``\sim 10^{-2}`` with zero secular drift (and eliminable
   identically with a single [`LinearConstraints`](@ref) equality ``a_{p_1^2} = a_{p_2^2}`` if
   isotropy is known a priori).
