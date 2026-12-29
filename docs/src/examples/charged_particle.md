```@meta
CurrentModule = SparseIdentification
```

# Charged Particle in Electromagnetic Fields

## Problem Statement

Planar motion of a charged particle in a spatially graded magnetic field and a crossed electric
field is a foundational non-separable Hamiltonian problem in plasma physics [Littlejohn1983](@ref)
and [Morrison1998](@ref). Unlike separable mechanical systems ``H = T(p) + V(q)``, minimal
coupling mixes positions and canonical momenta inside the kinetic energy, producing a fourth-order
non-separable polynomial Hamiltonian in canonical coordinates ``(q, p)``. Rewriting the same
dynamics in physical velocity coordinates ``(q, v)`` simplifies the Hamiltonian to a purely
quadratic-plus-linear energy at the expense of a state-dependent noncanonical Poisson bracket.

This benchmark verifies coordinate consistency between both formulations, performs live sparse
identification with [`CanonicalSymplectic`](@ref) and [`PoissonStructure`](@ref), and compares
learned Hamiltonian slices, gyrating–drifting Larmor orbits, long-time energy conservation, and
canonical momentum conservation.

## Mathematical Formulation

Consider a unit-mass, unit-charge particle moving in the ``(q_1, q_2)`` plane under a uniform
electric field ``\mathbf{E} = E_0 \hat{e}_1`` and a linearly graded magnetic field
``\mathbf{B}(q) = B(q_1)\hat{e}_3 = (B_0 + B_1 q_1)\hat{e}_3``, with physical parameters
``B_0 = 1.2``, ``B_1 = 0.35``, and ``E_0 = 0.20``.

### Canonical Formulation

Choosing the Landau-type vector potential ``\mathbf{A}(q) = (0, A_2(q_1), 0)`` with
``A_2(q_1) = B_0 q_1 + \tfrac{1}{2} B_1 q_1^2`` (so ``\partial A_2 / \partial q_1 = B(q_1)``) and
scalar potential ``\phi(q_1) = -E_0 q_1``, the canonical Hamiltonian on
``z = (q_1, q_2, p_1, p_2)^\top \in \mathbb{R}^4`` is

```math
H(q, p) = \frac{1}{2} p_1^2 + \frac{1}{2}\!\left(p_2 - B_0 q_1 - \frac{1}{2} B_1 q_1^2\right)^2 - E_0 q_1.
```

Expanding the square yields an eight-term degree-4 polynomial that is independent of ``q_2``:

```math
H(q, p) = -E_0 q_1 + \frac{1}{2} B_0^2 q_1^2 - B_0 q_1 p_2 + \frac{1}{2} p_1^2 + \frac{1}{2} p_2^2
          + \frac{1}{2} B_0 B_1 q_1^3 - \frac{1}{2} B_1 q_1^2 p_2 + \frac{1}{8} B_1^2 q_1^4.
```

The canonical equations ``\dot{z} = J \nabla H(z)`` are

```math
\dot{q}_1 = p_1, \qquad
\dot{q}_2 = p_2 - A_2(q_1), \qquad
\dot{p}_1 = \bigl(p_2 - A_2(q_1)\bigr) B(q_1) + E_0, \qquad
\dot{p}_2 = 0.
```

Because ``q_2`` is cyclic (``\partial H / \partial q_2 \equiv 0``), the canonical momentum ``p_2``
is an exact Noether invariant along every trajectory. Physically, the particle executes rapid
Larmor gyration around a guiding centre that drifts along ``q_2`` under the combined
``\mathbf{E} \times \mathbf{B}`` drift (``v_{E\times B} = -E_0 / B``) and grad-``B`` drift
(``v_{\nabla B} \propto +v_\perp^2 B_1 / (2 B^2)``).

### Noncanonical Velocity Formulation

Applying the invertible coordinate map
``w = \Phi(z) = \bigl(q_1,\; q_2,\; p_1,\; p_2 - A_2(q_1)\bigr)^\top = (q_1, q_2, v_1, v_2)^\top``
transforms the Hamiltonian into the three-term quadratic-plus-linear energy

```math
H_{\mathrm{nc}}(w) = \frac{1}{2}\bigl(v_1^2 + v_2^2\bigr) - E_0 q_1,
```

with state-dependent skew-symmetric Poisson matrix

```math
B_{\mathrm{nc}}(w) = \begin{pmatrix} 0 & I_2 \\ -I_2 & \mathcal{B}(q_1) \end{pmatrix}, \qquad
\mathcal{B}(q_1) = \begin{pmatrix} 0 & B(q_1) \\ -B(q_1) & 0 \end{pmatrix},
```

generating the Lorentz equations ``\dot{w} = B_{\mathrm{nc}}(w) \nabla H_{\mathrm{nc}}(w)``:

```math
\dot{q}_1 = v_1, \qquad \dot{q}_2 = v_2, \qquad
\dot{v}_1 = E_0 + B(q_1) v_2, \qquad \dot{v}_2 = -B(q_1) v_1.
```

Since ``\nabla \cdot \mathbf{B} = 0``, ``B_{\mathrm{nc}}(w)`` satisfies the Jacobi identity
identically [MarsdenRatiu1999](@ref), [Morrison1998](@ref).

## Identification Setup

First, an executed consistency check confirms that pushing forward the canonical vector field by
``D\Phi(z)`` matches ``B_{\mathrm{nc}}(\Phi(z)) \nabla H_{\mathrm{nc}}(\Phi(z))`` to machine
precision across random phase-space states. Two identification runs are then performed on
``N = 400`` Gaussian states ``z \sim \mathcal{N}(0, 2.25 I_4)`` (both clean and corrupted by
additive Gaussian derivative noise ``\eta = 0.02``):

1. **Canonical identification ([`CanonicalSymplectic`](@ref)):** `hamiltonian_basis(polyorder = 4)`
   (``69`` candidate monomials in four variables) at ``\lambda = 5 \times 10^{-3}`` (chosen below
   half of the smallest analytical coefficient ``\frac{1}{8} B_1^2 = 0.0153125``).
2. **Noncanonical identification ([`PoissonStructure`](@ref)):** `hamiltonian_basis(polyorder = 2)`
   (``14`` candidate monomials) with `structure = PoissonStructure(B_nc)` at ``\lambda = 0.05``.

Identified canonical models are integrated with `HODEProblem` and symplectic `Gauss(2)`;
identified noncanonical models are integrated with `ODEProblem` and `RK4()` from
``q_0 = (0, 0)^\top``, ``v_0 = (0.6, 0)^\top`` (``p_0 = (0.6, 0)^\top``) over ``t \in [0, 50]``
at ``\Delta t = 0.02``.

## Quantitative Results

### Canonical-versus-Noncanonical Vector-Field Verification

```@example charged
using CairoMakie
using GeometricEquations: HODEProblem, ODEProblem
using GeometricIntegrators: Gauss, RK4, integrate
using Random
using SparseIdentification

include(joinpath(pkgdir(SparseIdentification), "docs", "src", "plot_helpers.jl"))

B0, B1, E0 = 1.2, 0.35, 0.20
B_field(q1) = B0 + B1 * q1
A2(q1) = B0 * q1 + 0.5 * B1 * q1^2

# Canonical Hamiltonian and vector field
H_canon(q, p) = 0.5 * p[1]^2 + 0.5 * (p[2] - A2(q[1]))^2 - E0 * q[1]
H_canon_prob(t, q, p, params) = H_canon(q, p)

function v_canon!(v, t, q, p, params)
    v[1] = p[1]
    v[2] = p[2] - A2(q[1])
    return v
end

function f_canon!(f, t, q, p, params)
    f[1] = (p[2] - A2(q[1])) * B_field(q[1]) + E0
    f[2] = 0.0
    return f
end

# Noncanonical Hamiltonian and state-dependent Poisson structure B_nc(w)
H_nc(w) = 0.5 * (w[3]^2 + w[4]^2) - E0 * w[1]
grad_H_nc(w) = [-E0, 0.0, w[3], w[4]]

function B_nc(w)
    b = B_field(w[1])
    return [0.0  0.0  1.0  0.0;
            0.0  0.0  0.0  1.0;
           -1.0  0.0  0.0    b;
            0.0 -1.0   -b  0.0]
end

# Coordinate transformation Φ(q, p) = (q, v) and its Jacobian DΦ
Φ(z) = [z[1], z[2], z[3], z[4] - A2(z[1])]
function DΦ(z)
    b = B_field(z[1])
    return [1.0  0.0  0.0  0.0;
            0.0  1.0  0.0  0.0;
            0.0  0.0  1.0  0.0;
             -b  0.0  0.0  1.0]
end

# Consistency verification: pushforward of canonical J∇H equals B_nc(Φ(z)) ∇H_nc(Φ(z))
rng_chk = MersenneTwister(800)
max_consistency_err = maximum(1:20) do _
    z = randn(rng_chk, 4)
    v = zeros(2)
    f = zeros(2)
    v_canon!(v, 0.0, z[1:2], z[3:4], nothing)
    f_canon!(f, 0.0, z[1:2], z[3:4], nothing)
    w = Φ(z)
    ẇ_from_canon = DΦ(z) * vcat(v, f)
    ẇ_noncanon = B_nc(w) * grad_H_nc(w)
    maximum(abs, ẇ_from_canon - ẇ_noncanon)
end
@assert max_consistency_err < 1e-13 "Canonical and noncanonical vector fields disagree: $max_consistency_err"
max_consistency_err
```

### Canonical Symplectic and Noncanonical Poisson Identification

```@example charged
rng_data = MersenneTwister(801)
Z_c = 1.5 .* randn(rng_data, 4, 400)
dZ_c = reduce(hcat, [let v = zeros(2); f = zeros(2);
    v_canon!(v, 0.0, z[1:2], z[3:4], nothing);
    f_canon!(f, 0.0, z[1:2], z[3:4], nothing);
    vcat(v, f) end for z in eachcol(Z_c)])
dZ_c_noisy = dZ_c .+ 0.02 .* randn(MersenneTwister(802), size(dZ_c))

W_nc = reduce(hcat, [Φ(z) for z in eachcol(Z_c)])
dW_nc = reduce(hcat, [B_nc(w) * grad_H_nc(w) for w in eachcol(W_nc)])
dW_nc_noisy = dW_nc .+ 0.02 .* randn(MersenneTwister(803), size(dW_nc))

hbasis4 = hamiltonian_basis(polyorder = 4)
hbasis2 = hamiltonian_basis(polyorder = 2)

m_canon = HamiltonianSINDy(hbasis4; λ = 5e-3)
m_poiss = HamiltonianSINDy(hbasis2; λ = 0.05, structure = PoissonStructure(B_nc))

res_c_clean = identify(SINDyData(Z_c, dZ_c), m_canon)
res_c_noisy = identify(SINDyData(Z_c, dZ_c_noisy), m_canon)
res_nc_clean = identify(SINDyData(W_nc, dW_nc), m_poiss)
res_nc_noisy = identify(SINDyData(W_nc, dW_nc_noisy), m_poiss)

(
    canonical_library = nterms(hbasis4, 4),
    canonical_clean_k = nterms(res_c_clean),
    canonical_noisy_k = nterms(res_c_noisy),
    canonical_clean_H = equations(res_c_clean),
    noncanonical_library = nterms(hbasis2, 4),
    noncanonical_clean_k = nterms(res_nc_clean),
    noncanonical_noisy_k = nterms(res_nc_noisy),
    noncanonical_noisy_H = equations(res_nc_noisy)
)
```

Both formulations achieve exact support recovery on clean and noisy (``\eta = 0.02``) data:
canonical [`HamiltonianSINDy`](@ref) selects all ``8`` non-separable degree-4 terms from the
``69``-term library (discarding every ``q_2``-dependent monomial), while noncanonical
[`PoissonStructure`](@ref) selects the ``3`` kinetic-plus-electric terms from a ``14``-term
degree-2 library.

### Hamiltonian Slices, Gyrating–Drifting Orbits, and Invariant Conservation

```@example charged
# Figure 1: Gauge-shifted Hamiltonian slice H(q₁, 0, p₁⁰, p₂⁰) and pointwise slice error
q1_grid = range(-1.5, 1.5; length = 200)
p_sl = [0.6, 0.2]

H_true_sl = [H_canon([q1, 0.0], p_sl) - H_canon([0.0, 0.0], p_sl) for q1 in q1_grid]

a_c = (a = parameters(res_c_noisy),)
Hc_id_fn = res_c_noisy.hamiltonian.H
Hc_0 = Hc_id_fn(0.0, [0.0, 0.0], p_sl, a_c)
H_cid_sl = [Hc_id_fn(0.0, [q1, 0.0], p_sl, a_c) - Hc_0 for q1 in q1_grid]

a_nc = (a = parameters(res_nc_noisy),)
Hnc_id_fn = res_nc_noisy.hamiltonian.H
Hnc_0 = Hnc_id_fn(0.0, Φ([0.0, 0.0, p_sl[1], p_sl[2]]), a_nc)
H_ncid_sl = [Hnc_id_fn(0.0, Φ([q1, 0.0, p_sl[1], p_sl[2]]), a_nc) - Hnc_0 for q1 in q1_grid]

err_cid_sl = max.(abs.(H_cid_sl .- H_true_sl), 1e-16)
err_ncid_sl = max.(abs.(H_ncid_sl .- H_true_sl), 1e-16)

apply_monograph_theme!()
fig_sl = Figure(size = (900, 395))

ax_h = Axis(fig_sl[1, 1];
    xlabel = L"Coordinate $q_1$",
    ylabel = L"$H(q_1, 0, p_0) - H(0, 0, p_0)$",
    title = "(a) Gauge-shifted Hamiltonian slice")
lines!(ax_h, collect(q1_grid), H_true_sl;
    color = MONOGRAPH_PALETTE.black, linewidth = 2.2, label = "True H")
lines!(ax_h, collect(q1_grid), H_cid_sl;
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.8,
    label = "Canonical H-SINDy")
lines!(ax_h, collect(q1_grid), H_ncid_sl;
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dot, linewidth = 2.0,
    label = "Noncanonical Poisson")
Legend(fig_sl[2, 1], ax_h; orientation = :horizontal, tellheight = true, tellwidth = false)

ax_he = Axis(fig_sl[1, 2];
    yscale = log10,
    xlabel = L"Coordinate $q_1$ ($z = (q_1, 0, p_0)$, $z_0 = (0, 0, p_0)$)",
    ylabel = L"$|[H_{\mathrm{id}}(z) - H_{\mathrm{id}}(z_0)] - [H_{\mathrm{true}}(z) - H_{\mathrm{true}}(z_0)]|$",
    title = "(b) Gauge-shifted Hamiltonian slice error")
lines!(ax_he, collect(q1_grid), err_cid_sl;
    color = MONOGRAPH_PALETTE.blue, linewidth = 1.8, label = "Canonical (69-term deg-4)")
lines!(ax_he, collect(q1_grid), err_ncid_sl;
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dash, linewidth = 1.8,
    label = "Noncanonical (14-term deg-2)")
Legend(fig_sl[2, 2], ax_he; orientation = :horizontal, tellheight = true, tellwidth = false)

save_figure("charged_particle_hamiltonian_slice.png", fig_sl)

# Long-time integration of reference, canonical, noncanonical, and uniform-B reference (B₁ = 0)
q0 = [0.0, 0.0]
v0 = [0.6, 0.0]
p0 = [v0[1], v0[2] + A2(q0[1])]
w0 = vcat(q0, v0)
tspan = (0.0, 50.0)
Δt = 0.02

sol_ref = integrate(HODEProblem(v_canon!, f_canon!, H_canon_prob, tspan, Δt, q0, p0), Gauss(2))
sol_cid = integrate(HODEProblem(res_c_noisy, tspan, Δt, q0, p0), Gauss(2))
sol_ncid = integrate(ODEProblem(res_nc_noisy, tspan, Δt, w0), RK4())

# Uniform-field reference (B₁ = 0) to visualise the ∇B drift offset relative to pure E×B drift
v_unif!(v, t, q, p, params) = (v[1] = p[1]; v[2] = p[2] - B0 * q[1]; v)
f_unif!(f, t, q, p, params) = (f[1] = (p[2] - B0 * q[1]) * B0 + E0; f[2] = 0.0; f)
H_unif(t, q, p, params) = 0.5 * p[1]^2 + 0.5 * (p[2] - B0 * q[1])^2 - E0 * q[1]
sol_unif = integrate(HODEProblem(v_unif!, f_unif!, H_unif, tspan, Δt, q0, p0), Gauss(2))

idx = collect(eachindex(sol_ref.q))
ts = Float64[sol_ref.t[n] for n in idx]

q1_ref = [sol_ref.q[n][1] for n in idx]; q2_ref = [sol_ref.q[n][2] for n in idx]
q1_cid = [sol_cid.q[n][1] for n in idx]; q2_cid = [sol_cid.q[n][2] for n in idx]
q1_ncid = [sol_ncid.q[n][1] for n in idx]; q2_ncid = [sol_ncid.q[n][2] for n in idx]
q1_unif = [sol_unif.q[n][1] for n in idx]; q2_unif = [sol_unif.q[n][2] for n in idx]

# Figure 2: Gyrating + drifting (q₁, q₂) orbit with zoomed Larmor-loop inset
q2_min, q2_max = extrema(Iterators.flatten((q2_unif, q2_ref, q2_cid, q2_ncid)))
q2_pad = 0.05 * (q2_max - q2_min)
q1_min, q1_max = extrema(Iterators.flatten((q1_unif, q1_ref, q1_cid, q1_ncid)))
q1_span = q1_max - q1_min

fig_orb = Figure(size = (900, 480))
ax_orb = Axis(fig_orb[1, 1];
    xlabel = L"Position $q_2$ (drift direction)",
    ylabel = L"Position $q_1$ (field gradient direction)",
    limits = ((q2_min - q2_pad, q2_max + q2_pad), (q1_min - 1.4 * q1_span, q1_max + 0.18 * q1_span)),
    title = "Planar Charged-Particle Orbit (B₀ = 1.2, B₁ = 0.35, E₀ = 0.20)")

lines!(ax_orb, q2_unif, q1_unif;
    color = (MONOGRAPH_PALETTE.grey, 0.55), linestyle = :dot, linewidth = 1.3,
    label = L"Uniform $B_0$ ($B_1 = 0$, pure $\mathbf{E}\times\mathbf{B}$ drift)")
lines!(ax_orb, q2_ref, q1_ref;
    color = MONOGRAPH_PALETTE.black, linewidth = 2.0, label = "Reference (graded B)")
lines!(ax_orb, q2_cid, q1_cid;
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.5,
    label = "Canonical H-SINDy")
lines!(ax_orb, q2_ncid, q1_ncid;
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dot, linewidth = 1.8,
    label = "Noncanonical Poisson")

# Highlight zoomed Larmor loop region around t ∈ [10, 18]
zoom_mask = (ts .>= 10.0) .& (ts .<= 18.0)
q2_zmin, q2_zmax = extrema(q2_ref[zoom_mask])
q1_zmin, q1_zmax = extrema(q1_ref[zoom_mask])
pad2 = 0.08; pad1 = 0.06
rect_x = [q2_zmin - pad2, q2_zmax + pad2, q2_zmax + pad2, q2_zmin - pad2, q2_zmin - pad2]
rect_y = [q1_zmin - pad1, q1_zmin - pad1, q1_zmax + pad1, q1_zmax + pad1, q1_zmin - pad1]
lines!(ax_orb, rect_x, rect_y; color = MONOGRAPH_PALETTE.bluish_green, linewidth = 1.3)

Legend(fig_orb[2, 1], ax_orb;
    orientation = :horizontal, nbanks = 2, tellheight = true, tellwidth = false)

# Zoomed Larmor-loop inset placed inside the empty lower band (q₁ ∈ [-1.75, -0.55])
ax_in = Axis(fig_orb[1, 1];
    width = Relative(0.42),
    height = Relative(0.38),
    halign = 0.14,
    valign = 0.11,
    backgroundcolor = (:white, 0.98),
    title = "Larmor loop (t ∈ [10, 18])",
    titlesize = 9.5,
    xticklabelsize = 8.5,
    yticklabelsize = 8.5,
    topspinevisible = true,
    rightspinevisible = true,
    spinewidth = 0.9)
lines!(ax_in, q2_ref[zoom_mask], q1_ref[zoom_mask];
    color = MONOGRAPH_PALETTE.black, linewidth = 2.0)
lines!(ax_in, q2_cid[zoom_mask], q1_cid[zoom_mask];
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.6)
lines!(ax_in, q2_ncid[zoom_mask], q1_ncid[zoom_mask];
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dot, linewidth = 1.8)
xlims!(ax_in, q2_zmin - pad2, q2_zmax + pad2)
ylims!(ax_in, q1_zmin - pad1, q1_zmax + pad1)
translate!(ax_in.blockscene, 0, 0, 100)

save_figure("charged_particle_orbit.png", fig_orb)

# Figure 3: Long-time energy error |ΔH(t)| and canonical momentum conservation |p₂(t) - p₂(0)|
H0 = H_canon(q0, p0)
Hc_id0 = Hc_id_fn(0.0, q0, p0, a_c)
Hnc_id0 = Hnc_id_fn(0.0, w0, a_nc)

dH_ref = [max(abs(H_canon(collect(sol_ref.q[n]), collect(sol_ref.p[n])) - H0), 1e-16) for n in idx]
dHid_cid = [max(abs(Hc_id_fn(sol_cid.t[n], collect(sol_cid.q[n]), collect(sol_cid.p[n]), a_c) - Hc_id0), 1e-16) for n in idx]
dH_cid = [max(abs(H_canon(collect(sol_cid.q[n]), collect(sol_cid.p[n])) - H0), 1e-16) for n in idx]
dHid_ncid = [max(abs(Hnc_id_fn(sol_ncid.t[n], collect(sol_ncid.q[n]), a_nc) - Hnc_id0), 1e-16) for n in idx]
dH_ncid = [max(abs(H_nc(collect(sol_ncid.q[n])) - H0), 1e-16) for n in idx]

dp2_cid = [max(abs(sol_cid.p[n][2] - p0[2]), 1e-16) for n in idx]
dp2_ncid = [max(abs((sol_ncid.q[n][4] + A2(sol_ncid.q[n][1])) - p0[2]), 1e-16) for n in idx]

fig_inv = Figure(size = (900, 420))

ax_e = Axis(fig_inv[1, 1];
    yscale = log10,
    xlabel = L"Time $t$",
    ylabel = L"$|\Delta H(t)|$",
    title = "(a) Long-time energy error")
lines!(ax_e, ts, dH_ncid;
    color = MONOGRAPH_PALETTE.vermilion, linewidth = 1.6, label = "Noncanonical (true H)")
lines!(ax_e, ts, dH_cid;
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.6, label = "Canonical (true H)")
lines!(ax_e, ts, dHid_ncid;
    color = MONOGRAPH_PALETTE.orange, linewidth = 1.5, label = "Noncanonical (identified H, RK4)")
lines!(ax_e, ts, dHid_cid;
    color = MONOGRAPH_PALETTE.bluish_green, linewidth = 1.6, label = "Canonical (identified H, Gauss2)")
lines!(ax_e, ts, dH_ref;
    color = MONOGRAPH_PALETTE.black, linestyle = :dot, linewidth = 1.5, label = "Reference (Gauss2)")
Legend(fig_inv[2, 1], ax_e;
    orientation = :horizontal, nbanks = 3, tellheight = true, tellwidth = false)

ax_p2 = Axis(fig_inv[1, 2];
    yscale = log10,
    limits = (nothing, (3e-17, 1e-7)),
    xlabel = L"Time $t$",
    ylabel = L"$|p_2(t) - p_2(0)|$",
    title = "(b) Canonical momentum conservation")
lines!(ax_p2, ts, dp2_ncid;
    color = MONOGRAPH_PALETTE.vermilion, linewidth = 1.8,
    label = L"Noncanonical Poisson ($v_2 + A_2(q_1)$, RK4)")
lines!(ax_p2, ts, dp2_cid;
    color = MONOGRAPH_PALETTE.blue, linewidth = 2.0,
    label = L"Canonical H-SINDy (exact $0$, clamped $10^{-16}$)")
Legend(fig_inv[2, 2], ax_p2;
    orientation = :horizontal, nbanks = 2, tellheight = true, tellwidth = false)

save_figure("charged_particle_invariants.png", fig_inv)
nothing # hide
```

![Gauge-shifted Hamiltonian slice and error for the planar charged particle](charged_particle_hamiltonian_slice.png)

![Planar charged-particle gyrating and drifting orbit with zoomed Larmor-loop inset](charged_particle_orbit.png)

![Long-time energy error and canonical momentum conservation for canonical and noncanonical models](charged_particle_invariants.png)

## Discussion

1. **Trade-off between canonical simplicity of ``J`` and noncanonical simplicity of ``H``.**
   In canonical coordinates, the structure matrix is constant (``J``) and symplectic integrators
   (`Gauss(2)`, `ImplicitMidpoint()`) apply directly via `HODEProblem`, conserving the identified
   Hamiltonian to ``\sim 10^{-10}`` and the cyclic canonical momentum ``p_2`` to exact
   machine zero (``0.0``). However, minimal coupling pushes the magnetic field into a degree-4
   non-separable Hamiltonian (``8`` terms in a ``69``-term library, coefficient spread
   ``B_0 / (\tfrac{1}{8} B_1^2) \approx 78``). Moving ``B(q_1)`` into [`PoissonStructure`](@ref)
   collapses the unknown Hamiltonian to ``3`` quadratic-plus-linear terms in a ``14``-term library
   with coefficient spread ``2.5``, achieving comparable pointwise energy accuracy at a
   ``10\times`` larger sparsity threshold and a ``5\times`` smaller library on the same noisy data.
2. **Simultaneous ``\mathbf{E} \times \mathbf{B}`` and ``\nabla B`` drift fidelity.** Comparing
   the graded-field orbit (``B_1 = 0.35``) against the uniform-field curve (``B_1 = 0``) shows
   both the negative-``q_2`` ``\mathbf{E} \times \mathbf{B}`` drift and the opposing positive-``q_2``
   ``\nabla B`` drift clearly. In the zoomed Larmor-loop inset, both identified models track the
   asymmetric gyro-orbit radius across the magnetic gradient accurately.
3. **Invariant structure across integrators.** Because every ``q_2``-dependent basis function is
   thresholded to exact zero in the canonical fit, `Gauss(2)` preserves ``p_2(t) = p_2(0)``
   identically. Under noncanonical velocity coordinates integrated with `RK4()`, the reconstructed
   invariant ``p_2(w) = v_2 + A_2(q_1)`` exhibits only small ``\mathcal{O}(\Delta t^4) \sim 10^{-10}``
   truncation drift over ``t \in [0, 50]``; see [Hamiltonian and Poisson Systems](@ref) and
   [JuliaGNI Integration](@ref).
