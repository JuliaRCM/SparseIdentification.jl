```@meta
CurrentModule = SparseIdentification
```

# Toda Lattice

## Problem Statement

The Toda lattice is a one-dimensional chain of particles coupled through exponential
nearest-neighbour interactions [Khan2023](@ref). Because the interaction depends solely on
pairwise coordinate differences ``r = q_{n+1} - q_n``, it tests difference-based symbolic library
construction via [`Differences`](@ref) and demonstrates how enforcing a shared scalar Hamiltonian
(plus optional translation-invariance constraints via [`LinearConstraints`](@ref)) eliminates
secular energy drift relative to unconstrained classical [`SINDy`](@ref).

## Mathematical Formulation

For a two-particle chain on canonical phase space ``z = (q_1, q_2, p_1, p_2)^\top \in \mathbb{R}^4``
with nearest-neighbour separation ``r = q_2 - q_1``, the Hamiltonian is

```math
H(q, p) = \frac{1}{2}\left(p_1^2 + p_2^2\right) + V(q_2 - q_1),
\qquad V(r) = \mathrm{e}^{-r} + r - 1.
```

The normalised Toda potential satisfies ``V(0) = 0``, ``V'(0) = 0``, and ``V''(0) = 1`` (verified
in `scripts/verify_thesis_examples.jl`), so the lattice reduces to unit-stiffness harmonic
coupling at small displacements while exponential repulsion dominates under compression (``r < 0``).
The canonical equations of motion ``\dot{z} = J \nabla H(z)`` are

```math
\dot{q}_1 = p_1, \qquad \dot{q}_2 = p_2, \qquad
\dot{p}_1 = 1 - \mathrm{e}^{-(q_2 - q_1)}, \qquad
\dot{p}_2 = \mathrm{e}^{-(q_2 - q_1)} - 1.
```

Translation invariance ``H(q_1 + c, q_2 + c, p) = H(q_1, q_2, p)`` implies exact conservation of
total momentum ``P = p_1 + p_2`` (``\dot{p}_1 + \dot{p}_2 = 0``), and the additive constant ``-1``
in ``V(r)`` is a gauge offset that does not enter ``\nabla H``.

## Identification Setup

The scalar Hamiltonian library combines quadratic polynomials with exponential functions of the
nearest-neighbour position difference via [`Differences`](@ref)`(1:2; consecutive = true)`,
including both ``\mathrm{e}^{-(q_2 - q_1)}`` and a distractor ``\mathrm{e}^{+(q_2 - q_1)}``:

```math
\mathcal{B}_H = \texttt{hamiltonian\_basis(polyorder = 2)} \oplus
\texttt{ExponentialBasis(Differences(1:2; consecutive = true); rates = (-1.0, 1.0))}.
```

This yields ``16`` scalar candidate terms (``14`` polynomials without the constant plus ``2``
exponential differences), compared with ``17`` candidate terms per equation (``68`` scalar
parameters) for classical [`SINDy`](@ref).

Three tests are executed with deterministic seeded random number generators on ``N = 250``
Gaussian states ``z \sim \mathcal{N}(0, I_4)``:

1. **Library expressiveness check:** compile [`hamiltonian_functions`](@ref)`(hbasis, 2)` and verify that
   substituting the analytical coefficients reproduces the exact canonical vector field to
   machine precision before any fitting.
2. **Clean recovery:** [`HamiltonianSINDy`](@ref) on exact derivatives at ``\lambda = 0.05``.
3. **Noisy comparison (``\eta = 0.25``, ``\lambda = 0.04``):** unconstrained
   [`HamiltonianSINDy`](@ref), translation-invariant [`HamiltonianSINDy`](@ref) imposing
   ``\partial_{q_1} H + \partial_{q_2} H \equiv 0`` across all position-dependent basis terms
   via [`LinearConstraints`](@ref), and unconstrained classical [`SINDy`](@ref) on the identical
   noisy dataset.

## Quantitative Results

### Library Expressiveness Check and Clean / Noisy Identification

```@example toda
using CairoMakie
using GeometricEquations: HODEProblem, ODEProblem
using GeometricIntegrators: ImplicitMidpoint, RK4, integrate
using Random
using SparseIdentification
using Symbolics

include(joinpath(pkgdir(SparseIdentification), "docs", "plot_helpers.jl"))

V_toda(r) = exp(-r) + r - 1.0
H_toda(q, p) = 0.5 * (p[1]^2 + p[2]^2) + V_toda(q[2] - q[1])
H_toda_prob(t, q, p, params) = H_toda(q, p)

v_toda!(v, t, q, p, params) = (v[1] = p[1]; v[2] = p[2]; v)
function f_toda!(f, t, q, p, params)
    e = exp(-(q[2] - q[1]))
    f[1] = 1.0 - e
    f[2] = e - 1.0
    return f
end

hbasis = hamiltonian_basis(polyorder = 2) ⊕
         ExponentialBasis(Differences(1:2; consecutive = true); rates = (-1.0, 1.0))
sbasis = CompoundBasis(polyorder = 2) ⊕
         ExponentialBasis(Differences(1:2; consecutive = true); rates = (-1.0, 1.0))

# Pre-fit expressiveness check: exact vector field reproduces J∇H to machine precision
z_sym = Symbolics.variables(:z, 1:4)
φ_h = basis_functions(hbasis, z_sym)
hfuns = hamiltonian_functions(hbasis, 2)

a_true = zeros(hfuns.nparam)
a_true[findfirst(isequal(z_sym[1]), φ_h)] = -1.0
a_true[findfirst(isequal(z_sym[2]), φ_h)] = 1.0
a_true[findfirst(isequal(z_sym[3]^2), φ_h)] = 0.5
a_true[findfirst(isequal(z_sym[4]^2), φ_h)] = 0.5
a_true[findfirst(isequal(exp(z_sym[1] - z_sym[2])), φ_h)] = 1.0

z_probe = [0.3, -0.7, 1.1, 0.4]
out_probe = zeros(4)
hfuns.ż(out_probe, z_probe, a_true)
e_probe = exp(-(z_probe[2] - z_probe[1]))
exact_probe = [z_probe[3], z_probe[4], 1.0 - e_probe, e_probe - 1.0]
expressiveness_err = maximum(abs, out_probe - exact_probe)
@assert expressiveness_err < 1e-14

# Clean and noisy state-space identification
rng_z = MersenneTwister(715)
Z = randn(rng_z, 4, 250)
dZ = reduce(hcat, [let e = exp(-(z[2] - z[1])); [z[3], z[4], 1.0 - e, e - 1.0] end
                   for z in eachcol(Z)])
dZ_noisy = dZ .+ 0.25 .* randn(MersenneTwister(716), size(dZ))

res_h_clean = identify(SINDyData(Z, dZ), HamiltonianSINDy(hbasis; λ = 0.05))
res_h_noisy = identify(SINDyData(Z, dZ_noisy), HamiltonianSINDy(hbasis; λ = 0.04))

# Full translation-invariance constraint ∂_{q₁} H + ∂_{q₂} H ≡ 0 across all basis terms:
#   a(q₁) + a(q₂) = 0,  2a(q₁²) + a(q₁q₂) = 0,  a(q₁q₂) + 2a(q₂²) = 0,
#   a(q₁p₁) + a(q₂p₁) = 0,  a(q₁p₂) + a(q₂p₂) = 0
idx_term(expr) = findfirst(isequal(expr), φ_h)
C_trans = zeros(5, nterms(hbasis, 4))
C_trans[1, idx_term(z_sym[1])] = 1.0
C_trans[1, idx_term(z_sym[2])] = 1.0
C_trans[2, idx_term(z_sym[1]^2)] = 2.0
C_trans[2, idx_term(z_sym[1] * z_sym[2])] = 1.0
C_trans[3, idx_term(z_sym[1] * z_sym[2])] = 1.0
C_trans[3, idx_term(z_sym[2]^2)] = 2.0
C_trans[4, idx_term(z_sym[1] * z_sym[3])] = 1.0
C_trans[4, idx_term(z_sym[2] * z_sym[3])] = 1.0
C_trans[5, idx_term(z_sym[1] * z_sym[4])] = 1.0
C_trans[5, idx_term(z_sym[2] * z_sym[4])] = 1.0
@assert all(iszero, C_trans * a_true)
res_hc_noisy = identify(SINDyData(Z, dZ_noisy), HamiltonianSINDy(hbasis; λ = 0.04);
    constraints = LinearConstraints(C_trans, zeros(5)))

res_s_noisy = identify(SINDyData(Z, dZ_noisy), SINDy(sbasis; λ = 0.04))

(
    expressiveness_err = expressiveness_err,
    clean_max_err = maximum(abs, parameters(res_h_clean) - a_true),
    h_noisy_nterms = nterms(res_h_noisy),
    hc_noisy_nterms = nterms(res_hc_noisy),
    s_noisy_nterms = nterms(res_s_noisy),
    hc_equation = equations(res_hc_noisy),
    s_equations = equations(res_s_noisy)
)
```

On clean data, [`HamiltonianSINDy`](@ref) recovers all five Hamiltonian terms to machine
precision (``\sim 10^{-15}``) and discards the distractor ``\mathrm{e}^{+(q_2 - q_1)}``. Under
``\eta = 0.25`` derivative noise, both [`HamiltonianSINDy`](@ref) models recover the exact
five-term support; imposing the five linear translation-invariance constraints
(``\partial_{q_1} H + \partial_{q_2} H \equiv 0`` across all linear, quadratic-position, and mixed
position–momentum monomials, while the exponential difference terms already lie in the kernel)
enforces ``\dot{p}_1 + \dot{p}_2 \equiv 0`` identically for every feasible coefficient vector.
Classical [`SINDy`](@ref), by contrast, fits ``\dot{p}_1`` and ``\dot{p}_2`` independently,
producing unequal constant and exponential force coefficients across the two particles and
breaking both Newton's third law and conservative gradient symmetry.

### Toda Potential, Particle Orbits, and Long-Time Energy Conservation

```@example toda
q0 = [-0.4, 0.5]
p0 = [0.6, -0.6]
z0 = vcat(q0, p0)
tspan = (0.0, 80.0)
Δt = 0.02

sol_ref = integrate(HODEProblem(v_toda!, f_toda!, H_toda_prob, tspan, Δt, q0, p0), ImplicitMidpoint())
sol_hc = integrate(HODEProblem(res_hc_noisy, tspan, Δt, q0, p0), ImplicitMidpoint())
sol_s = integrate(ODEProblem(res_s_noisy, tspan, Δt, z0), RK4())

idx = collect(eachindex(sol_ref.q))
ts = Float64[sol_ref.t[n] for n in idx]

# Extract gauge-shifted identified Toda potential V_id(r) = H_id(0, r, 0, 0) - H_id(0, 0, 0, 0)
r_grid = range(-1.2, 2.2; length = 200)
V_true_vals = V_toda.(r_grid)
a_hc = (a = parameters(res_hc_noisy),)
H_id_fn = res_hc_noisy.hamiltonian.H
V_id_0 = H_id_fn(0.0, [0.0, 0.0], [0.0, 0.0], a_hc)
V_id_vals = [H_id_fn(0.0, [0.0, r], [0.0, 0.0], a_hc) - V_id_0 for r in r_grid]

apply_monograph_theme!()
fig_po = Figure(size = (900, 400))

ax_v = Axis(fig_po[1, 1];
    xlabel = L"Relative separation $r = q_2 - q_1$",
    ylabel = L"Potential $V(r)$",
    title = "(a) Toda interaction potential")
lines!(ax_v, collect(r_grid), V_true_vals;
    color = MONOGRAPH_PALETTE.black, linewidth = 2.2, label = L"True $V(r) = e^{-r} + r - 1$")
lines!(ax_v, collect(r_grid), V_id_vals;
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.8,
    label = L"Identified $V_{\mathrm{id}}(r)$ (noisy)")
Legend(fig_po[2, 1], ax_v; orientation = :horizontal, tellheight = true, tellwidth = false)

orb_mask = ts .<= 25.0
t_orb = ts[orb_mask]
ax_q = Axis(fig_po[1, 2];
    xlabel = L"Time $t$",
    ylabel = L"Positions $q_1(t),\, q_2(t)$",
    title = "(b) Particle orbits (t ∈ [0, 25])")
lines!(ax_q, t_orb, [sol_ref.q[n][1] for n in idx[orb_mask]];
    color = MONOGRAPH_PALETTE.black, linewidth = 2.0, label = "Reference")
lines!(ax_q, t_orb, [sol_ref.q[n][2] for n in idx[orb_mask]];
    color = MONOGRAPH_PALETTE.black, linewidth = 2.0)
lines!(ax_q, t_orb, [sol_hc.q[n][1] for n in idx[orb_mask]];
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.6, label = "H-SINDy (constrained)")
lines!(ax_q, t_orb, [sol_hc.q[n][2] for n in idx[orb_mask]];
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.6)
lines!(ax_q, t_orb, [sol_s.q[n][1] for n in idx[orb_mask]];
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dot, linewidth = 1.8, label = "Classical SINDy")
lines!(ax_q, t_orb, [sol_s.q[n][2] for n in idx[orb_mask]];
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dot, linewidth = 1.8)
Legend(fig_po[2, 2], ax_q; orientation = :horizontal, tellheight = true, tellwidth = false)

save_figure("toda_potential_orbits.png", fig_po)

# Long-time energy conservation over t ∈ [0, 80]
H0 = H_toda(q0, p0)
H_id0 = H_id_fn(0.0, q0, p0, a_hc)

dH_ref = [abs(H_toda(collect(sol_ref.q[n]), collect(sol_ref.p[n])) - H0) for n in idx]
dHid_hc = [abs(H_id_fn(sol_hc.t[n], collect(sol_hc.q[n]), collect(sol_hc.p[n]), a_hc) - H_id0) for n in idx]
dH_hc = [abs(H_toda(collect(sol_hc.q[n]), collect(sol_hc.p[n])) - H0) for n in idx]
dH_s = [abs(H_toda(collect(sol_s.q[n])[1:2], collect(sol_s.q[n])[3:4]) - H0) for n in idx]

fig_en = energy_drift_figure(
    ts,
    [
        "Classical SINDy (true H)" => dH_s,
        "H-SINDy constrained (true H)" => dH_hc,
        "H-SINDy constrained (identified H)" => dHid_hc,
        "Reference ImplicitMidpoint (true H)" => dH_ref
    ];
    title = "Toda Lattice Long-Time Energy Conservation",
    size = (760, 340))
save_figure("toda_energy_conservation.png", fig_en)
nothing # hide
```

![Toda interaction potential and particle orbits comparing HamiltonianSINDy and classical SINDy](toda_potential_orbits.png)

![Long-time Hamiltonian energy conservation for the two-particle Toda lattice](toda_energy_conservation.png)

## Four-Particle Periodic Toda Lattice

On a four-particle periodic ring (the four-particle Toda benchmark of [Khan2023](@ref)), the
canonical phase space has dimension ``2d = 8`` with state
``z = (q_1, q_2, q_3, q_4, p_1, p_2, p_3, p_4)^\top``. Because the linear terms telescope
identically around a periodic ring (``\sum_{n=1}^{4} (q_{n+1} - q_n) = 0`` with
``q_5 \equiv q_1``), `GeometricProblems.TodaLattice` defines the periodic Toda Hamiltonian with
interaction strength ``\alpha`` (default ``\alpha = 0.64``) as

```math
H(q, p) = \frac{1}{2}\sum_{n=1}^{4} p_n^2
        + \alpha \sum_{n=1}^{4} \mathrm{e}^{q_n - q_{n+1}},
\qquad q_5 \equiv q_1 .
```

The scalar Hamiltonian library pairs quadratic polynomials with exponential nearest-neighbour
differences via [`Differences`](@ref)`(1:4; consecutive = true)` and the periodic wrap-around bond
[`Differences`](@ref)`([4, 1]; consecutive = true)`, including both the true rate ``-1`` (giving
``\mathrm{e}^{q_1 - q_2}, \mathrm{e}^{q_2 - q_3}, \mathrm{e}^{q_3 - q_4}, \mathrm{e}^{q_4 - q_1}``)
and the reverse-sign distractors (``\mathrm{e}^{-(q_n - q_{n+1})}``):

```math
\mathcal{B}_{H,4} = \texttt{hamiltonian\_basis(polyorder = 2)}
\oplus \texttt{ExponentialBasis(Differences(1:4; consecutive = true); rates = (-1.0, 1.0))}
\oplus \texttt{ExponentialBasis(Differences([4, 1]; consecutive = true); rates = (-1.0, 1.0))} .
```

This yields ``52`` scalar Hamiltonian candidates (``44`` quadratic/linear monomials plus ``8``
exponential bond terms), compared with ``53`` terms per equation (``424`` scalar parameters) for
classical [`SINDy`](@ref).

```@example toda
using GeometricProblems: TodaLattice

params_toda4 = TodaLattice.default_parameters()
α4 = params_toda4.α

hbasis4 = hamiltonian_basis(polyorder = 2) ⊕
          ExponentialBasis(Differences(1:4; consecutive = true); rates = (-1.0, 1.0)) ⊕
          ExponentialBasis(Differences([4, 1]; consecutive = true); rates = (-1.0, 1.0))
sbasis4 = CompoundBasis(polyorder = 2) ⊕
          ExponentialBasis(Differences(1:4; consecutive = true); rates = (-1.0, 1.0)) ⊕
          ExponentialBasis(Differences([4, 1]; consecutive = true); rates = (-1.0, 1.0))

z_sym4 = Symbolics.variables(:z, 1:8)
φ_h4 = basis_functions(hbasis4, z_sym4)
hfuns4 = hamiltonian_functions(hbasis4, 4)

a_true4 = zeros(hfuns4.nparam)
for i in 5:8
    a_true4[findfirst(isequal(z_sym4[i]^2), φ_h4)] = 0.5
end
a_true4[findfirst(isequal(exp(z_sym4[1] - z_sym4[2])), φ_h4)] = α4
a_true4[findfirst(isequal(exp(z_sym4[2] - z_sym4[3])), φ_h4)] = α4
a_true4[findfirst(isequal(exp(z_sym4[3] - z_sym4[4])), φ_h4)] = α4
a_true4[findfirst(isequal(exp(z_sym4[4] - z_sym4[1])), φ_h4)] = α4

# Pre-fit expressiveness check: verify periodic vector field J∇H against analytical forces
z_probe4 = [0.3, -0.7, 0.5, -0.2, 1.1, 0.4, -0.6, 0.8]
out_probe4 = zeros(8)
hfuns4.ż(out_probe4, z_probe4, a_true4)
q_p4, p_p4 = z_probe4[1:4], z_probe4[5:8]
e12 = exp(q_p4[1] - q_p4[2]); e23 = exp(q_p4[2] - q_p4[3])
e34 = exp(q_p4[3] - q_p4[4]); e41 = exp(q_p4[4] - q_p4[1])
exact_probe4 = [p_p4[1], p_p4[2], p_p4[3], p_p4[4],
    α4 * (e41 - e12), α4 * (e12 - e23), α4 * (e23 - e34), α4 * (e34 - e41)]
@assert maximum(abs, out_probe4 - exact_probe4) < 1e-14

# Collect training snapshots from 12 trajectories of GeometricProblems.TodaLattice.hodeproblem(4, ...)
rng4 = MersenneTwister(401)
Z4_cols = Vector{Vector{Float64}}()
dZ4_cols = Vector{Vector{Float64}}()
for _ in 1:12
    q0_k = 0.6 .* randn(rng4, 4)
    p0_k = 0.8 .* randn(rng4, 4)
    prob_k = TodaLattice.hodeproblem(4, q0_k, p0_k;
        timespan = (0.0, 4.0), timestep = 0.1, parameters = params_toda4)
    sol_k = integrate(prob_k, ImplicitMidpoint())
    sd_k = SINDyData(sol_k)
    for j in 1:nsamples(sd_k)
        push!(Z4_cols, sd_k.x[j])
        push!(dZ4_cols, sd_k.ẋ[j])
    end
end
Z4 = reduce(hcat, Z4_cols)
dZ4 = reduce(hcat, dZ4_cols)
dZ4_noisy = dZ4 .+ 0.15 .* randn(MersenneTwister(402), size(dZ4))

res_h4_clean = identify(SINDyData(Z4, dZ4), HamiltonianSINDy(hbasis4; λ = 0.05))
res_s4_clean = identify(SINDyData(Z4, dZ4), SINDy(sbasis4; λ = 0.05))
res_h4_noisy = identify(SINDyData(Z4, dZ4_noisy), HamiltonianSINDy(hbasis4; λ = 0.05))
res_s4_noisy = identify(SINDyData(Z4, dZ4_noisy), SINDy(sbasis4; λ = 0.05))

(
    nsamples = size(Z4, 2),
    h_library = nterms(hbasis4, 8),
    h_clean_nterms = nterms(res_h4_clean),
    h_clean_max_err = maximum(abs, parameters(res_h4_clean) - a_true4),
    s_clean_nterms = nterms(res_s4_clean),
    h_noisy_nterms = nterms(res_h4_noisy),
    h_noisy_max_err = maximum(abs, parameters(res_h4_noisy) - a_true4),
    s_noisy_nterms = nterms(res_s4_noisy),
    h_noisy_equation = equations(res_h4_noisy)
)
```

On clean data, [`HamiltonianSINDy`](@ref) recovers the exact eight-term periodic Hamiltonian
(four kinetic squares and all four cyclic exponential bonds including the wrap-around bond
``\mathrm{e}^{q_4 - q_1}``) to ``\sim 10^{-15}``. Under ``\eta = 0.15`` derivative noise,
[`HamiltonianSINDy`](@ref) retains the exact eight-term support with maximum coefficient error
``\approx 3.5 \times 10^{-3}``, whereas unconstrained classical [`SINDy`](@ref) overfits to
``85`` active terms across the eight state equations (compared to ``12`` true vector-field terms).

```@example toda
# Rollout comparison on a held-out initial condition over t ∈ [0, 50]
q0_4 = [0.5, -0.3, 0.2, -0.4]
p0_4 = [0.4, -0.5, 0.3, -0.2]
tspan4 = (0.0, 50.0)
Δt4 = 0.02

prob_ref4 = TodaLattice.hodeproblem(4, q0_4, p0_4;
    timespan = tspan4, timestep = Δt4, parameters = params_toda4)
sol_ref4 = integrate(prob_ref4, ImplicitMidpoint())
sol_h4 = integrate(HODEProblem(res_h4_noisy, tspan4, Δt4, q0_4, p0_4), ImplicitMidpoint())
sol_s4 = integrate(ODEProblem(res_s4_noisy, tspan4, Δt4, vcat(q0_4, p0_4)), RK4())

idx4 = collect(eachindex(sol_ref4.q))
ts4 = Float64[sol_ref4.t[n] for n in idx4]
H0_4 = TodaLattice.hamiltonian(0.0, q0_4, p0_4, params_toda4, 4)
a_h4 = (a = parameters(res_h4_noisy),)
H_id4_fn = res_h4_noisy.hamiltonian.H
Hid0_4 = H_id4_fn(0.0, q0_4, p0_4, a_h4)

dH_ref4 = [max(abs(TodaLattice.hamiltonian(0.0, collect(sol_ref4.q[n]), collect(sol_ref4.p[n]), params_toda4, 4) - H0_4), 1e-16) for n in idx4]
dH_h4 = [max(abs(TodaLattice.hamiltonian(0.0, collect(sol_h4.q[n]), collect(sol_h4.p[n]), params_toda4, 4) - H0_4), 1e-16) for n in idx4]
dHid_h4 = [max(abs(H_id4_fn(sol_h4.t[n], collect(sol_h4.q[n]), collect(sol_h4.p[n]), a_h4) - Hid0_4), 1e-16) for n in idx4]
dH_s4 = [max(abs(TodaLattice.hamiltonian(0.0, collect(sol_s4.q[n])[1:4], collect(sol_s4.q[n])[5:8], params_toda4, 4) - H0_4), 1e-16) for n in idx4]

apply_monograph_theme!()
fig_toda4 = Figure(size = (920, 410))

orb4_mask = ts4 .<= 20.0
t4_orb = ts4[orb4_mask]
ax_q4 = Axis(fig_toda4[1, 1];
    xlabel = L"Time $t$",
    ylabel = L"Particle 1 position $q_1(t)$",
    title = "(a) Four-particle ring orbit (t ∈ [0, 20])")
lines!(ax_q4, t4_orb, [sol_ref4.q[n][1] for n in idx4[orb4_mask]];
    color = MONOGRAPH_PALETTE.black, linewidth = 2.0, label = "Reference")
lines!(ax_q4, t4_orb, [sol_h4.q[n][1] for n in idx4[orb4_mask]];
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.7, label = "HamiltonianSINDy (8 terms)")
lines!(ax_q4, t4_orb, [sol_s4.q[n][1] for n in idx4[orb4_mask]];
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dot, linewidth = 1.8, label = "Classical SINDy (85 terms)")
Legend(fig_toda4[2, 1], ax_q4; orientation = :horizontal, nbanks = 2,
    tellheight = true, tellwidth = false)

ax_e4 = Axis(fig_toda4[1, 2];
    yscale = log10,
    xlabel = L"Time $t$",
    ylabel = L"$|H(z(t)) - H(z(0))|$",
    title = "(b) Energy conservation (t ∈ [0, 50])")
lines!(ax_e4, ts4, dH_s4;
    color = MONOGRAPH_PALETTE.vermilion, linewidth = 1.8, label = "Classical SINDy (true H)")
lines!(ax_e4, ts4, dH_h4;
    color = MONOGRAPH_PALETTE.blue, linewidth = 1.6, label = "H-SINDy (true H)")
lines!(ax_e4, ts4, dHid_h4;
    color = MONOGRAPH_PALETTE.bluish_green, linestyle = :dash, linewidth = 1.6, label = "H-SINDy (identified H)")
lines!(ax_e4, ts4, dH_ref4;
    color = MONOGRAPH_PALETTE.black, linestyle = :dot, linewidth = 1.6, label = "Reference (ImplicitMidpoint)")
Legend(fig_toda4[2, 2], ax_e4; orientation = :horizontal, nbanks = 2,
    tellheight = true, tellwidth = false)

save_figure("toda_4particle_comparison.png", fig_toda4)
nothing # hide
```

![Four-particle periodic Toda lattice orbit and energy conservation comparing HamiltonianSINDy and classical SINDy](toda_4particle_comparison.png)

## Discussion

1. **Shared scalar coupling enforces action–reaction and energy conservation.** In the Toda chain,
   both particle forces derive from a single scalar interaction ``V(q_2 - q_1)``. Unconstrained
   [`SINDy`](@ref) fits ``\dot{p}_1`` and ``\dot{p}_2`` with independent coefficients; measurement
   noise breaks ``\dot{p}_1 + \dot{p}_2 = 0`` and violates Hessian symmetry, driving secular drift
   in both the centre-of-mass trajectory and the total energy (reaching ``|\Delta H| \approx 0.75``
   by ``t = 80``). Parameterising a scalar Hamiltonian enforces conservative pairing identically,
   so the identified energy stays conserved at the symplectic integrator's ``\sim 7 \times 10^{-5}``
   floor and the true energy error remains bounded at ``\sim 1.3 \times 10^{-2}`` without secular
   growth. On the four-particle periodic ring above, the advantage widens sharply as the state
   dimension grows: [`HamiltonianSINDy`](@ref) recovers all ``8`` terms cleanly from ``52``
   candidates and keeps the true energy error below ``10^{-2}``, while unconstrained [`SINDy`](@ref)
   retains ``85`` terms across ``424`` free parameters and drifts to ``|\Delta H| \approx 0.23``.
2. **Exact symmetry enforcement with `LinearConstraints`.** While [`HamiltonianSINDy`](@ref)
   guarantees exact energy conservation for every coefficient vector, unconstrained
   position-dependent polynomial terms can break translation symmetry and violate total momentum
   conservation ``\dot{p}_1 + \dot{p}_2 = -(\partial_{q_1} H + \partial_{q_2} H) = 0``. Passing the
   full five-row constraint matrix ``C_{\mathrm{trans}} a = 0`` via [`LinearConstraints`](@ref)
   restricts every linear, quadratic-position, and mixed position–momentum monomial to functions
   of the separation ``q_2 - q_1`` (joining the shift-invariant exponentials
   ``\mathrm{e}^{\pm(q_2 - q_1)}``), restoring exact translation invariance and total momentum
   conservation directly inside every thresholding pass.
3. **Pre-fit representability verification.** Checking [`hamiltonian_functions`](@ref)`(hbasis, d)` against
   the analytical vector field confirms that [`Differences`](@ref)`(1:2; consecutive = true)`
   (and the wrap-around bond [`Differences`](@ref)`([4, 1]; consecutive = true)` on the periodic
   ring) generates the exact exponential interactions before any regression runs, preventing
   silent approximation bias from an incomplete library.
