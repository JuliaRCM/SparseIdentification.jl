```@meta
CurrentModule = SparseIdentification
```

# Planar Point Vortices

## Problem Statement

Planar ``N``-vortex dynamics in an ideal incompressible two-dimensional fluid is benchmark K6 of
[Khan2023](@ref) and a classical noncanonical Hamiltonian (constant-bracket Poisson) system
[Morrison1998](@ref), [MarsdenRatiu1999](@ref). Each vortex moves under the Biot–Savart velocity
field induced by all other vortices, governed by a logarithmic pairwise interaction Hamiltonian
and a circulation-weighted skew-symmetric Poisson matrix ``P``. Because the Hamiltonian depends
on pairwise Euclidean squared distances ``r_{ij}^2 = (x_i - x_j)^2 + (y_i - y_j)^2`` rather than
univariate coordinate differences, this benchmark demonstrates custom parameterless
`AbstractNeuralNetworks.Chain` libraries with [`HamiltonianSINDy`](@ref) and
[`ConstantStructure`](@ref), along with direct conversion to
`GeometricEquations.PoissonODEProblem` and `GeometricEquations.ODEProblem` using
`GeometricProblems.PointVorticesLinear`.

## Mathematical Formulation

Consider ``N = 3`` planar point vortices with nonzero circulations
``\Gamma = (\Gamma_1, \Gamma_2, \Gamma_3) = (1.0, 1.5, 2.0)`` and physical position vector
``z = (x_1, y_1, x_2, y_2, x_3, y_3)^\top \in \mathbb{R}^6``. `GeometricProblems.PointVorticesLinear`
defines the logarithmic interaction Hamiltonian

```math
H(z) = \frac{1}{4\pi} \sum_{1 \le i < j \le 3} \Gamma_i \Gamma_j
       \log\Bigl((x_i - x_j)^2 + (y_i - y_j)^2\Bigr) ,
```

with analytical coefficients
``c_{12} = \frac{\Gamma_1 \Gamma_2}{4\pi} \approx 0.11937``,
``c_{13} = \frac{\Gamma_1 \Gamma_3}{4\pi} \approx 0.15915``, and
``c_{23} = \frac{\Gamma_2 \Gamma_3}{4\pi} \approx 0.23873``.
The equations of motion take the constant-bracket Poisson form ``\dot{z} = P \nabla H(z)``, where
``P = \texttt{PointVorticesLinear.poisson\_matrix}(\Gamma)`` is block-diagonal with ``2 \times 2``
skew blocks:

```math
P = \operatorname{diag}\!\left(
    \begin{pmatrix} 0 & -1/\Gamma_1 \\ 1/\Gamma_1 & 0 \end{pmatrix},
    \begin{pmatrix} 0 & -1/\Gamma_2 \\ 1/\Gamma_2 & 0 \end{pmatrix},
    \begin{pmatrix} 0 & -1/\Gamma_3 \\ 1/\Gamma_3 & 0 \end{pmatrix}
\right) .
```

Because all three circulations are strictly positive (``\Gamma_i > 0``), every non-colliding
initial configuration remains bounded and smooth for all time, conserving both the Hamiltonian
``H(z)`` and the rotational angular impulse (angular momentum)

```math
I(z) = \frac{1}{2} \sum_{i=1}^{3} \Gamma_i \bigl(x_i^2 + y_i^2\bigr) ,
```

as well as the linear impulse ``\sum_i \Gamma_i x_i`` and ``\sum_i \Gamma_i y_i``.

## Identification Setup

Because pairwise Euclidean distances ``r_{ij}^2 = (x_i - x_j)^2 + (y_i - y_j)^2`` combine two
coordinate differences per vortex pair, we construct a ``15``-feature parameterless
`AbstractNeuralNetworks.NestedSymbolicChain` composed of `FixedLinear`, `DictionaryLayer`,
`PolynomialLayer`, and `ConcatLayer`:

- **Pairwise distance pipeline (`9` features):** a `FixedLinear` difference operator extracts
  ``(\Delta x_{ij}, \Delta y_{ij})`` for ``(i, j) \in \{(1, 2), (1, 3), (2, 3)\}``, a
  `DictionaryLayer` squares each component, a second `FixedLinear` sums pairs into
  ``(r_{12}^2, r_{13}^2, r_{23}^2)``, and a final `DictionaryLayer` evaluates the true
  logarithmic terms ``\log(r_{ij}^2)`` alongside ``6`` nonlinear distractors
  (``r_{ij}^2`` and ``r_{ij}^{-1} = 1/\sqrt{r_{ij}^2}``).
- **Linear coordinate distractors (`6` features):** `PolynomialLayer(6, 1; include_constant = false)`
  appends ``(x_1, y_1, x_2, y_2, x_3, y_3)``.

Training snapshots are collected from three well-separated non-collinear three-vortex orbits of
`GeometricProblems.PointVorticesLinear` over ``t \in [0, 12]`` at ``\Delta t = 0.05`` via
`Gauss(2)` (``723`` samples total), varying all three pairwise separations so ``\log(r_{ij}^2)``,
``r_{ij}^2``, and ``r_{ij}^{-1}`` are cleanly distinguishable. [`HamiltonianSINDy`](@ref) is run
with `structure = ConstantStructure(P)` and ``\lambda = 0.03`` on both clean and noisy
(``\eta = 0.01``) derivative snapshots.

## Quantitative Results

### Three-Vortex Logarithmic Hamiltonian Recovery

```@example point_vortices
using AbstractNeuralNetworks: Chain, ConcatLayer, DictionaryLayer, FixedLinear,
                              NestedSymbolicChain, PolynomialLayer
using CairoMakie
using GeometricEquations: ODEProblem, PoissonODEProblem, invariants, isconstantbracket
using GeometricIntegrators: Gauss, integrate
using GeometricProblems: PointVorticesLinear
using Random
using SparseIdentification

include(joinpath(pkgdir(SparseIdentification), "docs", "plot_helpers.jl"))

params_pv = (Γ = [1.0, 1.5, 2.0],)
P_pv = PointVorticesLinear.poisson_matrix(params_pv.Γ)

# Verify the reference PoissonODEProblem metadata and collect 3 smooth non-colliding orbits
pv_ics = [
    [1.0, 0.0, -0.5, 0.9, -0.4, -0.85],
    [1.4, 0.2, -0.3, 0.6, -0.8, -0.7],
    [0.7, 0.5, -1.1, 0.2, 0.1, -1.2]
]
ref_pprob = PointVorticesLinear.poissonodeproblem(pv_ics[1];
    timespan = (0.0, 12.0), timestep = 0.05, parameters = params_pv)

Z_cols = Vector{Vector{Float64}}()
dZ_cols = Vector{Vector{Float64}}()
for ic in pv_ics
    sol_i = integrate(PointVorticesLinear.odeproblem(ic;
        timespan = (0.0, 12.0), timestep = 0.05, parameters = params_pv), Gauss(2))
    sd_i = SINDyData(sol_i)
    for j in 1:nsamples(sd_i)
        push!(Z_cols, sd_i.x[j])
        push!(dZ_cols, sd_i.ẋ[j])
    end
end
Z_pv = reduce(hcat, Z_cols)
dZ_pv = reduce(hcat, dZ_cols)
dZ_pv_noisy = dZ_pv .+ 0.01 .* randn(MersenneTwister(610), size(dZ_pv))

# Parameterless chain: pairwise log(rᵢⱼ²) + distractors (rᵢⱼ², rᵢⱼ⁻¹, linear state terms)
W_diff = [
    1.0  0.0 -1.0  0.0  0.0  0.0;
    0.0  1.0  0.0 -1.0  0.0  0.0;
    1.0  0.0  0.0  0.0 -1.0  0.0;
    0.0  1.0  0.0  0.0  0.0 -1.0;
    0.0  0.0  1.0  0.0 -1.0  0.0;
    0.0  0.0  0.0  1.0  0.0 -1.0
]
W_sum = [
    1.0 1.0 0.0 0.0 0.0 0.0;
    0.0 0.0 1.0 1.0 0.0 0.0;
    0.0 0.0 0.0 0.0 1.0 1.0
]
sq_fn(x) = x^2
inv_sqrt_fn(x) = 1 / sqrt(x)

pv_chain = NestedSymbolicChain(
    ConcatLayer(
        Chain(
            FixedLinear(W_diff),
            DictionaryLayer(6, ntuple(_ -> sq_fn, 6); channels = (1, 2, 3, 4, 5, 6)),
            FixedLinear(W_sum),
            DictionaryLayer(3, (log, log, log, identity, identity, identity,
                                inv_sqrt_fn, inv_sqrt_fn, inv_sqrt_fn);
                            channels = (1, 2, 3, 1, 2, 3, 1, 2, 3))
        ),
        PolynomialLayer(6, 1; include_constant = false)
    )
)

method_pv = HamiltonianSINDy(pv_chain; structure = ConstantStructure(P_pv), λ = 0.03)
res_clean = identify(SINDyData(Z_pv, dZ_pv), method_pv)
res_noisy = identify(SINDyData(Z_pv, dZ_pv_noisy), method_pv)

# Convert identified model to both PoissonODEProblem and ODEProblem
q0_test = pv_ics[1]
tspan_test = (0.0, 40.0)
dt_test = 0.02
pprob_id = PoissonODEProblem(res_noisy, tspan_test, dt_test, q0_test)
ode_id = ODEProblem(res_noisy, tspan_test, dt_test, q0_test)

c_true = [params_pv.Γ[1] * params_pv.Γ[2] / (4π),
          params_pv.Γ[1] * params_pv.Γ[3] / (4π),
          params_pv.Γ[2] * params_pv.Γ[3] / (4π)]

(
    library_size = nterms(pv_chain, 6),
    true_coeffs = round.(c_true; digits = 5),
    clean = (nterms = nterms(res_clean), max_err = maximum(abs, parameters(res_clean)[1:3] - c_true)),
    noisy = (nterms = nterms(res_noisy), max_err = round(maximum(abs, parameters(res_noisy)[1:3] - c_true); digits = 5),
             H = equations(res_noisy)),
    poisson_problem = (ref_const = isconstantbracket(ref_pprob),
                       id_const = isconstantbracket(pprob_id),
                       has_H_invariant = haskey(invariants(pprob_id), :H))
)
```

On clean data, [`HamiltonianSINDy`](@ref) recovers all three logarithmic pairwise coefficients to
``\sim 10^{-15}`` and sets all ``12`` distractors (``r_{ij}^2``, ``r_{ij}^{-1}``, and linear
coordinate terms) to exact zero. Under ``\eta = 0.01`` derivative noise, it recovers the exact
three-term logarithmic support with maximum coefficient error ``\approx 3.0 \times 10^{-4}``, and
`PoissonODEProblem(res_noisy, ...)` preserves the constant skew-symmetric bracket
(`isconstantbracket == true`) with the learned Hamiltonian attached as invariant `:H`.

### Vortex Trajectories and Invariant Conservation

```@example point_vortices
sol_ref = integrate(PointVorticesLinear.odeproblem(q0_test;
    timespan = tspan_test, timestep = dt_test, parameters = params_pv), Gauss(2))
sol_id = integrate(ode_id, Gauss(2))

idx = collect(eachindex(sol_ref.q))
ts = Float64[sol_ref.t[n] for n in idx]
X_ref = reduce(hcat, [collect(sol_ref.q[n]) for n in idx])
X_id = reduce(hcat, [collect(sol_id.q[n]) for n in idx])

# Confirm orbits remain well-separated and non-colliding
min_sep = minimum(axes(X_ref, 2)) do k
    z = X_ref[:, k]
    min(hypot(z[1] - z[3], z[2] - z[4]),
        hypot(z[1] - z[5], z[2] - z[6]),
        hypot(z[3] - z[5], z[4] - z[6]))
end
@assert min_sep > 1.0

H_true(z) = PointVorticesLinear.hamiltonian(0.0, z, params_pv)
I_true(z) = PointVorticesLinear.angular_momentum(0.0, z, params_pv)
a_id = (a = parameters(res_noisy),)
H_id(z) = res_noisy.hamiltonian.H(0.0, z, a_id)

H0 = H_true(q0_test)
Hid0 = H_id(q0_test)
I0 = I_true(q0_test)

dH_ref = [max(abs(H_true(X_ref[:, k]) - H0), 1e-16) for k in axes(X_ref, 2)]
dH_id_true = [max(abs(H_true(X_id[:, k]) - H0), 1e-16) for k in axes(X_id, 2)]
dHid_id = [max(abs(H_id(X_id[:, k]) - Hid0), 1e-16) for k in axes(X_id, 2)]
dI_ref = [max(abs(I_true(X_ref[:, k]) - I0), 1e-16) for k in axes(X_ref, 2)]
dI_id = [max(abs(I_true(X_id[:, k]) - I0), 1e-16) for k in axes(X_id, 2)]

apply_monograph_theme!()
fig = Figure(size = (960, 430))

# Panel (a): Planar 3-vortex trajectories (t ∈ [0, 20])
mask20 = ts .<= 20.0
v_colors = (MONOGRAPH_PALETTE.blue, MONOGRAPH_PALETTE.vermilion, MONOGRAPH_PALETTE.bluish_green)

ax_v = Axis(fig[1, 1];
    xlabel = L"$x$",
    ylabel = L"$y$",
    aspect = DataAspect(),
    title = "(a) Three-vortex trajectories (t ∈ [0, 20])")
for i in 1:3
    lines!(ax_v, vec(X_ref[2i - 1, mask20]), vec(X_ref[2i, mask20]);
        color = (MONOGRAPH_PALETTE.black, 0.85), linewidth = 2.0,
        label = i == 1 ? "Reference (vortices 1–3)" : nothing)
    lines!(ax_v, vec(X_id[2i - 1, mask20]), vec(X_id[2i, mask20]);
        color = v_colors[i], linestyle = :dash, linewidth = 1.6,
        label = "Identified vortex $i (Γ = $(params_pv.Γ[i]))")
    scatter!(ax_v, [q0_test[2i - 1]], [q0_test[2i]];
        color = v_colors[i], markersize = 8, strokecolor = MONOGRAPH_PALETTE.black, strokewidth = 0.8)
end
Legend(fig[2, 1], ax_v; orientation = :horizontal, nbanks = 2,
    tellheight = true, tellwidth = false)

# Panel (b): Hamiltonian and angular momentum conservation over t ∈ [0, 40]
ax_inv = Axis(fig[1, 2];
    yscale = log10,
    xlabel = L"Time $t$",
    ylabel = L"Invariant error $|\Delta H(t)|,\; |\Delta I(t)|$",
    title = "(b) Hamiltonian and angular impulse errors")
lines!(ax_inv, ts, dH_id_true;
    color = MONOGRAPH_PALETTE.vermilion, linewidth = 1.8, label = "Identified (true H)")
lines!(ax_inv, ts, dHid_id;
    color = MONOGRAPH_PALETTE.blue, linewidth = 1.7, label = "Identified (learned H, Gauss2)")
lines!(ax_inv, ts, dI_id;
    color = MONOGRAPH_PALETTE.bluish_green, linestyle = :dash, linewidth = 1.7,
    label = "Identified (angular impulse I)")
lines!(ax_inv, ts, dH_ref;
    color = MONOGRAPH_PALETTE.black, linestyle = :dot, linewidth = 1.6,
    label = "Reference (true H, Gauss2)")
lines!(ax_inv, ts, dI_ref;
    color = MONOGRAPH_PALETTE.orange, linestyle = :dashdot, linewidth = 1.5,
    label = "Reference (angular impulse I)")
Legend(fig[2, 2], ax_inv; orientation = :horizontal, nbanks = 3,
    tellheight = true, tellwidth = false)

save_figure("point_vortices_orbits_invariants.png", fig)
nothing # hide
```

![Three-vortex planar trajectories and Hamiltonian and angular impulse conservation](point_vortices_orbits_invariants.png)

## Discussion

1. **Exact rotational and translational symmetry from pairwise-distance features.** Because the
   identified Hamiltonian depends solely on the Euclidean squared separations ``r_{ij}^2``, it is
   manifestly invariant under simultaneous planar rotations and translations of all three vortices.
   By Noether's theorem for the constant Poisson bracket ``P``, the learned dynamics conserve
   not only the learned energy ``H_{\mathrm{id}}(z)`` (preserved by `Gauss(2)` to
   ``\sim 10^{-15}``) but also the exact rotational angular impulse ``I(z)`` to machine precision
   (``\sim 10^{-15}``, because `Gauss(2)` conserves all quadratic invariants identically!).
2. **Expressing multi-coordinate Euclidean interactions with `AbstractNeuralNetworks.Chain`.**
   Built-in univariate bases act on single state components or one-dimensional differences.
   Composing `FixedLinear`, `DictionaryLayer`, and `ConcatLayer` inside a parameterless
   `NestedSymbolicChain` lets [`HamiltonianSINDy`](@ref) symbolically differentiate arbitrary
   two- and three-dimensional pairwise potentials while remaining a single linear sparse regression
   problem in the scalar Hamiltonian weights.
3. **Multi-orbit excitation separates logarithmic from algebraic decay.** On a single nearly
   equilateral three-vortex orbit, a pair distance ``r_{ij}(t)`` can vary over only a narrow
   interval where ``\log(r_{ij}^2)`` and ``r_{ij}^{-1}`` have closely correlated gradients.
   Sampling three diverse non-collinear initial triangles breaks this correlation and distinguishes
   the exact logarithmic potential cleanly from both quadratic and inverse-distance distractors.
