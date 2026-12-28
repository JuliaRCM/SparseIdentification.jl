```@meta
CurrentModule = SparseIdentification
```

# Lorenz Attractor

## Problem Statement

The Lorenz-63 system is the canonical chaotic benchmark for sparse identification
[BruntonProctorKutz2016](@ref). Sensitive dependence on initial conditions limits direct
trajectory matching to a few Lyapunov times, while high-frequency measurement noise on sampled
trajectories degrades numerical differentiation severely. This benchmark evaluates clean
state-space recovery with [`SINDy`](@ref) and compares finite-difference [`SINDy`](@ref) against
Galerkin Weak SINDy ([`WeakData`](@ref), [`WeakTestBasis`](@ref)) [MessengerBortz2021](@ref)
across a sweep of trajectory measurement noise levels.

## Mathematical Formulation

The state ``x = (x_1, x_2, x_3)^\top \in \mathbb{R}^3`` obeys

```math
\begin{aligned}
\dot{x}_1 &= \sigma (x_2 - x_1), \\
\dot{x}_2 &= x_1 (\rho - x_3) - x_2, \\
\dot{x}_3 &= x_1 x_2 - \beta x_3,
\end{aligned}
```

with the standard chaotic parameters ``\sigma = 10``, ``\rho = 28``, and ``\beta = 8/3``. The
right-hand side is quadratic with seven nonzero terms inside the 10-term degree-2 polynomial
library ``[1,\; x_1,\; x_2,\; x_3,\; x_1^2,\; x_1 x_2,\; x_1 x_3,\; x_2^2,\; x_2 x_3,\; x_3^2]``.
The largest Lyapunov exponent is ``\lambda_{\max} \approx 0.906``, corresponding to a Lyapunov time
``\tau_L = \lambda_{\max}^{-1} \approx 1.10``.

## Identification Setup

Two data regimes are tested with explicitly seeded random number generators:

1. **Clean state-space snapshots:** ``N = 1000`` states drawn from ``\mathcal{N}(0, 100 I_3)``
   paired with exact derivatives, identified via [`SINDy`](@ref) over `CompoundBasis(polyorder = 2)`
   at ``\lambda = 0.1``.
2. **Noisy trajectory sweep:** A single chaotic trajectory is integrated from
   ``x_0 = (-8, 7, 27)^\top`` over ``t \in [0, 20]`` with `GeometricIntegrators.RK4()` at
   ``\Delta t = 0.005`` (``N = 4001`` samples) and corrupted by additive Gaussian state noise
   ``\eta \in \{0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0\}``. At each noise level:
   - **Finite-difference SINDy** estimates interior derivatives by central differences
     ``(x_{k+1} - x_{k-1}) / (2 \Delta t)`` and solves [`SINDyData`](@ref) at ``\lambda = 0.35``.
   - **Weak SINDy** passes `(t, X_noisy)` directly to [`WeakData`](@ref) with
     `WeakTestBasis(order = 4, nsubdomains = 200, points_per_subdomain = 41)` and the same
     [`SINDy`](@ref) method (``\lambda = 0.35``), transferring the time derivative analytically
     onto compactly supported test functions ``\psi_m(\tau) = (1 - \tau^2)^4``.

## Quantitative Results

### Clean State-Space Recovery

```@example lorenz
using CairoMakie
using GeometricEquations: ODEProblem
using GeometricIntegrators: RK4, integrate
using Random
using SparseIdentification

include(joinpath(pkgdir(SparseIdentification), "docs", "src", "plot_helpers.jl"))

σ, ρ, β = 10.0, 28.0, 8.0 / 3.0

function lorenz_v!(v, t, q, params)
    v[1] = σ * (q[2] - q[1])
    v[2] = q[1] * (ρ - q[3]) - q[2]
    v[3] = q[1] * q[2] - β * q[3]
    return v
end

truth = zeros(10, 3)
truth[2, 1] = -σ;  truth[3, 1] = σ
truth[2, 2] = ρ;   truth[3, 2] = -1.0;  truth[7, 2] = -1.0
truth[4, 3] = -β;  truth[6, 3] = 1.0

basis = CompoundBasis(polyorder = 2, trigonometric = 0)

rng_ss = MersenneTwister(401)
X_ss = 10.0 .* randn(rng_ss, 3, 1000)
dX_ss = reduce(hcat, [let v = zeros(3); lorenz_v!(v, 0.0, X_ss[:, j], nothing); v end
                      for j in axes(X_ss, 2)])

res_clean = identify(SINDyData(X_ss, dX_ss), SINDy(basis; λ = 0.1))
(
    clean_nterms = nterms(res_clean),
    clean_max_err = maximum(abs, parameters(res_clean) - truth),
    clean_equations = equations(res_clean)
)
```

On clean state-space snapshots, all seven coefficients are recovered to ``\sim 10^{-14}`` with
exact support.

### Noisy Trajectory Sweep: Finite-Difference SINDy versus Weak SINDy

```@example lorenz
Δt = 0.005
x0 = [-8.0, 7.0, 27.0]
sol_ref = integrate(ODEProblem(lorenz_v!, (0.0, 20.0), Δt, x0), RK4())
idx = collect(eachindex(sol_ref.q))
ts = Float64[sol_ref.t[n] for n in idx]
X_traj = reduce(hcat, [collect(sol_ref.q[n]) for n in idx])

method = SINDy(basis; λ = 0.35)
tb = WeakTestBasis(order = 4, nsubdomains = 200, points_per_subdomain = 41)

sigmas = [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
err_fd = Float64[]
err_wk = Float64[]
k_fd = Int[]
k_wk = Int[]
results_fd = Any[]
results_wk = Any[]

for (i, η) in enumerate(sigmas)
    rng_i = MersenneTwister(500 + i)
    Xn = η == 0.0 ? X_traj : X_traj .+ η .* randn(rng_i, size(X_traj))

    dXn = (Xn[:, 3:end] .- Xn[:, 1:(end - 2)]) ./ (2 * Δt)
    Xint = Xn[:, 2:(end - 1)]

    r_fd = identify(SINDyData(Xint, dXn), method)
    r_wk = identify(WeakData(ts, Xn), method; test_basis = tb)

    push!(err_fd, maximum(abs, parameters(r_fd) - truth))
    push!(err_wk, maximum(abs, parameters(r_wk) - truth))
    push!(k_fd, nterms(r_fd))
    push!(k_wk, nterms(r_wk))
    push!(results_fd, r_fd)
    push!(results_wk, r_wk)
end

mid_idx = findfirst(==(0.25), sigmas)
res_fd_mid = results_fd[mid_idx]
res_wk_mid = results_wk[mid_idx]

(
    sigmas = sigmas,
    err_fd = round.(err_fd; sigdigits = 3),
    err_wk = round.(err_wk; sigdigits = 3),
    k_fd = k_fd,
    k_wk = k_wk,
    weak_equations_at_025 = equations(res_wk_mid)
)
```

Across every tested noise amplitude up to ``\eta = 1.0``, Weak SINDy recovers the exact 7-term
support and reduces maximum coefficient error substantially at every noise level (by up to two
orders of magnitude at low noise, and from ``2.62`` to ``0.039`` at ``\eta = 0.25``).

### Attractor Projections, Lyapunov Horizon, and Noise-Sweep Curves

```@example lorenz
sol_wk = integrate(ODEProblem(res_wk_mid, (0.0, 20.0), Δt, x0), RK4())
sol_fd = integrate(ODEProblem(res_fd_mid, (0.0, 20.0), Δt, x0), RK4())

X_wk = reduce(hcat, [collect(sol_wk.q[n]) for n in idx])
X_fd = reduce(hcat, [collect(sol_fd.q[n]) for n in idx])

# Figure 1: (x₁, x₃) attractor projection and Lyapunov-horizon x₁(t) comparison
apply_monograph_theme!()
fig_att = Figure(size = (880, 400))

ax1 = Axis(fig_att[1, 1];
    xlabel = L"$x_1$",
    ylabel = L"$x_3$",
    title = "(a) Attractor projection (η = 0.25)")
lines!(ax1, vec(X_traj[1, :]), vec(X_traj[3, :]);
    color = MONOGRAPH_PALETTE.black, linewidth = 1.3, label = "Reference")
lines!(ax1, vec(X_wk[1, :]), vec(X_wk[3, :]);
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.2,
    label = "Weak SINDy")
Legend(fig_att[2, 1], ax1; orientation = :horizontal, tellheight = true, tellwidth = false)

horizon_mask = ts .<= 10.0
ax2 = Axis(fig_att[1, 2];
    xlabel = L"Time $t$",
    ylabel = L"$x_1(t)$",
    title = "(b) Lyapunov-horizon rollout (η = 0.25)")
lines!(ax2, ts[horizon_mask], vec(X_traj[1, horizon_mask]);
    color = MONOGRAPH_PALETTE.black, linewidth = 2.0, label = "Reference")
lines!(ax2, ts[horizon_mask], vec(X_wk[1, horizon_mask]);
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.6,
    label = "Weak SINDy")
lines!(ax2, ts[horizon_mask], vec(X_fd[1, horizon_mask]);
    color = MONOGRAPH_PALETTE.vermilion, linestyle = :dot, linewidth = 1.6,
    label = "FD-SINDy")
Legend(fig_att[2, 2], ax2; orientation = :horizontal, tellheight = true, tellwidth = false)

save_figure("lorenz_attractor_horizon.png", fig_att)

# Figure 2: noise-sweep coefficient error and recovered support size
fig_ns = Figure(size = (880, 350))
x_pos = 1:length(sigmas)
x_labels = [η == 0.0 ? "0" : string(η) for η in sigmas]

ax_err = Axis(fig_ns[1, 1];
    yscale = log10,
    xticks = (x_pos, x_labels),
    xlabel = L"Measurement noise $\eta$",
    ylabel = L"$\max\,|\Xi_{\mathrm{id}} - \Xi_{\mathrm{true}}|$",
    title = "(a) Maximum coefficient error")
lines!(ax_err, x_pos, err_fd;
    color = MONOGRAPH_PALETTE.vermilion, linewidth = 1.8, label = "FD-SINDy")
scatter!(ax_err, x_pos, err_fd;
    color = MONOGRAPH_PALETTE.vermilion, marker = :utriangle, markersize = 8)
lines!(ax_err, x_pos, err_wk;
    color = MONOGRAPH_PALETTE.blue, linewidth = 1.8, label = "Weak SINDy")
scatter!(ax_err, x_pos, err_wk;
    color = MONOGRAPH_PALETTE.blue, marker = :circle, markersize = 7)
axislegend(ax_err; position = :lt)

ax_k = Axis(fig_ns[1, 2];
    xticks = (x_pos, x_labels),
    yticks = 5:10,
    limits = (nothing, (5.5, 9.8)),
    xlabel = L"Measurement noise $\eta$",
    ylabel = L"Active terms $k$",
    title = "(b) Recovered support size")
hlines!(ax_k, [7];
    color = MONOGRAPH_PALETTE.bluish_green, linestyle = :dot, linewidth = 1.5,
    label = "True support (7)")
lines!(ax_k, x_pos, k_fd;
    color = MONOGRAPH_PALETTE.vermilion, linewidth = 1.8, label = "FD-SINDy")
scatter!(ax_k, x_pos, k_fd;
    color = MONOGRAPH_PALETTE.vermilion, marker = :utriangle, markersize = 8)
lines!(ax_k, x_pos, k_wk;
    color = MONOGRAPH_PALETTE.blue, linestyle = :dash, linewidth = 1.8, label = "Weak SINDy")
scatter!(ax_k, x_pos, k_wk;
    color = MONOGRAPH_PALETTE.blue, marker = :circle, markersize = 7)
axislegend(ax_k; position = :lt)

save_figure("lorenz_noise_sweep.png", fig_ns)
nothing # hide
```

![Lorenz attractor projection and Lyapunov-horizon rollout comparing Weak SINDy and FD-SINDy](lorenz_attractor_horizon.png)

![Noise-sweep coefficient error and recovered support size for FD-SINDy and Weak SINDy on Lorenz](lorenz_noise_sweep.png)

## Discussion

1. **Weak integration suppresses differentiation noise amplification.** Central differences amplify
   white state noise of amplitude ``\eta`` by ``\mathcal{O}(\eta / \Delta t)``; at
   ``\Delta t = 0.005`` and ``\eta = 0.25``, finite-difference derivative noise has standard
   deviation ``\eta / (\sqrt{2}\,\Delta t) \approx 35`` (with peak pointwise errors exceeding
   ``100``).
   Integration by parts in [`WeakData`](@ref) averages over ``41``-point subdomains weighted by
   smooth compactly supported test functions ``\psi_m`` and ``\psi_m'``, reducing both truncation
   error at ``\eta = 0`` (from ``4.9 \times 10^{-2}`` to ``1.2 \times 10^{-4}``) and noise-induced
   coefficient error across the entire sweep.
2. **Chaotic horizon versus attractor fidelity.** Because ``\lambda_{\max} \approx 0.906``,
   even a small parameter error grows exponentially along individual trajectories, so pointwise
   trajectory matching holds only over a finite Lyapunov window (visible around ``t \approx 4\text{--}6``
   in panel (b), where Weak SINDy tracks the reference significantly longer than FD-SINDy). Beyond
   that horizon, the Weak SINDy model still reproduces the two-lobed butterfly attractor geometry
   faithfully, confirming that coefficient accuracy and support recovery—not indefinite pointwise
   trajectory tracking—are the right evaluation metrics for chaotic systems.
3. **Attractor geometry and conditioning.** A trajectory confined to the strange attractor
   (Hausdorff dimension ``\approx 2.06``) spans a lower-dimensional subset of ``\mathbb{R}^3``
   than ambient state-space snapshots. For noisy experimental trajectories where exact derivatives
   are unavailable, combining trajectory data with [`WeakData`](@ref) recovers the governing
   equations cleanly without needing off-attractor sampling; see [Sparse Identification](@ref).
