
# ─────────────────────────────────────────────────────────────────────────────────────────────
# Galerkin Weak SINDy and Weak Hamiltonian SINDy
#
# Moves the time derivative off noisy or non-uniformly sampled trajectories onto smooth
# compactly supported polynomial test functions `ψ_m(τ) = (1 - τ²)^p` via integration by parts
# (Messenger & Bortz 2021, doi:10.1137/20M1343166).
# ─────────────────────────────────────────────────────────────────────────────────────────────

"""
    WeakTestBasis(; order = 4, nsubdomains = 0, points_per_subdomain = 0)

Compactly supported polynomial test-function basis `ψ_m(τ) = (1 - τ²)^p` on grid-aligned time
subdomains `[t_{i₁}, t_{i₂}]`, for weak-form identification with [`WeakData`](@ref).

# Keywords

  - `order::Int = 4`: polynomial exponent `p ≥ 2` (so both `ψ_m` and `ψ_m'` vanish at endpoints)
  - `nsubdomains::Int = 0`: number of subdomains (`0` selects `min(100, N - K + 1)` automatically)
  - `points_per_subdomain::Int = 0`: grid nodes `K` per subdomain (`0` selects
    `N ≥ 5 ? clamp(N ÷ 4, 5, 41) : N`; explicit values must satisfy `K ≥ 3`)
"""
struct WeakTestBasis
    order::Int
    nsubdomains::Int
    points_per_subdomain::Int

    function WeakTestBasis(; order::Int = 4, nsubdomains::Int = 0,
            points_per_subdomain::Int = 0)
        order ≥ 2 ||
            throw(ArgumentError("test function order must be ≥ 2, got $order"))
        nsubdomains ≥ 0 ||
            throw(ArgumentError("nsubdomains must be ≥ 0, got $nsubdomains"))
        (points_per_subdomain == 0 || points_per_subdomain ≥ 3) || throw(ArgumentError(
            "points_per_subdomain must be 0 (auto) or ≥ 3, got $points_per_subdomain"))
        return new(order, nsubdomains, points_per_subdomain)
    end
end

# Evaluate `ψ_m(τ) = (1 - τ²)^p` and `ψ_m'(t) = -(2p / h_m) τ (1 - τ²)^(p - 1)` on a local
# subdomain grid `t_sub`. Endpoints vanish identically and `τ` is clamped to `[-1, 1]` so large
# time offsets in `Float32` never produce `1 - τ² < 0`.
function _weak_test_values(p::Int, t_sub::AbstractVector{R}) where {R <: AbstractFloat}
    K = length(t_sub)
    ta = t_sub[1]
    tb = t_sub[K]
    h_m = (tb - ta) / R(2)
    (isfinite(h_m) && h_m > zero(R)) || throw(ArgumentError(
        "weak subdomain has non-positive or non-finite half-width h_m = $h_m in $R"))
    c_m = ta + h_m

    ψ = zeros(R, K)
    dψ = zeros(R, K)
    @inbounds for l in 2:(K - 1)
        τ = clamp((t_sub[l] - c_m) / h_m, -one(R), one(R))
        u = max(zero(R), (one(R) - τ) * (one(R) + τ))
        u_pm1 = u^(p - 1)
        ψ[l] = u_pm1 * u
        dψ[l] = -(R(2 * p) / h_m) * τ * u_pm1
    end
    return (ψ, dψ, h_m)
end

# Composite trapezoidal weights over the actual local panel widths `t_sub[l + 1] - t_sub[l]`.
function _trapezoidal_weights(t_sub::AbstractVector{R}) where {R <: AbstractFloat}
    K = length(t_sub)
    w = Vector{R}(undef, K)
    @inbounds begin
        dt_first = t_sub[2] - t_sub[1]
        (isfinite(dt_first) && dt_first > zero(R)) || throw(ArgumentError(
            "weak subdomain panel width must be finite and positive in $R, got $dt_first"))
        w[1] = dt_first / R(2)
        prev_dt = dt_first
        for l in 2:(K - 1)
            next_dt = t_sub[l + 1] - t_sub[l]
            (isfinite(next_dt) && next_dt > zero(R)) || throw(ArgumentError(
                "weak subdomain panel width must be finite and positive in $R, got $next_dt"))
            w[l] = (prev_dt + next_dt) / R(2)
            prev_dt = next_dt
        end
        w[K] = prev_dt / R(2)
    end
    return w
end

# Build `M` distinct grid-aligned subdomains of `K` nodes and normalised composite trapezoidal
# quadrature weights `w_ψ[l, m] = w_l ψ_m(t_l) / L_m` and `w_dψ[l, m] = w_l ψ_m'(t_l) / L_m`.
function _weak_quadrature(
        basis::WeakTestBasis, t::AbstractVector, ::Type{R}) where {R <: AbstractFloat}
    N = length(t)
    N ≥ 3 ||
        throw(ArgumentError("weak formulation requires at least 3 time points, got $N"))

    K = if basis.points_per_subdomain == 0
        N ≥ 5 ? clamp(N ÷ 4, 5, 41) : N
    else
        basis.points_per_subdomain
    end
    K ≤ N || throw(ArgumentError(
        "points_per_subdomain ($K) exceeds number of time points ($N)"))

    max_sub = N - K + 1
    M = basis.nsubdomains == 0 ? min(100, max_sub) : basis.nsubdomains
    M ≤ max_sub || throw(ArgumentError(
        "nsubdomains ($M) exceeds maximum distinct subdomains ($max_sub) for " *
        "N = $N and points_per_subdomain = $K"))

    starts = if M == 1
        [1]
    else
        [1 + Int((Int128(m - 1) * Int128(max_sub - 1)) ÷ Int128(M - 1)) for m in 1:M]
    end

    t_R = t isa Vector{R} ? t : R[R(tk) for tk in t]
    w_ψ = Matrix{R}(undef, K, M)
    w_dψ = Matrix{R}(undef, K, M)

    for m in 1:M
        i1 = starts[m]
        t_sub = view(t_R, i1:(i1 + K - 1))
        ψ, dψ, _ = _weak_test_values(basis.order, t_sub)
        w = _trapezoidal_weights(t_sub)
        L_m = zero(R)
        @inbounds for l in 1:K
            L_m += w[l] * ψ[l]
        end
        (isfinite(L_m) && L_m > zero(R)) || throw(ArgumentError(
            "weak subdomain $m has non-positive or non-finite normalisation integral L_m = $L_m in $R"))
        @inbounds for l in 1:K
            w_ψ[l, m] = (w[l] * ψ[l]) / L_m
            w_dψ[l, m] = (w[l] * dψ[l]) / L_m
        end
        (all(isfinite, view(w_ψ, :, m)) && all(isfinite, view(w_dψ, :, m))) ||
            throw(ArgumentError("weak quadrature weights overflowed $R on subdomain $m"))
    end

    return (starts, K, w_ψ, w_dψ)
end

function _weak_work_type(problem::WeakData)
    return _concrete_numeric_float_type(
        promote_type(_element_type(problem.t), _data_eltype(problem.x)))
end

# Integrate `-∫ ψ_m'(t) z(t) dt / L_m` for every state component and subdomain.
function _weak_integrate_rhs(X_mat::Matrix{T}, starts::Vector{Int}, K::Int,
        w_dψ::Matrix{R}) where {T, R <: AbstractFloat}
    d = size(X_mat, 1)
    M = length(starts)
    B = Matrix{T}(undef, d, M)
    @inbounds for m in 1:M
        i1 = starts[m]
        for i in 1:d
            acc = zero(T)
            for l in 1:K
                acc += w_dψ[l, m] * X_mat[i, i1 + l - 1]
            end
            B[i, m] = -acc
        end
    end
    return B
end

# Integrate `∫ ψ_m(t) Θ(z(t)) dt / L_m` for every library column and subdomain.
function _weak_integrate_basis(Θ::AbstractMatrix, starts::Vector{Int}, K::Int,
        w_ψ::Matrix{R}, ::Type{T_eff}) where {R <: AbstractFloat, T_eff}
    n_cols = size(Θ, 2)
    M = length(starts)
    G = Matrix{T_eff}(undef, M, n_cols)
    @inbounds for k in 1:n_cols
        for m in 1:M
            i1 = starts[m]
            acc = zero(T_eff)
            for l in 1:K
                acc += w_ψ[l, m] * Θ[i1 + l - 1, k]
            end
            G[m, k] = acc
        end
    end
    return G
end

# Function barrier after `evaluate` (whose return type is `Any`) so weak quadrature and sparse
# regression run with concrete `Θ` and `T_eff`.
function _weak_sindy_solve(
        Θ::AbstractMatrix, X_mat::Matrix{T}, starts::Vector{Int}, K::Int,
        w_ψ::Matrix{R}, w_dψ::Matrix{R}, method::SINDy, solver, constraints) where {
        T, R <: AbstractFloat}
    all(isfinite, Θ) ||
        throw(ArgumentError("basis evaluation on WeakData produced non-finite values"))

    T_eff = float(promote_type(T, _element_type(Θ)))
    n_cols = size(Θ, 2)
    d = size(X_mat, 1)
    _validate_sindy_constraints(constraints, n_cols, d)

    G = _weak_integrate_basis(Θ, starts, K, w_ψ, T_eff)
    B_raw = _weak_integrate_rhs(X_mat, starts, K, w_dψ)
    B = T_eff === T ? B_raw : Matrix{T_eff}(B_raw)
    (all(isfinite, G) && all(isfinite, B)) ||
        throw(ArgumentError("weak quadrature produced non-finite values"))

    Ξ = _linear_sparsify(G, B, sparsity_threshold(method), nloops(method),
        normalize_columns(method), ridge_penalty(method), solver, constraints)
    return SINDyResult(method, Ξ)
end

function identify(problem::WeakData, method::SINDy;
        solver::AbstractSolver = JuliaLeastSquare(),
        test_basis = WeakTestBasis(),
        constraints = nothing)
    test_basis isa WeakTestBasis || throw(ArgumentError(
        "test_basis must be a WeakTestBasis, got $(typeof(test_basis))"))

    T = _weak_work_type(problem)
    R = real(T)
    X_mat = _as_typed_matrix(problem.x, T)
    all(isfinite, X_mat) ||
        throw(ArgumentError("WeakData state data x contains non-finite values"))

    starts, K, w_ψ, w_dψ = _weak_quadrature(test_basis, problem.t, R)
    Θ = evaluate(X_mat, method.basis)
    return _weak_sindy_solve(Θ, X_mat, starts, K, w_ψ, w_dψ, method, solver, constraints)
end

function identify(problem::WeakData, method::HamiltonianSINDy;
        solver::AbstractSolver = JuliaLeastSquare(),
        test_basis = WeakTestBasis(),
        constraints = nothing)
    nd = statedimension(problem)
    iseven(nd) ||
        throw(ArgumentError("a Hamiltonian system needs an even state dimension, got $nd"))
    test_basis isa WeakTestBasis || throw(ArgumentError(
        "test_basis must be a WeakTestBasis, got $(typeof(test_basis))"))

    hfuns = hamiltonian_functions(method.basis, nd ÷ 2)
    _validate_hamiltonian_constraints(constraints, hfuns.nparam)

    T = _weak_work_type(problem)
    R = real(T)
    X_mat = _as_typed_matrix(problem.x, T)
    all(isfinite, X_mat) ||
        throw(ArgumentError("WeakData state data x contains non-finite values"))

    starts, K, w_ψ, w_dψ = _weak_quadrature(test_basis, problem.t, R)
    Θ_H = _hamiltonian_design_matrix(hfuns, eachcol(X_mat), T)
    all(isfinite, Θ_H) || throw(ArgumentError(
        "symplectic-gradient design matrix Θ_H contains non-finite values"))

    M = length(starts)
    nparam = hfuns.nparam
    G_H = Matrix{T}(undef, M * nd, nparam)
    @inbounds for k in 1:nparam
        for m in 1:M
            i1 = starts[m]
            row_offset = (m - 1) * nd
            for i in 1:nd
                acc = zero(T)
                for l in 1:K
                    acc += w_ψ[l, m] * Θ_H[(i1 + l - 2) * nd + i, k]
                end
                G_H[row_offset + i, k] = acc
            end
        end
    end

    b_H = vec(_weak_integrate_rhs(X_mat, starts, K, w_dψ))
    (all(isfinite, G_H) && all(isfinite, b_H)) ||
        throw(ArgumentError("weak Hamiltonian quadrature produced non-finite values"))

    coeffs = vec(_linear_sparsify(
        G_H, reshape(b_H, 1, :), sparsity_threshold(method), nloops(method),
        normalize_columns(method), ridge_penalty(method), solver, constraints))
    return HamiltonianSINDyResult(method, coeffs, hfuns)
end
