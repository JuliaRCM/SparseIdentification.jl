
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
    `N ≥ 5 ? clamp(N ÷ 4, 5, 41) : N`; explicit values must satisfy `K ≥ 4`)

Weak-form regression assembles `M` normalised subdomain rows rather than `N` snapshot rows, so
regularisation parameters (`λ`, `γ`) may need retuning relative to [`SINDyData`](@ref)
(especially when `normalize_columns = false`). Quadrature and regression run in the promoted
floating type of `problem.t` and `problem.x`.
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
        (points_per_subdomain == 0 || points_per_subdomain ≥ 4) || throw(ArgumentError(
            "points_per_subdomain must be 0 (auto) or ≥ 4, got $points_per_subdomain"))
        return new(order, nsubdomains, points_per_subdomain)
    end
end

# Evaluate `ψ_m(τ) = (1 - τ²)^p` and `ψ_m'(t) = -(2p / h_m) τ (1 - τ²)^(p - 1)` on a local
# subdomain grid `t_sub`. Endpoints vanish identically, finite spans compute `τ` from local
# differences `(t_sub[l] - ta) - h_m` so large time offsets preserve midpoint symmetry, and `τ`
# is clamped to `[-1, 1]` so rounding never produces `1 - τ² < 0`.
function _weak_test_values!(
        ψ::Vector{R}, dψ::Vector{R}, p::Int, t_sub::AbstractVector{R}) where {
        R <: AbstractFloat}
    K = length(t_sub)
    ta = t_sub[1]
    tb = t_sub[K]
    span = tb - ta
    finite_span = isfinite(span)
    h_m = finite_span ? span / R(2) : (tb / R(2) - ta / R(2))
    (isfinite(h_m) && h_m > zero(R)) || throw(ArgumentError(
        "weak subdomain has non-positive or non-finite half-width h_m = $h_m in $R"))
    c_m = finite_span ? zero(R) : (ta / R(2) + tb / R(2))

    @inbounds begin
        ψ[1] = zero(R)
        ψ[K] = zero(R)
        dψ[1] = zero(R)
        dψ[K] = zero(R)
        for l in 2:(K - 1)
            τ = clamp(
                finite_span ? (((t_sub[l] - ta) - h_m) / h_m) : ((t_sub[l] - c_m) / h_m),
                -one(R), one(R))
            u = max(zero(R), (one(R) - τ) * (one(R) + τ))
            u_pm1 = u^(p - 1)
            ψ[l] = u_pm1 * u
            dψ[l] = -(R(2) * R(p) / h_m) * τ * u_pm1
        end
    end
    return h_m
end

function _weak_test_values(p::Int, t_sub::AbstractVector{R}) where {R <: AbstractFloat}
    K = length(t_sub)
    ψ = Vector{R}(undef, K)
    dψ = Vector{R}(undef, K)
    h_m = _weak_test_values!(ψ, dψ, p, t_sub)
    return (ψ, dψ, h_m)
end

# Composite trapezoidal weights over the actual local panel widths `t_sub[l + 1] - t_sub[l]`.
function _trapezoidal_weights!(w::Vector{R}, t_sub::AbstractVector{R}) where {
        R <: AbstractFloat}
    K = length(t_sub)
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
            dt_sum = prev_dt + next_dt
            w[l] = isfinite(dt_sum) ? dt_sum / R(2) : (prev_dt / R(2) + next_dt / R(2))
            prev_dt = next_dt
        end
        w[K] = prev_dt / R(2)
    end
    return w
end

const _GridInt = Union{
    Bool, Int8, Int16, Int32, Int64, Int128,
    UInt8, UInt16, UInt32, UInt64, UInt128, BigInt
}

# Convert time grid `t` to `Vector{R}`, shifting built-in integer grids in `BigInt` and
# finite-span `AbstractFloat` grids in their input type before narrowing so large offsets
# preserve local panel widths without integer wrap or overflow.
function _weak_time_grid(t::AbstractVector, ::Type{R}) where {R <: AbstractFloat}
    t isa Vector{R} && return t
    eltype(t) === R && return Vector{R}(t)
    t0 = first(t)
    if all(tk -> tk isa _GridInt, t)
        t0_bi = BigInt(t0)
        return R[R(BigInt(tk) - t0_bi) for tk in t]
    end
    if all(tk -> tk isa AbstractFloat, t)
        span = last(t) - t0
        if isfinite(span) && isfinite(R(span))
            return R[R(tk - t0) for tk in t]
        end
    end
    return R[R(tk) for tk in t]
end

# Build `M` distinct grid-aligned subdomains of `K` nodes and normalised composite trapezoidal
# quadrature weights `w_ψ[l, m] = w_l ψ_m(t_l) / L_m` and `w_dψ[l, m] = w_l ψ_m'(t_l) / L_m`.
function _weak_quadrature(
        basis::WeakTestBasis, t::AbstractVector, ::Type{R}) where {R <: AbstractFloat}
    N = length(t)
    N ≥ 4 ||
        throw(ArgumentError("weak formulation requires at least 4 time points, got $N"))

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

    t_R = _weak_time_grid(t, R)
    w_ψ = Matrix{R}(undef, K, M)
    w_dψ = Matrix{R}(undef, K, M)
    ψ = Vector{R}(undef, K)
    dψ = Vector{R}(undef, K)
    w = Vector{R}(undef, K)
    tol_dψ = sqrt(eps(R))

    for m in 1:M
        i1 = starts[m]
        t_sub = view(t_R, i1:(i1 + K - 1))
        h_m = _weak_test_values!(ψ, dψ, basis.order, t_sub)
        _trapezoidal_weights!(w, t_sub)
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
        s_dψ = sum(x -> abs(x) * h_m, view(w_dψ, :, m))
        (isfinite(s_dψ) && s_dψ > tol_dψ) || throw(ArgumentError(
            "weak subdomain $m has degenerate derivative weights " *
            "(scaled L1 norm $s_dψ must be finite and > $tol_dψ in $R); " *
            "increase points_per_subdomain or reduce order"))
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

# Function barrier so weak quadrature and sparse regression run with concrete `Θ` and `T_eff`.
function _weak_sindy_solve(
        Θ::AbstractMatrix, X_mat::Matrix{T}, starts::Vector{Int}, K::Int,
        w_ψ::Matrix{R}, w_dψ::Matrix{R}, method::SINDy, solver, constraints) where {
        T, R <: AbstractFloat}
    T_eff = _concrete_numeric_float_type(promote_type(T, _element_type(Θ)))
    all(isfinite, Θ) ||
        throw(ArgumentError("basis evaluation on WeakData produced non-finite values"))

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
    all(isfinite, Ξ) || throw(ArgumentError(
        "weak SINDy regression produced non-finite coefficients"))
    return SINDyResult(method, Ξ)
end

function _identify_parametric_weak_sindy(
        problem::WeakData, method::SINDy, solver, test_basis::WeakTestBasis,
        constraints, initial_params, rng)
    chain = method.basis::Chain
    d = statedimension(problem)
    input_dimension(chain) == d || throw(DimensionMismatch(
        "parametric Chain expects input dimension $(input_dimension(chain)), got $d"))
    output_dimension(chain) == d || throw(DimensionMismatch(
        "parametric Chain for SINDy expects output dimension $d, got $(output_dimension(chain))"))

    T = _weak_work_type(problem)
    R = real(T)
    X_mat = _as_typed_matrix(problem.x, T)
    all(isfinite, X_mat) ||
        throw(ArgumentError("WeakData state data x contains non-finite values"))

    starts, K, w_ψ, w_dψ = _weak_quadrature(test_basis, problem.t, R)
    B_rhs = _weak_integrate_rhs(X_mat, starts, K, w_dψ)
    all(isfinite, B_rhs) ||
        throw(ArgumentError("weak quadrature produced non-finite values"))

    θ_init, layout, part = _prepare_parametric_initial_params(
        chain, T, initial_params, rng)
    has_nonlinear = !isempty(part.nonlinear)
    eff_solver = _resolve_parametric_solver(
        solver, has_nonlinear, constraints, normalize_columns(method))

    M = length(starts)
    N = size(X_mat, 2)
    if !has_nonlinear
        n_p = length(θ_init)
        if constraints !== nothing
            constraints isa LinearConstraints || throw(ArgumentError(
                "constraints must be nothing or a LinearConstraints for parametric Chain, " *
                "got $(typeof(constraints))"))
            size(constraints.C, 2) == n_p || throw(DimensionMismatch(
                "LinearConstraints has $(size(constraints.C, 2)) columns, expected $n_p"))
        end
        Θ_snap = _sindy_parametric_design_matrix(chain, layout, X_mat, n_p)
        all(isfinite, Θ_snap) || throw(ArgumentError(
            "parametric Chain design matrix contains non-finite values"))
        G_lin = Matrix{T}(undef, M * d, n_p)
        @inbounds for k in 1:n_p
            for m_idx in 1:M
                i1 = starts[m_idx]
                row_offset = (m_idx - 1) * d
                for i in 1:d
                    acc = zero(T)
                    for l in 1:K
                        acc += w_ψ[l, m_idx] * Θ_snap[(i1 + l - 2) * d + i, k]
                    end
                    G_lin[row_offset + i, k] = acc
                end
            end
        end
        all(isfinite, G_lin) ||
            throw(ArgumentError("weak quadrature produced non-finite values"))
        b_lin = vec(B_rhs)
        θ_sol = vec(_linear_sparsify(G_lin, reshape(b_lin, 1, :),
            sparsity_threshold(method), nloops(method), normalize_columns(method),
            ridge_penalty(method), eff_solver, constraints))
        return SINDyResult(method, θ_sol)
    end

    m_res = M * d
    function eval_weak_res!(r, θ)
        ET = eltype(θ)
        ps = unflatten(layout, θ)
        Y_pred = Matrix{ET}(undef, d, N)
        for j in 1:N
            yj = chain(view(X_mat, :, j), ps)
            @inbounds for i in 1:d
                Y_pred[i, j] = yj[i]
            end
        end
        @inbounds for m_idx in 1:M
            i1 = starts[m_idx]
            row_offset = (m_idx - 1) * d
            for i in 1:d
                acc = zero(ET)
                for l in 1:K
                    acc += w_ψ[l, m_idx] * Y_pred[i, i1 + l - 1]
                end
                r[row_offset + i] = acc - B_rhs[i, m_idx]
            end
        end
        return r
    end

    θ_sol = _solve_parametric_nonlinear(eval_weak_res!, m_res, θ_init, part,
        sparsity_threshold(method), nloops(method), ridge_penalty(method), eff_solver;
        use_vp = true, data_scale = LinearAlgebra.norm(B_rhs))
    return SINDyResult(method, θ_sol)
end

function identify(problem::WeakData, method::SINDy;
        solver = nothing,
        test_basis = WeakTestBasis(),
        constraints = nothing,
        initial_params = nothing,
        rng::Random.AbstractRNG = Random.Xoshiro(0))
    test_basis isa WeakTestBasis || throw(ArgumentError(
        "test_basis must be a WeakTestBasis, got $(typeof(test_basis))"))

    if _is_parametric_chain(method.basis)
        return _identify_parametric_weak_sindy(
            problem, method, solver, test_basis, constraints, initial_params, rng)
    end
    initial_params === nothing || throw(ArgumentError(
        "initial_params is only supported for parametric Chain bases"))
    _validate_solver_arg(solver)
    eff_solver = something(solver, JuliaLeastSquare())

    T = _weak_work_type(problem)
    R = real(T)
    X_mat = _as_typed_matrix(problem.x, T)
    all(isfinite, X_mat) ||
        throw(ArgumentError("WeakData state data x contains non-finite values"))

    starts, K, w_ψ, w_dψ = _weak_quadrature(test_basis, problem.t, R)
    Θ = evaluate(X_mat, method.basis)
    return _weak_sindy_solve(
        Θ, X_mat, starts, K, w_ψ, w_dψ, method, eff_solver, constraints)
end

function _identify_parametric_weak_hamiltonian(
        problem::WeakData, method::HamiltonianSINDy, solver, test_basis::WeakTestBasis,
        constraints, initial_params, rng)
    chain = method.basis::Chain
    nd = statedimension(problem)
    _validate_parametric_hamiltonian_chain(chain, nd, method.structure)

    T = _structure_work_type(_weak_work_type(problem), method.structure)
    R = real(T)
    X_mat = _as_typed_matrix(problem.x, T)
    all(isfinite, X_mat) ||
        throw(ArgumentError("WeakData state data x contains non-finite values"))
    _validate_structure_on_states(method.structure, eachcol(X_mat), nd)

    starts, K, w_ψ, w_dψ = _weak_quadrature(test_basis, problem.t, R)
    B_rhs = _weak_integrate_rhs(X_mat, starts, K, w_dψ)
    all(isfinite, B_rhs) ||
        throw(ArgumentError("weak Hamiltonian quadrature produced non-finite values"))

    θ_init, layout, part = _prepare_parametric_initial_params(
        chain, T, initial_params, rng)
    has_nonlinear = !isempty(part.nonlinear)
    eff_solver = _resolve_parametric_solver(
        solver, has_nonlinear, constraints, normalize_columns(method))

    hfuns = _build_parametric_hamiltonian_functions(chain, nd, method.structure, layout)
    M = length(starts)
    N = size(X_mat, 2)
    if !has_nonlinear
        _validate_hamiltonian_constraints(constraints, hfuns.nparam)
        Θ_H = _hamiltonian_design_matrix(hfuns, eachcol(X_mat), T)
        all(isfinite, Θ_H) || throw(ArgumentError(
            "symplectic-gradient design matrix Θ_H contains non-finite values"))
        nparam = hfuns.nparam
        G_H = Matrix{T}(undef, M * nd, nparam)
        @inbounds for k in 1:nparam
            for m_idx in 1:M
                i1 = starts[m_idx]
                row_offset = (m_idx - 1) * nd
                for i in 1:nd
                    acc = zero(T)
                    for l in 1:K
                        acc += w_ψ[l, m_idx] * Θ_H[(i1 + l - 2) * nd + i, k]
                    end
                    G_H[row_offset + i, k] = acc
                end
            end
        end
        all(isfinite, G_H) || throw(ArgumentError(
            "weak Hamiltonian quadrature produced non-finite values"))
        b_H = vec(B_rhs)
        γ_eff = _linear_hamiltonian_ridge(method, T, constraints)
        coeffs = vec(_linear_sparsify(
            G_H, reshape(b_H, 1, :), sparsity_threshold(method), nloops(method),
            normalize_columns(method), γ_eff, eff_solver, constraints))
        return HamiltonianSINDyResult(method, coeffs, hfuns)
    end

    fθ = hfuns.ż
    m_res = M * nd
    function eval_weak_ham_res!(r, θ)
        ET = eltype(θ)
        f_buf = Vector{ET}(undef, nd)
        F_all = Matrix{ET}(undef, nd, N)
        for j in 1:N
            fθ(f_buf, view(X_mat, :, j), θ)
            @inbounds for i in 1:nd
                F_all[i, j] = f_buf[i]
            end
        end
        @inbounds for m_idx in 1:M
            i1 = starts[m_idx]
            row_offset = (m_idx - 1) * nd
            for i in 1:nd
                acc = zero(ET)
                for l in 1:K
                    acc += w_ψ[l, m_idx] * F_all[i, i1 + l - 1]
                end
                r[row_offset + i] = acc - B_rhs[i, m_idx]
            end
        end
        return r
    end

    γ_eff = _linear_hamiltonian_ridge(method, T, nothing)
    coeffs = _solve_parametric_nonlinear(eval_weak_ham_res!, m_res, θ_init, part,
        sparsity_threshold(method), nloops(method), γ_eff, eff_solver;
        use_vp = true, data_scale = LinearAlgebra.norm(B_rhs))
    return HamiltonianSINDyResult(method, coeffs, hfuns)
end

function identify(problem::WeakData, method::HamiltonianSINDy;
        solver = nothing,
        test_basis = WeakTestBasis(),
        constraints = nothing,
        initial_params = nothing,
        rng::Random.AbstractRNG = Random.Xoshiro(0))
    nd = statedimension(problem)
    test_basis isa WeakTestBasis || throw(ArgumentError(
        "test_basis must be a WeakTestBasis, got $(typeof(test_basis))"))

    if _is_parametric_chain(method.basis)
        return _identify_parametric_weak_hamiltonian(
            problem, method, solver, test_basis, constraints, initial_params, rng)
    end
    initial_params === nothing || throw(ArgumentError(
        "initial_params is only supported for parametric Chain bases"))
    _validate_solver_arg(solver)
    eff_solver = something(solver, JuliaLeastSquare())

    hfuns = _hamiltonian_functions_for_dim(method, nd)
    _validate_hamiltonian_constraints(constraints, hfuns.nparam)

    T = _structure_work_type(_weak_work_type(problem), hfuns.structure)
    R = real(T)
    X_mat = _as_typed_matrix(problem.x, T)
    all(isfinite, X_mat) ||
        throw(ArgumentError("WeakData state data x contains non-finite values"))
    _validate_structure_on_states(hfuns.structure, eachcol(X_mat), nd)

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

    γ_eff = _linear_hamiltonian_ridge(method, T, constraints)
    coeffs = vec(_linear_sparsify(
        G_H, reshape(b_H, 1, :), sparsity_threshold(method), nloops(method),
        normalize_columns(method), γ_eff, eff_solver, constraints))
    all(isfinite, coeffs) || throw(ArgumentError(
        "weak Hamiltonian SINDy regression produced non-finite coefficients"))
    return HamiltonianSINDyResult(method, coeffs, hfuns)
end
