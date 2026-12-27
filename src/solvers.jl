
"""
    JuliaLeastSquare()

Solve the regression `Θ x = ẋ` by the ordinary least-squares solution `Θ \\ ẋ`.

This is the right solver whenever the model is linear in the coefficients, which is the case for
every method in this package that fits a fixed library of candidate functions.
"""
struct JuliaLeastSquare <: AbstractSolver end

function _concretize(x::AbstractArray, fallback)
    isconcretetype(eltype(x)) && return x
    T = _element_type(x)
    if T === Union{}
        return isconcretetype(fallback) ? convert(AbstractArray{fallback}, x) : x
    end
    isconcretetype(T) || return x
    return convert(AbstractArray{T}, x)
end

_concretize(x, fallback) = x

function solve(Θ::AbstractMatrix, ẋ, ::JuliaLeastSquare)
    isconcretetype(eltype(Θ)) &&
        (!(ẋ isa AbstractArray) || isconcretetype(eltype(ẋ))) &&
        return Θ \ ẋ
    T_fb = promote_type(
        _element_type(Θ), ẋ isa AbstractArray ? _element_type(ẋ) : eltype(ẋ))
    fallback = isconcretetype(T_fb) ? float(T_fb) : (T_fb === Union{} ? Float64 : T_fb)
    Θc = _concretize(Θ, fallback)
    ẋc = _concretize(ẋ, fallback)
    return Θc \ ẋc
end

function _promoted_solve_float_type(Θ::AbstractMatrix, ẋ::AbstractVecOrMat)
    T_fb = promote_type(_element_type(Θ), _element_type(ẋ))
    T_fb === Union{} && return Float64
    if isconcretetype(T_fb) && T_fb <: Number
        return float(T_fb)
    end
    throw(ArgumentError(
        "cannot determine a concrete numeric element type from $(eltype(Θ)) and $(eltype(ẋ))"))
end

function _is_valid_lls_method(::Union{QRFactorization{TF}, SVDFactorization{TF}}) where {TF}
    TF === Nothing || (isconcretetype(TF) && TF <: AbstractFloat)
end
_is_valid_lls_method(_) = false

"""
    LinearLeastSquaresSolver(; linsolve = QRFactorization())

Solve the linear least-squares regression `Θ x = ẋ` with `GeometricSolvers.LinearProblem`.

`linsolve` must be a `GeometricSolvers.QRFactorization` or `GeometricSolvers.SVDFactorization`
without a precision marker (`TF32`, `FP16`, `BF16`). For a matrix right-hand side, `Θ` is
factorised once and reused across columns without aliasing the solver buffer.
"""
struct LinearLeastSquaresSolver{LT} <: AbstractSolver
    linsolve::LT

    function LinearLeastSquaresSolver(; linsolve = QRFactorization())
        _is_valid_lls_method(linsolve) || throw(ArgumentError(
            "linsolve must be a QRFactorization or SVDFactorization without a precision marker, " *
            "got $(repr(linsolve))"))
        return new{typeof(linsolve)}(linsolve)
    end
end

function solve(Θ::AbstractMatrix, ẋ::AbstractVector, solver::LinearLeastSquaresSolver)
    Base.require_one_based_indexing(Θ, ẋ)
    m, n = size(Θ)
    length(ẋ) == m || throw(DimensionMismatch(
        "Θ has $m rows, but right-hand side has $(length(ẋ)) entries"))
    T = _promoted_solve_float_type(Θ, ẋ)
    (m == 0 || n == 0) && return zeros(T, n)
    A = Θ isa Matrix{T} ? Θ : Matrix{T}(Θ)
    b = ẋ isa Vector{T} ? ẋ : Vector{T}(ẋ)
    ls = init(LinearProblem(A), solver.linsolve)
    x, _ = solve!(ls, b)
    return copy(x)
end

function solve(Θ::AbstractMatrix, ẋ::AbstractMatrix, solver::LinearLeastSquaresSolver)
    Base.require_one_based_indexing(Θ, ẋ)
    m, n = size(Θ)
    m_rhs, k = size(ẋ)
    m == m_rhs || throw(DimensionMismatch(
        "Θ has $m rows, but right-hand side has $m_rhs rows"))
    T = _promoted_solve_float_type(Θ, ẋ)
    (m == 0 || n == 0 || k == 0) && return zeros(T, n, k)
    A = Θ isa Matrix{T} ? Θ : Matrix{T}(Θ)
    ls = init(LinearProblem(A), solver.linsolve)
    X = Matrix{T}(undef, n, k)
    b = Vector{T}(undef, m)
    @inbounds for j in 1:k
        for i in 1:m
            b[i] = T(ẋ[i, j])
        end
        x, _ = solve!(ls, b)
        X[:, j] .= x
    end
    return X
end

"""
    NonlinearLeastSquaresSolver(;
        method = GaussNewton(; globalization = LevenbergMarquardt()),
        options = nothing,
        check_convergence = true)

Solve a nonlinear least-squares problem via `GeometricSolvers.LeastSquaresProblem`.

When `options === nothing`, `GeometricSolvers.solve` selects `Options(eltype(x₀))` automatically,
preserving `Float32` and `Float64` precision. When `check_convergence == true`, any return status
other than `GeometricSolvers.SUCCESS` throws an `ErrorException` naming the status code,
iteration count, and final residual norm.

Prefer [`JuliaLeastSquare`](@ref) or [`LinearLeastSquaresSolver`](@ref) wherever the model is
linear in its coefficients.
"""
struct NonlinearLeastSquaresSolver{MT <: NonlinearMethod, OT <: Union{Nothing, Options}} <:
       AbstractSolver
    method::MT
    options::OT
    check_convergence::Bool

    function NonlinearLeastSquaresSolver(;
            method = GaussNewton(; globalization = LevenbergMarquardt()),
            options = nothing,
            check_convergence::Bool = true)
        method isa NonlinearMethod || throw(ArgumentError(
            "method must be a GeometricSolvers.NonlinearMethod, got $(typeof(method))"))
        options isa Union{Nothing, Options} || throw(ArgumentError(
            "options must be nothing or a GeometricSolvers.Options, got $(typeof(options))"))
        return new{typeof(method), typeof(options)}(method, options, check_convergence)
    end
end

"""
    solve(prob::LeastSquaresProblem, x₀::AbstractVector, solver::NonlinearLeastSquaresSolver; p = nothing)

Solve `prob` starting from `x₀` with `solver`, returning the solution vector. `x₀` is not modified.
"""
function solve(prob::LeastSquaresProblem, x₀::AbstractVector,
        solver::NonlinearLeastSquaresSolver; p = nothing)
    x, status = solve(prob, x₀, solver.method, p; options = solver.options)
    if solver.check_convergence && status.code != SUCCESS
        error("NonlinearLeastSquaresSolver did not converge: " *
              "code = $(status.code), iterations = $(status.iterations), " *
              "fnorm = $(status.fnorm)")
    end
    return x
end

_check_options(::Type, ::Nothing) = nothing
function _check_options(::Type{T}, ::Options{R}) where {T, R}
    R === real(T) || throw(ArgumentError(
        "options are Options{$R}, but the iterate has element type $T: pass Options($T; …)"))
    return nothing
end

_abs_max(x::Real) = abs(x)
_abs_max(z::Complex) = max(abs(real(z)), abs(imag(z)))

_ldexp(x::AbstractFloat, k::Integer) = ldexp(x, k)
function _ldexp(z::Complex{<:AbstractFloat}, k::Integer)
    Complex(ldexp(real(z), k), ldexp(imag(z), k))
end

# Scale linear least-squares data by exact powers of two when default options are active so
# unscaled tolerances and Levenberg-Marquardt damping operate at O(1) magnitude without
# introducing rounding error or intermediate overflow.
function _scale_nls_matrix(A::Matrix{T}, options) where {T}
    options === nothing || return (A, 0, false)
    maxA = maximum(_abs_max, A)
    (isfinite(maxA) && !iszero(maxA)) || return (A, 0, false)
    eA = exponent(maxA)
    A_s = eA == 0 ? A : _ldexp.(A, -eA)
    return (A_s, eA, true)
end

function _linear_nls_problem(A::Matrix{T}, b::Vector{T}) where {T}
    function residual!(r, x, _)
        LinearAlgebra.mul!(r, A, x)
        r .-= b
        return r
    end
    function jacobian!(J, _, _)
        copyto!(J, A)
        return J
    end
    return LeastSquaresProblem(residual!, jacobian!, size(A, 1))
end

function solve(Θ::AbstractMatrix, ẋ::AbstractVector, solver::NonlinearLeastSquaresSolver)
    Base.require_one_based_indexing(Θ, ẋ)
    m, n = size(Θ)
    length(ẋ) == m || throw(DimensionMismatch(
        "Θ has $m rows, but right-hand side has $(length(ẋ)) entries"))
    T = _promoted_solve_float_type(Θ, ẋ)
    m < n && throw(DimensionMismatch(
        "NonlinearLeastSquaresSolver requires m >= n (overdetermined or square), " *
        "got m = $m < n = $n"))
    _check_options(T, solver.options)
    n == 0 && return zeros(T, 0)
    A = Θ isa Matrix{T} ? Θ : Matrix{T}(Θ)
    b = ẋ isa Vector{T} ? ẋ : Vector{T}(ẋ)
    A_s, eA, scale_A = _scale_nls_matrix(A, solver.options)
    maxb = scale_A ? maximum(_abs_max, b) : zero(real(T))
    scale_b = scale_A && isfinite(maxb) && !iszero(maxb)
    eb = scale_b ? exponent(maxb) : 0
    b_s = (scale_b && eb != 0) ? _ldexp.(b, -eb) : b
    prob = _linear_nls_problem(A_s, b_s)
    z = solve(prob, zeros(T, n), solver)
    shift = eb - eA
    return (scale_b && shift != 0) ? _ldexp.(z, shift) : z
end

# The nonlinear solver operates on a vector, so a matrix right-hand side is solved column by
# column. Each column is an independent least-squares problem — the coefficients are not coupled
# across columns — so this yields the same solution as the matrix form.
function solve(Θ::AbstractMatrix, ẋ::AbstractMatrix, solver::NonlinearLeastSquaresSolver)
    Base.require_one_based_indexing(Θ, ẋ)
    m, n = size(Θ)
    m_rhs, k = size(ẋ)
    m == m_rhs || throw(DimensionMismatch(
        "Θ has $m rows, but right-hand side has $m_rhs rows"))
    T = _promoted_solve_float_type(Θ, ẋ)
    m < n && throw(DimensionMismatch(
        "NonlinearLeastSquaresSolver requires m >= n (overdetermined or square), " *
        "got m = $m < n = $n"))
    _check_options(T, solver.options)
    (n == 0 || k == 0) && return zeros(T, n, k)
    A = Θ isa Matrix{T} ? Θ : Matrix{T}(Θ)
    A_s, eA, scale_A = _scale_nls_matrix(A, solver.options)
    X = Matrix{T}(undef, n, k)
    b = Vector{T}(undef, m)
    prob = _linear_nls_problem(A_s, b)
    x₀ = zeros(T, n)
    @inbounds for j in 1:k
        for i in 1:m
            b[i] = T(ẋ[i, j])
        end
        if scale_A
            maxb = maximum(_abs_max, b)
            if isfinite(maxb) && !iszero(maxb)
                eb = exponent(maxb)
                eb != 0 && (b .= _ldexp.(b, -eb))
                z = solve(prob, x₀, solver)
                shift = eb - eA
                if shift != 0
                    X[:, j] .= _ldexp.(z, shift)
                else
                    X[:, j] .= z
                end
            else
                X[:, j] .= solve(prob, x₀, solver)
            end
        else
            X[:, j] .= solve(prob, x₀, solver)
        end
    end
    return X
end

# ─────────────────────────────────────────────────────────────────────────────────────────────
# Structural linear equality constraints and stacked ridge regression
# ─────────────────────────────────────────────────────────────────────────────────────────────

"""
    LinearConstraints(C, d)

Linear equality constraints `C * a = d` on the parameter vector `a`.

Enforced via SVD nullspace parameterisation `a(w) = a_p + Z * w` on every pass of
[`identify`](@ref) and [`sparsify`](@ref). Combine constraint sets vertically with `vcat`, or
build common structural constraints with [`fixed`](@ref) and [`exclude`](@ref).
"""
struct LinearConstraints{T <: Number}
    C::Matrix{T}
    d::Vector{T}

    function LinearConstraints(C::AbstractMatrix, d::AbstractVector)
        Base.require_one_based_indexing(C, d)
        size(C, 1) == length(d) || throw(DimensionMismatch(
            "constraint matrix C has $(size(C, 1)) rows, but right-hand side d has $(length(d)) entries"))
        T_fb = promote_type(_element_type(C), _element_type(d))
        if T_fb === Union{}
            (eltype(C) <: Number && eltype(d) <: Number) || throw(ArgumentError(
                "cannot determine a concrete numeric element type from $(eltype(C)) and $(eltype(d))"))
            T = Int
        elseif isconcretetype(T_fb) && T_fb <: Number
            T = T_fb
        else
            throw(ArgumentError(
                "cannot determine a concrete numeric element type from $(eltype(C)) and $(eltype(d))"))
        end
        Cm = copyto!(Matrix{T}(undef, size(C)), C)
        dv = copyto!(Vector{T}(undef, length(d)), d)
        (all(isfinite, Cm) && all(isfinite, dv)) ||
            throw(ArgumentError("LinearConstraints entries must be finite"))
        return new{T}(Cm, dv)
    end
end

Base.:(==)(a::LinearConstraints, b::LinearConstraints) = a.C == b.C && a.d == b.d

function Base.hash(a::LinearConstraints, h::UInt)
    hash(a.d, hash(a.C, hash(LinearConstraints, h)))
end

function Base.vcat(c::LinearConstraints, cs::LinearConstraints...)
    n = size(c.C, 2)
    for other in cs
        size(other.C, 2) == n || throw(DimensionMismatch(
            "LinearConstraints in vcat must have the same number of columns, " *
            "got $n and $(size(other.C, 2))"))
    end
    isempty(cs) && return LinearConstraints(c.C, c.d)
    return LinearConstraints(
        vcat(c.C, (other.C for other in cs)...),
        vcat(c.d, (other.d for other in cs)...))
end

"""
    fixed(n, pairs...)

Build a [`LinearConstraints`](@ref) fixing selected entries `i => val` out of `n` parameters
(`a[i] = val`).

Preserves concrete numeric precision of `val` (e.g. `Float32` stays `Float32`). Identical
duplicate indices are deduplicated; conflicting duplicate indices raise an `ArgumentError`.
"""
function fixed(n::Integer, pairs::Pair...)
    n ≥ 0 || throw(ArgumentError("number of parameters n must be ≥ 0, got $n"))
    n_int = Int(n)
    isempty(pairs) && return LinearConstraints(zeros(Int, 0, n_int), Int[])
    for (idx, val) in pairs
        idx isa Integer ||
            throw(ArgumentError("fixed index must be an Integer, got $(typeof(idx))"))
        i = Int(idx)
        (1 ≤ i ≤ n_int) ||
            throw(ArgumentError("fixed index must satisfy 1 ≤ i ≤ $n_int, got $i"))
        (val isa Number && isfinite(val)) || throw(ArgumentError(
            "fixed value for index $i must be a finite number, got $val"))
    end
    T = mapreduce(p -> typeof(last(p)), promote_type, pairs)
    seen = Dict{Int, Int}()
    unique_inds = Int[]
    unique_vals = T[]
    for (pair_idx, (idx, val)) in enumerate(pairs)
        i = Int(idx)
        if haskey(seen, i)
            prev = last(pairs[seen[i]])
            prev == val || throw(ArgumentError(
                "conflicting fixed values for index $i: $prev and $val"))
        else
            seen[i] = pair_idx
            push!(unique_inds, i)
            push!(unique_vals, convert(T, val))
        end
    end
    r = length(unique_inds)
    C = zeros(T, r, n_int)
    d = Vector{T}(undef, r)
    @inbounds for (row, (i, val)) in enumerate(zip(unique_inds, unique_vals))
        C[row, i] = one(T)
        d[row] = val
    end
    return LinearConstraints(C, d)
end

function _exclude(n::Integer, inds)
    n ≥ 0 || throw(ArgumentError("number of parameters n must be ≥ 0, got $n"))
    n_int = Int(n)
    uinds = Int[]
    seen = Set{Int}()
    for idx in inds
        i = Int(idx)
        (1 ≤ i ≤ n_int) ||
            throw(ArgumentError("excluded index must satisfy 1 ≤ i ≤ $n_int, got $i"))
        if !(i in seen)
            push!(seen, i)
            push!(uinds, i)
        end
    end
    r = length(uinds)
    C = zeros(Int, r, n_int)
    d = zeros(Int, r)
    @inbounds for (row, i) in enumerate(uinds)
        C[row, i] = 1
    end
    return LinearConstraints(C, d)
end

"""
    exclude(n, inds...)

Build an integer [`LinearConstraints`](@ref) fixing the parameter indices `inds` out of `n` to
zero (`a[i] = 0`).

Uses `Int` entries so passing `exclude` to a `Float32` problem preserves `Float32` precision.
"""
exclude(n::Integer, inds::Integer...) = _exclude(n, inds)
exclude(n::Integer, inds::AbstractVector{<:Integer}) = _exclude(n, inds)

# Compute the minimum-norm particular solution `a_p = C⁺ d` and an orthonormal nullspace basis
# `Z` (`C * Z == 0`, `Z' * Z == I`, `Z' * a_p == 0`) for `C * a = d`. Row equilibration ensures
# constraints spanning many orders of magnitude (e.g. under column normalisation) keep full rank.
function _nullspace_parametrization(
        C::AbstractMatrix, d::AbstractVector; throw_on_inconsistent::Bool = true)
    T = float(promote_type(eltype(C), eltype(d)))
    R = real(T)
    r, n = size(C)
    r == 0 && return (zeros(T, n), Matrix{T}(LinearAlgebra.I, n, n))

    nonzero_rows = Int[]
    row_norms = R[]
    for i in 1:r
        rn = LinearAlgebra.norm(view(C, i, :))
        if iszero(rn)
            if !iszero(d[i])
                throw_on_inconsistent && throw(ArgumentError(
                    "linear constraints C a = d are inconsistent: row $i of C is zero with d[$i] = $(d[i])"))
                return nothing
            end
        else
            push!(nonzero_rows, i)
            push!(row_norms, R(rn))
        end
    end

    r_eq = length(nonzero_rows)
    r_eq == 0 && return (zeros(T, n), Matrix{T}(LinearAlgebra.I, n, n))

    C_eq = Matrix{T}(undef, r_eq, n)
    d_eq = Vector{T}(undef, r_eq)
    @inbounds for (j, i) in enumerate(nonzero_rows)
        rn = row_norms[j]
        for col in 1:n
            C_eq[j, col] = T(C[i, col]) / rn
        end
        d_eq[j] = T(d[i]) / rn
    end

    F = LinearAlgebra.svd(C_eq; full = true)
    σmax = F.S[1]
    rank_tol = max(r_eq, n) * eps(R) * σmax
    k = count(>(rank_tol), F.S)

    u_d = F.U' * d_eq
    a_p = k == 0 ? zeros(T, n) : F.V[:, 1:k] * (u_d[1:k] ./ F.S[1:k])

    res = LinearAlgebra.norm(C_eq * a_p - d_eq)
    scale = LinearAlgebra.norm(d_eq) + σmax * LinearAlgebra.norm(a_p)
    cons_tol = 64 * max(r_eq, n) * eps(R)
    if res > cons_tol * scale
        throw_on_inconsistent && throw(ArgumentError(
            "linear constraints C a = d are inconsistent: residual norm $res exceeds tolerance $(cons_tol * scale)"))
        return nothing
    end

    Z = F.V[:, (k + 1):n]
    return (a_p, Z)
end

function _is_constraints_feasible(
        C::AbstractMatrix, d::AbstractVector, active::AbstractVector{Bool})
    return _nullspace_parametrization(
        view(C, :, active), d; throw_on_inconsistent = false) !== nothing
end

function _initial_constrained_active(
        col_norms::Union{Nothing, AbstractVector}, C_eff::AbstractMatrix, n::Int)
    col_norms === nothing && return trues(n)
    active = falses(n)
    @inbounds for k in 1:n
        active[k] = !iszero(col_norms[k]) || any(!iszero, view(C_eff, :, k))
    end
    return active
end

# Drop below-threshold active entries in ascending magnitude order while keeping `C_eff * a = d_eff`
# feasible. Returns `(new_active, needs_refit)`.
function _prune_constrained_support(
        active::BitVector, ã::AbstractVector,
        C_eff::AbstractMatrix, d_eff::AbstractVector, λ::Real)
    n = length(active)
    candidates = Int[]
    @inbounds for k in 1:n
        if active[k] && abs(ã[k]) < λ
            push!(candidates, k)
        end
    end
    isempty(candidates) && return (active, false)
    sort!(candidates; by = k -> abs(ã[k]))
    new_active = copy(active)
    any_dropped = false
    all_dropped_zero = true
    for k in candidates
        new_active[k] = false
        if _is_constraints_feasible(C_eff, d_eff, new_active)
            any_dropped = true
            iszero(ã[k]) || (all_dropped_zero = false)
        else
            new_active[k] = true
        end
    end
    (!any_dropped || all_dropped_zero) && return (new_active, false)
    return (new_active, true)
end

function _scale_constraints(
        c::LinearConstraints, s_eff::AbstractVector, ::Type{T}) where {T}
    r, n = size(c.C)
    C_eff = Matrix{T}(undef, r, n)
    @inbounds for j in 1:n
        sj = s_eff[j]
        for i in 1:r
            C_eff[i, j] = T(c.C[i, j]) / sj
        end
    end
    return (C_eff, Vector{T}(c.d))
end

# Stacked ridge augmentation `[A; √γ I]` avoids squaring the condition number in normal equations.
function _ridge_solve(A::AbstractMatrix{T}, b::AbstractVector{T}, γ::Real, solver) where {T}
    iszero(γ) && return solve(A, b, solver)
    m, n = size(A)
    n == 0 && return zeros(T, 0)
    sγ = sqrt(real(T)(γ))
    A_aug = zeros(T, m + n, n)
    A_aug[1:m, :] .= A
    @inbounds for j in 1:n
        A_aug[m + j, j] = T(sγ)
    end
    b_aug = zeros(T, m + n)
    b_aug[1:m] .= b
    return solve(A_aug, b_aug, solver)
end

function _ridge_solve(A::AbstractMatrix{T}, B::AbstractMatrix{T}, γ::Real, solver) where {T}
    iszero(γ) && return solve(A, B, solver)
    m, n = size(A)
    k = size(B, 2)
    (n == 0 || k == 0) && return zeros(T, n, k)
    sγ = sqrt(real(T)(γ))
    A_aug = zeros(T, m + n, n)
    A_aug[1:m, :] .= A
    @inbounds for j in 1:n
        A_aug[m + j, j] = T(sγ)
    end
    B_aug = zeros(T, m + n, k)
    B_aug[1:m, :] .= B
    return solve(A_aug, B_aug, solver)
end
