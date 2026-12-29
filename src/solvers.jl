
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

function _concrete_numeric_float_type(T_raw)
    T_raw === Union{} && return Float64
    if isconcretetype(T_raw) && T_raw <: Number
        return float(T_raw)
    end
    throw(ArgumentError(
        "cannot determine a concrete numeric element type from $T_raw"))
end

@inline function _max_finite_abs_iter(iter, ::Type{T}) where {T}
    R = real(T)
    max_val = zero(R)
    for x in iter
        ax = _abs_max(T(x))
        isfinite(ax) || return (false, max_val)
        ax > max_val && (max_val = ax)
    end
    return (true, max_val)
end

_max_finite_abs(A::AbstractArray, ::Type{T}) where {T} = _max_finite_abs_iter(A, T)
function _max_finite_abs(A::LinearAlgebra.Diagonal, ::Type{T}) where {T}
    return _max_finite_abs_iter(A.diag, T)
end
function _max_finite_abs(A::LinearAlgebra.Bidiagonal, ::Type{T}) where {T}
    ok1, m1 = _max_finite_abs_iter(A.dv, T)
    ok1 || return (false, m1)
    ok2, m2 = _max_finite_abs_iter(A.ev, T)
    return (ok2, max(m1, m2))
end
function _max_finite_abs(A::LinearAlgebra.Tridiagonal, ::Type{T}) where {T}
    ok1, m1 = _max_finite_abs_iter(A.d, T)
    ok1 || return (false, m1)
    ok2, m2 = _max_finite_abs_iter(A.dl, T)
    ok2 || return (false, max(m1, m2))
    ok3, m3 = _max_finite_abs_iter(A.du, T)
    return (ok3, max(m1, m2, m3))
end
function _max_finite_abs(A::LinearAlgebra.SymTridiagonal, ::Type{T}) where {T}
    ok1, m1 = _max_finite_abs_iter(A.dv, T)
    ok1 || return (false, m1)
    ok2, m2 = _max_finite_abs_iter(A.ev, T)
    return (ok2, max(m1, m2))
end
function _max_finite_abs(A::LinearAlgebra.Adjoint, ::Type{T}) where {T}
    return _max_finite_abs(parent(A), T)
end
function _max_finite_abs(A::LinearAlgebra.Transpose, ::Type{T}) where {T}
    return _max_finite_abs(parent(A), T)
end

@inline function _min_nonzero_exp_iter(iter, ::Type{T}, min_exp::Int) where {T}
    for x in iter
        tx = T(x)
        if tx isa Complex
            re = abs(real(tx))
            im_ = abs(imag(tx))
            if !iszero(re)
                er = exponent(re)
                er < min_exp && (min_exp = er)
            end
            if !iszero(im_)
                ei = exponent(im_)
                ei < min_exp && (min_exp = ei)
            end
        else
            ax = abs(tx)
            if !iszero(ax)
                ex = exponent(ax)
                ex < min_exp && (min_exp = ex)
            end
        end
    end
    return min_exp
end

function _min_nonzero_exp(A::AbstractArray, ::Type{T}) where {T}
    return _min_nonzero_exp_iter(A, T, typemax(Int))
end
function _min_nonzero_exp(A::LinearAlgebra.Diagonal, ::Type{T}) where {T}
    return _min_nonzero_exp_iter(A.diag, T, typemax(Int))
end
function _min_nonzero_exp(A::LinearAlgebra.Bidiagonal, ::Type{T}) where {T}
    e = _min_nonzero_exp_iter(A.dv, T, typemax(Int))
    return _min_nonzero_exp_iter(A.ev, T, e)
end
function _min_nonzero_exp(A::LinearAlgebra.Tridiagonal, ::Type{T}) where {T}
    e = _min_nonzero_exp_iter(A.d, T, typemax(Int))
    e = _min_nonzero_exp_iter(A.dl, T, e)
    return _min_nonzero_exp_iter(A.du, T, e)
end
function _min_nonzero_exp(A::LinearAlgebra.SymTridiagonal, ::Type{T}) where {T}
    e = _min_nonzero_exp_iter(A.dv, T, typemax(Int))
    return _min_nonzero_exp_iter(A.ev, T, e)
end
function _min_nonzero_exp(A::LinearAlgebra.Adjoint, ::Type{T}) where {T}
    return _min_nonzero_exp(parent(A), T)
end
function _min_nonzero_exp(A::LinearAlgebra.Transpose, ::Type{T}) where {T}
    return _min_nonzero_exp(parent(A), T)
end

_is_diagonal_matrix(_) = false
_is_diagonal_matrix(::LinearAlgebra.Diagonal) = true
_is_diagonal_matrix(A::LinearAlgebra.Adjoint) = _is_diagonal_matrix(parent(A))
_is_diagonal_matrix(A::LinearAlgebra.Transpose) = _is_diagonal_matrix(parent(A))

# Return a power-of-two exponent `e` for scaling `A` by `2^(-e)` without underflowing any
# nonzero component into subnormals or zero (so no mantissa bits are lost). Returns `0` when
# `max_val` is already within `[-safe_exp, safe_exp]` or no lossless downward shift exists.
function _lossless_scale_exponent(A, ::Type{T}, max_val, safe_exp::Int) where {T}
    iszero(max_val) && return 0
    max_exp = exponent(max_val)
    abs(max_exp) <= safe_exp && return 0
    max_exp < 0 && return max_exp
    emin = exponent(floatmin(real(T)))
    min_exp = _min_nonzero_exp(A, T)
    if min_exp >= max_exp + emin
        return max_exp
    elseif min_exp > emin
        return min_exp - emin
    else
        return 0
    end
end

function _scale_vector(v::AbstractVector, ::Type{T}, e::Int) where {T}
    e == 0 && return v
    v_s = Vector{T}(undef, length(v))
    @inbounds for (i, x) in enumerate(v)
        v_s[i] = _ldexp(T(x), -e)
    end
    return v_s
end

function _scale_matrix(A::AbstractMatrix, ::Type{T}, e::Int) where {T}
    e == 0 && return A
    m, n = size(A)
    A_s = Matrix{T}(undef, m, n)
    for (j, col) in enumerate(eachcol(A))
        @inbounds for (i, x) in enumerate(col)
            A_s[i, j] = _ldexp(T(x), -e)
        end
    end
    return A_s
end
function _scale_matrix(A::LinearAlgebra.Bidiagonal, ::Type{T}, e::Int) where {T}
    e == 0 && return A
    return LinearAlgebra.Bidiagonal(
        _scale_vector(A.dv, T, e), _scale_vector(A.ev, T, e), A.uplo)
end
function _scale_matrix(A::LinearAlgebra.Tridiagonal, ::Type{T}, e::Int) where {T}
    e == 0 && return A
    return LinearAlgebra.Tridiagonal(
        _scale_vector(A.dl, T, e), _scale_vector(A.d, T, e), _scale_vector(A.du, T, e))
end
function _scale_matrix(A::LinearAlgebra.SymTridiagonal, ::Type{T}, e::Int) where {T}
    e == 0 && return A
    return LinearAlgebra.SymTridiagonal(
        _scale_vector(A.dv, T, e), _scale_vector(A.ev, T, e))
end
function _scale_matrix(
        A::LinearAlgebra.Adjoint{<:Any, <:AbstractMatrix}, ::Type{T}, e::Int) where {T}
    e == 0 && return A
    return adjoint(_scale_matrix(parent(A), T, e))
end
function _scale_matrix(
        A::LinearAlgebra.Transpose{<:Any, <:AbstractMatrix}, ::Type{T}, e::Int) where {T}
    e == 0 && return A
    return transpose(_scale_matrix(parent(A), T, e))
end

function _julia_least_square_solve(Θ::AbstractMatrix, ẋ::AbstractVecOrMat)
    T = float(promote_type(eltype(Θ), eltype(ẋ)))
    R = real(T)
    m, n = size(Θ)
    if ẋ isa AbstractVector
        length(ẋ) == m || throw(DimensionMismatch(
            "Θ has $m rows, but right-hand side has $(length(ẋ)) entries"))
    else
        size(ẋ, 1) == m || throw(DimensionMismatch(
            "Θ has $m rows, but right-hand side has $(size(ẋ, 1)) rows"))
    end
    (isempty(Θ) || isempty(ẋ)) && return Θ \ ẋ

    A_finite, max_A = _max_finite_abs(Θ, T)
    if !A_finite
        nan_T = zero(T) / zero(T)
        return ẋ isa AbstractVector ? fill(nan_T, n) : fill(nan_T, n, size(ẋ, 2))
    end
    # Diagonal solves divide elementwise without intermediate squaring and stay O(n).
    _is_diagonal_matrix(Θ) && return Θ \ ẋ

    safe_exp = exponent(floatmax(R)) ÷ 2
    eA_raw = iszero(max_A) ? 0 : exponent(max_A)
    need_scale = abs(eA_raw) > safe_exp
    if !need_scale
        for x in ẋ
            ax = _abs_max(T(x))
            if isfinite(ax) && !iszero(ax) && abs(exponent(ax)) > safe_exp
                need_scale = true
                break
            end
        end
    end
    need_scale || return Θ \ ẋ

    # Power-of-two equilibration of `Θ` and each RHS column avoids intermediate overflow or
    # underflow in `\` without introducing mantissa rounding error, underflowing small
    # nonzero entries, or altering minimum-norm solutions.
    eA = _lossless_scale_exponent(Θ, T, max_A, safe_exp)
    if ẋ isa AbstractVector
        b_finite, max_b = _max_finite_abs_iter(ẋ, T)
        eb = b_finite ? _lossless_scale_exponent(ẋ, T, max_b, safe_exp) : 0
        (eA == 0 && eb == 0) && return Θ \ ẋ
        Θ_s = _scale_matrix(Θ, T, eA)
        b_s = _scale_vector(ẋ, T, eb)
        z = Θ_s \ b_s
        shift = eb - eA
        if shift != 0
            @inbounds for i in eachindex(z)
                z[i] = _ldexp(z[i], shift)
            end
        end
        return z
    else
        k = size(ẋ, 2)
        ebs = Vector{Int}(undef, k)
        any_eb = false
        for (j, col) in enumerate(eachcol(ẋ))
            b_finite, max_b = _max_finite_abs_iter(col, T)
            eb = b_finite ? _lossless_scale_exponent(col, T, max_b, safe_exp) : 0
            ebs[j] = eb
            eb != 0 && (any_eb = true)
        end
        (eA == 0 && !any_eb) && return Θ \ ẋ
        Θ_s = _scale_matrix(Θ, T, eA)
        B_s = if !any_eb
            ẋ
        else
            M_s = Matrix{T}(undef, m, k)
            for (j, col) in enumerate(eachcol(ẋ))
                eb = ebs[j]
                if eb == 0
                    @inbounds for (i, x) in enumerate(col)
                        M_s[i, j] = T(x)
                    end
                else
                    @inbounds for (i, x) in enumerate(col)
                        M_s[i, j] = _ldexp(T(x), -eb)
                    end
                end
            end
            M_s
        end
        Z = Θ_s \ B_s
        @inbounds for j in 1:k
            shift = ebs[j] - eA
            if shift != 0
                for i in 1:n
                    Z[i, j] = _ldexp(Z[i, j], shift)
                end
            end
        end
        return Z
    end
end

function solve(Θ::AbstractMatrix, ẋ, ::JuliaLeastSquare)
    Θc, ẋc = if isconcretetype(eltype(Θ)) &&
                (!(ẋ isa AbstractArray) || isconcretetype(eltype(ẋ)))
        (Θ, ẋ)
    else
        T_fb = promote_type(
            _element_type(Θ), ẋ isa AbstractArray ? _element_type(ẋ) : eltype(ẋ))
        fallback = isconcretetype(T_fb) ? float(T_fb) : (T_fb === Union{} ? Float64 : T_fb)
        (_concretize(Θ, fallback), _concretize(ẋ, fallback))
    end
    if ẋc isa AbstractVecOrMat && isconcretetype(eltype(Θc)) && isconcretetype(eltype(ẋc))
        T_p = promote_type(eltype(Θc), eltype(ẋc))
        if isconcretetype(T_p) && (T_p <: AbstractFloat || T_p <: Complex{<:AbstractFloat})
            return _julia_least_square_solve(Θc, ẋc)
        end
    end
    return Θc \ ẋc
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
    T = _concrete_numeric_float_type(promote_type(_element_type(Θ), _element_type(ẋ)))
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
    T = _concrete_numeric_float_type(promote_type(_element_type(Θ), _element_type(ẋ)))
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
preserving `Float32` and `Float64` precision; for linear `solve(Θ, ẋ, solver)` calls, `Θ` and
`ẋ` are also rescaled by exact powers of two before solving and rescaled back afterwards when
the scaling is lossless, whereas explicit `options` leave them unscaled. When
`check_convergence == true`, any return status other than `GeometricSolvers.SUCCESS` throws an
`ErrorException` naming the status code, iteration count, and final residual norm.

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
    Base.require_one_based_indexing(x₀)
    x, status = solve(prob, x₀, solver.method, p; options = solver.options)
    if solver.check_convergence && status.code != SUCCESS
        error("NonlinearLeastSquaresSolver did not converge: " *
              "code = $(status.code), iterations = $(status.iterations), " *
              "fnorm = $(status.fnorm)")
    end
    return x
end

"""
    solve(prob::VariableProjection, x₀::AbstractVector, solver::NonlinearLeastSquaresSolver; p = nothing)

Solve the variable-projection problem `prob` starting from `x₀` with `solver`, returning the
solution vector. `x₀` is not modified.
"""
function solve(prob::VariableProjection, x₀::AbstractVector,
        solver::NonlinearLeastSquaresSolver; p = nothing)
    Base.require_one_based_indexing(x₀)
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

# Return `(e, true)` when scaling every entry of `arr` by `2^(-e)` is finite, nonzero, and
# lossless (no entry underflows to zero or loses mantissa bits into subnormals); otherwise
# return `(0, false)` so callers leave `arr` unscaled.
function _safe_scale_exponent(arr::AbstractArray)
    maxval = maximum(_abs_max, arr)
    (isfinite(maxval) && !iszero(maxval)) || return (0, false)
    e = exponent(maxval)
    if e > 0
        for x in arr
            _ldexp(_ldexp(x, -e), e) == x || return (0, false)
        end
    end
    return (e, true)
end

# Scale linear least-squares data by exact powers of two when default options are active and
# scaling is lossless so unscaled tolerances and Levenberg-Marquardt damping operate at O(1)
# magnitude without introducing rounding error, underflow erasure, or intermediate overflow.
function _scale_nls_matrix(A::Matrix{T}, options) where {T}
    options === nothing || return (A, 0, false)
    eA, scale_A = _safe_scale_exponent(A)
    scale_A || return (A, 0, false)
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
    T = _concrete_numeric_float_type(promote_type(_element_type(Θ), _element_type(ẋ)))
    m < n && throw(DimensionMismatch(
        "NonlinearLeastSquaresSolver requires m >= n (overdetermined or square), " *
        "got m = $m < n = $n"))
    _check_options(T, solver.options)
    n == 0 && return zeros(T, 0)
    A = Θ isa Matrix{T} ? Θ : Matrix{T}(Θ)
    b = ẋ isa Vector{T} ? ẋ : Vector{T}(ẋ)
    A_s, eA, scale_A = _scale_nls_matrix(A, solver.options)
    eb, scale_b = scale_A ? _safe_scale_exponent(b) : (0, false)
    b_s = (scale_b && eb != 0) ? _ldexp.(b, -eb) : b
    prob = _linear_nls_problem(A_s, b_s)
    z = solve(prob, zeros(T, n), solver)
    shift = eb - eA
    return shift != 0 ? _ldexp.(z, shift) : z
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
    T = _concrete_numeric_float_type(promote_type(_element_type(Θ), _element_type(ẋ)))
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
        eb, scale_b = scale_A ? _safe_scale_exponent(b) : (0, false)
        (scale_b && eb != 0) && (b .= _ldexp.(b, -eb))
        z = solve(prob, x₀, solver)
        shift = eb - eA
        if shift != 0
            X[:, j] .= _ldexp.(z, shift)
        else
            X[:, j] .= z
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
    n isa Bool &&
        throw(ArgumentError("number of parameters n must not be Bool, got $n"))
    n ≥ 0 || throw(ArgumentError("number of parameters n must be ≥ 0, got $n"))
    n ≤ typemax(Int) ||
        throw(ArgumentError("number of parameters n exceeds typemax(Int), got $n"))
    n_int = Int(n)
    isempty(pairs) && return LinearConstraints(zeros(Int, 0, n_int), Int[])
    for (idx, val) in pairs
        (idx isa Integer && !(idx isa Bool)) ||
            throw(ArgumentError(
                "fixed index must be an Integer (not Bool), got $(typeof(idx))"))
        (1 ≤ idx ≤ n_int) ||
            throw(ArgumentError("fixed index must satisfy 1 ≤ i ≤ $n_int, got $idx"))
        i = Int(idx)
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
                "conflicting fixed values for index $i: " *
                "$(repr(prev)) ($(typeof(prev))) and $(repr(val)) ($(typeof(val)))"))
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
    n isa Bool &&
        throw(ArgumentError("number of parameters n must not be Bool, got $n"))
    n ≥ 0 || throw(ArgumentError("number of parameters n must be ≥ 0, got $n"))
    n ≤ typemax(Int) ||
        throw(ArgumentError("number of parameters n exceeds typemax(Int), got $n"))
    n_int = Int(n)
    uinds = Int[]
    seen = Set{Int}()
    for idx in inds
        !(idx isa Bool) ||
            throw(ArgumentError(
                "excluded index must be an Integer (not Bool), got $(typeof(idx))"))
        (1 ≤ idx ≤ n_int) ||
            throw(ArgumentError("excluded index must satisfy 1 ≤ i ≤ $n_int, got $idx"))
        i = Int(idx)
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

# Exact power-of-two scaling that peels large exponents in normal-range steps so it works
# identically on hardware floats, complex numbers, and ForwardDiff.Dual numbers without overflow.
@inline function _scale_pow2(x, ::Type{R}, k::Int) where {R <: AbstractFloat}
    (k == 0 || iszero(x)) && return x
    step_max = exponent(floatmax(R)) - 1
    y = x
    rem = k
    while rem != 0
        s = clamp(rem, -step_max, step_max)
        y = y * ldexp(one(R), s)
        rem -= s
    end
    return y
end

const _SVDBlasFloat = Union{Float32, Float64, ComplexF32, ComplexF64}

function _factor_eq_component(C_eq::Matrix{T}) where {T <: _SVDBlasFloat}
    R = real(T)
    rc, nc = size(C_eq)
    F = LinearAlgebra.svd(C_eq; full = true)
    σmax = F.S[1]
    rank_tol = max(rc, nc) * eps(R) * σmax
    k = count(>(rank_tol), F.S)
    U_k = F.U[:, 1:k]
    V_k = F.V[:, 1:k]
    S_k = F.S[1:k]
    solve_step = r_s -> V_k * ((U_k' * r_s) ./ S_k)
    Z_comp = F.V[:, (k + 1):nc]
    return (k, σmax, solve_step, Z_comp)
end

# Rank-revealing pivoted QR of `C_eq'` for non-BLAS floating-point types (`BigFloat`,
# `Complex{BigFloat}`, `Float16`, ...). With `C_eq' * P = Q * R`, the trailing `nc - k`
# columns of `Q` form an orthonormal nullspace basis and `Q[:, 1:k] * (R[1:k, :]' \ r[p])`
# gives the exact minimum-norm least-squares solution.
function _factor_eq_component(C_eq::Matrix{T}) where {T}
    R = real(T)
    rc, nc = size(C_eq)
    F1 = LinearAlgebra.qr(Matrix(adjoint(C_eq)), LinearAlgebra.ColumnNorm())
    R1 = F1.R
    p1 = F1.p
    m_diag = min(rc, nc)
    dmax = m_diag == 0 ? zero(R) : abs(R1[1, 1])
    rank_tol = max(rc, nc) * eps(R) * dmax
    k = 0
    while k < m_diag && abs(R1[k + 1, k + 1]) > rank_tol
        k += 1
    end
    σmax = LinearAlgebra.norm(C_eq)
    Qfull = LinearAlgebra.lmul!(F1.Q, Matrix{T}(LinearAlgebra.I, nc, nc))
    Q1 = Qfull[:, 1:k]
    Z_comp = Qfull[:, (k + 1):nc]
    solve_step = if k == 0
        _ -> zeros(T, nc)
    elseif k == rc
        L = LinearAlgebra.LowerTriangular(Matrix(adjoint(R1[1:k, :])))
        r_s -> Q1 * (L \ r_s[p1])
    else
        F2 = LinearAlgebra.qr(Matrix(adjoint(R1[1:k, :])))
        r_s -> Q1 * (F2 \ r_s[p1])
    end
    return (k, σmax, solve_step, Z_comp)
end

# Compute the minimum-norm particular solution `a_p = C⁺ d` and an orthonormal nullspace basis
# `Z` (`C * Z == 0`, `Z' * Z == I`, `Z' * a_p == 0`) for `C * a = d`. Exponent-scaled row
# equilibration handles rows spanning many orders of magnitude without overflow or underflow.
function _nullspace_parametrization(
        C::AbstractMatrix, d::AbstractVector; throw_on_inconsistent::Bool = true)
    T = float(promote_type(eltype(C), eltype(d)))
    R = real(T)
    r, n = size(C)
    r == 0 && return (zeros(T, n), Matrix{T}(LinearAlgebra.I, n, n))

    nonzero_rows = Int[]
    row_exps = Int[]
    for i in 1:r
        rm = zero(R)
        for col in 1:n
            v = _abs_max(T(C[i, col]))
            if !isfinite(v)
                throw_on_inconsistent && throw(ArgumentError(
                    "linear constraints C a = d contain a non-finite entry in row $i"))
                return nothing
            end
            v > rm && (rm = v)
        end
        if iszero(rm)
            if !iszero(d[i])
                throw_on_inconsistent && throw(ArgumentError(
                    "linear constraints C a = d are inconsistent: row $i of C is zero with d[$i] = $(d[i])"))
                return nothing
            end
        else
            push!(nonzero_rows, i)
            push!(row_exps, exponent(rm))
        end
    end

    r_eq = length(nonzero_rows)
    r_eq == 0 && return (zeros(T, n), Matrix{T}(LinearAlgebra.I, n, n))

    # Separate identically-zero columns from constrained columns so unconstrained coordinates
    # keep exact zeros in `a_p` and exact unit vectors in `Z` without SVD cross-talk.
    nonzero_cols = Int[]
    zero_cols = Int[]
    for col in 1:n
        if any(i -> !iszero(C[i, col]), nonzero_rows)
            push!(nonzero_cols, col)
        else
            push!(zero_cols, col)
        end
    end
    n_nz = length(nonzero_cols)

    # Partition `(nonzero_rows, nonzero_cols)` into connected components of the bipartite
    # incidence graph so decoupled blocks never share exponent scaling, SVD cross-talk, or
    # consistency tolerances.
    visited_row = falses(r_eq)
    visited_col = falses(n_nz)
    a_p = zeros(T, n)
    null_cols = Vector{Vector{T}}()

    for start_r in 1:r_eq
        visited_row[start_r] && continue
        comp_rows = Int[start_r]
        comp_cols = Int[]
        visited_row[start_r] = true
        qr_idx = 1
        qc_idx = 1
        while qr_idx ≤ length(comp_rows) || qc_idx ≤ length(comp_cols)
            while qr_idx ≤ length(comp_rows)
                rj = comp_rows[qr_idx]
                qr_idx += 1
                orig_r = nonzero_rows[rj]
                for cj in 1:n_nz
                    visited_col[cj] && continue
                    if !iszero(C[orig_r, nonzero_cols[cj]])
                        visited_col[cj] = true
                        push!(comp_cols, cj)
                    end
                end
            end
            while qc_idx ≤ length(comp_cols)
                cj = comp_cols[qc_idx]
                qc_idx += 1
                orig_c = nonzero_cols[cj]
                for rj in 1:r_eq
                    visited_row[rj] && continue
                    if !iszero(C[nonzero_rows[rj], orig_c])
                        visited_row[rj] = true
                        push!(comp_rows, rj)
                    end
                end
            end
        end

        rc = length(comp_rows)
        nc = length(comp_cols)
        C_eq = Matrix{T}(undef, rc, nc)
        d_eq = Vector{T}(undef, rc)
        @inbounds for (j, rj) in enumerate(comp_rows)
            orig_r = nonzero_rows[rj]
            ei = row_exps[rj]
            for (c_idx, cj) in enumerate(comp_cols)
                C_eq[j, c_idx] = _ldexp(T(C[orig_r, nonzero_cols[cj]]), -ei)
            end
            rn = LinearAlgebra.norm(view(C_eq, j, :))
            for c_idx in 1:nc
                C_eq[j, c_idx] /= rn
            end
            d_eq[j] = _ldexp(T(d[orig_r]), -ei) / rn
        end

        if !(all(isfinite, C_eq) && all(isfinite, d_eq))
            throw_on_inconsistent && throw(ArgumentError(
                "linear constraints C a = d cannot be equilibrated finitely in $T"))
            return nothing
        end

        k, σmax, solve_step, Z_comp = _factor_eq_component(C_eq)

        # Solve with exponent-scaled RHS plus up to two steps of exponent-scaled iterative
        # refinement so coupled constraints spanning wide RHS scales stay accurate.
        a_c = zeros(T, nc)
        res_vec = copy(d_eq)
        for iter in 1:3
            r_max = maximum(_abs_max, res_vec)
            (iszero(r_max) || !isfinite(r_max)) && break
            er = exponent(r_max)
            r_s = er == 0 ? res_vec : _ldexp.(res_vec, -er)
            da_s = solve_step(r_s)
            da = er == 0 ? da_s : _ldexp.(da_s, er)
            if iter == 1
                a_c = da
                all(isfinite, a_c) || break
            else
                all(isfinite, da) || break
                a_next = a_c .+ da
                all(isfinite, a_next) || break
                a_c = a_next
            end
            iter == 3 && break
            @inbounds for i in 1:rc
                e_row = iszero(d_eq[i]) ? typemin(Int) : exponent(_abs_max(d_eq[i]))
                for c_idx in 1:nc
                    if !iszero(C_eq[i, c_idx]) && !iszero(a_c[c_idx])
                        ec = exponent(_abs_max(a_c[c_idx]))
                        ec > e_row && (e_row = ec)
                    end
                end
                if e_row == typemin(Int)
                    res_vec[i] = zero(T)
                else
                    s_dot = zero(T)
                    for c_idx in 1:nc
                        if !iszero(C_eq[i, c_idx]) && !iszero(a_c[c_idx])
                            s_dot += C_eq[i, c_idx] * _ldexp(a_c[c_idx], -e_row)
                        end
                    end
                    res_vec[i] = _ldexp(_ldexp(d_eq[i], -e_row) - s_dot, e_row)
                end
            end
        end

        if !all(isfinite, a_c)
            throw_on_inconsistent && throw(ArgumentError(
                "linear constraints C a = d have no finite particular solution in $T"))
            return nothing
        end

        cons_tol = 64 * max(rc, nc) * eps(R)
        if k < rc
            e_glob = typemin(Int)
            for v in d_eq
                !iszero(v) && (e_glob = max(e_glob, exponent(_abs_max(v))))
            end
            for v in a_c
                !iszero(v) && (e_glob = max(e_glob, exponent(_abs_max(v))))
            end
            if e_glob != typemin(Int)
                d_g = _ldexp.(d_eq, -e_glob)
                a_g = _ldexp.(a_c, -e_glob)
                res_g = LinearAlgebra.norm(C_eq * a_g - d_g)
                scale_g = LinearAlgebra.norm(d_g) + σmax * LinearAlgebra.norm(a_g)
                if !(isfinite(res_g) && isfinite(scale_g)) || res_g > cons_tol * scale_g
                    throw_on_inconsistent && throw(ArgumentError(
                        "linear constraints C a = d are inconsistent: residual norm $res_g exceeds tolerance $(cons_tol * scale_g)"))
                    return nothing
                end
            end
            # Check each nonzero-RHS row independently so a large row in the same component
            # cannot borrow tolerance into contradicting smaller-magnitude rows.
            @inbounds for i in 1:rc
                iszero(d_eq[i]) && continue
                e_row = exponent(_abs_max(d_eq[i]))
                for c_idx in 1:nc
                    if !iszero(C_eq[i, c_idx]) && !iszero(a_c[c_idx])
                        ec = exponent(_abs_max(a_c[c_idx]))
                        ec > e_row && (e_row = ec)
                    end
                end
                s_dot = zero(T)
                row_scale = abs(_ldexp(d_eq[i], -e_row))
                for c_idx in 1:nc
                    if !iszero(C_eq[i, c_idx]) && !iszero(a_c[c_idx])
                        ac = _ldexp(a_c[c_idx], -e_row)
                        s_dot += C_eq[i, c_idx] * ac
                        row_scale += abs(C_eq[i, c_idx]) * abs(ac)
                    end
                end
                ri = abs(s_dot - _ldexp(d_eq[i], -e_row))
                if !(isfinite(ri) && isfinite(row_scale)) || ri > cons_tol * row_scale
                    throw_on_inconsistent && throw(ArgumentError(
                        "linear constraints C a = d are inconsistent: row residual $ri exceeds tolerance $(cons_tol * row_scale)"))
                    return nothing
                end
            end
        end

        @inbounds for (c_idx, cj) in enumerate(comp_cols)
            a_p[nonzero_cols[cj]] = a_c[c_idx]
        end
        for j in 1:(nc - k)
            z_col = zeros(T, n)
            @inbounds for (c_idx, cj) in enumerate(comp_cols)
                z_col[nonzero_cols[cj]] = Z_comp[c_idx, j]
            end
            push!(null_cols, z_col)
        end
    end

    n_null_nz = length(null_cols)
    n_null_z = length(zero_cols)
    Z = zeros(T, n, n_null_nz + n_null_z)
    @inbounds for j in 1:n_null_nz
        Z[:, j] .= null_cols[j]
    end
    @inbounds for (j, col) in enumerate(zero_cols)
        Z[col, n_null_nz + j] = one(T)
    end
    return (a_p, Z)
end

function _is_constraints_feasible(
        C::AbstractMatrix, d::AbstractVector, active::AbstractVector{Bool})
    return _nullspace_parametrization(
        view(C, :, active), d; throw_on_inconsistent = false) !== nothing
end

function _initial_constrained_active(
        col_norms::Union{Nothing, AbstractVector}, C::AbstractMatrix, n::Int)
    col_norms === nothing && return trues(n)
    active = falses(n)
    @inbounds for k in 1:n
        active[k] = !iszero(col_norms[k]) || any(!iszero, view(C, :, k))
    end
    return active
end

# Drop below-threshold active entries in ascending magnitude order while keeping `C * a = d`
# feasible. Returns `(new_active, needs_refit)`.
function _prune_constrained_support(
        active::BitVector, ã::AbstractVector,
        C::AbstractMatrix, d::AbstractVector, λ::Real)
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
        if _is_constraints_feasible(C, d, new_active)
            any_dropped = true
            iszero(ã[k]) || (all_dropped_zero = false)
        else
            new_active[k] = true
        end
    end
    (!any_dropped || all_dropped_zero) && return (new_active, false)
    return (new_active, true)
end

# Overflow-safe `(exponent, significand)` Euclidean norm of `s .* a`.
function _scaled_norm_em(s::AbstractVector, a::AbstractVector{T}) where {T}
    R = real(T)
    e_max = typemin(Int)
    @inbounds for i in eachindex(s, a)
        si = R(s[i])
        ai = _abs_max(a[i])
        if !iszero(si) && !iszero(ai)
            ei = exponent(si) + exponent(ai)
            ei > e_max && (e_max = ei)
        end
    end
    e_max == typemin(Int) && return (typemin(Int), zero(R))
    acc = zero(R)
    @inbounds for i in eachindex(s, a)
        si = R(s[i])
        ai = _abs_max(a[i])
        if !iszero(si) && !iszero(ai)
            es = exponent(si)
            ea = exponent(ai)
            v = _ldexp(ldexp(si, -es) * _ldexp(a[i], -ea), (es + ea) - e_max)
            acc += abs2(v)
        end
    end
    m = sqrt(acc)
    iszero(m) && return (typemin(Int), zero(R))
    em = exponent(m)
    return (e_max + em, ldexp(m, -em))
end

@inline function _norm_em_le(a::Tuple{Int, R}, b::Tuple{Int, R}) where {R}
    return a[1] < b[1] || (a[1] == b[1] && a[2] ≤ b[2])
end

# Find a feasible particular solution `a_p_s` (`C_sub * a_p_s = d`) with minimal overflow-safe
# `‖diag(s_sub) * a_p_s‖₂` by greedily zeroing the largest-scale coordinates while `C * a = d`
# remains feasible. Eliminates both `O(s * eps)` rounding amplification in `D * a_p` when
# multiple large-scale coordinates couple to a smaller-scale coordinate and spurious overflow.
function _min_scaled_particular_solution(
        C_sub::AbstractMatrix{T}, d::AbstractVector{T},
        s_sub::AbstractVector, a_p::Vector{T}) where {T}
    all(iszero, d) && return zeros(T, length(a_p))
    R = real(T)
    n = length(a_p)
    a_best = copy(a_p)
    best_em = _scaled_norm_em(s_sub, a_best)

    order = sortperm(1:n; by = i -> R(s_sub[i]), rev = true)
    keep = trues(n)
    a_cur = copy(a_p)
    for col in order
        if iszero(a_cur[col])
            keep[col] = false
            continue
        end
        keep[col] = false
        res = _nullspace_parametrization(
            view(C_sub, :, keep), d; throw_on_inconsistent = false)
        if res === nothing
            keep[col] = true
        else
            a_sub, _ = res
            a_cand = zeros(T, n)
            a_cand[keep] .= a_sub
            a_cur = a_cand
            cand_em = _scaled_norm_em(s_sub, a_cand)
            if _norm_em_le(cand_em, best_em)
                a_best = a_cand
                best_em = cand_em
            end
        end
    end
    return a_best
end

# Build a well-conditioned nullspace parameterisation for `C * a = d` with optional column
# normalisation `ã = diag(s_sub) * a`. Working from the physical nullspace `(a_p, Z)` and
# rotating `Z` with dynamic row-norm pivoting on `s_sub[i] * ‖Z_rot[i, col:p]‖₂` avoids both
# `C / s_j` overflow/underflow and the `O(eps * s_max / s_min)` accuracy loss of `svd(C * D⁻¹)`
# on multi-scale columns.
function _constrained_parametrization(
        C_sub::AbstractMatrix{T}, d::AbstractVector{T},
        s_sub::Union{Nothing, AbstractVector}) where {T}
    R = real(T)
    a_p, Z = _nullspace_parametrization(C_sub, d)
    n, p = size(Z)
    if p == 0 || s_sub === nothing
        return (; a_p, Z_rot = Z, Q_B = Z, R_B = nothing,
            col_norms = nothing, col_exps = nothing,
            c_proj = zeros(T, p), ã_p_perp = a_p)
    end

    Z_rot = copy(Z)
    used = falses(n)
    col = 1
    while col ≤ p
        best_row = 0
        best_e = typemin(Int)
        best_m = zero(R)
        best_ez = 0
        for i in 1:n
            used[i] && continue
            si = R(s_sub[i])
            iszero(si) && continue
            nv = LinearAlgebra.norm(view(Z_rot, i, col:p))
            iszero(nv) && continue
            es = exponent(si)
            ez = exponent(nv)
            e = es + ez
            m = ldexp(si, -es) * ldexp(nv, -ez)
            if m ≥ R(2)
                m = ldexp(m, -1)
                e += 1
            end
            if best_row == 0 || e > best_e || (e == best_e && m > best_m)
                best_row = i
                best_e = e
                best_m = m
                best_ez = ez
            end
        end
        best_row == 0 && break
        used[best_row] = true
        v = _ldexp.(conj.(view(Z_rot, best_row, col:p)), -best_ez)
        nv = LinearAlgebra.norm(v)
        α = v[1]
        β = iszero(α) ? -T(nv) : -sign(α) * nv
        u = copy(v)
        u[1] -= β
        nu = LinearAlgebra.norm(u)
        if !iszero(nu)
            u ./= nu
            Z_sub = view(Z_rot, :, col:p)
            w = Z_sub * u
            Z_sub .-= 2 .* (w * u')
        end
        @inbounds for c in (col + 1):p
            Z_rot[best_row, c] = zero(T)
        end
        col += 1
    end

    B = Matrix{T}(undef, n, p)
    col_exps = Vector{Int}(undef, p)
    col_norms = Vector{R}(undef, p)
    col_shifted = Vector{T}(undef, n)
    @inbounds for j in 1:p
        ej = typemin(Int)
        for i in 1:n
            zi = Z_rot[i, j]
            si = R(s_sub[i])
            if !iszero(zi) && !iszero(si)
                e_ij = exponent(si) + exponent(_abs_max(zi))
                e_ij > ej && (ej = e_ij)
            end
        end
        ej == typemin(Int) && (ej = 0)
        col_exps[j] = ej
        for i in 1:n
            zi = Z_rot[i, j]
            si = R(s_sub[i])
            if iszero(zi) || iszero(si)
                col_shifted[i] = zero(T)
            else
                es = exponent(si)
                ez = exponent(_abs_max(zi))
                col_shifted[i] = _ldexp(
                    ldexp(si, -es) * _ldexp(zi, -ez), (es + ez) - ej)
            end
        end
        nj = LinearAlgebra.norm(col_shifted)
        col_norms[j] = nj
        for i in 1:n
            B[i, j] = iszero(nj) ? zero(T) : col_shifted[i] / nj
        end
    end

    a_p_s = _min_scaled_particular_solution(C_sub, d, s_sub, a_p)

    F_B = LinearAlgebra.qr(B)
    Q_B = Matrix(F_B.Q)
    R_B = LinearAlgebra.UpperTriangular(F_B.R)

    ã_p0 = s_sub .* a_p_s
    all(isfinite, ã_p0) || throw(ArgumentError(
        "scaled particular solution D * a_p overflows $T"))
    c_proj = Q_B' * ã_p0
    ã_p_perp = ã_p0 .- Q_B * c_proj
    return (; a_p = a_p_s, Z_rot, Q_B, R_B, col_norms, col_exps, c_proj, ã_p_perp)
end

function _map_constrained_to_phys(y::AbstractVector, cp, ::Type{R}) where {R <:
                                                                           AbstractFloat}
    cp.R_B === nothing && return cp.a_p .+ cp.Z_rot * y
    w = cp.R_B \ (y .- cp.c_proj)
    p = length(w)
    u_phys = Vector{eltype(w)}(undef, p)
    step_max = exponent(floatmax(R)) - 1
    @inbounds for j in 1:p
        nj = cp.col_norms[j]
        if iszero(nj)
            u_phys[j] = zero(eltype(w))
        else
            k = -cp.col_exps[j]
            wj = w[j]
            if k > 0 && nj > one(R) && abs(wj) < nj * floatmin(R)
                k1 = min(k, step_max)
                wj_up = _scale_pow2(wj, R, k1)
                if iszero(wj_up - wj_up)
                    u_phys[j] = _scale_pow2(wj_up / nj, R, k - k1)
                else
                    u_phys[j] = _scale_pow2(wj / nj, R, k)
                end
            else
                u_phys[j] = _scale_pow2(wj / nj, R, k)
            end
        end
    end
    return cp.a_p .+ cp.Z_rot * u_phys
end

# Stacked ridge augmentation `[A; √γ I]` avoids squaring the condition number in normal equations.
function _ridge_augment_matrix(A::AbstractMatrix{T}, γ::Real) where {T}
    m, n = size(A)
    sγ = sqrt(real(T)(γ))
    A_aug = zeros(T, m + n, n)
    A_aug[1:m, :] .= A
    @inbounds for j in 1:n
        A_aug[m + j, j] = T(sγ)
    end
    return A_aug
end

function _ridge_solve(A::AbstractMatrix{T}, b::AbstractVector{T}, γ::Real, solver) where {T}
    iszero(γ) && return solve(A, b, solver)
    m, n = size(A)
    n == 0 && return zeros(T, 0)
    A_aug = _ridge_augment_matrix(A, γ)
    b_aug = zeros(T, m + n)
    b_aug[1:m] .= b
    return solve(A_aug, b_aug, solver)
end

function _ridge_solve(A::AbstractMatrix{T}, B::AbstractMatrix{T}, γ::Real, solver) where {T}
    iszero(γ) && return solve(A, B, solver)
    m, n = size(A)
    k = size(B, 2)
    (n == 0 || k == 0) && return zeros(T, n, k)
    A_aug = _ridge_augment_matrix(A, γ)
    B_aug = zeros(T, m + n, k)
    B_aug[1:m, :] .= B
    return solve(A_aug, B_aug, solver)
end
