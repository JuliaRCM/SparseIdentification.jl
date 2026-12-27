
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
    T = _promoted_solve_float_type(Θ, ẋ)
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
