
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

function _is_valid_lls_method(::QRFactorization{TF}) where {TF}
    TF === Nothing || TF <: AbstractFloat
end
function _is_valid_lls_method(::SVDFactorization{TF}) where {TF}
    TF === Nothing || TF <: AbstractFloat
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
    @inbounds for (col_idx, j) in enumerate(axes(ẋ, 2))
        for (row_idx, i) in enumerate(axes(ẋ, 1))
            b[row_idx] = T(ẋ[i, j])
        end
        x, _ = solve!(ls, b)
        X[:, col_idx] .= x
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

function solve(Θ::AbstractMatrix, ẋ::AbstractVector, solver::NonlinearLeastSquaresSolver)
    m, n = size(Θ)
    length(ẋ) == m || throw(DimensionMismatch(
        "Θ has $m rows, but right-hand side has $(length(ẋ)) entries"))
    T = _promoted_solve_float_type(Θ, ẋ)
    m < n && throw(DimensionMismatch(
        "NonlinearLeastSquaresSolver requires m >= n (overdetermined or square), " *
        "got m = $m < n = $n"))
    n == 0 && return zeros(T, 0)
    A = Θ isa Matrix{T} ? Θ : Matrix{T}(Θ)
    b = ẋ isa Vector{T} ? ẋ : Vector{T}(ẋ)
    function residual!(r, x, _)
        LinearAlgebra.mul!(r, A, x)
        r .-= b
        return r
    end
    function jacobian!(J, _, _)
        copyto!(J, A)
        return J
    end
    prob = LeastSquaresProblem(residual!, jacobian!, m)
    return solve(prob, zeros(T, n), solver)
end

# The nonlinear solver operates on a vector, so a matrix right-hand side is solved column by
# column. Each column is an independent least-squares problem — the coefficients are not coupled
# across columns — so this yields the same solution as the matrix form.
function solve(Θ::AbstractMatrix, ẋ::AbstractMatrix, solver::NonlinearLeastSquaresSolver)
    m, n = size(Θ)
    m_rhs, k = size(ẋ)
    m == m_rhs || throw(DimensionMismatch(
        "Θ has $m rows, but right-hand side has $m_rhs rows"))
    T = _promoted_solve_float_type(Θ, ẋ)
    m < n && throw(DimensionMismatch(
        "NonlinearLeastSquaresSolver requires m >= n (overdetermined or square), " *
        "got m = $m < n = $n"))
    (n == 0 || k == 0) && return zeros(T, n, k)
    A = Θ isa Matrix{T} ? Θ : Matrix{T}(Θ)
    X = Matrix{T}(undef, n, k)
    b = Vector{T}(undef, m)
    @inbounds for (col_idx, j) in enumerate(axes(ẋ, 2))
        for (row_idx, i) in enumerate(axes(ẋ, 1))
            b[row_idx] = T(ẋ[i, j])
        end
        X[:, col_idx] .= solve(A, b, solver)
    end
    return X
end
