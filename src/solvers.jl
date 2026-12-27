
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

"""
    OptimizerSolver(; algorithm = BFGS(), linesearch = Backtracking())

Minimise a nonlinear least-squares loss with [`GeometricOptimizers`](https://github.com/JuliaGNI/GeometricOptimizers.jl).

Only needed where the model is *not* linear in its coefficients — in this package that is the
flow-map formulation of [`HamiltonianSINDy`](@ref), where the coefficients enter through an
integrator. Prefer [`JuliaLeastSquare`](@ref) wherever the problem is linear.
"""
struct OptimizerSolver{AT, LT} <: AbstractSolver
    algorithm::AT
    linesearch::LT

    function OptimizerSolver(; algorithm = BFGS(), linesearch = Backtracking())
        new{typeof(algorithm), typeof(linesearch)}(algorithm, linesearch)
    end
end

"""
    minimize(loss, x₀, solver::OptimizerSolver)

Minimise `loss` starting from `x₀`, returning the minimiser. `x₀` is not modified.
"""
function minimize(loss, x₀::AbstractVector, solver::OptimizerSolver)
    x = copy(x₀)
    state = OptimizerState(solver.algorithm, x)
    optimizer = Optimizer(x, loss; algorithm = solver.algorithm, linesearch = solver.linesearch)
    solve!(x, state, optimizer)
    return x
end

function _promoted_float_type(a, b)
    T = promote_type(_element_type(a), _element_type(b))
    return T === Union{} ? Float64 : float(T)
end

function solve(Θ::AbstractMatrix, ẋ::AbstractVector, solver::OptimizerSolver)
    T = _promoted_float_type(Θ, ẋ)
    loss(x) = sum(abs2, ẋ .- Θ * x)
    minimize(loss, zeros(T, size(Θ, 2)), solver)
end

# The optimizer works on a vector, so a matrix right-hand side is solved column by column. Each
# column is an independent least-squares problem — the coefficients are not coupled across
# columns — so this is the same solution the matrix form would give, not an approximation of it.
function solve(Θ::AbstractMatrix, ẋ::AbstractMatrix, solver::OptimizerSolver)
    reduce(hcat, solve(Θ, view(ẋ, :, j), solver) for j in axes(ẋ, 2))
end
