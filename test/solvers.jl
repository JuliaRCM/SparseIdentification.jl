using GeometricBase
using Random
using SparseIdentification
using Test

Random.seed!(1234)

# `OptimizerSolver` is compared at 1e-6, not at the 1e-12 the direct solve reaches. Its
# stopping criterion is on the gradient, so it bounds the residual and not the distance to the
# minimiser; on these problems that lands a few times 1e-9 away. The test asserts the two solvers
# agree, which is the property — a tighter number would only be pinning one run's luck.
const OPTIMIZER_ATOL = 1e-6

@testset "The solvers are the ecosystem's AbstractSolvers" begin
    # `AbstractSolver` is GeometricBase's, not a second abstract type of the same name declared
    # here — otherwise `using GeometricBase` alongside `using SparseIdentification` would resolve
    # the exported name to neither of them.
    @test AbstractSolver === GeometricBase.AbstractSolver
    @test JuliaLeastSquare() isa GeometricBase.AbstractSolver
    @test OptimizerSolver() isa GeometricBase.AbstractSolver
    @test GeometricBase.isAbstractSolver(JuliaLeastSquare())
    @test GeometricBase.isAbstractSolver(OptimizerSolver())
end

@testset "Least squares solvers" begin
    n = 10
    m = 5

    A = rand(n, m)
    y = rand(n)
    x = A \ y

    @test solve(A, y, JuliaLeastSquare()) == x
    @test solve(A, y, OptimizerSolver())≈x atol=OPTIMIZER_ATOL
end

@testset "Matrix right-hand side" begin
    A = rand(12, 4)
    Y = rand(12, 3)

    @test solve(A, Y, JuliaLeastSquare()) ≈ A \ Y
    @test solve(A, Y, OptimizerSolver())≈A \ Y atol=OPTIMIZER_ATOL
end

@testset "minimize" begin
    # `minimize` must not modify the starting point it is handed.
    f(x) = sum(abs2, x .- [1.0, -2.0, 0.5])
    x₀ = zeros(3)
    x = minimize(f, x₀, OptimizerSolver())

    @test x≈[1.0, -2.0, 0.5] atol=1e-6
    @test x₀ == zeros(3)
end

@testset "Precision preservation and non-concrete inputs" begin
    A64 = randn(12, 4)
    y64 = randn(12)
    Y64 = randn(12, 3)

    for T in (Float32, Float64)
        A = T.(A64)
        y = T.(y64)
        Y = T.(Y64)
        # Gradient-based BFGS stopping accuracy scales with `√eps(T)`.
        atol = 10 * √eps(T)

        x_jls = solve(A, y, JuliaLeastSquare())
        x_opt = solve(A, y, OptimizerSolver())
        @test eltype(x_jls) === T
        @test eltype(x_opt) === T
        @test x_opt≈x_jls atol=atol

        X_jls = solve(A, Y, JuliaLeastSquare())
        X_opt = solve(A, Y, OptimizerSolver())
        @test eltype(X_jls) === T
        @test eltype(X_opt) === T
        @test X_opt≈X_jls atol=atol
    end

    # Mixed Float32 and Float64 promote to Float64 in either argument order.
    @test eltype(solve(Float32.(A64), y64, OptimizerSolver())) === Float64
    @test eltype(solve(A64, Float32.(y64), OptimizerSolver())) === Float64

    # Integer inputs promote via `float(...)` to Float64.
    A_int = Int[1 2; 3 5; 2 7; 4 1; 6 3]
    y_int = Int[3, 8, 9, 5, 9]
    x_int = solve(A_int, y_int, OptimizerSolver())
    @test eltype(x_int) === Float64
    @test x_int≈A_int \ y_int atol=OPTIMIZER_ATOL

    # Non-concrete `Real` containers with concrete values promote at runtime.
    A_real = Matrix{Real}(A64)
    y_real = Vector{Real}(y64)
    x_real = solve(A_real, y_real, OptimizerSolver())
    @test eltype(x_real) === Float64
    @test x_real≈A64 \ y64 atol=OPTIMIZER_ATOL

    A_real32 = Matrix{Real}(Float32.(A64))
    y_real32 = Vector{Real}(Float32.(y64))
    x_real32 = solve(A_real32, y_real32, OptimizerSolver())
    @test eltype(x_real32) === Float32
    @test x_real32≈Float32.(A64) \ Float32.(y64) atol=1.0f-4
end
