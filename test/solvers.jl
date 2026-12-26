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
    for (A_mix, y_mix) in ((Float32.(A64), y64), (A64, Float32.(y64)))
        x_mix = solve(A_mix, y_mix, OptimizerSolver())
        @test eltype(x_mix) === Float64
        @test all(isfinite, x_mix)
        @test x_mix≈A_mix \ y_mix atol=OPTIMIZER_ATOL
    end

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

    # Empty abstract-eltype operands do not discard a concrete `Float32` partner.
    @test SparseIdentification._promoted_float_type(
        Matrix{Float32}(undef, 0, 2), Vector{Real}(Float32[])) === Float32
    @test SparseIdentification._promoted_float_type(
        Matrix{Real}(undef, 0, 2), Float32[]) === Float32
    @test SparseIdentification._promoted_float_type(
        Float32[1 2; 3 4], Real[]) === Float32
    @test SparseIdentification._promoted_float_type(
        Matrix{Real}(Float32[1 2; 3 4]), Real[]) === Float32
    @test SparseIdentification._promoted_float_type(
        Matrix{Real}(undef, 0, 2), Real[]) === Float64
    @test SparseIdentification._promoted_float_type(
        Matrix{Float32}(undef, 0, 2), Float32[]) === Float32
    @test (@inferred SparseIdentification._promoted_float_type(
        zeros(Float32, 2, 2), zeros(Float32, 2))) === Float32
    @test (@inferred SparseIdentification._promoted_float_type(
        zeros(Float64, 2, 2), zeros(Float64, 2))) === Float64
end

@testset "JuliaLeastSquare non-concrete operand narrowing" begin
    A64 = randn(12, 4)
    y64 = randn(12)
    Yt64 = randn(3, 12)

    for T in (Float32, Float64)
        A = T.(A64)
        y = T.(y64)
        Yt = T.(Yt64)
        rtol = 8 * eps(T)

        # Direct operand-narrowing combinations: Matrix{Real}, Vector{Real}, Transpose{Real, Matrix{Real}}.
        r_mat = solve(Matrix{Real}(A), y, JuliaLeastSquare())
        @test eltype(r_mat) === T
        @test r_mat ≈ A \ y rtol=rtol

        r_vec = solve(A, Vector{Real}(y), JuliaLeastSquare())
        @test eltype(r_vec) === T
        @test r_vec ≈ A \ y rtol=rtol

        r_tr = solve(A, transpose(Matrix{Real}(Yt)), JuliaLeastSquare())
        @test eltype(r_tr) === T
        @test r_tr ≈ A \ transpose(Yt) rtol=rtol

        r_both = solve(Matrix{Real}(A), transpose(Matrix{Real}(Yt)), JuliaLeastSquare())
        @test eltype(r_both) === T
        @test r_both ≈ A \ transpose(Yt) rtol=rtol

        # Scale extremes (non-power-of-two factor).
        for k in (-8, 8)
            s = T(3.7) * T(10)^k
            r_scale = solve(Matrix{Real}(s .* A), Vector{Real}(s .* y), JuliaLeastSquare())
            @test eltype(r_scale) === T
            @test all(isfinite, r_scale)
            @test r_scale ≈ (s .* A) \ (s .* y) rtol=rtol
        end

        # Near floatmin(T) and floatmax(T) where the exact solution is finite.
        y_fmin = fill(floatmin(T), size(A, 1))
        r_fmin = solve(A, Vector{Real}(y_fmin), JuliaLeastSquare())
        @test eltype(r_fmin) === T
        @test all(isfinite, r_fmin)
        @test r_fmin ≈ A \ y_fmin rtol=rtol

        y_fmax = fill(floatmax(T) / T(1000), size(A, 1))
        r_fmax = solve(A, Vector{Real}(y_fmax), JuliaLeastSquare())
        @test eltype(r_fmax) === T
        @test all(isfinite, r_fmax)
        @test r_fmax ≈ A \ y_fmax rtol=rtol

        # Zero RHS.
        r_zero = solve(A, Vector{Real}(zeros(T, size(A, 1))), JuliaLeastSquare())
        @test eltype(r_zero) === T
        @test all(iszero, r_zero)

        # One-element / 1-snapshot system.
        r_one = solve(Matrix{Real}(reshape(T[2.0], 1, 1)), Vector{Real}(T[6.0]),
            JuliaLeastSquare())
        @test eltype(r_one) === T
        @test r_one ≈ T[3.0] rtol=rtol

        # NaN and Inf propagate with element type preserved.
        for bad in (T(NaN), T(Inf), -T(Inf))
            y_bad = copy(y)
            y_bad[1] = bad
            r_bad = solve(A, Vector{Real}(y_bad), JuliaLeastSquare())
            @test eltype(r_bad) === T
            @test any(!isfinite, r_bad)
        end

        # Concrete operands return identical objects and infer cleanly.
        xm = zeros(T, 2, 2)
        xv = zeros(T, 2)
        xt = transpose(xm)
        @test (@inferred SparseIdentification._concretize(xm)) === xm
        @test (@inferred SparseIdentification._concretize(xv)) === xv
        @test (@inferred SparseIdentification._concretize(xt)) === xt
        @test (@inferred SparseIdentification._concretize(one(T))) === one(T)
    end

    # Mixed Float32 / Float64 in Real containers promotes to Float64 without narrowing RHS.
    r_mix_both = solve(Matrix{Real}(Float32.(A64)), Vector{Real}(y64), JuliaLeastSquare())
    @test eltype(r_mix_both) === Float64
    @test r_mix_both ≈ Float32.(A64) \ y64 rtol=(8 * eps(Float64))
    @test r_mix_both ≈ A64 \ y64 rtol=√eps(Float32)

    r_mix_rhs = solve(Float32.(A64), Vector{Real}(y64), JuliaLeastSquare())
    @test eltype(r_mix_rhs) === Float64
    @test r_mix_rhs ≈ Float32.(A64) \ y64 rtol=(8 * eps(Float64))
    @test r_mix_rhs ≈ A64 \ y64 rtol=√eps(Float32)

    r_mix_tr = solve(Float32.(A64), transpose(Matrix{Real}(Yt64)), JuliaLeastSquare())
    @test eltype(r_mix_tr) === Float64
    @test r_mix_tr ≈ Float32.(A64) \ transpose(Yt64) rtol=(8 * eps(Float64))
    @test r_mix_tr ≈ A64 \ transpose(Yt64) rtol=√eps(Float32)

    # Empty abstract operands and non-concretizable operands stay untouched.
    r_empty = Real[]
    @test SparseIdentification._concretize(r_empty) === r_empty
    m_empty = Matrix{Real}(undef, 0, 2)
    @test SparseIdentification._concretize(m_empty) === m_empty
    x_any = Any["a", 1.0]
    @test SparseIdentification._concretize(x_any) === x_any
    x_union = Union{Float64, String}["a", 1.0]
    @test SparseIdentification._concretize(x_union) === x_union
end
