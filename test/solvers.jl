using GeometricBase
using GeometricSolvers: BF16, CholeskyFactorization, FP16, GaussNewton, LDLTFactorization,
                        LUFactorization, LeastSquaresProblem, LevenbergMarquardt, Newton,
                        Options, QRFactorization, SVDFactorization, TF32,
                        VariableProjection
using LinearAlgebra
using Random
using SparseIdentification
using Test

include(joinpath(@__DIR__, "helpers", "allocations.jl"))

Random.seed!(1234)

@testset "The solvers are the ecosystem's AbstractSolvers" begin
    # `AbstractSolver` is GeometricBase's, not a second abstract type of the same name declared
    # here — otherwise `using GeometricBase` alongside `using SparseIdentification` would resolve
    # the exported name to neither of them.
    @test AbstractSolver === GeometricBase.AbstractSolver
    @test JuliaLeastSquare() isa GeometricBase.AbstractSolver
    @test LinearLeastSquaresSolver() isa GeometricBase.AbstractSolver
    @test LinearLeastSquaresSolver(; linsolve = SVDFactorization()) isa
          GeometricBase.AbstractSolver
    @test NonlinearLeastSquaresSolver() isa GeometricBase.AbstractSolver
    @test GeometricBase.isAbstractSolver(JuliaLeastSquare())
    @test GeometricBase.isAbstractSolver(LinearLeastSquaresSolver())
    @test GeometricBase.isAbstractSolver(NonlinearLeastSquaresSolver())
end

@testset "Least squares solvers" begin
    m = 10
    n = 5

    A = randn(m, n)
    y = randn(m)
    x = A \ y

    @test solve(A, y, JuliaLeastSquare()) == x
    @test solve(A, y, LinearLeastSquaresSolver()) ≈ x rtol=(64 * eps(Float64))
    @test solve(A, y, LinearLeastSquaresSolver(; linsolve = SVDFactorization())) ≈ x rtol=(64 *
                                                                                           eps(Float64))
    @test solve(A, y, NonlinearLeastSquaresSolver()) ≈ x atol=(10 * √eps(Float64))
end

@testset "Matrix right-hand side" begin
    A = randn(12, 4)
    Y = randn(12, 3)
    X_ref = A \ Y

    @test solve(A, Y, JuliaLeastSquare()) ≈ X_ref
    @test solve(A, Y, LinearLeastSquaresSolver()) ≈ X_ref rtol=(64 * eps(Float64))
    @test solve(A, Y, LinearLeastSquaresSolver(; linsolve = SVDFactorization())) ≈ X_ref rtol=(64 *
                                                                                               eps(Float64))
    @test solve(A, Y, NonlinearLeastSquaresSolver()) ≈ X_ref atol=(10 * √eps(Float64))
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
        @test (@inferred SparseIdentification._concretize(xm, Float64)) === xm
        @test (@inferred SparseIdentification._concretize(xv, Float64)) === xv
        @test (@inferred SparseIdentification._concretize(xt, Float64)) === xt
        @test (@inferred SparseIdentification._concretize(one(T), Float64)) === one(T)
        @test (@inferred solve(A, y, JuliaLeastSquare())) isa Vector{T}
        @test (@inferred solve(A, transpose(Yt), JuliaLeastSquare())) isa Matrix{T}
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

    # Empty abstract operands convert to a concrete fallback, and stay untouched when the
    # fallback or a non-empty operand is non-concretizable.
    r_empty = Real[]
    @test SparseIdentification._concretize(r_empty, Float32) isa Vector{Float32}
    @test SparseIdentification._concretize(r_empty, Any) === r_empty
    m_empty = Matrix{Real}(undef, 0, 2)
    @test SparseIdentification._concretize(m_empty, Float32) isa Matrix{Float32}
    @test SparseIdentification._concretize(m_empty, Any) === m_empty
    x_any = Any["a", 1.0]
    @test SparseIdentification._concretize(x_any, Float64) === x_any
    x_union = Union{Float64, String}["a", 1.0]
    @test SparseIdentification._concretize(x_union, Float64) === x_union

    # Structured wrapper preservation under `_concretize`.
    for T in (Float32, Float64)
        dc = SparseIdentification._concretize(Diagonal(Real[T(1), T(2)]), Float64)
        @test dc isa Diagonal{T, Vector{T}}
        @test dc == Diagonal(T[1, 2])

        sc = SparseIdentification._concretize(
            Symmetric(Matrix{Real}(T[1 2; 2 3])), Float64)
        @test sc isa Symmetric{T, Matrix{T}}
        @test sc == Symmetric(T[1 2; 2 3])

        uc = SparseIdentification._concretize(
            UpperTriangular(Matrix{Real}(T[1 2; 0 3])), Float64)
        @test uc isa UpperTriangular{T, Matrix{T}}
        @test uc == UpperTriangular(T[1 2; 0 3])

        dc_empty = SparseIdentification._concretize(Diagonal(Real[]), T)
        @test dc_empty isa Diagonal{T, Vector{T}}
    end

    # Empty abstract-eltype operands in `solve(..., JuliaLeastSquare())` inherit the partner's
    # promoted floating-point precision across 0-row, 0-column, 0×0, and transposed shapes.
    for T in (Float32, Float64)
        r1 = solve(Matrix{Real}(undef, 0, 2), T[], JuliaLeastSquare())
        @test eltype(r1) === T
        @test size(r1) == (2,)

        r2 = solve(Matrix{Real}(undef, 0, 4), transpose(Matrix{T}(undef, 3, 0)),
            JuliaLeastSquare())
        @test eltype(r2) === T
        @test size(r2) == (4, 3)

        r3 = solve(Matrix{T}(undef, 0, 0), Real[], JuliaLeastSquare())
        @test eltype(r3) === T
        @test size(r3) == (0,)

        r4 = solve(Matrix{Real}(undef, 0, 0), T[], JuliaLeastSquare())
        @test eltype(r4) === T
        @test size(r4) == (0,)

        r5 = solve(Matrix{Real}(undef, 12, 0), T.(1:12), JuliaLeastSquare())
        @test eltype(r5) === T
        @test size(r5) == (0,)

        r6 = solve(Matrix{Real}(undef, 12, 0), Vector{Real}(T.(1:12)), JuliaLeastSquare())
        @test eltype(r6) === T
        @test size(r6) == (0,)

        r7 = solve(T[1 2; 3 4], Matrix{Real}(undef, 2, 0), JuliaLeastSquare())
        @test eltype(r7) === T
        @test size(r7) == (2, 0)

        r8 = solve(Matrix{T}(undef, 0, 2), Real[], JuliaLeastSquare())
        @test eltype(r8) === T
        @test size(r8) == (2,)

        r_tr_empty = solve(Matrix{T}(undef, 0, 4), transpose(Matrix{Real}(undef, 3, 0)),
            JuliaLeastSquare())
        @test eltype(r_tr_empty) === T
        @test size(r_tr_empty) == (4, 3)
    end

    # Both operands empty and abstract default to Float64.
    r_both_02 = solve(Matrix{Real}(undef, 0, 2), Real[], JuliaLeastSquare())
    @test r_both_02 isa Vector{Float64}
    @test size(r_both_02) == (2,)

    r_both_00 = solve(Matrix{Real}(undef, 0, 0), Real[], JuliaLeastSquare())
    @test r_both_00 isa Vector{Float64}
    @test size(r_both_00) == (0,)

    # Integer and complex concrete partners with empty abstract operands.
    r_int_rhs = solve(Int[1 2; 3 4], Matrix{Real}(undef, 2, 0), JuliaLeastSquare())
    @test r_int_rhs isa Matrix{Float64}
    @test size(r_int_rhs) == (2, 0)

    r_int_lhs = solve(Matrix{Real}(undef, 0, 2), Int[], JuliaLeastSquare())
    @test r_int_lhs isa Vector{Float64}
    @test size(r_int_lhs) == (2,)

    r_c32_rhs = solve(ComplexF32[1+im 2; 3 4-im], Matrix{Number}(undef, 2, 0),
        JuliaLeastSquare())
    @test r_c32_rhs isa Matrix{ComplexF32}
    @test size(r_c32_rhs) == (2, 0)

    r_c32_lhs = solve(Matrix{Number}(undef, 0, 2), ComplexF32[], JuliaLeastSquare())
    @test r_c32_lhs isa Vector{ComplexF32}
    @test size(r_c32_lhs) == (2,)

    # Non-empty Rational{Int} operands stay Rational{Int}; an empty abstract partner uses float.
    r_rat = solve(Matrix{Real}(Rational{Int}[1//1 2//1; 3//1 5//1]),
        Vector{Real}(Rational{Int}[3 // 1, 8 // 1]), JuliaLeastSquare())
    @test r_rat isa Vector{Rational{Int}}
    @test r_rat == Rational{Int}[1 // 1, 1 // 1]

    r_rat_empty = solve(Matrix{Real}(Rational{Int}[1//1 2//1; 3//1 5//1]),
        Matrix{Real}(undef, 2, 0), JuliaLeastSquare())
    @test r_rat_empty isa Matrix{Float64}
    @test size(r_rat_empty) == (2, 0)

    # Non-concretizable `Any` operands fail in `\` rather than calling `float(Any)`.
    err_any_lhs = try
        solve(Matrix{Any}(["a" 1.0; 2.0 3.0]), Matrix{Real}(undef, 2, 0), JuliaLeastSquare())
        nothing
    catch e
        e
    end
    @test err_any_lhs isa Union{MethodError, DimensionMismatch, ArgumentError}
    @test !(err_any_lhs isa MethodError && err_any_lhs.f === float)

    err_any_rhs = try
        solve(Matrix{Real}(undef, 0, 2), Any["a", 1.0], JuliaLeastSquare())
        nothing
    catch e
        e
    end
    @test err_any_rhs isa Union{MethodError, DimensionMismatch, ArgumentError}
    @test !(err_any_rhs isa MethodError && err_any_rhs.f === float)

    # Non-AbstractArray RHS (`UniformScaling`) does not invoke `_element_type` on it.
    r_us = solve(Matrix{Real}(Float32[1 2; 3 4]), 2.0f0 * I, JuliaLeastSquare())
    @test r_us isa Matrix{Float32}
    @test r_us ≈ Float32[1 2; 3 4] \ (2.0f0 * I) rtol=(8 * eps(Float32))
    r_us_abs = solve(
        Matrix{Real}(Float32[1 2; 3 4]), UniformScaling{Real}(2.0f0), JuliaLeastSquare())
    @test r_us_abs ≈ Float32[1 2; 3 4] \ (2.0f0 * I) rtol=(8 * eps(Float32))

    # Extremes on empty abstract LHS (`1×0` and `12×0`) and generic float partners.
    for T in (Float32, Float64)
        for k in (-8, 8)
            s = T(3.7) * T(10)^k
            for nrows in (1, 12)
                r_ext = solve(Matrix{Real}(undef, nrows, 0), fill(s, nrows),
                    JuliaLeastSquare())
                @test eltype(r_ext) === T
                @test size(r_ext) == (0,)
            end
        end

        for val in (floatmax(T), floatmin(T), zero(T), T(NaN), T(Inf), -T(Inf))
            for nrows in (1, 12)
                r_ext = solve(Matrix{Real}(undef, nrows, 0), fill(val, nrows),
                    JuliaLeastSquare())
                @test eltype(r_ext) === T
                @test size(r_ext) == (0,)
            end
        end
    end

    for T in (Float16, BigFloat)
        r_g1 = solve(Matrix{Real}(undef, 0, 2), T[], JuliaLeastSquare())
        @test eltype(r_g1) === T
        @test size(r_g1) == (2,)

        r_g2 = solve(Matrix{Real}(undef, 12, 0), T.(1:12), JuliaLeastSquare())
        @test eltype(r_g2) === T
        @test size(r_g2) == (0,)

        r_g3 = solve(T[1 2; 3 4], Matrix{Real}(undef, 2, 0), JuliaLeastSquare())
        @test eltype(r_g3) === T
        @test size(r_g3) == (2, 0)

        r_g4 = solve(Matrix{T}(undef, 0, 2), Real[], JuliaLeastSquare())
        @test eltype(r_g4) === T
        @test size(r_g4) == (2,)
    end
end

@testset "LinearLeastSquaresSolver constructor validation" begin
    @test LinearLeastSquaresSolver().linsolve == QRFactorization()
    @test LinearLeastSquaresSolver(; linsolve = QRFactorization()) isa AbstractSolver
    @test LinearLeastSquaresSolver(; linsolve = SVDFactorization()) isa AbstractSolver
    @test LinearLeastSquaresSolver(; linsolve = SVDFactorization(; rtol = 1e-10)) isa
          AbstractSolver
    @test LinearLeastSquaresSolver(; linsolve = QRFactorization(Float32)) isa AbstractSolver
    @test LinearLeastSquaresSolver(; linsolve = SVDFactorization(Float32)) isa
          AbstractSolver

    for bad in (LUFactorization(), CholeskyFactorization(), LDLTFactorization(),
        QRFactorization(TF32()), QRFactorization(FP16()), QRFactorization(BF16()),
        QRFactorization(Union{}), QRFactorization(AbstractFloat),
        SVDFactorization(TF32()), SVDFactorization(FP16()), SVDFactorization(BF16()),
        SVDFactorization(Union{}), SVDFactorization(AbstractFloat),
        :bad)
        @test_throws r"^ArgumentError: linsolve must be a QRFactorization or SVDFactorization without a precision marker" LinearLeastSquaresSolver(;
            linsolve = bad)
    end
end

@testset "LinearLeastSquaresSolver accuracy, multi-column non-aliasing, and SINDy integration" begin
    for linsolve in (QRFactorization(), SVDFactorization())
        solver = LinearLeastSquaresSolver(; linsolve)

        for (m, n) in ((12, 4), (4, 4), (4, 8))
            Ar64 = randn(m, n)
            Ai64 = randn(m, n)
            yr64 = randn(m)
            yi64 = randn(m)
            Yr64 = randn(m, 3)
            Yi64 = randn(m, 3)
            Ytr64 = randn(3, m)
            Yti64 = randn(3, m)

            for T in (Float32, Float64, ComplexF32, ComplexF64)
                A = T <: Complex ? Complex{real(T)}.(Ar64, Ai64) : T.(Ar64)
                y = T <: Complex ? Complex{real(T)}.(yr64, yi64) : T.(yr64)
                Y = T <: Complex ? Complex{real(T)}.(Yr64, Yi64) : T.(Yr64)
                Yt = T <: Complex ? Complex{real(T)}.(Ytr64, Yti64) : T.(Ytr64)
                rtol = 64 * eps(real(T))

                x_sol = solve(A, y, solver)
                @test eltype(x_sol) === T
                @test x_sol ≈ A \ y rtol=rtol

                X_sol = solve(A, Y, solver)
                @test eltype(X_sol) === T
                @test size(X_sol) == (n, 3)
                @test X_sol[:, 1] != X_sol[:, 2]
                @test X_sol[:, 2] != X_sol[:, 3]
                @test X_sol ≈ A \ Y rtol=rtol

                # Non-conjugating Transpose RHS (distinguishes transpose from adjoint on Complex).
                Xt_sol = solve(A, transpose(Yt), solver)
                @test eltype(Xt_sol) === T
                @test size(Xt_sol) == (n, 3)
                @test Xt_sol ≈ A \ transpose(Yt) rtol=rtol
                if T <: Complex
                    @test !(Xt_sol ≈ A \ adjoint(Yt))
                end
            end
        end

        # SINDy integration: standard oscillator and a system where one component thresholds to zero.
        A_osc = [-0.1 2.0; -2.0 -0.1]
        x_osc = randn(2, 300)
        basis = CompoundBasis(polyorder = 3, trigonometric = 0)
        res = identify(SINDyData(x_osc, A_osc * x_osc), SINDy(basis; λ = 0.05); solver)
        Ξ = parameters(res)
        @test eltype(Ξ) === Float64
        @test Ξ[2:3, :] ≈ transpose(A_osc) atol=1e-10
        @test nterms(res) == 4

        # Second state component has zero derivative so all its coefficients threshold to zero.
        A_zero_comp = [-0.2 1.5; 0.0 0.0]
        res_zero = identify(
            SINDyData(x_osc, A_zero_comp * x_osc), SINDy(basis; λ = 0.05); solver)
        Ξ_zero = parameters(res_zero)
        @test eltype(Ξ_zero) === Float64
        @test Ξ_zero[2:3, 1] ≈ A_zero_comp[1, :] atol=1e-10
        @test all(iszero, Ξ_zero[:, 2])
        @test nterms(res_zero) == 2
    end

    # Rank-deficient minimum-norm solve with SVDFactorization().
    svd_solver = LinearLeastSquaresSolver(; linsolve = SVDFactorization())
    U64 = randn(10, 2)
    V64 = randn(2, 4)
    A_rd64 = U64 * V64
    y_rd64 = randn(10)
    Y_rd64 = randn(10, 3)

    for T in (Float32, Float64, ComplexF32, ComplexF64)
        A_rd = T <: Complex ? Complex{real(T)}.(A_rd64, 0.5 .* A_rd64) : T.(A_rd64)
        y_rd = T <: Complex ? Complex{real(T)}.(y_rd64, -y_rd64) : T.(y_rd64)
        Y_rd = T <: Complex ? Complex{real(T)}.(Y_rd64, 0.3 .* Y_rd64) : T.(Y_rd64)
        rtol = 64 * eps(real(T))

        x_rd = solve(A_rd, y_rd, svd_solver)
        @test eltype(x_rd) === T
        @test x_rd ≈ pinv(A_rd) * y_rd rtol=rtol

        X_rd = solve(A_rd, Y_rd, svd_solver)
        @test eltype(X_rd) === T
        @test X_rd ≈ pinv(A_rd) * Y_rd rtol=rtol
    end
end

@testset "LinearLeastSquaresSolver non-concrete, integer, empty, extreme-scale, and non-finite edges" begin
    A64 = randn(12, 4)
    y64 = randn(12)
    Yt64 = randn(3, 12)

    for linsolve in (QRFactorization(), SVDFactorization())
        solver = LinearLeastSquaresSolver(; linsolve)

        for T in (Float32, Float64)
            A = T.(A64)
            y = T.(y64)
            Yt = T.(Yt64)
            rtol = 64 * eps(T)

            # Non-concrete containers: Matrix{Real}, Vector{Real}, Transpose{Real, Matrix{Real}}.
            r_mat = solve(Matrix{Real}(A), y, solver)
            @test eltype(r_mat) === T
            @test r_mat ≈ A \ y rtol=rtol

            r_vec = solve(A, Vector{Real}(y), solver)
            @test eltype(r_vec) === T
            @test r_vec ≈ A \ y rtol=rtol

            r_tr = solve(A, transpose(Matrix{Real}(Yt)), solver)
            @test eltype(r_tr) === T
            @test r_tr ≈ A \ transpose(Yt) rtol=rtol

            r_both = solve(Matrix{Real}(A), transpose(Matrix{Real}(Yt)), solver)
            @test eltype(r_both) === T
            @test r_both ≈ A \ transpose(Yt) rtol=rtol

            # One-element (1, 1) and zero RHS.
            r_one = solve(reshape(T[2.0], 1, 1), T[6.0], solver)
            @test eltype(r_one) === T
            @test r_one ≈ T[3.0] rtol=rtol

            r_zero = solve(A, zeros(T, size(A, 1)), solver)
            @test eltype(r_zero) === T
            @test all(iszero, r_zero)

            # Scale extremes: 3.7 * 10^±8.
            for k in (-8, 8)
                s = T(3.7) * T(10)^k
                r_scale = solve(s .* A, s .* y, solver)
                @test eltype(r_scale) === T
                @test all(isfinite, r_scale)
                @test r_scale ≈ (s .* A) \ (s .* y) rtol=rtol
            end

            # Near floatmin(T) and floatmax(T) / 1000.
            y_fmin = fill(floatmin(T), size(A, 1))
            r_fmin = solve(A, y_fmin, solver)
            @test eltype(r_fmin) === T
            @test all(isfinite, r_fmin)
            @test r_fmin ≈ A \ y_fmin rtol=rtol

            y_fmax = fill(floatmax(T) / T(1000), size(A, 1))
            r_fmax = solve(A, y_fmax, solver)
            @test eltype(r_fmax) === T
            @test all(isfinite, r_fmax)
            @test r_fmax ≈ A \ y_fmax rtol=rtol

            # NaN and ±Inf in RHS and matrix return eltype === T with non-finite entries.
            for bad in (T(NaN), T(Inf), -T(Inf))
                y_bad = copy(y)
                y_bad[1] = bad
                r_bad = solve(A, y_bad, solver)
                @test eltype(r_bad) === T
                @test any(!isfinite, r_bad)

                A_bad = copy(A)
                A_bad[1, 1] = bad
                r_bad_A = solve(A_bad, y, solver)
                @test eltype(r_bad_A) === T
                @test any(!isfinite, r_bad_A)
            end

            # Empty dimensions and shared-fallback precision preservation.
            e1 = solve(Matrix{T}(undef, 0, 3), T[], solver)
            @test e1 isa Vector{T}
            @test size(e1) == (3,)
            @test all(iszero, e1)

            e2 = solve(Matrix{T}(undef, 5, 0), ones(T, 5), solver)
            @test e2 isa Vector{T}
            @test size(e2) == (0,)

            e3 = solve(Matrix{T}(undef, 0, 0), T[], solver)
            @test e3 isa Vector{T}
            @test size(e3) == (0,)

            e4 = solve(A, Matrix{T}(undef, size(A, 1), 0), solver)
            @test e4 isa Matrix{T}
            @test size(e4) == (size(A, 2), 0)

            e5 = solve(Matrix{Real}(undef, 0, 3), T[], solver)
            @test e5 isa Vector{T}
            @test size(e5) == (3,)

            e6 = solve(Matrix{T}(undef, 0, 3), Real[], solver)
            @test e6 isa Vector{T}
            @test size(e6) == (3,)

            e7 = solve(Matrix{Real}(undef, 5, 0), Vector{Real}(ones(T, 5)), solver)
            @test e7 isa Vector{T}
            @test size(e7) == (0,)

            e8 = solve(Matrix{Real}(undef, 0, 4), transpose(Matrix{T}(undef, 3, 0)), solver)
            @test e8 isa Matrix{T}
            @test size(e8) == (4, 3)

            e9 = solve(A, Matrix{Real}(undef, size(A, 1), 0), solver)
            @test e9 isa Matrix{T}
            @test size(e9) == (size(A, 2), 0)
        end

        # Both-empty abstract defaults to Float64.
        @test solve(Matrix{Real}(undef, 0, 2), Real[], solver) isa Vector{Float64}
        @test size(solve(Matrix{Real}(undef, 0, 2), Real[], solver)) == (2,)
        @test solve(Matrix{Real}(undef, 0, 2), Matrix{Real}(undef, 0, 3), solver) isa
              Matrix{Float64}
        @test size(solve(Matrix{Real}(undef, 0, 2), Matrix{Real}(undef, 0, 3), solver)) ==
              (2, 3)

        # Mixed Float32 / Float64 promotes both operands to Float64 before factorising.
        for (A_m, y_m) in ((Float32.(A64), y64), (A64, Float32.(y64)))
            r_m = solve(A_m, y_m, solver)
            @test eltype(r_m) === Float64
            @test r_m ≈ Float64.(A_m) \ Float64.(y_m) rtol=(64 * eps(Float64))
        end

        # Int and Bool promote to Float64.
        A_int = Int[1 2; 3 5; 2 7; 4 1; 6 3]
        y_int = Int[3, 8, 9, 5, 9]
        r_int = solve(A_int, y_int, solver)
        @test eltype(r_int) === Float64
        @test r_int ≈ A_int \ y_int rtol=(64 * eps(Float64))

        A_bool = Bool[true false; true true; false true]
        y_bool = Bool[true, false, true]
        r_bool = solve(A_bool, y_bool, solver)
        @test eltype(r_bool) === Float64
        @test r_bool ≈ A_bool \ y_bool rtol=(64 * eps(Float64))

        # Row-count mismatches throw DimensionMismatch, including when size(Θ, 2) == 0.
        @test_throws r"^DimensionMismatch: Θ has 5 rows, but right-hand side has 4 entries$" solve(
            randn(5, 3), randn(4), solver)
        @test_throws r"^DimensionMismatch: Θ has 5 rows, but right-hand side has 4 rows$" solve(
            randn(5, 3), randn(4, 2), solver)
        @test_throws r"^DimensionMismatch: Θ has 5 rows, but right-hand side has 4 entries$" solve(
            Matrix{Float64}(undef, 5, 0), randn(4), solver)
        @test_throws r"^DimensionMismatch: Θ has 5 rows, but right-hand side has 4 rows$" solve(
            Matrix{Float64}(undef, 5, 0), randn(4, 2), solver)
        @test_throws r"^DimensionMismatch: Θ has 0 rows, but right-hand side has 2 entries$" solve(
            Matrix{Float64}(undef, 0, 3), randn(2), solver)
        @test_throws r"^DimensionMismatch: Θ has 0 rows, but right-hand side has 2 rows$" solve(
            Matrix{Float64}(undef, 0, 3), randn(2, 2), solver)

        # Non-concretizable Any operands throw without MethodError on `float`.
        for (A_any, b_any) in (
            (Matrix{Any}(["a" 1.0; 2.0 3.0]), Float64[1.0, 2.0]),
            (Matrix{Any}(["a" 1.0; 2.0 3.0]), Matrix{Real}(undef, 2, 0)),
            (Matrix{Real}(undef, 2, 0), Any["a", 1.0]),
            (Matrix{Real}(undef, 0, 2), Any["a", 1.0]))
            err = try
                solve(A_any, b_any, solver)
                nothing
            catch e
                e
            end
            @test err isa Union{MethodError, DimensionMismatch, ArgumentError}
            @test !(err isa MethodError && err.f === float)
        end

        # Concrete non-numeric operands (e.g. Matrix{String}) throw ArgumentError cleanly.
        @test_throws r"^ArgumentError: cannot determine a concrete numeric element type" solve(
            Matrix{String}(["a" "b"; "c" "d"]), ["e", "f"], solver)
    end

    # QRFactorization() supports Float16 and BigFloat, preserving element type.
    qr_solver = LinearLeastSquaresSolver(; linsolve = QRFactorization())
    for T in (Float16, BigFloat)
        A_g = T[2 1; 1 3; 0 1]
        y_g = T[3, 4, 1]
        x_g = solve(A_g, y_g, qr_solver)
        @test eltype(x_g) === T
        @test x_g ≈ A_g \ y_g rtol=(64 * eps(T))
    end

    # Singular zero-column matrix with QRFactorization() returns eltype === T with non-finite entries.
    for T in (Float32, Float64)
        A_sing = T[1 0; 2 0; 3 0]
        y_sing = T[1, 2, 3]
        r_sing = solve(A_sing, y_sing, qr_solver)
        @test eltype(r_sing) === T
        @test any(!isfinite, r_sing)
    end
end

@testset "NonlinearLeastSquaresSolver constructor validation and non-mutating solve" begin
    s_default = NonlinearLeastSquaresSolver()
    @test s_default isa AbstractSolver
    @test s_default.options === nothing
    @test s_default.check_convergence === true

    @test NonlinearLeastSquaresSolver(; method = GaussNewton()) isa AbstractSolver
    @test NonlinearLeastSquaresSolver(;
        method = Newton(; globalization = LevenbergMarquardt())) isa AbstractSolver
    @test NonlinearLeastSquaresSolver(;
        options = Options(Float64; max_iterations = 50)) isa AbstractSolver
    @test NonlinearLeastSquaresSolver(; check_convergence = false).check_convergence ===
          false

    for bad_method in (QRFactorization(), :bad, 123)
        @test_throws r"^ArgumentError: method must be a GeometricSolvers\.NonlinearMethod" NonlinearLeastSquaresSolver(;
            method = bad_method)
    end

    for bad_options in (42, (; max_iterations = 10), "bad")
        @test_throws r"^ArgumentError: options must be nothing or a GeometricSolvers\.Options" NonlinearLeastSquaresSolver(;
            options = bad_options)
    end

    # Nonlinear residual solved in both Float32 and Float64 without mutating x₀, forwarding `p`.
    function nl_res!(r, x, p)
        c = p === nothing ? one(eltype(x)) : p
        r[1] = x[1] - c
        r[2] = x[2] + 2 * c
        r[3] = x[1]^2 + x[2] - (c^2 - 2 * c)
        r[4] = x[1] * x[2] + 2 * c^2
        return r
    end
    prob = LeastSquaresProblem(nl_res!, 4)

    for T in (Float32, Float64)
        x₀ = T[0.2, -0.5]
        x₀_copy = copy(x₀)
        x_sol = solve(prob, x₀, NonlinearLeastSquaresSolver(); p = T(1.5))

        @test x₀ == x₀_copy
        @test eltype(x_sol) === T
        @test x_sol ≈ T[1.5, -3.0] atol=(10 * √eps(T))
    end
end

@testset "NonlinearLeastSquaresSolver SolverStatus and ReturnCode checking" begin
    # (a) MAXITERS: nonlinear residual far from minimum with max_iterations = 1.
    function slow_nl!(r, x, _)
        r[1] = exp(x[1]) - 100
        r[2] = x[2]^3 - 50
        r[3] = x[1] * x[2] - 10
        return r
    end
    prob_max = LeastSquaresProblem(slow_nl!, 3)

    # (b) NONFINITE: residual producing NaN / Inf.
    function nan_nl!(r, x, _)
        r[1] = eltype(x)(NaN)
        r[2] = x[1]
        return r
    end
    prob_nan = LeastSquaresProblem(nan_nl!, 2)

    function inf_nl!(r, x, _)
        r[1] = eltype(x)(Inf)
        r[2] = x[1]
        return r
    end
    prob_inf = LeastSquaresProblem(inf_nl!, 2)

    for T in (Float32, Float64)
        s_max_checked = NonlinearLeastSquaresSolver(;
            options = Options(T; max_iterations = 1), check_convergence = true)
        err_max = try
            solve(prob_max, T[0.0, 0.0], s_max_checked)
            nothing
        catch e
            e
        end
        @test err_max isa ErrorException
        @test occursin(
            r"^NonlinearLeastSquaresSolver did not converge: code = MAXITERS, iterations = \d+, fnorm = \S+$",
            err_max.msg)

        s_max_unchecked = NonlinearLeastSquaresSolver(;
            options = Options(T; max_iterations = 1), check_convergence = false)
        x_max = solve(prob_max, T[0.0, 0.0], s_max_unchecked)
        @test x_max isa Vector{T}

        s_checked = NonlinearLeastSquaresSolver(; check_convergence = true)
        s_unchecked = NonlinearLeastSquaresSolver(; check_convergence = false)

        for prob_nf in (prob_nan, prob_inf)
            err_nf = try
                solve(prob_nf, T[1.0, 1.0], s_checked)
                nothing
            catch e
                e
            end
            @test err_nf isa ErrorException
            @test occursin(
                r"^NonlinearLeastSquaresSolver did not converge: code = NONFINITE, iterations = \d+, fnorm = \S+$",
                err_nf.msg)
            x_nf = solve(prob_nf, T[1.0, 1.0], s_unchecked)
            @test x_nf isa Vector{T}
        end
    end
end

@testset "NonlinearLeastSquaresSolver linear dispatch and edge cases" begin
    A64 = randn(12, 4)
    y64 = randn(12)
    Y64 = randn(12, 3)
    Yt64 = randn(3, 12)
    solver = NonlinearLeastSquaresSolver()
    solver_unchecked = NonlinearLeastSquaresSolver(; check_convergence = false)

    for T in (Float32, Float64)
        A = T.(A64)
        y = T.(y64)
        Y = T.(Y64)
        Yt = T.(Yt64)
        atol = 10 * √eps(T)

        # Overdetermined and square systems (vector and multi-column matrix RHS).
        x_v = solve(A, y, solver)
        @test eltype(x_v) === T
        @test x_v ≈ A \ y atol=atol

        X_m = solve(A, Y, solver)
        @test eltype(X_m) === T
        @test size(X_m) == (4, 3)
        @test X_m ≈ A \ Y atol=atol

        A_sq = A[1:4, :]
        y_sq = y[1:4]
        x_sq = solve(A_sq, y_sq, solver)
        @test eltype(x_sq) === T
        @test x_sq ≈ A_sq \ y_sq atol=atol

        # Non-concrete containers: Matrix{Real}, Vector{Real}, Transpose{Real, Matrix{Real}}.
        r_mat = solve(Matrix{Real}(A), Vector{Real}(y), solver)
        @test eltype(r_mat) === T
        @test r_mat ≈ A \ y atol=atol

        r_tr = solve(Matrix{Real}(A), transpose(Matrix{Real}(Yt)), solver)
        @test eltype(r_tr) === T
        @test r_tr ≈ A \ transpose(Yt) atol=atol

        # One-element (1, 1) and zero RHS.
        r_one = solve(reshape(T[2.0], 1, 1), T[6.0], solver)
        @test eltype(r_one) === T
        @test r_one ≈ T[3.0] atol=atol

        r_zero = solve(A, zeros(T, size(A, 1)), solver)
        @test eltype(r_zero) === T
        @test all(iszero, r_zero)

        r_zero_A = solve(zeros(T, 5, 2), zeros(T, 5), solver)
        @test eltype(r_zero_A) === T
        @test size(r_zero_A) == (2,)
        @test all(iszero, r_zero_A)

        R_zero_A = solve(zeros(T, 5, 2), zeros(T, 5, 2), solver)
        @test eltype(R_zero_A) === T
        @test size(R_zero_A) == (2, 2)
        @test all(iszero, R_zero_A)

        # Scale extremes: multi-seed sweep at 3.7 * 10^±4 and 3.7 * 10^±8 (vector and matrix RHS).
        scale_rng = MersenneTwister(2026)
        bound = 10 * √eps(T)
        for k in (-4, 4, -8, 8)
            s = T(3.7) * T(10)^k
            for _ in 1:20
                Ak = T.(randn(scale_rng, 12, 4)) .* s
                yk = T.(randn(scale_rng, 12)) .* s
                rk = Ak \ yk
                xk = solve(Ak, yk, solver)
                @test eltype(xk) === T
                @test all(isfinite, xk)
                @test isapprox(xk, rk; rtol = bound)
            end
            Am = s .* A
            Ym = s .* Y
            Xm = solve(Am, Ym, solver)
            @test eltype(Xm) === T
            @test all(isfinite, Xm)
            @test isapprox(Xm, Am \ Ym; rtol = bound)
        end

        # Asymmetric scales between A and b (catches missing eA or eb rescaling, and non-positive
        # entries catch dropping `abs` in the scale factor).
        s_small = T(3.7) * T(10)^(-4)
        x_asym_A = solve(s_small .* A, y, solver)
        @test eltype(x_asym_A) === T
        @test isapprox(x_asym_A, (s_small .* A) \ y; rtol = bound)

        x_asym_b = solve(A, s_small .* y, solver)
        @test eltype(x_asym_b) === T
        @test isapprox(x_asym_b, A \ (s_small .* y); rtol = bound)

        se_neg = T(3.7) * T(10)^(T === Float32 ? -30 : -160)
        A_neg0 = -abs.(A)
        A_neg0[1, 1] = zero(T)
        y_neg0 = -abs.(y)
        y_neg0[1] = zero(T)
        Y_neg0 = -abs.(Y)
        Y_neg0[1, 1] = zero(T)
        x_neg = solve(A_neg0 .* se_neg, y_neg0 .* se_neg, solver)
        @test eltype(x_neg) === T
        @test all(isfinite, x_neg)
        @test isapprox(x_neg, A_neg0 \ y_neg0; rtol = bound)
        X_neg = solve(A_neg0 .* se_neg, Y_neg0 .* se_neg, solver)
        @test eltype(X_neg) === T
        @test all(isfinite, X_neg)
        @test isapprox(X_neg, A_neg0 \ Y_neg0; rtol = bound)

        # Extreme scales near floatmin / floatmax / subnormal where exact solution is finite.
        extreme_k = T === Float32 ? (-30, 30) : (-160, 160)
        for k in extreme_k
            se = T(3.7) * T(10)^k
            xe = solve(se .* A, se .* y, solver)
            @test eltype(xe) === T
            @test all(isfinite, xe)
            @test isapprox(xe, A \ y; rtol = bound)
        end
        for yb in (fill(floatmin(T), size(A, 1)), fill(floatmax(T) / T(1000), size(A, 1)))
            xb = solve(A, yb, solver)
            @test eltype(xb) === T
            @test all(isfinite, xb)
            @test isapprox(xb, A \ yb; rtol = bound)
        end
        # Matrix RHS with mixed-scale columns including a zero column.
        Y_mix = hcat(s_small .* y, zeros(T, size(A, 1)), (T(3.7) * T(10)^4) .* y)
        X_mix = solve(s_small .* A, Y_mix, solver)
        @test eltype(X_mix) === T
        @test isapprox(X_mix[:, 1], (s_small .* A) \ Y_mix[:, 1]; rtol = bound)
        @test all(iszero, X_mix[:, 2])
        @test isapprox(X_mix[:, 3], (s_small .* A) \ Y_mix[:, 3]; rtol = bound)

        # Complex scaled system (exercises complex _abs_max and _ldexp).
        Ac = Complex{T}.(A, T(0.5) .* A) .* s_small
        yc = Complex{T}.(y, -y) .* s_small
        xc = solve(Ac, yc, solver)
        @test eltype(xc) === Complex{T}
        @test isapprox(xc, Ac \ yc; rtol = bound)

        # Purely imaginary extreme-scale system (exercises imag(z) in _abs_max).
        se_im = T(3.7) * T(10)^(T === Float32 ? -30 : -160)
        Ac_im = (im .* A) .* se_im
        yc_im = (im .* y) .* se_im
        Yc_im = (im .* Y) .* se_im
        xc_im = solve(Ac_im, yc_im, solver)
        @test eltype(xc_im) === Complex{T}
        @test all(isfinite, xc_im)
        @test isapprox(xc_im, A \ y; rtol = bound)
        Xc_im = solve(Ac_im, Yc_im, solver)
        @test eltype(Xc_im) === Complex{T}
        @test all(isfinite, Xc_im)
        @test isapprox(Xc_im, A \ Y; rtol = bound)

        # Explicit options disable automatic power-of-two rescaling on both vector and matrix RHS.
        s_explicit = NonlinearLeastSquaresSolver(;
            options = Options(T; max_iterations = 50))
        @test isapprox(solve(A, y, s_explicit), A \ y; rtol = bound)
        @test isapprox(solve(A, Y, s_explicit), A \ Y; rtol = bound)

        se_opt = T(3.7) * T(10)^(T === Float32 ? -30 : -160)
        if T === Float64
            err_opt_v = try
                solve(se_opt .* A, se_opt .* y, s_explicit)
                nothing
            catch e
                e
            end
            @test err_opt_v isa ErrorException
            @test occursin(
                r"^NonlinearLeastSquaresSolver did not converge: code = (MAXITERS|NONFINITE|STALLED|SINGULAR|LINESEARCH_FAILED), iterations = \d+, fnorm = \S+$",
                err_opt_v.msg)
            err_opt_m = try
                solve(se_opt .* A, se_opt .* Y, s_explicit)
                nothing
            catch e
                e
            end
            @test err_opt_m isa ErrorException
            @test occursin(
                r"^NonlinearLeastSquaresSolver did not converge: code = (MAXITERS|NONFINITE|STALLED|SINGULAR|LINESEARCH_FAILED), iterations = \d+, fnorm = \S+$",
                err_opt_m.msg)
        else
            s_explicit_unchecked = NonlinearLeastSquaresSolver(;
                options = Options(T; max_iterations = 50), check_convergence = false)
            x_opt_v = solve(se_opt .* A, se_opt .* y, s_explicit_unchecked)
            X_opt_m = solve(se_opt .* A, se_opt .* Y, s_explicit_unchecked)
            @test !isapprox(x_opt_v, A \ y; rtol = bound)
            @test !isapprox(X_opt_m, A \ Y; rtol = bound)
        end

        # Empty dimensions with shared-fallback T.
        e1 = solve(Matrix{T}(undef, 5, 0), ones(T, 5), solver)
        @test e1 isa Vector{T}
        @test size(e1) == (0,)

        e2 = solve(Matrix{Real}(undef, 5, 0), Vector{Real}(ones(T, 5)), solver)
        @test e2 isa Vector{T}
        @test size(e2) == (0,)

        e3 = solve(A, Matrix{T}(undef, size(A, 1), 0), solver)
        @test e3 isa Matrix{T}
        @test size(e3) == (size(A, 2), 0)

        e4 = solve(A, Matrix{Real}(undef, size(A, 1), 0), solver)
        @test e4 isa Matrix{T}
        @test size(e4) == (size(A, 2), 0)

        # NaN and ±Inf raise ErrorException naming NONFINITE under default check_convergence = true
        # and return eltype === T under check_convergence = false.
        for bad in (T(NaN), T(Inf), -T(Inf))
            y_bad = copy(y)
            y_bad[1] = bad
            err_y = try
                solve(A, y_bad, solver)
                nothing
            catch e
                e
            end
            @test err_y isa ErrorException
            @test occursin(
                r"^NonlinearLeastSquaresSolver did not converge: code = NONFINITE, iterations = \d+, fnorm = \S+$",
                err_y.msg)
            r_nf = solve(A, y_bad, solver_unchecked)
            @test eltype(r_nf) === T

            A_bad = copy(A)
            A_bad[1, 1] = bad
            err_A = try
                solve(A_bad, y, solver)
                nothing
            catch e
                e
            end
            @test err_A isa ErrorException
            @test occursin(
                r"^NonlinearLeastSquaresSolver did not converge: code = NONFINITE, iterations = \d+, fnorm = \S+$",
                err_A.msg)
            r_nf_A = solve(A_bad, y, solver_unchecked)
            @test eltype(r_nf_A) === T

            Y_bad = copy(Y)
            Y_bad[1, 1] = bad
            err_Y = try
                solve(A, Y_bad, solver)
                nothing
            catch e
                e
            end
            @test err_Y isa ErrorException
            @test occursin(
                r"^NonlinearLeastSquaresSolver did not converge: code = NONFINITE, iterations = \d+, fnorm = \S+$",
                err_Y.msg)
            R_nf_Y = solve(A, Y_bad, solver_unchecked)
            @test eltype(R_nf_Y) === T
        end
    end

    # Both-empty (0, 0) abstract defaults to Float64.
    e_both = solve(Matrix{Real}(undef, 0, 0), Real[], solver)
    @test e_both isa Vector{Float64}
    @test size(e_both) == (0,)

    # Mixed Float32 / Float64 promotes to Float64 in both argument orders.
    for (A_m, y_m) in ((Float32.(A64), y64), (A64, Float32.(y64)))
        r_m = solve(A_m, y_m, solver)
        @test eltype(r_m) === Float64
        @test r_m ≈ A_m \ y_m atol=(10 * √eps(Float64))
    end

    # Int and Bool promote to Float64.
    A_int = Int[1 2; 3 5; 2 7; 4 1; 6 3]
    y_int = Int[3, 8, 9, 5, 9]
    r_int = solve(A_int, y_int, solver)
    @test eltype(r_int) === Float64
    @test r_int ≈ A_int \ y_int atol=(10 * √eps(Float64))

    A_bool = Bool[true false; true true; false true]
    y_bool = Bool[true, false, true]
    r_bool = solve(A_bool, y_bool, solver)
    @test eltype(r_bool) === Float64
    @test r_bool ≈ A_bool \ y_bool atol=(10 * √eps(Float64))

    # Mismatched row counts (normal and empty-column/zero-row) throw DimensionMismatch.
    @test_throws r"^DimensionMismatch: Θ has 5 rows, but right-hand side has 4 entries$" solve(
        randn(5, 3), randn(4), solver)
    @test_throws r"^DimensionMismatch: Θ has 5 rows, but right-hand side has 4 rows$" solve(
        randn(5, 3), randn(4, 2), solver)
    @test_throws r"^DimensionMismatch: Θ has 5 rows, but right-hand side has 4 entries$" solve(
        Matrix{Float64}(undef, 5, 0), randn(4), solver)
    @test_throws r"^DimensionMismatch: Θ has 5 rows, but right-hand side has 4 rows$" solve(
        Matrix{Float64}(undef, 5, 0), randn(4, 2), solver)
    @test_throws r"^DimensionMismatch: Θ has 0 rows, but right-hand side has 2 entries$" solve(
        Matrix{Float64}(undef, 0, 3), randn(2), solver)
    @test_throws r"^DimensionMismatch: Θ has 0 rows, but right-hand side has 2 rows$" solve(
        Matrix{Float64}(undef, 0, 3), randn(2, 2), solver)

    # Underdetermined m < n throws DimensionMismatch.
    @test_throws r"^DimensionMismatch: NonlinearLeastSquaresSolver requires m >= n \(overdetermined or square\), got m = 3 < n = 5$" solve(
        randn(3, 5), randn(3), solver)
    @test_throws r"^DimensionMismatch: NonlinearLeastSquaresSolver requires m >= n \(overdetermined or square\), got m = 3 < n = 5$" solve(
        randn(3, 5), randn(3, 2), solver)
    @test_throws r"^DimensionMismatch: NonlinearLeastSquaresSolver requires m >= n \(overdetermined or square\), got m = 0 < n = 3$" solve(
        Matrix{Float64}(undef, 0, 3), Float64[], solver)
    @test_throws r"^DimensionMismatch: NonlinearLeastSquaresSolver requires m >= n \(overdetermined or square\), got m = 0 < n = 3$" solve(
        Matrix{Float64}(undef, 0, 3), Matrix{Float64}(undef, 0, 2), solver)
    @test_throws r"^DimensionMismatch: NonlinearLeastSquaresSolver requires m >= n \(overdetermined or square\), got m = 2 < n = 4$" solve(
        Matrix{Float64}(undef, 2, 4), Matrix{Float64}(undef, 2, 0), solver)

    # Non-concretizable Any operands throw without calling `float(Any)`.
    for (A_any, b_any) in (
        (Matrix{Any}(["a" 1.0; 2.0 3.0]), Float64[1.0, 2.0]),
        (Matrix{Any}(["a" 1.0; 2.0 3.0]), Matrix{Real}(undef, 2, 0)),
        (Matrix{Real}(undef, 2, 0), Any["a", 1.0]),
        (Matrix{Real}(undef, 0, 2), Any["a", 1.0]))
        err = try
            solve(A_any, b_any, solver)
            nothing
        catch e
            e
        end
        @test err isa Union{MethodError, DimensionMismatch, ArgumentError}
        @test !(err isa MethodError && err.f === float)
    end

    # Mismatched Options on both non-empty and empty inputs raise ArgumentError.
    s_opt64 = NonlinearLeastSquaresSolver(; options = Options(Float64))
    s_opt32 = NonlinearLeastSquaresSolver(; options = Options(Float32))
    @test_throws r"^ArgumentError: options are Options\{Float64\}, but the iterate has element type Float32" solve(
        Float32.(A64), Float32.(y64), s_opt64)
    @test_throws r"^ArgumentError: options are Options\{Float64\}, but the iterate has element type Float32" solve(
        Matrix{Float32}(undef, 5, 0), zeros(Float32, 5), s_opt64)
    @test_throws r"^ArgumentError: options are Options\{Float64\}, but the iterate has element type Float32" solve(
        Matrix{Float32}(undef, 5, 0), zeros(Float32, 5, 2), s_opt64)
    @test_throws r"^ArgumentError: options are Options\{Float64\}, but the iterate has element type Float32" solve(
        Float32.(A64), Matrix{Float32}(undef, 12, 0), s_opt64)
    @test_throws r"^ArgumentError: options are Options\{Float32\}, but the iterate has element type Float64" solve(
        Matrix{Float64}(undef, 5, 0), zeros(Float64, 5), s_opt32)
    @test_throws r"^ArgumentError: options are Options\{Float32\}, but the iterate has element type Float64" solve(
        A64, Matrix{Float64}(undef, 12, 0), s_opt32)
    @test size(solve(Matrix{Float32}(undef, 5, 0), zeros(Float32, 5), s_opt32)) == (0,)
    @test size(solve(Float32.(A64), Matrix{Float32}(undef, 12, 0), s_opt32)) == (4, 0)

    # Complex iterates match real-type Options (R === real(T)) and reject mismatched real Options.
    for (Tc, s_good, s_bad, bad_re) in (
        (ComplexF32, s_opt32, s_opt64,
        r"^ArgumentError: options are Options\{Float64\}, but the iterate has element type ComplexF32"),
        (ComplexF64, s_opt64, s_opt32,
        r"^ArgumentError: options are Options\{Float32\}, but the iterate has element type ComplexF64"))
        Ac = Tc.(A64)
        yc = Tc.(y64)
        xc_opt = solve(Ac, yc, s_good)
        @test eltype(xc_opt) === Tc
        @test isapprox(xc_opt, Ac \ yc; rtol = 10 * √eps(real(Tc)))

        ec_v = solve(Matrix{Tc}(undef, 5, 0), zeros(Tc, 5), s_good)
        @test eltype(ec_v) === Tc
        @test size(ec_v) == (0,)
        ec_m1 = solve(Matrix{Tc}(undef, 5, 0), zeros(Tc, 5, 2), s_good)
        @test eltype(ec_m1) === Tc
        @test size(ec_m1) == (0, 2)
        ec_m2 = solve(Ac, Matrix{Tc}(undef, 12, 0), s_good)
        @test eltype(ec_m2) === Tc
        @test size(ec_m2) == (4, 0)

        @test_throws bad_re solve(Ac, yc, s_bad)
        @test_throws bad_re solve(Matrix{Tc}(undef, 5, 0), zeros(Tc, 5), s_bad)
        @test_throws bad_re solve(Matrix{Tc}(undef, 5, 0), zeros(Tc, 5, 2), s_bad)
        @test_throws bad_re solve(Ac, Matrix{Tc}(undef, 12, 0), s_bad)
    end
end

struct ZeroBasedArray{T, N, A <: AbstractArray{T, N}} <: AbstractArray{T, N}
    parent::A
end
Base.size(a::ZeroBasedArray) = size(a.parent)
Base.axes(a::ZeroBasedArray) = map(n -> 0:(n - 1), size(a.parent))
function Base.getindex(a::ZeroBasedArray{T, N}, I::Vararg{Int, N}) where {T, N}
    a.parent[(I .+ 1)...]
end

@testset "Offset-axis operands are refused uniformly" begin
    A = randn(8, 3)
    y = randn(8)
    Y = randn(8, 2)
    A_off = ZeroBasedArray(A)
    y_off = ZeroBasedArray(y)
    Y_off = ZeroBasedArray(Y)

    for s in (LinearLeastSquaresSolver(),
        LinearLeastSquaresSolver(; linsolve = SVDFactorization()),
        NonlinearLeastSquaresSolver())
        @test_throws r"^ArgumentError: offset arrays are not supported" solve(A_off, y, s)
        @test_throws r"^ArgumentError: offset arrays are not supported" solve(A, y_off, s)
        @test_throws r"^ArgumentError: offset arrays are not supported" solve(A_off, y_off, s)
        @test_throws r"^ArgumentError: offset arrays are not supported" solve(A_off, Y, s)
        @test_throws r"^ArgumentError: offset arrays are not supported" solve(A, Y_off, s)
        @test_throws r"^ArgumentError: offset arrays are not supported" solve(A_off, Y_off, s)
    end

    prob_off = LeastSquaresProblem((r, x, _) -> (r .= x; r), 3)
    @test_throws r"^ArgumentError: offset arrays are not supported" solve(
        prob_off, ZeroBasedArray(zeros(3)), NonlinearLeastSquaresSolver())
end

@testset "NonlinearLeastSquaresSolver skips lossy power-of-two scaling" begin
    # Extreme dynamic-range RHS and matrix inputs where power-of-two scaling would erase
    # nonzero entries are left unscaled instead of silently zeroing small components.
    a64 = ldexp(1.0, -600)
    b_lossy = [a64, ldexp(1.0, 500)]
    @test SparseIdentification._safe_scale_exponent(b_lossy) == (0, false)

    A_lossy = [ldexp(1.0, 500) 0.0; 0.0 a64]
    @test SparseIdentification._safe_scale_exponent(A_lossy) == (0, false)
    A_unsc, eA_unsc, scaled_A = SparseIdentification._scale_nls_matrix(A_lossy, nothing)
    @test A_unsc === A_lossy
    @test eA_unsc == 0
    @test !scaled_A

    # Complex dynamic-range loss is also detected.
    @test SparseIdentification._safe_scale_exponent(
        ComplexF64[Complex(a64, ldexp(1.0, 500))]) == (0, false)

    # Subnormal-erasing positive shift on an O(1) matrix skips scaling and solves accurately.
    A_sub = [2.0 0.0; 0.0 nextfloat(0.0)]
    b_sub = [2.0, 0.0]
    @test SparseIdentification._safe_scale_exponent(A_sub) == (0, false)
    x_sub = solve(A_sub, b_sub, NonlinearLeastSquaresSolver())
    @test isapprox(x_sub, [1.0, 0.0]; atol = 1e-12, rtol = 1e-12)

    # Lossless extreme scales (all entries within normal exponent span) still scale cleanly.
    @test SparseIdentification._safe_scale_exponent([ldexp(1.0, -600), ldexp(1.0, -590)]) ==
          (-590, true)
    @test SparseIdentification._safe_scale_exponent([ldexp(1.0, 500), ldexp(1.0, 490)]) ==
          (500, true)

    # Float32 extreme-span diagonal system skips lossy power-of-two scaling under default
    # options and recovers the exact solution (vector and matrix RHS) with undamped GaussNewton;
    # applying lossy 2^-120 scaling erases the small diagonal entry to zero and turns the system singular.
    A_f32_lossy = Float32[ldexp(1.0f0, 120) 0.0f0; 0.0f0 ldexp(1.0f0, -30)]
    b_f32_lossy = Float32[ldexp(1.0f0, 120), ldexp(1.0f0, -30)]
    B_f32_lossy = hcat(b_f32_lossy, b_f32_lossy)
    solver_gn = NonlinearLeastSquaresSolver(; method = GaussNewton())
    @test solve(A_f32_lossy, b_f32_lossy, solver_gn) == Float32[1.0, 1.0]
    @test solve(A_f32_lossy, B_f32_lossy, solver_gn) == Float32[1.0 1.0; 1.0 1.0]
end

@testset "LinearConstraints, fixed, exclude, and vcat" begin
    # Valid construction across numeric types, abstract Real containers, and empty 0 × n matrices.
    for T in (Float32, Float64, ComplexF32, ComplexF64, Int, Bool)
        C = T === Bool ? Bool[true false true; false true false] :
            T <: Complex ? T[1+im 0 -im; 0 2-im 1] : T[1 0 -1; 0 2 1]
        d = T === Bool ? Bool[true, false] :
            T <: Complex ? T[1 - im, 2 + im] : T[1, 2]
        C_orig = copy(C)
        d_orig = copy(d)
        lc = LinearConstraints(C, d)
        @test eltype(lc.C) === T
        @test eltype(lc.d) === T
        @test lc.C == C_orig
        @test lc.d == d_orig

        # Mutating caller inputs must not affect the stored LinearConstraints.
        C[1, 1] = zero(T)
        d[1] = zero(T)
        @test lc.C == C_orig
        @test lc.d == d_orig

        # Equality and hash consistency.
        lc2 = LinearConstraints(copy(C_orig), copy(d_orig))
        @test lc == lc2
        @test hash(lc) == hash(lc2)
    end

    # Non-concrete Matrix{Real} / Vector{Real} concretize cleanly.
    for T in (Float32, Float64)
        C_real = Matrix{Real}(T[1 0 -1; 0 1 1])
        d_real = Vector{Real}(T[0, 2])
        lc_real = LinearConstraints(C_real, d_real)
        @test eltype(lc_real.C) === T
        @test eltype(lc_real.d) === T
        @test lc_real.C == T[1 0 -1; 0 1 1]
        @test lc_real.d == T[0, 2]

        # Empty 0 × n constraint matrices preserve concrete type or default concretely.
        lc_empty = LinearConstraints(Matrix{T}(undef, 0, 4), T[])
        @test eltype(lc_empty.C) === T
        @test size(lc_empty.C) == (0, 4)
        @test isempty(lc_empty.d)

        lc_empty_mix = LinearConstraints(Matrix{Real}(undef, 0, 4), T[])
        @test eltype(lc_empty_mix.C) === T
        @test size(lc_empty_mix.C) == (0, 4)
    end

    lc_empty_real = LinearConstraints(Matrix{Real}(undef, 0, 3), Real[])
    @test isconcretetype(eltype(lc_empty_real.C))
    @test eltype(lc_empty_real.C) <: Number
    @test size(lc_empty_real.C) == (0, 3)

    lc_zero_cols = LinearConstraints(Matrix{Float64}(undef, 0, 0), Float64[])
    @test size(lc_zero_cols.C) == (0, 0)

    # Row-count mismatch throws DimensionMismatch.
    @test_throws r"^DimensionMismatch: constraint matrix C has 2 rows, but right-hand side d has 3 entries$" LinearConstraints(
        [1.0 0.0; 0.0 1.0], [1.0, 2.0, 3.0])

    # Non-finite entries in C or d throw ArgumentError.
    for T in (Float32, Float64)
        for bad in (T(NaN), T(Inf), -T(Inf))
            @test_throws r"^ArgumentError: LinearConstraints entries must be finite" LinearConstraints(
                T[bad 0; 0 1], T[1, 2])
            @test_throws r"^ArgumentError: LinearConstraints entries must be finite" LinearConstraints(
                T[1 0; 0 1], T[bad, 2])
        end
    end
    for bad_c in (ComplexF64(NaN, 0.0), ComplexF64(0.0, Inf), ComplexF64(0.0, -Inf))
        @test_throws r"^ArgumentError: LinearConstraints entries must be finite" LinearConstraints(
            ComplexF64[bad_c 0; 0 1], ComplexF64[1, 2])
        @test_throws r"^ArgumentError: LinearConstraints entries must be finite" LinearConstraints(
            ComplexF64[1 0; 0 1], ComplexF64[bad_c, 2])
    end

    # Offset arrays are refused.
    @test_throws r"^ArgumentError: offset arrays are not supported" LinearConstraints(
        ZeroBasedArray([1.0 0.0]), [1.0])
    @test_throws r"^ArgumentError: offset arrays are not supported" LinearConstraints(
        [1.0 0.0], ZeroBasedArray([1.0]))

    # Non-numeric containers are refused.
    @test_throws r"^ArgumentError: .*concrete numeric element type" LinearConstraints(
        Matrix{String}(["a" "b"]), ["c"])
    @test_throws r"^ArgumentError: .*concrete numeric element type" LinearConstraints(
        Matrix{Any}(["a" 1.0]), Any[1.0])
    @test_throws r"^ArgumentError: .*concrete numeric element type" LinearConstraints(
        Matrix{Any}(undef, 0, 2), Any[])

    # `fixed` constructor: valid, precision-preserving, duplicate handling, and errors.
    for T in (Float32, Float64, ComplexF64)
        v1 = T <: Complex ? T(1.5 - 0.5im) : T(0.5)
        v2 = T <: Complex ? T(-2.0 + 1.0im) : T(-2.0)
        cf = fixed(5, 2 => v1, 5 => v2)
        @test cf isa LinearConstraints{T}
        @test size(cf.C) == (2, 5)
        @test cf.C == T[0 1 0 0 0; 0 0 0 0 1]
        @test cf.d == T[v1, v2]

        # Identical duplicate indices succeed cleanly.
        cf_dup = fixed(3, 1 => v1, 1 => v1)
        @test cf_dup isa LinearConstraints{T}
        @test size(cf_dup.C) == (1, 3)
        @test cf_dup.d == T[v1]

        # Conflicting duplicate indices throw ArgumentError.
        @test_throws r"^ArgumentError: conflicting fixed values for index 1" fixed(
            3, 1 => v1, 1 => v2)
    end

    @test size(fixed(3).C) == (0, 3)
    @test eltype(fixed(3).C) === Int
    @test size(fixed(0).C) == (0, 0)
    @test_throws r"^ArgumentError: number of parameters n must be ≥ 0, got -1$" fixed(-1)
    @test_throws r"^ArgumentError: number of parameters n must not be Bool" fixed(true)
    @test_throws r"^ArgumentError: number of parameters n exceeds typemax\(Int\)" fixed(
        Int128(10)^20, 1 => 1.0)
    @test_throws r"^ArgumentError: number of parameters n exceeds typemax\(Int\)" fixed(
        typemax(UInt64), 1 => 1.0)
    @test_throws r"^ArgumentError: fixed index must be an Integer \(not Bool\)" fixed(
        3, true => 1.0)
    @test_throws r"^ArgumentError: fixed index must satisfy 1 ≤ i ≤ 3, got 0$" fixed(
        3, 0 => 1.0)
    @test_throws r"^ArgumentError: fixed index must satisfy 1 ≤ i ≤ 3, got 4$" fixed(
        3, 4 => 1.0)
    @test_throws r"^ArgumentError: fixed index must satisfy 1 ≤ i ≤ 3, got " fixed(
        3, Int128(10)^20 => 1.0)
    @test_throws r"^ArgumentError: conflicting fixed values for index 1: .*Float32.*Float64" fixed(
        3, 1 => 0.1f0, 1 => 0.1)
    for T in (Float32, Float64)
        for bad in (T(NaN), T(Inf), -T(Inf))
            @test_throws r"^ArgumentError: fixed value for index 1 must be a finite number" fixed(
                3, 1 => bad)
        end
    end

    # `exclude` constructor: integer entries (never widens Float32), deduplication, and errors.
    ce = exclude(5, 1, 3)
    @test ce isa LinearConstraints{Int}
    @test size(ce.C) == (2, 5)
    @test ce.C == Int[1 0 0 0 0; 0 0 1 0 0]
    @test ce.d == Int[0, 0]

    @test exclude(5, 2, 2) == exclude(5, 2)
    @test exclude(5, [1, 3]) == ce
    @test exclude(5, 1:2) == exclude(5, 1, 2)
    @test size(exclude(4).C) == (0, 4)
    @test eltype(exclude(4).C) === Int
    @test size(exclude(0).C) == (0, 0)
    @test_throws r"^ArgumentError: number of parameters n must be ≥ 0, got -1$" exclude(-1)
    @test_throws r"^ArgumentError: number of parameters n must not be Bool" exclude(true)
    @test_throws r"^ArgumentError: number of parameters n exceeds typemax\(Int\)" exclude(
        Int128(10)^20, 1)
    @test_throws r"^ArgumentError: excluded index must be an Integer \(not Bool\)" exclude(
        3, true)
    @test_throws r"^ArgumentError: excluded index must satisfy 1 ≤ i ≤ 3, got 0$" exclude(
        3, 0)
    @test_throws r"^ArgumentError: excluded index must satisfy 1 ≤ i ≤ 3, got 4$" exclude(
        3, 4)
    @test_throws r"^ArgumentError: excluded index must satisfy 1 ≤ i ≤ 3, got " exclude(
        3, Int128(10)^20)

    # `vcat` combines constraints and preserves Float32 with integer `exclude`.
    c_f32 = fixed(5, 5 => 0.5f0)
    c_exc = exclude(5, 1, 2)
    c_comb = vcat(c_f32, c_exc)
    @test c_comb isa LinearConstraints{Float32}
    @test size(c_comb.C) == (3, 5)
    @test c_comb.d == Float32[0.5f0, 0.0f0, 0.0f0]
    @test vcat(c_f32) == c_f32
    @test size(vcat(c_f32, c_exc, fixed(5, 3 => -1.0f0)).C) == (4, 5)
    @test_throws r"^DimensionMismatch: LinearConstraints in vcat must have the same number of columns" vcat(
        fixed(3, 1 => 1.0), exclude(4, 2))

    # Nullspace parameterisation accuracy, orthogonality, overflow guards, and consistency checks.
    for T in (Float32, Float64, ComplexF32, ComplexF64)
        C = T <: Complex ? T[1+im -1 0 2im; 0 1 -1+im 1] : T[1 -1 0 2; 0 1 -1 1]
        d = T <: Complex ? T[1 - 2im, 3 + im] : T[1, 3]
        a_p, Z = SparseIdentification._nullspace_parametrization(C, d)
        rtol = 64 * eps(real(T))
        @test eltype(a_p) === T
        @test eltype(Z) === T
        @test size(Z) == (4, 2)
        @test C * a_p ≈ d rtol=rtol
        @test norm(C * Z) ≤ rtol * norm(C)
        @test Z' * Z ≈ Matrix{T}(I, 2, 2) rtol=rtol
        @test norm(Z' * a_p) ≤ rtol * (1 + norm(a_p))

        # Redundant consistent rows succeed cleanly.
        C_red = vcat(C, T(3) .* C[1:1, :])
        d_red = vcat(d, T(3) .* d[1:1])
        a_p_red, Z_red = SparseIdentification._nullspace_parametrization(C_red, d_red)
        @test size(Z_red) == (4, 2)
        @test C_red * a_p_red ≈ d_red rtol=rtol

        # Multi-scale row equilibration handles rows differing by 10^18 (> 1 / eps(Float64)) cleanly.
        if T === Float64
            C_ms = T[1e-8 0 0; 0 1e10 0]
            d_ms = T[5e-9, -2e10]
            a_ms, Z_ms = SparseIdentification._nullspace_parametrization(C_ms, d_ms)
            @test size(Z_ms) == (3, 1)
            @test a_ms ≈ T[0.5, -2.0, 0.0] rtol=rtol
        end

        # Inconsistent constraints throw ArgumentError.
        C_inc = T[1 0 0; 1 0 0]
        d_inc = T[1, 2]
        @test_throws r"^ArgumentError: .*inconsistent" SparseIdentification._nullspace_parametrization(
            C_inc, d_inc)

        C_zero_inc = zeros(T, 1, 3)
        d_zero_inc = T[1]
        @test_throws r"^ArgumentError: .*inconsistent" SparseIdentification._nullspace_parametrization(
            C_zero_inc, d_zero_inc)
    end

    # Overflowing equilibrated constraints and non-finite particular solutions are refused cleanly,
    # while representable floatmax rows equilibrate without overflow.
    @test_throws r"^ArgumentError: linear constraints C a = d cannot be equilibrated finitely" SparseIdentification._nullspace_parametrization(
        Float64[1e-320 0.0], Float64[1.0])
    @test_throws r"^ArgumentError: linear constraints C a = d cannot be equilibrated finitely" SparseIdentification._nullspace_parametrization(
        Float64[1e-200 1e-200], Float64[1e200])
    @test_throws r"^ArgumentError: linear constraints C a = d cannot be equilibrated finitely" SparseIdentification._nullspace_parametrization(
        Float32[1.0f-40 0.0f0], Float32[1.0f0])
    @test_throws r"^ArgumentError: linear constraints C a = d have no finite particular solution" SparseIdentification._nullspace_parametrization(
        Float32[1 1; 1 -1], Float32[floatmax(Float32), floatmax(Float32)])
    a_fmax, _ = SparseIdentification._nullspace_parametrization(
        Float64[floatmax(Float64) floatmax(Float64)], Float64[floatmax(Float64)])
    @test all(isfinite, a_fmax)
    @test isapprox(a_fmax, Float64[0.5, 0.5]; rtol = 64 * eps(Float64))

    # `_prune_constrained_support` drops smaller below-threshold entries first when constraints
    # forbid dropping both (index 1 has |0.02| > index 2's |0.01| under a₁ + a₂ = 0.03).
    for T in (Float32, Float64)
        new_act, needs_refit = SparseIdentification._prune_constrained_support(
            trues(2), T[0.02, 0.01], T[1 1], T[0.03], T(0.05))
        @test needs_refit === true
        @test new_act == BitVector([true, false])
    end

    # `_scale_pow2` exact power-of-two scaling across zero, subnormal, extreme exponents, and complex types.
    @test SparseIdentification._scale_pow2(0.0, Float64, 2126) === 0.0
    @test SparseIdentification._scale_pow2(-0.0, Float64, 2126) === -0.0
    @test SparseIdentification._scale_pow2(0.0f0, Float32, 300) === 0.0f0
    @test SparseIdentification._scale_pow2(-0.0f0, Float32, 300) === -0.0f0
    @test SparseIdentification._scale_pow2(ComplexF64(0.0, 0.0), Float64, 2126) ===
          ComplexF64(0.0, 0.0)
    @test SparseIdentification._scale_pow2(ComplexF32(0.0f0, 0.0f0), Float32, 300) ===
          ComplexF32(0.0f0, 0.0f0)
    @test SparseIdentification._scale_pow2(nextfloat(0.0), Float64, 2096) ==
          ldexp(1.0, 1022)
    @test SparseIdentification._scale_pow2(nextfloat(0.0), Float64, 2097) ==
          ldexp(1.0, 1023)
    @test SparseIdentification._scale_pow2(nextfloat(0.0), Float64, 2126) ==
          nextfloat(0.0) * ldexp(1.0, 1022) * ldexp(1.0, 1022) * ldexp(1.0, 82)
    @test SparseIdentification._scale_pow2(nextfloat(0.0f0), Float32, 275) ==
          ldexp(1.0f0, 126)
    @test SparseIdentification._scale_pow2(nextfloat(0.0f0), Float32, 276) ==
          ldexp(1.0f0, 127)
    @test SparseIdentification._scale_pow2(floatmax(Float64), Float64, -2096) ==
          ldexp(floatmax(Float64), -2096)
    @test SparseIdentification._scale_pow2(floatmax(Float32), Float32, -275) ==
          ldexp(floatmax(Float32), -275)
    @test SparseIdentification._scale_pow2(
        ComplexF64(nextfloat(0.0), -nextfloat(0.0)), Float64, 2096) ==
          ComplexF64(ldexp(1.0, 1022), -ldexp(1.0, 1022))
    @test SparseIdentification._scale_pow2(
        ComplexF32(nextfloat(0.0f0), -nextfloat(0.0f0)), Float32, 275) ==
          ComplexF32(ldexp(1.0f0, 126), -ldexp(1.0f0, 126))

    # `_constrained_parametrization`: scaled particular solution D * a_p overflow guard.
    for (T, s_hi) in ((Float32, 1.0f38), (Float64, 1e308))
        c_ov = fixed(2, 1 => T(10.0))
        @test_throws r"^ArgumentError: scaled particular solution D \* a_p overflows" SparseIdentification._constrained_parametrization(
            Matrix{T}(c_ov.C), Vector{T}(c_ov.d), T[s_hi, one(T)])
    end

    # `_constrained_parametrization`: dynamic row-norm pivoting stays well-conditioned across
    # real and complex types and tiny-Z rows under extreme column scale ratios.
    for (T, C_p, d_p, s_p) in (
        (Float64, Float64[1e15 1.0 1.0], Float64[0.0], Float64[1e15, 1e15, 1.0]),
        (Float64, Float64[1e300 1.0 1.0], Float64[0.0], Float64[1e300, 1e300, 1.0]),
        (Float64, Float64[1e300 1.0 1.0], Float64[0.0], Float64[1e300, 1e-15, 1e-15]),
        (Float32, Float32[1.0f6 1.0f0 1.0f0], Float32[0.0f0], Float32[1.0f6, 1.0f6, 1.0f0]),
        (Float32, Float32[1.0f35 1.0f0 1.0f0],
        Float32[0.0f0], Float32[1.0f35, 1.0f-7, 1.0f-7]),
        (ComplexF64, ComplexF64[1e15 1+im 1-im], ComplexF64[0.0], Float64[1e15, 1e15, 1.0]),
        (ComplexF32, ComplexF32[1.0f6 1+im 1-im],
        ComplexF32[0.0f0], Float32[1.0f6, 1.0f6, 1.0f0]),
        (ComplexF64, ComplexF64[1e300 1+im 1-im],
        ComplexF64[0.0], Float64[1e300, 1e-15, 1e-15]),
        (ComplexF32, ComplexF32[1.0f35 1+im 1-im],
        ComplexF32[0.0f0], Float32[1.0f35, 1.0f-7, 1.0f-7])
    )
        R = real(T)
        cp = SparseIdentification._constrained_parametrization(C_p, d_p, s_p)
        @test cond(Matrix(cp.R_B)) < 1e2
        @test norm(C_p * cp.Z_rot) ≤ 64 * eps(R) * norm(C_p)
        @test cp.Z_rot' * cp.Z_rot ≈ Matrix{T}(I, 2, 2) rtol=(64 * eps(R))
    end

    # Extreme non-power-of-two scales (3.7 * 10^±8, near floatmax/floatmin, subnormals),
    # empty/1-element constraints, and synthetic zero column norm in `_map_constrained_to_phys`.
    for T in (Float32, Float64, ComplexF32, ComplexF64)
        R = real(T)
        for s_val in (R(3.7) * R(10)^(-8), R(3.7) * R(10)^8,
            floatmin(R), floatmax(R) / R(8),
            nextfloat(zero(R)), R(3) * nextfloat(zero(R)))
            C_s = T[one(T) -one(T)]
            d_s = T[zero(T)]
            cp_s = SparseIdentification._constrained_parametrization(
                C_s, d_s, R[s_val, s_val])
            @test cond(Matrix(cp_s.R_B)) < 1e2
            y_test = T[T(s_val)]
            a_mapped = SparseIdentification._map_constrained_to_phys(y_test, cp_s, R)
            @test eltype(a_mapped) === T
            @test all(isfinite, a_mapped)
            @test all(!iszero, a_mapped)
            @test norm(C_s * a_mapped - d_s) ≤ 64 * eps(R) * (1 + norm(a_mapped))
        end

        # Empty 0 × 2 constraint and 1-element constraint.
        cp_empty = SparseIdentification._constrained_parametrization(
            Matrix{T}(undef, 0, 2), T[], R[R(3.7), R(1.0)])
        @test size(cp_empty.Z_rot) == (2, 2)
        @test cond(Matrix(cp_empty.R_B)) < 1e2

        cp_one = SparseIdentification._constrained_parametrization(
            reshape(T[one(T)], 1, 1), T[T(2)], R[R(3.7)])
        @test size(cp_one.Z_rot) == (1, 0)
        @test cp_one.a_p ≈ T[T(2)]

        # Zero column norm guard in `_map_constrained_to_phys`.
        cp_zero_col = (; a_p = zeros(T, 2), Z_rot = Matrix{T}(I, 2, 1),
            R_B = UpperTriangular(ones(T, 1, 1)), col_norms = R[zero(R)],
            col_exps = Int[0], c_proj = zeros(T, 1))
        a_zero_col = SparseIdentification._map_constrained_to_phys(T[one(T)], cp_zero_col, R)
        @test a_zero_col == zeros(T, 2)
    end

    # Row-local consistency checks: a large-magnitude row must not mask a contradiction in
    # smaller-magnitude rows (both decoupled and coupled), while consistent controls pass.
    @test_throws r"^ArgumentError: .*inconsistent" SparseIdentification._nullspace_parametrization(
        Float64[1 0; 0 1; 0 1], Float64[1e16, 1.0, 2.0])
    a_cons_dec, _ = SparseIdentification._nullspace_parametrization(
        Float64[1 0; 0 1; 0 1], Float64[1e16, 1.0, 1.0])
    @test a_cons_dec == Float64[1e16, 1.0]

    @test_throws r"^ArgumentError: .*inconsistent" SparseIdentification._nullspace_parametrization(
        Float64[1 1; 0 1; 0 1], Float64[1e16, 1.0, 2.0])
    a_cons_cpl, _ = SparseIdentification._nullspace_parametrization(
        Float64[1 1; 0 1; 0 1], Float64[1e16, 1.0, 1.0])
    @test isapprox(a_cons_cpl[1], 1e16; rtol = 64 * eps(Float64))
    @test isapprox(a_cons_cpl[2], 1.0; rtol = 64 * eps(Float64))

    a_cons_zero, _ = SparseIdentification._nullspace_parametrization(
        Float64[1 0; 1 1; 0 1], Float64[1.0, 1.0, 0.0])
    @test isapprox(a_cons_zero, Float64[1.0, 0.0]; atol = 64 * eps(Float64))

    # Extreme RHS exponent spans across decoupled constraints preserve small entries exactly.
    c_span = fixed(2, 1 => 2.0^600, 2 => 2.0^-600)
    a_span, Z_span = SparseIdentification._nullspace_parametrization(c_span.C, c_span.d)
    @test size(Z_span) == (2, 0)
    @test a_span == Float64[2.0 ^ 600, 2.0 ^ -600]

    # Generic non-BLAS nullspace parameterisation (`BigFloat`, `Complex{BigFloat}`, `Float16`,
    # `Complex{Float16}`): full-rank underdetermined, square, rank-deficient redundant, and
    # inconsistent systems.
    for T in (BigFloat, Complex{BigFloat}, Float16, Complex{Float16})
        R = real(T)
        rtol = 128 * eps(R)

        # Underdetermined full row rank (2 × 4).
        C_u = T <: Complex ? T[1+im -1 0 2im; 0 1 -1+im 1] : T[1 -1 0 2; 0 1 -1 1]
        d_u = T <: Complex ? T[1 - 2im, 3 + im] : T[1, 3]
        a_u, Z_u = SparseIdentification._nullspace_parametrization(C_u, d_u)
        @test eltype(a_u) === T
        @test eltype(Z_u) === T
        @test size(Z_u) == (4, 2)
        @test C_u * a_u ≈ d_u rtol=rtol
        @test norm(C_u * Z_u) ≤ rtol * norm(C_u)
        @test Z_u' * Z_u ≈ Matrix{T}(I, 2, 2) rtol=rtol
        @test norm(Z_u' * a_u) ≤ rtol * (one(R) + norm(a_u))

        # Square full rank (2 × 2).
        C_sq = T <: Complex ? T[2+im -1; 1 3-im] : T[2 -1; 1 3]
        d_sq = T <: Complex ? T[1 + im, 4 - im] : T[1, 4]
        a_sq, Z_sq = SparseIdentification._nullspace_parametrization(C_sq, d_sq)
        @test eltype(a_sq) === T
        @test size(Z_sq) == (2, 0)
        @test C_sq * a_sq ≈ d_sq rtol=rtol

        # Redundant rank-deficient consistent rows (3 × 4, rank 2).
        C_rd = vcat(C_u, T(3) .* C_u[1:1, :])
        d_rd = vcat(d_u, T(3) .* d_u[1:1])
        a_rd, Z_rd = SparseIdentification._nullspace_parametrization(C_rd, d_rd)
        @test eltype(a_rd) === T
        @test size(Z_rd) == (4, 2)
        @test C_rd * a_rd ≈ d_rd rtol=rtol
        @test norm(C_rd * Z_rd) ≤ rtol * norm(C_rd)
        @test Z_rd' * Z_rd ≈ Matrix{T}(I, 2, 2) rtol=rtol
        @test norm(Z_rd' * a_rd) ≤ rtol * (one(R) + norm(a_rd))

        # Overdetermined full column rank (3 × 2, rank 2, consistent).
        C_ov = T <: Complex ? T[1+im 0; 0 2-im; 1+im 2-im] : T[1 0; 0 2; 1 2]
        d_ov = T <: Complex ? T[1 + im, 2 - im, 3] : T[1, 2, 3]
        a_ov, Z_ov = SparseIdentification._nullspace_parametrization(C_ov, d_ov)
        @test eltype(a_ov) === T
        @test size(Z_ov) == (2, 0)
        @test C_ov * a_ov ≈ d_ov rtol=rtol

        # Inconsistent constraints throw ArgumentError.
        @test_throws r"^ArgumentError: .*inconsistent" SparseIdentification._nullspace_parametrization(
            T[1 0 0; 1 0 0], T[1, 2])
        @test_throws r"^ArgumentError: .*inconsistent" SparseIdentification._nullspace_parametrization(
            vcat(C_u, T(2) .* C_u[1:1, :]),
            vcat(d_u, T(2) .* d_u[1:1] .+ T[T(50)]))
    end

    # End-to-end constrained BigFloat SINDy through `_nullspace_parametrization`.
    let
        rng_bf = MersenneTwister(6301)
        Θ_bf = BigFloat.(randn(rng_bf, 20, 3))
        a_bf_true = BigFloat[big"1.5", big"-2.0", big"0.0"]
        ẋ_bf = reshape(Θ_bf * a_bf_true, 1, 20)
        lc_bf = LinearConstraints(
            BigFloat[1 0 0; 0 0 1], BigFloat[big"1.5", big"0.0"])
        Ξ_bf = SparseIdentification.sparsify(
            SINDy(CompoundBasis(polyorder = 1); λ = big"0.05", normalize_columns = true),
            Θ_bf, ẋ_bf, JuliaLeastSquare(); constraints = lc_bf)
        @test eltype(Ξ_bf) === BigFloat
        @test isapprox(Ξ_bf[:, 1], a_bf_true; rtol = 128 * eps(BigFloat))
    end

    # Multi-scale coupled constraints in `_constrained_parametrization`:
    # (a) two large-scale coordinates coupled to a unit-scale coordinate keep ã_p_perp accurate;
    # (b) 9-row chain with 9 equal-scale 1e308 columns avoids spurious D * a_p overflow.
    for (T, s_hi) in ((Float32, 1.0f9), (Float64, 1.0e20))
        R = real(T)
        C_c2 = T[1 -1 0; 0 1 -1]
        d_c2 = T[0, -1]
        s_c2 = R[s_hi, s_hi, one(R)]
        cp_c2 = SparseIdentification._constrained_parametrization(C_c2, d_c2, s_c2)
        ã_true = T[0, 0, 1] .- cp_c2.Q_B * (cp_c2.Q_B' * T[0, 0, 1])
        @test isapprox(cp_c2.ã_p_perp, ã_true; atol = 64 * eps(R))
    end
    C_chain = zeros(Float64, 9, 10)
    for i in 1:9
        C_chain[i, i] = 1.0
        C_chain[i, i + 1] = -1.0
    end
    d_chain = zeros(Float64, 9)
    d_chain[9] = -100.0
    s_chain = [fill(1e308, 9); 1.0]
    cp_chain = SparseIdentification._constrained_parametrization(C_chain, d_chain, s_chain)
    @test all(isfinite, cp_chain.ã_p_perp)
    @test isapprox(cp_chain.a_p, [zeros(9); 100.0]; atol = 64 * eps(Float64))
end

# Dual-like number matching ForwardDiff.Dual semantics (`abs` and `isfinite` inspect only the
# primal, while `iszero` inspects both primal and partial) for testing `_map_constrained_to_phys`.
struct _TestDual{T <: AbstractFloat} <: Real
    val::T
    deriv::T
end
_TestDual{T}(x::Real) where {T <: AbstractFloat} = _TestDual{T}(T(x), zero(T))
_TestDual{T}(d::_TestDual{T}) where {T <: AbstractFloat} = d
Base.abs(d::_TestDual) = abs(d.val)
Base.isfinite(d::_TestDual) = isfinite(d.val)
Base.iszero(d::_TestDual) = iszero(d.val) && iszero(d.deriv)
Base.zero(::Type{_TestDual{T}}) where {T} = _TestDual(zero(T), zero(T))
Base.zero(d::_TestDual{T}) where {T} = _TestDual(zero(T), zero(T))
Base.one(::Type{_TestDual{T}}) where {T} = _TestDual(one(T), zero(T))
Base.float(::Type{_TestDual{T}}) where {T} = _TestDual{T}
Base.promote_rule(::Type{_TestDual{T}}, ::Type{T}) where {T <: AbstractFloat} = _TestDual{T}
function Base.:+(a::_TestDual{T}, b::_TestDual{T}) where {T}
    _TestDual(a.val + b.val, a.deriv + b.deriv)
end
function Base.:-(a::_TestDual{T}, b::_TestDual{T}) where {T}
    _TestDual(a.val - b.val, a.deriv - b.deriv)
end
function Base.:*(a::_TestDual{T}, b::_TestDual{T}) where {T}
    d1 = iszero(b.deriv) ? zero(T) : a.val * b.deriv
    d2 = iszero(a.deriv) ? zero(T) : a.deriv * b.val
    return _TestDual(a.val * b.val, d1 + d2)
end
function Base.:/(a::_TestDual{T}, b::_TestDual{T}) where {T}
    v = a.val / b.val
    d = iszero(b.deriv) ? (a.deriv / b.val) : (a.deriv - v * b.deriv) / b.val
    return _TestDual(v, d)
end

@testset "_map_constrained_to_phys Dual partial overflow and subnormal guards" begin
    for R in (Float32, Float64)
        cp = (; a_p = zeros(R, 1), Z_rot = ones(R, 1, 1),
            R_B = UpperTriangular(ones(R, 1, 1)), col_norms = R[R(2.0)],
            col_exps = Int[-1], c_proj = zeros(R, 1))

        # Large partial beside sub-unit primal (k = 1, nj = 2.0) must not overflow partial.
        for primal in (R(0.5), zero(R), nextfloat(zero(R)))
            d_in = _TestDual(primal, floatmax(R) / R(1.5))
            a_out = SparseIdentification._map_constrained_to_phys(
                _TestDual{R}[d_in], cp, R)
            @test isfinite(a_out[1].val)
            @test isfinite(a_out[1].deriv)
            @test isapprox(a_out[1].val, primal; atol = 8 * eps(R))
            @test isapprox(a_out[1].deriv, floatmax(R) / R(1.5); rtol = 8 * eps(R))
        end

        # Subnormal primal and subnormal partial retain full precision via pre-scale lift.
        k_sub = exponent(floatmax(R)) + (R === Float32 ? 23 : 52)
        cp_sub = (; a_p = zeros(R, 1), Z_rot = ones(R, 1, 1),
            R_B = UpperTriangular(ones(R, 1, 1)), col_norms = R[sqrt(R(2))],
            col_exps = Int[-k_sub], c_proj = zeros(R, 1))
        s_min = nextfloat(zero(R))
        a_sub = SparseIdentification._map_constrained_to_phys(
            _TestDual{R}[_TestDual(s_min, s_min)], cp_sub, R)
        expected_sub = SparseIdentification._scale_pow2(s_min, R, k_sub) / sqrt(R(2))
        @test isfinite(a_sub[1].val) && isfinite(a_sub[1].deriv)
        @test isapprox(a_sub[1].val, expected_sub; rtol = 8 * eps(R))
        @test isapprox(a_sub[1].deriv, expected_sub; rtol = 8 * eps(R))
    end
end

@testset "JuliaLeastSquare extreme-scale equilibration and consistent non-finite handling" begin
    # Extreme-scale systems near floatmax / floatmin / subnormals solve finitely and accurately.
    Θ_ext = Float64[1e308 0; 0 1; 1e308 1]
    ẋ_ext = Float64[1e308; 1; 1e308 + 1;;]
    x_ext = solve(Θ_ext, ẋ_ext, JuliaLeastSquare())
    @test eltype(x_ext) === Float64
    @test size(x_ext) == (2, 1)
    @test all(isfinite, x_ext)
    @test isapprox(x_ext[1, 1], 1.0; rtol = 64 * eps(Float64))

    for (T, scales) in (
        (Float64, (1e308, 1e-308, 1e-320)),
        (Float32, (1.0f38, 1.0f-38, 1.0f-41)),
        (ComplexF64, (1e308, 1e-308)),
        (ComplexF32, (1.0f38, 1.0f-38)))
        R = real(T)
        for s in scales
            Θ_s = T[s 0; 0 s; s 0]
            b_s = T[s, s, s]
            B_s = hcat(b_s, T(0.5) .* b_s)
            xv = solve(Θ_s, b_s, JuliaLeastSquare())
            Xm = solve(Θ_s, B_s, JuliaLeastSquare())
            @test eltype(xv) === T
            @test all(isfinite, xv)
            @test isapprox(xv, T[1, 1]; rtol = 64 * eps(R))
            @test eltype(Xm) === T
            @test all(isfinite, Xm)
            @test isapprox(Xm, T[1 0.5; 1 0.5]; rtol = 64 * eps(R))
        end

        # Multi-column RHS spanning opposite extreme scales and a zero column.
        s_hi = R === Float64 ? 1e200 : 1.0f25
        s_lo = R === Float64 ? 1e-200 : 1.0f-25
        Θ_u = T[2 0; 0 4; 2 0]
        B_multi = T[2*s_hi 0 2*s_lo; 4*s_hi 0 4*s_lo; 2*s_hi 0 2*s_lo]
        X_multi = solve(Θ_u, B_multi, JuliaLeastSquare())
        @test eltype(X_multi) === T
        @test all(isfinite, X_multi)
        @test isapprox(X_multi[:, 1], T[s_hi, s_hi]; rtol = 64 * eps(R))
        @test all(iszero, X_multi[:, 2])
        @test isapprox(X_multi[:, 3], T[s_lo, s_lo]; rtol = 64 * eps(R))
    end

    # Multi-scale systems whose matrix or RHS spans beyond half the exponent range must not
    # underflow smaller nonzero entries to zero during equilibration.
    let
        Θ_ms = Float64[1e300 0.0; 0.0 1e-100]
        b_ms = Float64[1e300, 1e-100]
        @test isapprox(solve(Θ_ms, b_ms, JuliaLeastSquare()), Float64[1.0, 1.0];
            rtol = 8 * eps(Float64))
        @test isapprox(
            solve(Diagonal(Float64[1e300, 1e-100]), b_ms, JuliaLeastSquare()),
            Float64[1.0, 1.0]; rtol = 8 * eps(Float64))

        Θ_rhs = Float64[1.0 0.0; 0.0 1e-100]
        @test isapprox(solve(Θ_rhs, b_ms, JuliaLeastSquare()), Float64[1e300, 1.0];
            rtol = 8 * eps(Float64))
        B_ms = Float64[1e300 1.0; 1e-100 1e-100]
        @test isapprox(solve(Θ_rhs, B_ms, JuliaLeastSquare()),
            Float64[1e300 1.0; 1.0 1.0]; rtol = 8 * eps(Float64))

        # Already-subnormal entries remain intact rather than being erased by downward shifts.
        Θ_sub = Float64[1e300 0.0; 0.0 1e-320]
        b_sub = Float64[1e300, 1e-320]
        @test isapprox(solve(Θ_sub, b_sub, JuliaLeastSquare()), Float64[1.0, 1.0];
            rtol = 8 * eps(Float64))
        @test isapprox(solve(Float64[1.0 0.0; 0.0 1e-320], b_sub, JuliaLeastSquare()),
            Float64[1e300, 1.0]; rtol = 8 * eps(Float64))

        # Complex entry with wide real/imag span preserves the smaller component.
        Θ_cms = ComplexF64[1e300 + 1e-100im 0.0; 0.0 1e-100]
        b_cms = ComplexF64[1e300 + 1e-100im, 1e-100]
        @test isapprox(solve(Θ_cms, b_cms, JuliaLeastSquare()), ComplexF64[1.0, 1.0];
            rtol = 8 * eps(Float64))
    end

    # Structured matrices (`Diagonal`, `Bidiagonal`, `Tridiagonal`, `SymTridiagonal`, and
    # adjoint/transpose wrappers) preserve structure and O(n) behaviour without densifying.
    let
        n_struct = 500
        d_diag = ones(Float64, n_struct)
        b_struct = ones(Float64, n_struct)
        D_big = Diagonal(d_diag)
        @test solve(D_big, b_struct, JuliaLeastSquare()) == b_struct
        @test solve(adjoint(D_big), b_struct, JuliaLeastSquare()) == b_struct
        @test all(isnan, solve(Diagonal(Float64[Inf, 1.0]), Float64[1.0, 1.0],
            JuliaLeastSquare()))

        B_hi = Bidiagonal(fill(1e308, n_struct), fill(1e308, n_struct - 1), :U)
        b_hi = fill(1e308, n_struct)
        x_bhi = solve(B_hi, b_hi, JuliaLeastSquare())
        @test all(isfinite, x_bhi)
        @test isapprox(x_bhi[end], 1.0; rtol = 8 * eps(Float64))

        T_hi = Tridiagonal(
            fill(1e307, n_struct - 1), fill(4e307, n_struct), fill(1e307, n_struct - 1))
        x_thi = solve(T_hi, T_hi * b_struct, JuliaLeastSquare())
        @test all(isfinite, x_thi)
        @test isapprox(x_thi, b_struct; rtol = 64 * eps(Float64))

        S_hi = SymTridiagonal(fill(4e307, n_struct), fill(1e307, n_struct - 1))
        x_shi = solve(S_hi, S_hi * b_struct, JuliaLeastSquare())
        @test all(isfinite, x_shi)
        @test isapprox(x_shi, b_struct; rtol = 64 * eps(Float64))

        # Extreme-scale structured solves stay well below dense O(n^2) (~2 MB) allocation
        # (skipped where a run forces `--check-bounds=yes`).
        if Base.JLOptions().check_bounds == 0
            @test min_allocated(solve, D_big, b_struct, JuliaLeastSquare()) < 64_000
            @test min_allocated(solve, B_hi, b_hi, JuliaLeastSquare()) < 256_000
        end
    end

    # Consistent NaN propagation on non-finite design matrices across square (general and
    # triangular), overdetermined, and underdetermined shapes (never throwing chkfinite error).
    for T in (Float32, Float64, ComplexF32, ComplexF64)
        R = real(T)
        for bad in (R(NaN), R(Inf), -R(Inf))
            bad_T = T(bad)
            for (Θ_nf, b_nf, B_nf) in (
                (T[bad_T 1; 2 1], T[1, 2], T[1 3; 2 4]),
                (T[bad_T 1; 0 1], T[1, 2], T[1 3; 2 4]),
                (T[bad_T 1; 2 1; 1 3], T[1, 2, 3], T[1 3; 2 4; 5 6]),
                (T[bad_T 1 2; 2 1 3], T[1, 2], T[1 3; 2 4]))
                rv = solve(Θ_nf, b_nf, JuliaLeastSquare())
                @test eltype(rv) === T
                @test size(rv) == (size(Θ_nf, 2),)
                @test all(isnan, rv)

                Rm = solve(Θ_nf, B_nf, JuliaLeastSquare())
                @test eltype(Rm) === T
                @test size(Rm) == (size(Θ_nf, 2), size(B_nf, 2))
                @test all(isnan, Rm)
            end
        end
    end

    # Dimension mismatch still throws on non-finite design matrices.
    @test_throws r"^DimensionMismatch: Θ has 2 rows, but right-hand side has 3 entries$" solve(
        Float64[Inf 1; 2 1], Float64[1, 2, 3], JuliaLeastSquare())
    @test_throws r"^DimensionMismatch: Θ has 2 rows, but right-hand side has 3 rows$" solve(
        Float64[NaN 1; 2 1], Float64[1 2; 3 4; 5 6], JuliaLeastSquare())
end

@testset "VariableProjection solver dispatch" begin
    struct ZeroBasedVPVector{T, V <: AbstractVector{T}} <: AbstractVector{T}
        parent::V
    end
    Base.size(a::ZeroBasedVPVector) = size(a.parent)
    Base.axes(a::ZeroBasedVPVector) = (0:(length(a.parent) - 1),)
    Base.getindex(a::ZeroBasedVPVector, i::Int) = a.parent[i + 1]

    t64 = collect(range(0.0, 2.0; length = 40))
    α_true = (-0.7, 1.8)
    c_true = (2.5, -1.3)

    function vp_res!(r, x, p)
        t_grid, y_obs = p
        α1, α2, c1, c2 = x[1], x[2], x[3], x[4]
        @inbounds for i in eachindex(t_grid)
            r[i] = c1 * exp(α1 * t_grid[i]) + c2 * sin(α2 * t_grid[i]) - y_obs[i]
        end
        return r
    end
    ls_prob = LeastSquaresProblem(vp_res!, length(t64))
    vp_prob = VariableProjection(ls_prob, 3:4; outer = 1:2, linsolve = SVDFactorization(),
        jacobian_mode = :kaufman, linear_inner = true)

    for T in (Float32, Float64)
        t_grid = T.(t64)
        y_obs = [T(c_true[1]) * exp(T(α_true[1]) * ti) +
                 T(c_true[2]) * sin(T(α_true[2]) * ti) for ti in t_grid]
        p_data = (t_grid, y_obs)

        x₀ = T[-0.5, 1.5, 0.0, 0.0]
        x₀_copy = copy(x₀)
        x_sol = solve(vp_prob, x₀, NonlinearLeastSquaresSolver(); p = p_data)

        @test x₀ == x₀_copy
        @test eltype(x_sol) === T
        tol = T === Float32 ? 1.0f-3 : 1e-8
        @test isapprox(x_sol, T[α_true[1], α_true[2], c_true[1], c_true[2]]; atol = tol)

        # Non-convergent MAXITERS throws ErrorException when check_convergence = true.
        s_max = NonlinearLeastSquaresSolver(;
            options = Options(T; max_iterations = 1), check_convergence = true)
        err_max = try
            solve(vp_prob, x₀, s_max; p = p_data)
            nothing
        catch e
            e
        end
        @test err_max isa ErrorException
        @test occursin(
            r"^NonlinearLeastSquaresSolver did not converge: code = MAXITERS, iterations = \d+, fnorm = \S+$",
            err_max.msg)

        # check_convergence = false returns Vector{T} without throwing.
        s_max_unchecked = NonlinearLeastSquaresSolver(;
            options = Options(T; max_iterations = 1), check_convergence = false)
        x_un = solve(vp_prob, x₀, s_max_unchecked; p = p_data)
        @test x_un isa Vector{T}

        # NONFINITE residual throws ErrorException when check_convergence = true.
        function nan_vp_res!(r, x, _)
            r[1] = eltype(x)(NaN)
            r[2] = x[1] + x[2]
            r[3] = x[1] - x[2]
            return r
        end
        vp_nan = VariableProjection(LeastSquaresProblem(nan_vp_res!, 3), 2:2; outer = 1:1)
        err_nf = try
            solve(vp_nan, T[1.0, 1.0], NonlinearLeastSquaresSolver())
            nothing
        catch e
            e
        end
        @test err_nf isa ErrorException
        @test occursin(
            r"^NonlinearLeastSquaresSolver did not converge: code = NONFINITE, iterations = \d+, fnorm = \S+$",
            err_nf.msg)

        # STALLED status throws ErrorException when check_convergence = true.
        function stalled_vp_res!(r, x, _)
            r[1] = x[1]^2 + T(1e-3)
            r[2] = x[2]
            r[3] = x[1] * x[2]
            return r
        end
        vp_stall = VariableProjection(LeastSquaresProblem(stalled_vp_res!, 3), 2:2; outer = 1:1)
        err_st = try
            solve(vp_stall, T[0.0, 0.0], NonlinearLeastSquaresSolver())
            nothing
        catch e
            e
        end
        @test err_st isa ErrorException
        @test occursin(
            r"^NonlinearLeastSquaresSolver did not converge: code = STALLED, iterations = \d+, fnorm = \S+$",
            err_st.msg)
        x_st_un = solve(vp_stall, T[0.0, 0.0],
            NonlinearLeastSquaresSolver(; check_convergence = false))
        @test x_st_un isa Vector{T}

        # Offset initial guess is rejected.
        @test_throws r"^ArgumentError: offset arrays are not supported" solve(
            vp_prob, ZeroBasedVPVector(x₀), NonlinearLeastSquaresSolver(); p = p_data)
    end
end
