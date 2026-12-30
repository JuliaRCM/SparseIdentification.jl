using AbstractNeuralNetworks: Chain, DictionaryLayer, Linear, MaskedAffine,
                              NestedSymbolicChain, PolynomialLayer, parameterlength
using GeometricBase: StateVariable, equations
using GeometricSolvers: LeastSquaresProblem, QRFactorization, STALLED, SVDFactorization,
                        solve
using LinearAlgebra
using NeuralNetworkParameters: NetworkParameters
using Random
using SparseIdentification
using Symbolics: Symbolics, Num, substitute
using Test

include(joinpath(@__DIR__, "..", "helpers", "allocations.jl"))

# The assertions below compare recovered coefficients to the truth at 1e-12 and 1e-10, which is
# what clean data earns — but only for a well-conditioned draw. Seeding fixes the draw for a given
# Julia version, so repeated runs agree and a failure means the estimator changed rather than that
# the sample was unlucky. The stream is not guaranteed across Julia versions, so this pins the
# tolerances rather than the exact matrix.
Random.seed!(1234)

"The Lorenz system, written out so the expected coefficients below are explicit."
function lorenz_rhs(y, σ, β, ρ)
    [σ * (y[2] - y[1]),
        y[1] * (ρ - y[3]) - y[2],
        y[1] * y[2] - β * y[3]]
end

@testset "Linear 2D oscillator" begin
    # ẋ = -0.1x + 2y,  ẏ = -2x - 0.1y — the illustrative example of Brunton, Proctor & Kutz
    # (PNAS 2016). On clean data the coefficients must come back exactly.
    A = [-0.1 2.0
         -2.0 -0.1]

    x = randn(2, 500)
    ẋ = A * x

    basis = CompoundBasis(polyorder = 3, trigonometric = 0)
    result = identify(SINDyData(x, ẋ), SINDy(basis; λ = 0.05))
    Ξ = parameters(result)

    # Rows 2 and 3 are the linear terms; `Ξ` maps library terms to state components, so the
    # linear block is the transpose of `A`.
    @test Ξ[2:3, :]≈A' atol=1e-12

    # Everything else is thresholded to exactly zero, not merely small.
    @test all(iszero, Ξ[1, :])
    @test all(iszero, Ξ[4:end, :])

    @test nterms(result) == 4
end

@testset "Lorenz 63" begin
    # σ = 10, ρ = 28, β = 8/3 — the headline example of the SINDy paper.
    σ, ρ, β = 10.0, 28.0, 8 / 3

    x = 10 .* randn(3, 2000)
    ẋ = reduce(hcat, [lorenz_rhs(x[:, j], σ, β, ρ) for j in axes(x, 2)])

    basis = CompoundBasis(polyorder = 2, trigonometric = 0)
    Ξ = parameters(identify(SINDyData(x, ẋ), SINDy(basis; λ = 0.1)))

    # Library order for 3 dof: [1, x, y, z, x², xy, xz, y², yz, z²]
    truth = zeros(10, 3)
    truth[2, 1] = -σ                     # ẋ = σ(y - x)
    truth[3, 1] = σ
    truth[2, 2] = ρ                      # ẏ = x(ρ - z) - y
    truth[3, 2] = -1.0
    truth[7, 2] = -1.0                   # -xz
    truth[4, 3] = -β                     # ż = xy - βz
    truth[6, 3] = 1.0                    # xy

    @test Ξ≈truth atol=1e-10
end

@testset "Thresholding is exact and terminating" begin
    # Zhang & Schaeffer (2019): STLSQ terminates in at most `n` iterations, where `n` is the
    # number of library terms. Running with far more loops than that must give the same answer
    # as running with `n`.
    A = [-0.1 2.0
         -2.0 -0.1]
    x = randn(2, 300)
    data = SINDyData(x, A * x)
    basis = CompoundBasis(polyorder = 3, trigonometric = 0)

    few = parameters(identify(data, SINDy(basis; λ = 0.05, nloops = 10)))
    many = parameters(identify(data, SINDy(basis; λ = 0.05, nloops = 200)))

    @test few == many
end

@testset "The thresholding objective decreases" begin
    # Zhang & Schaeffer (2019): STLSQ decreases `F(x) = ‖Θx - ẋ‖² + λ²‖x‖₀` at every
    # non-stationary step. `nloops` exposes the iterates, so fitting the same data with an
    # increasing number of loops recovers the sequence of iterates and `F` along it must be
    # non-increasing — `nloops = 0` is the initial dense least-squares fit the loop starts from.
    A = [-0.1 2.0
         -2.0 -0.1]
    x = randn(2, 300)
    ẋ = A * x
    data = SINDyData(x, ẋ)
    basis = CompoundBasis(polyorder = 3, trigonometric = 0)
    λ = 0.05

    Θ = evaluate(x, basis)
    F(Ξ, j) = sum(abs2, Θ * Ξ[:, j] - ẋ[j, :]) + λ^2 * count(!iszero, view(Ξ, :, j))

    iterates = [parameters(identify(data, SINDy(basis; λ = λ, nloops = n))) for n in 0:8]

    for j in axes(ẋ, 1)
        @test issorted([F(Ξ, j) for Ξ in iterates], rev = true)
    end

    # The penalty term is what the decrease buys: the support really does shrink from the dense
    # fit, so this is not a statement about the residual alone.
    @test count(!iszero, iterates[end]) < count(!iszero, iterates[1])
end

@testset "Identification is deterministic" begin
    # The estimator draws no randomness of its own, so two identical calls agree exactly. Noise
    # belongs to the data, not to the algorithm.
    A = [-0.1 2.0
         -2.0 -0.1]
    x = randn(2, 200)
    data = SINDyData(x, A * x)
    method = SINDy(CompoundBasis(polyorder = 3, trigonometric = 0); λ = 0.05)

    @test parameters(identify(data, method)) == parameters(identify(data, method))
end

@testset "Training data given as vectors of states" begin
    # `SINDyData` accepts both shapes, and `SINDyData(solution)` produces the vector one, so
    # `identify` must give the same answer for both.
    A = [-0.1 2.0
         -2.0 -0.1]
    x = randn(2, 200)
    basis = CompoundBasis(polyorder = 3, trigonometric = 0)
    method = SINDy(basis; λ = 0.05)

    from_matrix = parameters(identify(SINDyData(x, A * x), method))
    from_vectors = parameters(identify(
        SINDyData([x[:, j] for j in axes(x, 2)], [(A * x)[:, j] for j in axes(x, 2)]), method))

    @test from_vectors == from_matrix
end

@testset "Identified vector field evaluates" begin
    A = [-0.1 2.0
         -2.0 -0.1]
    x = randn(2, 300)
    result = identify(SINDyData(x, A * x),
        SINDy(CompoundBasis(polyorder = 3, trigonometric = 0); λ = 0.05))

    vf = SINDyVectorField(result)
    dz = zeros(2)
    z = [0.7, -0.3]

    # GeometricEquations calls a vector field as v(v, t, q, params).
    vf(dz, 0.0, z, nothing)
    @test dz≈A * z atol=1e-10
end

@testset "Complex linear system" begin
    # Purely imaginary system: `ẋ = Ac * x` must recover `transpose(Ac)` without conjugating `ẋ`.
    Ac_imag = [0.1im 0.0im
               0.0im 0.1im]
    xc = randn(2, 300) .+ im .* randn(2, 300)
    basis = CompoundBasis(polyorder = 2, trigonometric = 0)

    result_imag = identify(SINDyData(xc, Ac_imag * xc), SINDy(basis; λ = 0.05, nloops = 5))
    Ξ_imag = parameters(result_imag)
    @test eltype(Ξ_imag) === ComplexF64
    @test Ξ_imag[2:3, :]≈transpose(Ac_imag) atol=1e-10
    @test all(iszero, Ξ_imag[1, :])
    @test all(iszero, Ξ_imag[4:end, :])
    @test nterms(result_imag) == 2

    # `nloops = 0` directly exercises the initial least-squares solve for `Ac_imag`.
    result_imag0 = identify(SINDyData(xc, Ac_imag * xc), SINDy(basis; λ = 0.05, nloops = 0))
    @test eltype(parameters(result_imag0)) === ComplexF64
    @test parameters(result_imag0)[2:3, :]≈transpose(Ac_imag) atol=1e-10

    # General complex system with `nloops = 0` directly exercises the initial least-squares solve.
    Ac_gen = [-0.1+1.5im 0.8-0.4im
              -0.6+0.3im -0.2-1.2im]
    result_gen = identify(SINDyData(xc, Ac_gen * xc), SINDy(basis; λ = 0.05, nloops = 0))
    Ξ_gen = parameters(result_gen)
    @test eltype(Ξ_gen) === ComplexF64
    @test Ξ_gen[2:3, :]≈transpose(Ac_gen) atol=1e-10

    # ComplexF32 precision is preserved on both the initial solve and thresholded loops.
    xc32 = ComplexF32.(xc)
    Ac32 = ComplexF32.(Ac_imag)
    result32_0 = identify(SINDyData(xc32, Ac32 * xc32), SINDy(basis; λ = 0.05f0, nloops = 0))
    @test eltype(parameters(result32_0)) === ComplexF32
    @test parameters(result32_0)[2:3, :]≈transpose(Ac32) atol=1.0f-4

    result32 = identify(SINDyData(xc32, Ac32 * xc32), SINDy(basis; λ = 0.05f0, nloops = 5))
    @test eltype(parameters(result32)) === ComplexF32
    @test parameters(result32)[2:3, :]≈transpose(Ac32) atol=1.0f-4
    @test nterms(result32) == 2
end

@testset "Precision preservation (Float32 and Float64)" begin
    A64 = [-0.1 2.0
           -2.0 -0.1]
    x64 = randn(2, 500)
    basis = CompoundBasis(polyorder = 3, trigonometric = 0)

    for T in (Float32, Float64)
        A = T.(A64)
        x = T.(x64)
        result = identify(SINDyData(x, A * x), SINDy(basis; λ = T(0.05)))
        Ξ = parameters(result)

        @test eltype(Ξ) === T
        @test Ξ[2:3, :]≈transpose(A) atol=(T === Float32 ? 1.0f-5 : 1e-12)
        @test nterms(result) == 4
    end
end

@testset "SINDy constructor validation" begin
    basis = CompoundBasis(polyorder = 2)

    for T in (Float32, Float64)
        for bad_λ in (-T(0.1), T(NaN), T(Inf), -T(Inf))
            @test_throws r"^ArgumentError: sparsity threshold λ must be finite and ≥ 0, got " SINDy(
                basis; λ = bad_λ)
        end

        for good_λ in (zero(T), -zero(T), nextfloat(zero(T)), floatmin(T), eps(T), one(T),
            floatmax(T))
            @test SINDy(basis; λ = good_λ).λ === good_λ
        end
    end

    @test_throws r"^ArgumentError: nloops must be ≥ 0, got -1$" SINDy(basis; nloops = -1)
    @test SINDy(basis; nloops = 0).nloops == 0
end

@testset "Non-concrete Vector{Real} snapshots" begin
    A64 = [-0.1 2.0
           -2.0 -0.1]
    x64 = randn(2, 200)
    for T in (Float32, Float64)
        A = T.(A64)
        x = T.(x64)
        xr = [Vector{Real}(x[:, j]) for j in axes(x, 2)]
        dxr = [Vector{Real}((A * x)[:, j]) for j in axes(x, 2)]

        result = identify(SINDyData(xr, dxr), SINDy(CompoundBasis(polyorder = 2); λ = T(0.05)))
        Ξ = parameters(result)
        @test eltype(Ξ) === T
        @test Ξ[2:3, :]≈transpose(A) atol=(T === Float32 ? 1.0f-4 : 1e-10)

        # `nloops = 0` directly exercises the initial `Transpose{Real, Matrix{Real}}` solve.
        result0 = identify(SINDyData(xr, dxr),
            SINDy(CompoundBasis(polyorder = 2); λ = T(0.05), nloops = 0))
        Ξ0 = parameters(result0)
        @test eltype(Ξ0) === T
        @test Ξ0[2:3, :]≈transpose(A) atol=(T === Float32 ? 1.0f-4 : 1e-10)

        # All-thresholded `sparsify` exercises the `nsamples × 0` abstract slice `Θ[:, biginds]`.
        Θ_small = Matrix{Real}(T[1 2; 3 4; 5 6])
        ẋ_small = Matrix{Real}(T[0.001 0.002 0.003])
        Ξ_zero = SparseIdentification.sparsify(
            SINDy(CompoundBasis(polyorder = 1); λ = T(10), nloops = 2),
            Θ_small, ẋ_small, JuliaLeastSquare())
        @test Ξ_zero isa Matrix{T}
        @test size(Ξ_zero) == (2, 1)
        @test all(iszero, Ξ_zero)
    end
end

@testset "SINDy normalize_columns, γ validation, and accessors" begin
    basis = CompoundBasis(polyorder = 2)
    m_def = SINDy(basis)
    @test m_def.normalize_columns === false
    @test SparseIdentification.normalize_columns(m_def) === false
    @test m_def.γ === zero(m_def.λ)
    @test SparseIdentification.ridge_penalty(m_def) === zero(m_def.λ)

    for T in (Float32, Float64)
        for bad_γ in (-T(0.1), T(NaN), T(Inf), -T(Inf))
            @test_throws r"^ArgumentError: ridge penalty γ must be finite and ≥ 0, got " SINDy(
                basis; λ = T(0.05), γ = bad_γ)
        end

        for good_γ in (zero(T), -zero(T), nextfloat(zero(T)), floatmin(T), eps(T), one(T),
            floatmax(T))
            m = SINDy(basis; λ = T(0.05), γ = good_γ, normalize_columns = true)
            @test m.γ === good_γ
            @test SparseIdentification.ridge_penalty(m) === good_γ
            @test SparseIdentification.normalize_columns(m) === true
        end

        # Type promotion across λ and γ.
        m_int = SINDy(basis; λ = T(0.05), γ = 0)
        @test typeof(m_int.λ) === T
        @test typeof(m_int.γ) === T
    end

    m_mix = SINDy(basis; λ = 0.05f0, γ = 0.1)
    @test typeof(m_mix.λ) === Float64
    @test typeof(m_mix.γ) === Float64
end

@testset "SINDy column normalisation, zero columns, and multi-scale rescue" begin
    rng = MersenneTwister(3001)
    N = 300
    u64 = randn(rng, N)
    v64 = randn(rng, N)
    w64 = randn(rng, N)
    basis = CompoundBasis(polyorder = 1)

    # Zero column alongside nonzero columns in Float32, Float64, and ComplexF64.
    for T in (Float32, Float64, ComplexF64)
        c1 = T <: Complex ? ComplexF64.(u64, v64) : T.(u64)
        c2 = zeros(T, N)
        c3 = T <: Complex ? ComplexF64.(w64, -u64) : T.(w64)
        Θ_z = hcat(c1, c2, c3)
        a_true = T <: Complex ? ComplexF64[1.5 - 0.5im, 0.0, -2.0 + 0.7im] :
                 T[1.5, 0.0, -2.0]
        ẋ_z = reshape(Θ_z * a_true, 1, N)

        for solver in (JuliaLeastSquare(),
            LinearLeastSquaresSolver(; linsolve = QRFactorization()),
            LinearLeastSquaresSolver(; linsolve = SVDFactorization()))
            Ξ_z = SparseIdentification.sparsify(
                SINDy(basis; λ = real(T)(0.05), normalize_columns = true),
                Θ_z, ẋ_z, solver)
            @test eltype(Ξ_z) === T
            @test all(isfinite, Ξ_z)
            @test Ξ_z[2, 1] === zero(T)
            @test Ξ_z[:, 1] ≈ a_true rtol=(64 * eps(real(T)) * (1 + cond(hcat(c1, c3))))
        end

        # All-zero library returns exact zeros without NaN/Inf.
        Ξ_allzero = SparseIdentification.sparsify(
            SINDy(basis; λ = real(T)(0.05), normalize_columns = true),
            zeros(T, N, 3), ẋ_z, JuliaLeastSquare())
        @test eltype(Ξ_allzero) === T
        @test all(iszero, Ξ_allzero)
    end

    # Multi-scale rescue: features scaled by 10^±11 (raw coefficients spanning 10^22 > 10^20).
    for T in (Float32, Float64)
        s_big = T(1e11)
        s_small = T(1e-11)
        x_ms = vcat(transpose(s_big .* T.(u64)), transpose(s_small .* T.(v64)))
        c_small = T(2.5e-11)
        c_big = T(-1.8e11)
        A_ms = T[c_small c_big; -T(1.5e-11) T(3.2e11)]
        ẋ_ms = A_ms * x_ms
        data_ms = SINDyData(x_ms, ẋ_ms)

        for solver in (JuliaLeastSquare(),
            LinearLeastSquaresSolver(; linsolve = QRFactorization()),
            LinearLeastSquaresSolver(; linsolve = SVDFactorization()))
            # Without normalisation, the tiny coefficient 2.5e-11 < λ = 0.05 is deleted.
            res_raw = identify(
                data_ms, SINDy(basis; λ = T(0.05), normalize_columns = false); solver)
            Ξ_raw = parameters(res_raw)
            @test Ξ_raw[2, 1] == zero(T)
            @test Ξ_raw[2, 2] == zero(T)

            # With normalisation, both coefficients are recovered accurately and un-rescaled.
            res_norm = identify(
                data_ms, SINDy(basis; λ = T(0.05), normalize_columns = true); solver)
            Ξ_norm = parameters(res_norm)
            @test eltype(Ξ_norm) === T
            @test all(iszero, Ξ_norm[1, :])
            rtol = T === Float32 ? 1.0f-4 : 1e-10
            @test isapprox(Ξ_norm[2:3, :], transpose(A_ms); rtol)
            @test nterms(res_norm) == 4
        end

        # Overflow-safe norm test: column entries far exceeding sqrt(floatmax(T)).
        s_ovf = T === Float32 ? Float32(1e25) : Float64(1e180)
        Θ_ovf = hcat(s_ovf .* T.(u64), T.(v64))
        c_ovf = T[T(2.0) / s_ovf, T(-3.0)]
        ẋ_ovf = reshape(Θ_ovf * c_ovf, 1, N)
        Ξ_ovf = SparseIdentification.sparsify(
            SINDy(basis; λ = T(0.05), normalize_columns = true),
            Θ_ovf, ẋ_ovf, JuliaLeastSquare())
        @test eltype(Ξ_ovf) === T
        @test all(isfinite, Ξ_ovf)
        @test isapprox(Ξ_ovf[:, 1], c_ovf; rtol = T === Float32 ? 1.0f-4 : 1e-10)
    end

    # ComplexF32 precision preservation with normalize_columns = true.
    xc32 = ComplexF32.(randn(rng, 2, 200), randn(rng, 2, 200))
    Ac32 = ComplexF32[0.2f0+1.2f0im -0.5f0+0.3f0im; 0.4f0-0.8f0im -0.1f0+0.9f0im]
    res_c32 = identify(SINDyData(xc32, Ac32 * xc32),
        SINDy(CompoundBasis(polyorder = 2); λ = 0.05f0, normalize_columns = true))
    @test eltype(parameters(res_c32)) === ComplexF32
    @test parameters(res_c32)[2:3, :] ≈ transpose(Ac32) atol=1.0f-4
end

@testset "SINDy STRidge l2 regularisation" begin
    rng = MersenneTwister(3002)
    A64 = [-0.2 1.8; -1.5 -0.3]
    x64 = randn(rng, 2, 120)
    basis = CompoundBasis(polyorder = 2)

    # Exact ridge identity with nloops = 0 across precisions and solvers.
    for T in (Float32, Float64, ComplexF32, ComplexF64)
        R = real(T)
        x = T <: Complex ? Complex{R}.(x64, 0.5 .* randn(rng, 2, 120)) : T.(x64)
        A = T <: Complex ? Complex{R}.(A64, [-0.4 0.7; 0.3 -0.5]) : T.(A64)
        ẋ = A * x
        Θ = evaluate(x, basis)
        data = SINDyData(x, ẋ)
        rtol = 64 * eps(R) * (1 + cond(Θ))

        for γ in (R(0.25), R(4.0))
            Ξ_exact = (Θ' * Θ + γ * I) \ (Θ' * transpose(ẋ))
            Ξ_unreg = parameters(identify(data, SINDy(basis; λ = zero(R), nloops = 0)))

            for solver in (JuliaLeastSquare(),
                LinearLeastSquaresSolver(; linsolve = QRFactorization()),
                LinearLeastSquaresSolver(; linsolve = SVDFactorization()))
                res = identify(data, SINDy(basis; λ = R(0.05), nloops = 0, γ = γ); solver)
                Ξ = parameters(res)
                @test eltype(Ξ) === T
                @test isapprox(Ξ, Ξ_exact; rtol)
                @test !(Ξ ≈ Ξ_unreg)
            end
        end

        # γ = 0 matches unregularised STLSQ identically.
        res0 = identify(data, SINDy(basis; λ = R(0.05), γ = zero(R)))
        res_def = identify(data, SINDy(basis; λ = R(0.05)))
        @test parameters(res0) == parameters(res_def)

        # STRidge with nloops > 0 recovers exact sparse support.
        res_sp = identify(data, SINDy(basis; λ = R(0.05), nloops = 10, γ = R(1e-3)))
        Ξ_sp = parameters(res_sp)
        @test eltype(Ξ_sp) === T
        @test nterms(res_sp) == 4
        @test all(iszero, Ξ_sp[1, :])
        @test all(iszero, Ξ_sp[4:end, :])

        # Combined normalize_columns = true and γ > 0 matches exact normalised ridge solution.
        res_nc = identify(data,
            SINDy(basis; λ = R(0.05), nloops = 0, normalize_columns = true, γ = R(4.0)))
        Ξ_nc = parameters(res_nc)
        @test eltype(Ξ_nc) === T
        s = [norm(view(Θ, :, k)) for k in axes(Θ, 2)]
        Θ_n = Θ ./ transpose(s)
        Ξ_nc_ref = ((Θ_n' * Θ_n + R(4.0) * I) \ (Θ_n' * transpose(ẋ))) ./ s
        @test isapprox(Ξ_nc, Ξ_nc_ref; rtol = 64 * eps(R) * (1 + cond(Θ_n)))
    end

    # Rank-deficient collinear library: γ > 0 stabilises weights monotonically.
    u64 = randn(rng, 100)
    v64 = randn(rng, 100)
    for T in (Float32, Float64, ComplexF64)
        R = real(T)
        u = T <: Complex ? ComplexF64.(u64, v64) : T.(u64)
        v = T <: Complex ? ComplexF64.(v64, -u64) : T.(v64)
        Θ_col = hcat(u, u, v)
        ẋ_col = reshape(T(2.0) .* u .- T(1.5) .* v, 1, length(u))
        Ξ_small = SparseIdentification.sparsify(
            SINDy(basis; λ = zero(R), nloops = 0, γ = R(0.1)),
            Θ_col, ẋ_col, LinearLeastSquaresSolver(; linsolve = QRFactorization()))
        Ξ_large = SparseIdentification.sparsify(
            SINDy(basis; λ = zero(R), nloops = 0, γ = R(10.0)),
            Θ_col, ẋ_col, LinearLeastSquaresSolver(; linsolve = QRFactorization()))
        @test eltype(Ξ_small) === T
        @test eltype(Ξ_large) === T
        @test all(isfinite, Ξ_small)
        @test all(isfinite, Ξ_large)
        @test isapprox(Ξ_small[1, 1], Ξ_small[2, 1]; rtol = 64 * eps(R))
        @test norm(Ξ_large) < norm(Ξ_small)
    end
end

@testset "SINDy with LinearConstraints" begin
    rng = MersenneTwister(3003)
    x64 = randn(rng, 2, 200)
    A64 = [-0.2 1.8; -1.8 -0.2]
    basis = CompoundBasis(polyorder = 2) # 6 terms: [1, x₁, x₂, x₁², x₁x₂, x₂²]

    for T in (Float32, Float64, ComplexF64)
        R = real(T)
        x = T <: Complex ? ComplexF64.(x64, 0.5 .* randn(rng, 2, 200)) : T.(x64)
        A = T <: Complex ? ComplexF64[-0.2+0.4im 1.8-0.3im; -1.8+0.3im -0.2+0.4im] : T.(A64)
        ẋ = A * x
        data = SINDyData(x, ẋ)
        Θ = evaluate(x, basis)
        n = size(Θ, 2)
        tol = 64 * eps(R)

        for solver in (JuliaLeastSquare(),
            LinearLeastSquaresSolver(; linsolve = QRFactorization()),
            LinearLeastSquaresSolver(; linsolve = SVDFactorization()))
            # Single LinearConstraints applied to all components (`exclude` preserves Float32).
            c_exc = exclude(n, 1, 4, 5, 6)
            res_exc = identify(data, SINDy(basis; λ = R(0.05)); solver, constraints = c_exc)
            Ξ_exc = parameters(res_exc)
            @test eltype(Ξ_exc) === T
            @test all(iszero, Ξ_exc[[1, 4, 5, 6], :])
            @test isapprox(Ξ_exc[2:3, :], transpose(A); atol = R === Float32 ? 1.0f-4 :
                                                               1e-10)

            # Below-threshold `fixed` protection (0 < |v| < λ): protected while spurious terms drop.
            v_small = T <: Complex ? ComplexF64(0.01, -0.005) : T(0.01)
            c_prot = fixed(n, 1 => v_small)
            ẋ_noisy = ẋ .+
                      T(1e-3) .* (T <: Complex ? ComplexF64.(randn(rng, 2, 200)) :
                       T.(randn(rng, 2, 200)))
            res_prot = identify(
                SINDyData(x, ẋ_noisy), SINDy(basis; λ = R(0.05), nloops = 5);
                solver, constraints = c_prot)
            Ξ_prot = parameters(res_prot)
            @test eltype(Ξ_prot) === T
            @test isapprox(Ξ_prot[1, 1], v_small; rtol = tol)
            @test isapprox(Ξ_prot[1, 2], v_small; rtol = tol)
            @test all(iszero, Ξ_prot[4:6, :])

            # Per-component Vector{Union{Nothing, LinearConstraints}} with exchange symmetry a₂ - a₃ = 0.
            C_sym = zeros(T, 1, n)
            C_sym[1, 2] = one(T)
            C_sym[1, 3] = -one(T)
            c_sym = LinearConstraints(C_sym, T[zero(T)])
            res_vec = identify(data, SINDy(basis; λ = R(0.05));
                solver, constraints = Union{Nothing, LinearConstraints}[c_sym, nothing])
            Ξ_vec = parameters(res_vec)
            @test eltype(Ξ_vec) === T
            @test isapprox(Ξ_vec[2, 1], Ξ_vec[3, 1]; atol = tol * (1 + norm(Ξ_vec[:, 1])))
            @test isapprox(Ξ_vec[2:3, 2], A[2, :]; atol = R === Float32 ? 1.0f-4 : 1e-10)

            # Exact KKT optimum on constrained linear STRidge (nloops = 0, γ = 4.0).
            C_kkt = T[1 0 -1 0 0 0; 0 1 0 1 0 0]
            d_kkt = T[T(0.75), T(-0.5)]
            c_kkt = LinearConstraints(C_kkt, d_kkt)
            γ_kkt = R(4.0)
            res_kkt = identify(data, SINDy(basis; λ = R(0.05), nloops = 0, γ = γ_kkt);
                solver, constraints = c_kkt)
            Ξ_kkt = parameters(res_kkt)
            @test eltype(Ξ_kkt) === T
            _, Z_kkt = SparseIdentification._nullspace_parametrization(C_kkt, d_kkt)
            for j in 1:2
                @test isapprox(C_kkt * Ξ_kkt[:, j], d_kkt; rtol = tol * (1 + norm(d_kkt)))
                grad_j = Θ' * (Θ * Ξ_kkt[:, j] - ẋ[j, :]) + γ_kkt * Ξ_kkt[:, j]
                @test norm(Z_kkt' * grad_j) ≤ 128 * eps(R) * (1 + norm(grad_j))
            end

            # Combined normalize_columns = true + LinearConstraints + γ > 0 on non-unit-norm columns.
            x_sc = vcat(T(5.0) .* x[1:1, :], T(0.2) .* x[2:2, :])
            data_sc = SINDyData(x_sc, A * x_sc)
            C_comb = T[0 1 2 0 0 0; 0 0 0 1 0 -1]
            d_comb = T[T(1.5), T(0.25)]
            c_comb = LinearConstraints(C_comb, d_comb)
            res_comb = identify(data_sc,
                SINDy(basis; λ = R(0.05), nloops = 5, normalize_columns = true, γ = R(0.5));
                solver, constraints = c_comb)
            Ξ_comb = parameters(res_comb)
            @test eltype(Ξ_comb) === T
            for j in 1:2
                @test norm(C_comb * Ξ_comb[:, j] - d_comb) ≤ tol * (1 + norm(d_comb))
            end

            # Fully constrained (rank(C) == n) returns exact unique feasible vector.
            vals_full = [T(0.1 * k) for k in 1:n]
            c_full = fixed(n, (k => vals_full[k] for k in 1:n)...)
            res_full = identify(data, SINDy(basis; λ = R(0.05), nloops = 3);
                solver, constraints = c_full)
            Ξ_full = parameters(res_full)
            @test eltype(Ξ_full) === T
            @test isapprox(Ξ_full[:, 1], vals_full; rtol = tol)
            @test isapprox(Ξ_full[:, 2], vals_full; rtol = tol)

            # Empty 0 × n constraint matches unconstrained result.
            c_empty = LinearConstraints(Matrix{T}(undef, 0, n), T[])
            res_empty = identify(data, SINDy(basis; λ = R(0.05)); solver,
                constraints = c_empty)
            res_uncon = identify(data, SINDy(basis; λ = R(0.05)); solver)
            @test parameters(res_empty) == parameters(res_uncon)
        end

        # Error handling: wrong column count, wrong vector length, inconsistent constraints.
        @test_throws r"^DimensionMismatch: LinearConstraints has 5 columns, expected 6$" identify(
            data, SINDy(basis; λ = R(0.05)); constraints = exclude(n - 1, 1))
        @test_throws r"^DimensionMismatch: constraints vector has length 3, expected 2$" identify(
            data, SINDy(basis; λ = R(0.05));
            constraints = Union{Nothing, LinearConstraints}[nothing, nothing, nothing])
        @test_throws r"^ArgumentError: constraints must be nothing, a LinearConstraints" identify(
            data, SINDy(basis; λ = R(0.05)); constraints = :bad)
        @test_throws r"^ArgumentError: .*inconsistent" identify(
            data, SINDy(basis; λ = R(0.05));
            constraints = LinearConstraints(T[1 0 0 0 0 0; 1 0 0 0 0 0], T[1, 2]))
    end

    # Multi-scale normalize_columns = true + fixed across 15 orders of magnitude (row equilibration).
    x_ms2 = vcat(transpose(1e8 .* randn(rng, 200)), transpose(1e-7 .* randn(rng, 200)))
    A_ms2 = [5e-8 -3e7; 5e-8 -3e7]
    ẋ_ms2 = A_ms2 * x_ms2
    c_ms2 = fixed(3, 2 => 5e-8, 3 => -3e7)
    res_ms2 = identify(SINDyData(x_ms2, ẋ_ms2),
        SINDy(CompoundBasis(polyorder = 1); λ = 0.05, normalize_columns = true);
        constraints = c_ms2)
    Ξ_ms2 = parameters(res_ms2)
    @test isapprox(Ξ_ms2[2, 1], 5e-8; rtol = 64 * eps(Float64))
    @test isapprox(Ξ_ms2[3, 1], -3e7; rtol = 64 * eps(Float64))

    # Exchange symmetry a₁ - a₂ = 0 under normalize_columns = true across extreme scale ratios.
    u_ex = randn(rng, 60)
    v_ex = randn(rng, 60)
    c_ex64 = LinearConstraints([1.0 -1.0], [0.0])
    for s in (100.0, 1e4, 1e8, 1e12)
        Θ_ex = hcat(s .* u_ex, v_ex)
        ẋ_ex = reshape(Θ_ex * [1.0, 1.0], 1, length(u_ex))
        Ξ_ex = SparseIdentification.sparsify(
            SINDy(CompoundBasis(polyorder = 1); λ = 0.05, normalize_columns = true),
            Θ_ex, ẋ_ex, JuliaLeastSquare(); constraints = c_ex64)
        @test eltype(Ξ_ex) === Float64
        @test norm(c_ex64.C * Ξ_ex - c_ex64.d) ≤ 64 * eps(Float64) * (1 + norm(c_ex64.d))
        @test isapprox(Ξ_ex[:, 1], [1.0, 1.0]; rtol = 1e-10)
    end
    c_ex32 = LinearConstraints(Float32[1.0 -1.0], Float32[0.0])
    Θ_ex32 = hcat(100.0f0 .* Float32.(u_ex), Float32.(v_ex))
    ẋ_ex32 = reshape(Θ_ex32 * Float32[1.0f0, 1.0f0], 1, length(u_ex))
    Ξ_ex32 = SparseIdentification.sparsify(
        SINDy(CompoundBasis(polyorder = 1); λ = 0.05f0, normalize_columns = true),
        Θ_ex32, ẋ_ex32, JuliaLeastSquare(); constraints = c_ex32)
    @test eltype(Ξ_ex32) === Float32
    @test norm(c_ex32.C * Ξ_ex32 - c_ex32.d) ≤ 64 * eps(Float32) * (1 + norm(c_ex32.d))

    # Multi-column nullspace (p = 2) with 10^12 column scale ratio and ridge γ = 4.0:
    # exercises right-Householder grading of `Z` and pivot shifting of `a_p` in physical space.
    w_ex = randn(rng, 60)
    Θ_ms3 = hcat(1e12 .* u_ex, 1e6 .* v_ex, w_ex)
    s_ms3 = [norm(view(Θ_ms3, :, k)) for k in 1:3]
    Θ_ms3_w = Θ_ms3 ./ transpose(s_ms3)
    b_ms3 = Θ_ms3_w * [1.5, -2.0, 0.7] .+ 0.1 .* randn(rng, 60)
    C_ms3 = Float64[1.0 -1.0 1.0]
    d_ms3 = Float64[0.5]
    Ξ_ms3 = SparseIdentification.sparsify(
        SINDy(CompoundBasis(polyorder = 1); λ = 0.05, nloops = 0, normalize_columns = true,
            γ = 4.0),
        Θ_ms3, reshape(b_ms3, 1, 60), JuliaLeastSquare();
        constraints = LinearConstraints(C_ms3, d_ms3))
    a_ms3 = Ξ_ms3[:, 1]
    ã_ms3 = s_ms3 .* a_ms3
    @test norm(C_ms3 * a_ms3 - d_ms3) ≤ 64 * eps(Float64) * (1 + norm(d_ms3))
    cp_ms3 = SparseIdentification._constrained_parametrization(C_ms3, d_ms3, s_ms3)
    g_ms3 = Θ_ms3_w' * (Θ_ms3_w * ã_ms3 - b_ms3) + 4.0 * ã_ms3
    @test norm(cp_ms3.Q_B' * g_ms3) ≤ 64 * eps(Float64) * norm(g_ms3)

    # Dynamic row-norm pivoting keeps `cond(R_B)` O(1) and matches 256-bit BigFloat KKT even when
    # a large-scale row has a tiny-but-nonzero entry in `Z` alongside another large-scale row.
    for (T, C_c, d_c, s_c, γ_c, tol_c) in (
        (
        Float64, Float64[1e15 1.0 1.0], Float64[0.0], Float64[1e15, 1e15, 1.0], 1.0, 1e-10),
        (
        Float64, Float64[1e15 1.0 1.0], Float64[0.0], Float64[1e15, 1e15, 1.0], 0.0, 1e-10),
        (
        Float64, Float64[1e14 1.0 1.0], Float64[0.0], Float64[1e13, 1e12, 1.0], 1.0, 1e-10),
        (Float32, Float32[1.0f6 1.0f0 1.0f0], Float32[0.0f0],
        Float32[1.0f6, 1.0f6, 1.0f0], 1.0f0, 1.0f-4),
        (Float32, Float32[1.0f7 1.0f0 1.0f0], Float32[0.0f0],
        Float32[1.0f7, 1.0f7, 1.0f0], 1.0f0, 1.0f-4),
        (Float64, Float64[1e300 1.0 1.0], Float64[0.0],
        Float64[1e300, 1e-15, 1e-15], 1.0, 1e-10),
        (Float32, Float32[1.0f35 1.0f0 1.0f0], Float32[0.0f0],
        Float32[1.0f35, 1.0f-7, 1.0f-7], 1.0f0, 1.0f-4)
    )
        rng_cp = MersenneTwister(77)
        Θ_cp = hcat(s_c[1] .* T.(randn(rng_cp, 60)), s_c[2] .* T.(randn(rng_cp, 60)),
            s_c[3] .* T.(randn(rng_cp, 60)))
        s_eff_cp = [norm(view(Θ_cp, :, k)) for k in 1:3]
        Θ_cp_n = Θ_cp ./ transpose(s_eff_cp)
        b_cp = Θ_cp_n * T[1.0, -2.0, 0.5] .+ T(0.1) .* T.(randn(rng_cp, 60))

        Ξ_cp = SparseIdentification.sparsify(
            SINDy(CompoundBasis(polyorder = 1); λ = T(0.05), nloops = 0,
                normalize_columns = true, γ = γ_c),
            Θ_cp, reshape(b_cp, 1, 60), JuliaLeastSquare();
            constraints = LinearConstraints(C_c, d_c))
        a_cp = Ξ_cp[:, 1]
        cp_check = SparseIdentification._constrained_parametrization(C_c, d_c, s_eff_cp)
        @test eltype(a_cp) === T
        @test cond(Matrix(cp_check.R_B)) < 1e2
        err_cp = setprecision(BigFloat, 256) do
            Cb = big.(C_c)
            db = big.(d_c)
            sb = big.(s_eff_cp)
            Θwb = big.(Θ_cp_n)
            bb = big.(b_cp)
            γb = big(γ_c)
            Cnb = Cb ./ transpose(sb)
            H = Θwb' * Θwb + γb * I
            sol = [H Cnb'; Cnb zeros(BigFloat, 1, 1)] \ vcat(Θwb' * bb, db)
            a_ex = sol[1:3] ./ sb
            Float64(norm(big.(a_cp) - a_ex) / norm(a_ex))
        end
        @test err_cp ≤ tol_c
    end

    # Subnormal exchange-symmetric columns: scaling before dividing by `col_norms` prevents
    # flushing `nextfloat(zero(T))` to zero and preserves accuracy at `3 * nextfloat(zero(T))`.
    for T in (Float32, Float64)
        s_min = nextfloat(zero(T))
        Θ_sub1 = T[s_min zero(T); zero(T) s_min; s_min s_min]
        ẋ_sub1 = T[s_min s_min T(2) * s_min]
        Ξ_sub1 = SparseIdentification.sparsify(
            SINDy(CompoundBasis(polyorder = 1); λ = T(0.05), nloops = 0,
                normalize_columns = true),
            Θ_sub1, ẋ_sub1, JuliaLeastSquare();
            constraints = LinearConstraints(T[1 -1], T[0]))
        @test eltype(Ξ_sub1) === T
        @test all(!iszero, Ξ_sub1)
        # `nextfloat(zero(T))` has 1 mantissa bit, so `y_sol` rounds `√2 * s_min` to `s_min`,
        # mapping back to `1 / √2` rather than flushing to `0`.
        @test isapprox(Ξ_sub1[:, 1], fill(inv(sqrt(T(2))), 2); rtol = 64 * eps(T))

        s_sub3 = T(3) * s_min
        Θ_sub3 = T[s_sub3 zero(T); zero(T) s_sub3; s_sub3 s_sub3]
        ẋ_sub3 = T[s_sub3 s_sub3 T(2) * s_sub3]
        Ξ_sub3 = SparseIdentification.sparsify(
            SINDy(CompoundBasis(polyorder = 1); λ = T(0.05), nloops = 0,
                normalize_columns = true),
            Θ_sub3, ẋ_sub3, JuliaLeastSquare();
            constraints = LinearConstraints(T[1 -1], T[0]))
        @test eltype(Ξ_sub3) === T
        @test all(!iszero, Ξ_sub3)
        @test norm(Ξ_sub3[:, 1] .- T[1, 1]) / norm(T[1, 1]) < T(0.25)
    end

    # Scaled particular solution `D * a_p` overflow throws ArgumentError cleanly.
    for (T, s_hi) in ((Float32, 1.0f38), (Float64, 1e308))
        @test_throws r"^ArgumentError: scaled particular solution D \* a_p overflows" SparseIdentification.sparsify(
            SINDy(CompoundBasis(polyorder = 1); λ = T(0.05), nloops = 0,
                normalize_columns = true),
            T[s_hi zero(T); zero(T) one(T); zero(T) one(T)],
            T[one(T) one(T) one(T)], JuliaLeastSquare();
            constraints = fixed(2, 1 => T(10.0)))
    end

    # Subnormal column norm and huge column norm (1e308) with normalize_columns = true + constraints.
    for T in (Float32, Float64)
        s_tiny = T === Float32 ? Float32(1.0f-40) : 1e-320
        Θ_tiny = T[s_tiny zero(T); zero(T) one(T); s_tiny one(T)]
        ẋ_tiny = T[one(T) zero(T) one(T)]
        Ξ_tiny = SparseIdentification.sparsify(
            SINDy(CompoundBasis(polyorder = 1); λ = T(0.05), normalize_columns = true),
            Θ_tiny, ẋ_tiny, JuliaLeastSquare(); constraints = fixed(2, 1 => one(T)))
        @test eltype(Ξ_tiny) === T
        @test all(isfinite, Ξ_tiny)
        @test isapprox(Ξ_tiny[1, 1], one(T); rtol = 64 * eps(T))
    end
    Θ_huge = Float64[1e308 0.0; 0.0 1.0; 0.0 2.0]
    ẋ_huge = Float64[1e8 1.0 2.0]
    Ξ_huge = SparseIdentification.sparsify(
        SINDy(CompoundBasis(polyorder = 1); λ = 0.05, normalize_columns = true),
        Θ_huge, ẋ_huge, JuliaLeastSquare();
        constraints = LinearConstraints(Float64[1e-20 0.0], Float64[1e-320]))
    @test all(isfinite, Ξ_huge)
    @test isapprox(Ξ_huge[1, 1], 1e-300; rtol = 1e-3)
    # 1e-320 is subnormal (11-bit significand), leaving O(1e3) residual in row 1 so row 2/3 QR
    # accuracy is O(eps(Float64) * 1e3) ~ 1e-13.
    @test isapprox(Ξ_huge[2, 1], 1.0; rtol = 1e-11)

    # Per-component [c_sym, nothing] with normalize_columns = true, a zero column, and γ > 0.
    for T in (Float32, Float64)
        Θ_mix = hcat(T.(u_ex), zeros(T, length(u_ex)), T(10.0) .* T.(v_ex))
        ẋ_mix = vcat(
            transpose(T(2.0) .* T.(u_ex) .+ T(2.0) .* T(10.0) .* T.(v_ex)),
            transpose(T(-1.5) .* T.(u_ex) .+ T(0.5) .* T(10.0) .* T.(v_ex)))
        c_mix = LinearConstraints(T[1 0 -1], T[0])
        Ξ_mix = SparseIdentification.sparsify(
            SINDy(CompoundBasis(polyorder = 1); λ = T(0.05), normalize_columns = true,
                γ = T(1e-2)),
            Θ_mix, ẋ_mix, JuliaLeastSquare();
            constraints = Union{Nothing, LinearConstraints}[c_mix, nothing])
        @test eltype(Ξ_mix) === T
        @test all(isfinite, Ξ_mix)
        @test Ξ_mix[2, 1] === zero(T)
        @test Ξ_mix[2, 2] === zero(T)
        @test norm(c_mix.C * Ξ_mix[:, 1] - c_mix.d) ≤ 64 * eps(T) * (1 + norm(c_mix.d))
        @test !iszero(Ξ_mix[1, 2]) && !iszero(Ξ_mix[3, 2])
    end

    # Ascending-magnitude pruning under a₁ + a₂ = 0.03: drops smaller entry a₂ = 0.01, keeps a₁ = 0.02.
    for T in (Float32, Float64)
        Θ_ord = hcat(T.(u_ex), T.(v_ex))
        ẋ_ord = reshape(Θ_ord * T[0.02, 0.01], 1, length(u_ex))
        Ξ_ord = SparseIdentification.sparsify(
            SINDy(CompoundBasis(polyorder = 1); λ = T(0.05), nloops = 5),
            Θ_ord, ẋ_ord, JuliaLeastSquare();
            constraints = LinearConstraints(T[1 1], T[0.03]))
        @test isapprox(Ξ_ord[1, 1], T(0.03); rtol = 64 * eps(T))
        @test Ξ_ord[2, 1] === zero(T)
    end

    # Entry validation: snapshot-count mismatch (including zero Θ / fully constrained bypass),
    # non-finite Θ with normalize_columns = true, and offset arrays (Θ, ẋ, and constraints vector).
    @test_throws r"^DimensionMismatch: Θ has 5 rows, but ẋ has 4 columns$" SparseIdentification.sparsify(
        SINDy(CompoundBasis(polyorder = 1); λ = 0.05, normalize_columns = true),
        zeros(Float64, 5, 3), zeros(Float64, 2, 4), JuliaLeastSquare())
    @test_throws r"^DimensionMismatch: Θ has 5 rows, but ẋ has 4 columns$" SparseIdentification.sparsify(
        SINDy(CompoundBasis(polyorder = 1); λ = 0.05, normalize_columns = true),
        zeros(Float64, 5, 2), zeros(Float64, 2, 4), JuliaLeastSquare();
        constraints = fixed(2, 1 => 1.0, 2 => 2.0))
    @test_throws r"^ArgumentError: column 1 of Θ has non-finite norm" SparseIdentification.sparsify(
        SINDy(CompoundBasis(polyorder = 1); λ = 0.05, normalize_columns = true),
        Float64[Inf 1.0; 1.0 2.0; 2.0 3.0], Float64[1.0 2.0 3.0], JuliaLeastSquare();
        constraints = fixed(2, 1 => 5.0))
    @test_throws r"^ArgumentError: linear constraints C a = d cannot be equilibrated finitely" SparseIdentification.sparsify(
        SINDy(CompoundBasis(polyorder = 1); λ = 0.05),
        Float64[1 2; 3 4; 5 6], Float64[1 2 3], JuliaLeastSquare();
        constraints = LinearConstraints(Float64[1e-320 0.0], Float64[1.0]))

    struct ZeroBasedSINDyArray{T, N, A <: AbstractArray{T, N}} <: AbstractArray{T, N}
        parent::A
    end
    Base.size(a::ZeroBasedSINDyArray) = size(a.parent)
    Base.axes(a::ZeroBasedSINDyArray) = map(n -> 0:(n - 1), size(a.parent))
    function Base.getindex(a::ZeroBasedSINDyArray{T, N}, I::Vararg{Int, N}) where {T, N}
        a.parent[(I .+ 1)...]
    end

    Θ_ok = Float64[1 2; 3 4; 5 6; 7 8]
    ẋ_ok = Float64[1 2 3 4; 4 3 2 1]
    c_off = ZeroBasedSINDyArray(Union{Nothing, LinearConstraints}[fixed(2, 1 => 1.0), nothing])
    @test_throws r"^ArgumentError: offset arrays are not supported" SparseIdentification.sparsify(
        SINDy(CompoundBasis(polyorder = 1); λ = 0.05),
        ZeroBasedSINDyArray(Θ_ok), ẋ_ok, JuliaLeastSquare())
    @test_throws r"^ArgumentError: offset arrays are not supported" SparseIdentification.sparsify(
        SINDy(CompoundBasis(polyorder = 1); λ = 0.05, normalize_columns = true),
        ZeroBasedSINDyArray(Θ_ok), ẋ_ok, JuliaLeastSquare())
    @test_throws r"^ArgumentError: offset arrays are not supported" SparseIdentification.sparsify(
        SINDy(CompoundBasis(polyorder = 1); λ = 0.05),
        Θ_ok, ZeroBasedSINDyArray(ẋ_ok), JuliaLeastSquare())
    @test_throws r"^ArgumentError: offset arrays are not supported" SparseIdentification.sparsify(
        SINDy(CompoundBasis(polyorder = 1); λ = 0.05, normalize_columns = true),
        Θ_ok, ZeroBasedSINDyArray(ẋ_ok), JuliaLeastSquare())
    @test_throws r"^ArgumentError: offset arrays are not supported" SparseIdentification.sparsify(
        SINDy(CompoundBasis(polyorder = 1); λ = 0.05),
        Θ_ok, ẋ_ok, JuliaLeastSquare(); constraints = c_off)

    # Non-concrete Matrix{Real} snapshots with normalize_columns, γ > 0, and constraints.
    for T in (Float32, Float64)
        xr = [Vector{Real}(T.(x64[:, j])) for j in axes(x64, 2)]
        dxr = [Vector{Real}(T.((A64 * x64)[:, j])) for j in axes(x64, 2)]
        res_nc = identify(SINDyData(xr, dxr),
            SINDy(basis; λ = T(0.05), normalize_columns = true, γ = T(1e-3));
            constraints = exclude(6, 1, 4, 5, 6))
        @test eltype(parameters(res_nc)) === T
        @test all(iszero, parameters(res_nc)[[1, 4, 5, 6], :])
    end

    # Multi-scale coupled constraints in normalised SINDy (C couples two large-scale columns
    # to a unit-scale column): no O(s * eps) contamination of ã_p_perp.
    for (T, s_hi) in ((Float32, 1.0f9), (Float64, 1.0e20))
        rng_c = MersenneTwister(3017)
        Θ_c = hcat(s_hi .* T.(randn(rng_c, 40)), s_hi .* T.(randn(rng_c, 40)),
            T.(randn(rng_c, 40)))
        a_true = T[inv(s_hi), inv(s_hi), one(T) + inv(s_hi)]
        b_c = Θ_c * a_true
        Ξ_c = SparseIdentification.sparsify(
            SINDy(CompoundBasis(polyorder = 1); λ = T(0.05), nloops = 0,
                normalize_columns = true),
            Θ_c, reshape(b_c, 1, 40), JuliaLeastSquare();
            constraints = LinearConstraints(T[1 -1 0; 0 1 -1], T[0, -1]))
        @test eltype(Ξ_c) === T
        @test isapprox(Ξ_c[:, 1], a_true; rtol = T === Float32 ? 1.0f-4 : 1e-12)
        @test norm(Θ_c * Ξ_c[:, 1] - b_c) / norm(b_c) ≤ (T === Float32 ? 1.0f-4 : 1e-12)
    end

    # Contradictory small-magnitude rows cannot be masked by a 1e16 row, and extreme RHS
    # exponent spans in `fixed` preserve representable small values without underflow.
    @test_throws r"^ArgumentError: .*inconsistent" SparseIdentification.sparsify(
        SINDy(CompoundBasis(polyorder = 1); λ = 0.05, nloops = 0),
        Float64[1 2; 3 4; 5 6], Float64[1 2 3], JuliaLeastSquare();
        constraints = LinearConstraints(Float64[1 0; 0 1; 0 1], Float64[1e16, 1.0, 2.0]))

    Ξ_span = SparseIdentification.sparsify(
        SINDy(CompoundBasis(polyorder = 1); λ = 0.05, nloops = 0),
        Float64[1 2; 3 4; 5 6], Float64[1 2 3], JuliaLeastSquare();
        constraints = fixed(2, 1 => 2.0^600, 2 => 2.0^-600))
    @test Ξ_span[:, 1] == Float64[2.0 ^ 600, 2.0 ^ -600]
end

@testset "SINDyVectorField zero allocations and guards" begin
    rng = MersenneTwister(3201)
    x64 = randn(rng, 2, 200)
    rhs(z) = [-0.3 * z[1] + 1.7 * z[2] + 0.4 * z[1]^2, -1.9 * z[1] - 0.2 * z[2]]
    dx64 = reduce(hcat, [rhs(x64[:, j]) for j in axes(x64, 2)])
    basis = CompoundBasis(polyorder = 2)

    struct ZeroBasedSINDyVFVec{T, V <: AbstractVector{T}} <: AbstractVector{T}
        parent::V
    end
    Base.size(a::ZeroBasedSINDyVFVec) = size(a.parent)
    Base.axes(a::ZeroBasedSINDyVFVec) = (0:(length(a.parent) - 1),)
    Base.getindex(a::ZeroBasedSINDyVFVec, i::Int) = a.parent[i + 1]
    Base.setindex!(a::ZeroBasedSINDyVFVec, v, i::Int) = (a.parent[i + 1] = v)

    # Positive control confirms `min_allocated` detects heap allocations.
    @test min_allocated(collect, Float64[1.0, 2.0]) > 0

    for T in (Float32, Float64)
        res = identify(SINDyData(T.(x64), T.(dx64)), SINDy(basis; λ = T(0.05)))
        vf = SINDyVectorField(res)

        y = T[0.7, -0.3]
        dy = zeros(T, 2)
        vf(dy, y)
        @test eltype(dy) === T
        @test isapprox(dy, T.(rhs(Float64.(y))); rtol = T === Float32 ? 1.0f-4 : 1e-10)

        # 0 B on both Vector{T} and StateVariable{T} for 2-arg and 4-arg calls.
        @test min_allocated(vf, dy, y) == 0
        @test min_allocated(vf, dy, zero(T), y, nothing) == 0

        sv_y = StateVariable(copy(y))
        sv_dy = StateVariable(zeros(T, 2))
        @test min_allocated(vf, sv_dy, sv_y) == 0
        @test min_allocated(vf, sv_dy, zero(T), sv_y, nothing) == 0
        @test collect(sv_dy) ≈ dy rtol=(8 * eps(T))

        # Disjoint views of one backing buffer do not alias and allocate 0 B.
        buf = T[0, 0, y[1], y[2]]
        dy_v = view(buf, 1:2)
        y_v = view(buf, 3:4)
        @test !SparseIdentification._arrays_might_alias(dy_v, y_v)
        @test !SparseIdentification._arrays_might_alias(y_v, dy_v)
        @test min_allocated(vf, dy_v, y_v) == 0
        @test isapprox(dy_v, dy; rtol = 8 * eps(T))

        buf_rev = T[y[1], y[2], 0, 0]
        dy_vr = view(buf_rev, 3:4)
        y_vr = view(buf_rev, 1:2)
        @test !SparseIdentification._arrays_might_alias(dy_vr, y_vr)
        @test min_allocated(vf, dy_vr, y_vr) == 0
        @test isapprox(dy_vr, dy; rtol = 8 * eps(T))

        # Nested disjoint views and disjoint matrix column views allocate 0 B.
        buf_nest = T[0, 0, y[1], y[2], 0, 0]
        dy_nv = SubArray(view(buf_nest, 1:4), (1:2,))
        y_nv = view(buf_nest, 3:4)
        @test parent(dy_nv) isa SubArray
        @test !SparseIdentification._arrays_might_alias(dy_nv, y_nv)
        @test min_allocated(vf, dy_nv, y_nv) == 0
        @test isapprox(dy_nv, dy; rtol = 8 * eps(T))

        mat_buf = reshape(T[0, 0, y[1], y[2], 0, 0], 2, 3)
        dy_mv = view(mat_buf, :, 1)
        y_mv = view(mat_buf, :, 2)
        @test !SparseIdentification._arrays_might_alias(dy_mv, y_mv)
        @test min_allocated(vf, dy_mv, y_mv) == 0
        @test isapprox(dy_mv, dy; rtol = 8 * eps(T))
        @test !SparseIdentification._arrays_might_alias(
            vec(view(mat_buf, :, 1:1)), vec(view(mat_buf, :, 2:2)))

        sv_buf = StateVariable(T[0, 0, y[1], y[2]])
        sv_dy_v = view(sv_buf, 1:2)
        sv_y_v = view(sv_buf, 3:4)
        @test !SparseIdentification._arrays_might_alias(sv_dy_v, sv_y_v)
        @test min_allocated(vf, sv_dy_v, sv_y_v) == 0
        @test isapprox(sv_dy_v, dy; rtol = 8 * eps(T))

        # Disjoint views mixing StateVariable and its backing Vector allocate 0 B.
        raw_mix = T[0, 0, y[1], y[2]]
        sv_mix = StateVariable(raw_mix)
        dy_sv_mix = view(sv_mix, 1:2)
        y_raw_mix = view(raw_mix, 3:4)
        @test !SparseIdentification._arrays_might_alias(dy_sv_mix, y_raw_mix)
        @test min_allocated(vf, dy_sv_mix, y_raw_mix) == 0
        @test isapprox(dy_sv_mix, dy; rtol = 8 * eps(T))

        # All-zero Ξ allocates 0 B on both Vector{T} and StateVariable{T}.
        vf_zero = SINDyVectorField(basis, zeros(T, nterms(basis, 2), 2))
        dy_z = ones(T, 2)
        sv_dy_z = StateVariable(ones(T, 2))
        @test min_allocated(vf_zero, dy_z, y) == 0
        @test all(iszero, dy_z)
        @test min_allocated(vf_zero, sv_dy_z, sv_y) == 0
        @test all(iszero, sv_dy_z)
    end

    # ComplexF32 and ComplexF64 precision preservation and 0 B evaluation.
    for T in (ComplexF32, ComplexF64)
        R = real(T)
        Ac = T[-0.2+1.3im 0.7-0.4im; -0.8+0.5im -0.1-1.1im]
        xc = Complex{R}.(x64, 0.5 .* randn(rng, 2, 200))
        res_c = identify(SINDyData(xc, Ac * xc), SINDy(basis; λ = R(0.05)))
        vf_c = SINDyVectorField(res_c)
        yc = T[0.6 - 0.2im, -0.4 + 0.8im]
        dyc = zeros(T, 2)
        @test min_allocated(vf_c, dyc, yc) == 0
        @test isapprox(dyc, Ac * yc; rtol = R === Float32 ? 1.0f-4 : 1e-10)
    end

    # Length and 1-based indexing guards on y, dy, and constructor arguments.
    vf_g = SINDyVectorField(
        identify(SINDyData(x64, dx64), SINDy(basis; λ = 0.05)))
    @test_throws r"^DimensionMismatch: SINDyVectorField expects state vector y of length 2, got 1$" vf_g(
        zeros(2), [1.0])
    @test_throws r"^DimensionMismatch: SINDyVectorField expects state vector y of length 2, got 3$" vf_g(
        zeros(2), [1.0, 2.0, 3.0])
    @test_throws r"^DimensionMismatch: SINDyVectorField expects output vector dy of length 2, got 1$" vf_g(
        zeros(1), [1.0, 2.0])
    @test_throws r"^DimensionMismatch: SINDyVectorField expects output vector dy of length 2, got 3$" vf_g(
        zeros(3), [1.0, 2.0])
    @test_throws r"^DimensionMismatch: SINDyVectorField expects state vector y of length 2, got 1$" vf_g(
        zeros(2), 0.0, [1.0], nothing)
    @test_throws r"^DimensionMismatch: SINDyVectorField expects output vector dy of length 2, got 3$" vf_g(
        zeros(3), 0.0, [1.0, 2.0], nothing)
    @test_throws r"^ArgumentError: offset arrays are not supported" vf_g(
        zeros(2), ZeroBasedSINDyVFVec([1.0, 2.0]))
    @test_throws r"^ArgumentError: offset arrays are not supported" vf_g(
        ZeroBasedSINDyVFVec(zeros(2)), [1.0, 2.0])
    @test_throws r"^DimensionMismatch: coefficients has 4 rows, expected 6 for basis with state dimension 2$" SINDyVectorField(
        basis, zeros(4, 2))
    @test_throws r"^ArgumentError: SINDyVectorField requires at least 1 state dimension, got 0$" SINDyVectorField(
        basis, zeros(6, 0))
    @test_throws r"^ArgumentError: SINDyVectorField with a vector of coefficients requires a parametric Chain" SINDyVectorField(
        NestedSymbolicChain(PolynomialLayer(2, 1)), Float64[])

    # Aliasing safety: identical buffers, overlapping views, StateVariable, and parametric Chain.
    let
        b_al = CompoundBasis(polyorder = 1)
        Ξ_al = [0.0 0.0; -0.3 -1.9; 1.7 -0.2]
        vf_al = SINDyVectorField(b_al, Ξ_al)
        y_ref = [1.5, -2.3]
        dy_ref = zeros(2)
        vf_al(dy_ref, y_ref)

        y_same = copy(y_ref)
        vf_al(y_same, y_same)
        @test isapprox(y_same, dy_ref; rtol = 8 * eps(Float64))

        buf = [1.0, 2.0, 3.0]
        dy_ov_ref = zeros(2)
        vf_al(dy_ov_ref, buf[1:2])
        vf_al(view(buf, 2:3), view(buf, 1:2))
        @test isapprox(buf[2:3], dy_ov_ref; rtol = 8 * eps(Float64))

        vf_al32 = SINDyVectorField(b_al, Float32.(Ξ_al))
        sv_ref = StateVariable(zeros(Float32, 2))
        sv_same = StateVariable(Float32[1.5, -2.3])
        vf_al32(sv_ref, sv_same)
        vf_al32(sv_same, sv_same)
        @test isapprox(collect(sv_same), collect(sv_ref); rtol = 8 * eps(Float32))

        # StateVariable aliasing its backing Vector is detected and evaluated safely.
        raw_alias = Float32[1.5, -2.3]
        sv_alias = StateVariable(raw_alias)
        @test SparseIdentification._arrays_might_alias(sv_alias, raw_alias)
        vf_al32(sv_alias, raw_alias)
        @test isapprox(collect(sv_alias), collect(sv_ref); rtol = 8 * eps(Float32))

        # Overlapping views of a StateVariable (and mixed StateVariable/raw backing buffer)
        # are detected and evaluated safely.
        sv_ov_buf = StateVariable(Float32[1.0, 2.0, 3.0])
        dy_sv_ov_ref = zeros(Float32, 2)
        vf_al32(dy_sv_ov_ref, Float32[1.0, 2.0])
        @test SparseIdentification._arrays_might_alias(
            view(sv_ov_buf, 2:3), view(sv_ov_buf, 1:2))
        vf_al32(view(sv_ov_buf, 2:3), view(sv_ov_buf, 1:2))
        @test isapprox(collect(sv_ov_buf)[2:3], dy_sv_ov_ref; rtol = 8 * eps(Float32))

        raw_ov = Float32[1.0, 2.0, 3.0]
        sv_ov_raw = StateVariable(raw_ov)
        @test SparseIdentification._arrays_might_alias(
            view(sv_ov_raw, 2:3), view(raw_ov, 1:2))
        @test SparseIdentification._arrays_might_alias(view(sv_ov_raw, 1:2), raw_ov)
        vf_al32(view(sv_ov_raw, 2:3), view(raw_ov, 1:2))
        @test isapprox(raw_ov[2:3], dy_sv_ov_ref; rtol = 8 * eps(Float32))

        # Reshaped overlapping views sharing a backing buffer are detected via Base.mightalias.
        buf_sh = Float64[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        v_sh1 = vec(view(reshape(buf_sh, 2, 3), :, 1:2))
        v_sh2 = vec(view(reshape(buf_sh, 2, 3), :, 2:3))
        @test SparseIdentification._arrays_might_alias(v_sh1, v_sh2)
        @test SparseIdentification._arrays_might_alias(
            view(reshape(buf_sh, 2, 3), :, 1), view(buf_sh, 1:2))
        vf_al(view(reshape(buf_sh, 2, 3), :, 1), view(buf_sh, 1:2))
        @test isapprox(buf_sh[1:2], dy_ov_ref; rtol = 8 * eps(Float64))

        # Views of index-remapping wrappers (both plain and wrapped in StateVariable) are
        # detected safely when they overlap a view of the backing buffer, even when the
        # wrapper does not specialize Base.dataids (e.g. PermutedDimsArray, Diagonal).
        M_tr = Float64[1.0 2.0; 3.0 4.0]
        sv_M_tr = StateVariable(M_tr)
        @test SparseIdentification._arrays_might_alias(
            vec(view(transpose(sv_M_tr), :, 1:1)), view(M_tr, :, 2))
        @test SparseIdentification._arrays_might_alias(
            vec(view(adjoint(sv_M_tr), :, 1:1)), view(M_tr, :, 2))
        @test SparseIdentification._arrays_might_alias(
            view(PermutedDimsArray(sv_M_tr, (2, 1)), :, 1), view(M_tr, :, 2))
        dy_perm_ref = zeros(2)
        vf_al(dy_perm_ref, Float64[1.0, 2.0])
        M_perm = Float64[1.0 2.0; 3.0 4.0]
        sv_M_perm = StateVariable(M_perm)
        vf_al(view(M_perm, :, 2), view(PermutedDimsArray(sv_M_perm, (2, 1)), :, 1))
        @test isapprox(M_perm[:, 2], dy_perm_ref; rtol = 8 * eps(Float64))

        M_plain = Float64[1.0 2.0; 3.0 4.0]
        @test SparseIdentification._arrays_might_alias(
            view(PermutedDimsArray(M_plain, (2, 1)), :, 1), view(M_plain, :, 2))
        vf_al(view(M_plain, :, 2), view(PermutedDimsArray(M_plain, (2, 1)), :, 1))
        @test isapprox(M_plain[:, 2], dy_perm_ref; rtol = 8 * eps(Float64))

        M_sv_perm = Float64[1.0 2.0; 3.0 4.0]
        P_sv = PermutedDimsArray(M_sv_perm, (2, 1))
        sv_P = StateVariable(P_sv, (P_sv, P_sv), falses(size(P_sv)))
        @test SparseIdentification._arrays_might_alias(
            view(sv_P, :, 1), view(M_sv_perm, :, 2))
        vf_al(view(M_sv_perm, :, 2), view(sv_P, :, 1))
        @test isapprox(M_sv_perm[:, 2], dy_perm_ref; rtol = 8 * eps(Float64))

        v_diag = Float64[1.5, -2.3]
        dy_diag_ref = zeros(2)
        vf_al(dy_diag_ref, Float64[1.5, 0.0])
        @test SparseIdentification._arrays_might_alias(
            view(Diagonal(v_diag), 1:2, 1), view(v_diag, 1:2))
        vf_al(view(v_diag, 1:2), view(Diagonal(v_diag), 1:2, 1))
        @test isapprox(v_diag, dy_diag_ref; rtol = 8 * eps(Float64))

        c_al = NestedSymbolicChain(PolynomialLayer(2, 1), Linear(2, 2))
        vf_c_al = SINDyVectorField(c_al, [-0.3, -1.9, 1.7, -0.2])
        yc = copy(y_ref)
        dyc_ref = zeros(2)
        vf_c_al(dyc_ref, yc)
        vf_c_al(yc, yc)
        @test isapprox(yc, dyc_ref; rtol = 8 * eps(Float64))
    end

    # Defensive copy of coefficients prevents desync between vf(dy, y), vf.coefficients, and equations(vf).
    let
        b_cp = PolynomialBasis(1)
        C_mut = [1.0 0.0; 0.0 1.0]
        vf_cp = SINDyVectorField(b_cp, C_mut)
        eq_before = equations(vf_cp)
        C_mut[1, 1] = 10.0
        @test vf_cp.coefficients[1, 1] == 1.0
        @test isequal(equations(vf_cp), eq_before)
        dy_cp = zeros(2)
        vf_cp(dy_cp, [2.0, 3.0])
        @test dy_cp == [2.0, 3.0]
    end
end

@testset "symbolic_chain(result)" begin
    rng = MersenneTwister(3202)
    x64 = randn(rng, 2, 200)
    A64 = [-0.3 1.7; -1.9 -0.2]
    basis = CompoundBasis(polyorder = 2)

    for T in (Float32, Float64, ComplexF32, ComplexF64)
        R = real(T)
        X = T <: Complex ? Complex{R}.(x64, 0.4 .* randn(rng, 2, 200)) : T.(x64)
        A = T <: Complex ? Complex{R}.(A64, [0.5 -0.2; 0.3 -0.6]) : T.(A64)
        res = identify(SINDyData(X, A * X), SINDy(basis; λ = R(0.05)))
        vf = SINDyVectorField(res)

        chain, ps = symbolic_chain(res)
        @test chain isa Chain
        @test ps isa NetworkParameters
        readout = last(Tuple(chain))
        @test readout isa MaskedAffine
        @test typeof(readout).parameters[3] === false
        @test keys(last(values(ps))) == (:w,)
        @test parameterlength(chain) == nterms(res)

        z = T <: Complex ? T[0.6 - 0.3im, -0.4 + 0.7im] : T[0.6, -0.4]
        dy = zeros(T, 2)
        vf(dy, z)
        y_chain = chain(z, ps)
        @test eltype(y_chain) === T
        @test isapprox(y_chain, dy; rtol = 8 * eps(R), atol = 8 * eps(R))
    end

    # All-zero Ξ produces a MaskedAffine with 0 active weights and zero output.
    res_zero = SINDyResult(SINDy(basis; λ = 0.05), zeros(Float64, nterms(basis, 2), 2))
    chain_z, ps_z = symbolic_chain(res_zero)
    @test chain_z isa Chain
    @test last(Tuple(chain_z)) isa MaskedAffine
    @test parameterlength(chain_z) == 0
    @test isempty(last(values(ps_z)).w)
    @test chain_z([0.7, -0.3], ps_z) == [0.0, 0.0]

    # 0-term basis and 0-row coefficient matrix throw anchored ArgumentError.
    res_empty = SINDyResult(SINDy(TrigonometricBasis(0); λ = 0.05), zeros(Float64, 0, 2))
    @test_throws r"^ArgumentError: symbolic_chain requires a basis with at least one term, got 0 terms$" symbolic_chain(
        res_empty)
    res_empty_poly = SINDyResult(SINDy(PolynomialBasis(1); λ = 0.05), zeros(Float64, 0, 2))
    @test_throws r"^ArgumentError: symbolic_chain requires a basis with at least one term, got 0 terms$" symbolic_chain(
        res_empty_poly)

    # Parameterless Chain validates input_dimension and row count in symbolic_chain.
    ch_dim2 = NestedSymbolicChain(PolynomialLayer(2, 1))
    @test_throws r"^DimensionMismatch: Chain expects input dimension 2, got 3$" symbolic_chain(
        SINDyResult(SINDy(ch_dim2), zeros(2, 3)))
    @test_throws r"^DimensionMismatch: coefficients has 3 rows, expected 2 for Chain$" symbolic_chain(
        SINDyResult(SINDy(ch_dim2), zeros(3, 2)))

    # Parametric Chain validates 1-based indexing, shape, and length in symbolic_chain and equations.
    c_int = NestedSymbolicChain(PolynomialLayer(2, 1; include_constant = false), Linear(2, 2))
    @test_throws r"^ArgumentError: offset arrays are not supported" symbolic_chain(
        SINDyResult(SINDy(c_int), ZeroBasedSINDyVFVec([1.0, 0.0, 2.0, -3.0])))
    @test_throws r"^ArgumentError: offset arrays are not supported" equations(
        SINDyResult(SINDy(c_int), ZeroBasedSINDyVFVec([1.0, 0.0, 2.0, -3.0])))
    @test_throws r"^DimensionMismatch: coefficients has length 2, expected 4$" symbolic_chain(
        SINDyResult(SINDy(c_int), [1.0, 2.0]))
    @test_throws r"^ArgumentError: symbolic_chain for a parametric Chain requires a coefficient vector" symbolic_chain(
        SINDyResult(SINDy(c_int), reshape(Float64[1, 2, 3, 4], 2, 2)))
    @test_throws r"^ArgumentError: equations for a parametric Chain requires a coefficient vector" equations(
        SINDyResult(SINDy(c_int), reshape(Float64[1, 2, 3, 4], 2, 2)))
    @test_throws r"^ArgumentError: symbolic_chain requires a coefficient matrix" symbolic_chain(
        SINDyResult(SINDy(CompoundBasis(polyorder = 1)), Float64[1.0, 2.0, 3.0]))
    @test_throws r"^ArgumentError: equations requires a coefficient matrix" equations(
        SINDyResult(SINDy(CompoundBasis(polyorder = 1)), Float64[1.0, 2.0, 3.0]))

    # Parametric Chain with integer coefficients preserves Int element type in symbolic_chain and equations.
    res_p_int = SINDyResult(SINDy(c_int), Int[1, 0, 2, -3])
    ch_pi, ps_pi = symbolic_chain(res_p_int)
    @test ch_pi === c_int
    @test ps_pi isa NetworkParameters{Int}
    @test ch_pi([5, 7], ps_pi) == [19, -21]
    eqs_pi = equations(res_p_int)
    @test eqs_pi isa Vector{Num}
    @test length(eqs_pi) == 2
end

@testset "GeometricBase.equations for SINDyResult and SINDyVectorField" begin
    rng = MersenneTwister(3203)
    x64 = randn(rng, 2, 200)
    A64 = [-0.3 1.7; 0.0 0.0]
    basis = CompoundBasis(polyorder = 2)
    z_sym = Symbolics.variables(:z, 1:2)

    for T in (Float32, Float64)
        res = identify(SINDyData(T.(x64), T.(A64 * x64)), SINDy(basis; λ = T(0.05)))
        vf = SINDyVectorField(res)

        eqs_res = equations(res)
        eqs_vf = equations(vf)
        @test eqs_res isa Vector{Num}
        @test eqs_vf isa Vector{Num}
        @test length(eqs_res) == 2
        @test isequal(eqs_res, eqs_vf)

        # Second component is all-zero -> exact Num(0), and inactive quadratic terms are omitted.
        @test isequal(eqs_res[2], Num(0))
        @test !occursin("^2", string(eqs_res[1]))

        # Numerical substitution matches SINDyVectorField to 8 * eps(T).
        zv = T[0.8, -0.6]
        dy = zeros(T, 2)
        vf(dy, zv)
        subs = Dict(z_sym[1] => zv[1], z_sym[2] => zv[2])
        eq_vals = [T(Symbolics.value(substitute(e, subs; fold = Val(true))))
                   for e in eqs_res]
        @test isapprox(eq_vals, dy; rtol = 8 * eps(T), atol = 8 * eps(T))
    end

    # ComplexF32 and ComplexF64 equations on both AbstractBasis and parametric Chain.
    for T in (ComplexF32, ComplexF64)
        R = real(T)
        b_c = CompoundBasis(polyorder = 1)
        C_c = T[1+2im 0; 0 3-1im; -0.5+0.25im 0]
        res_c = SINDyResult(SINDy(b_c; λ = R(0.05)), C_c)
        vf_c = SINDyVectorField(res_c)
        eqs_c = equations(res_c)
        @test eqs_c isa Vector{Complex{Num}}
        @test length(eqs_c) == 2
        @test isequal(equations(vf_c), eqs_c)

        ch_c = NestedSymbolicChain(PolynomialLayer(2, 1), Linear(2, 2))
        res_pc = SINDyResult(SINDy(ch_c), T[1 + im, 0, 2, 3 - im])
        eqs_pc = equations(res_pc)
        @test eqs_pc isa Vector{Complex{Num}}
        @test length(eqs_pc) == 2
        @test isequal(equations(SINDyVectorField(res_pc)), eqs_pc)

        # Complex parametric Chain with elementary DictionaryLayer ops (#93).
        ops_c = (exp, exp2, exp10, cis, cispi, sin, cos, tan, sinpi, cospi, sinc,
            sinh, cosh, tanh, log, sqrt, angle)
        n_ops_c = length(ops_c)
        ch_trig = NestedSymbolicChain(
            PolynomialLayer(2, 1), Linear(2, n_ops_c),
            DictionaryLayer(n_ops_c, ops_c),
            Linear(n_ops_c, 2))
        θ_trig = T[Complex{R}(R(0.15) * ((k % 5) - 2) + R(0.11),
                       R(0.09) * ((k % 3) - 1) - R(0.07))
                   for k in 1:parameterlength(ch_trig)]
        res_trig = SINDyResult(SINDy(ch_trig), θ_trig)
        vf_trig = SINDyVectorField(res_trig)
        eqs_trig = equations(res_trig)
        @test eqs_trig isa Vector{Complex{Num}}
        @test length(eqs_trig) == 2
        @test isequal(equations(vf_trig), eqs_trig)
        for zv_c in (R[R(0.7), R(-0.4)], R[R(-0.7), R(0.4)], R[R(-0.3), R(-0.8)])
            dy_c = zeros(T, 2)
            vf_trig(dy_c, zv_c)
            subs_c = Dict(z_sym[1] => zv_c[1], z_sym[2] => zv_c[2])
            eq_vals_c = [T(
                             R(Symbolics.value(substitute(
                                 real(e), subs_c; fold = Val(true)))),
                             R(Symbolics.value(substitute(
                                 imag(e), subs_c; fold = Val(true)))))
                         for e in eqs_trig]
            @test isapprox(eq_vals_c, dy_c; rtol = 8 * eps(R), atol = 8 * eps(R))
        end

        # Complex sqrt across all quadrants, axes, zero, near-real-axis, and extreme scales;
        # log/abs at tiny/huge scales; tan/tanh at large arguments; sinc at zero.
        ch_1d(op) = NestedSymbolicChain(
            PolynomialLayer(1, 1), Linear(1, 1), DictionaryLayer(1, (op,)), Linear(1, 1))
        eps_near = T === ComplexF32 ? R(1.0f-4) : R(1e-8)
        tiny_sc = T === ComplexF32 ? R(1.0f-30) : R(1e-200)
        huge_sc = T === ComplexF32 ? R(1.0f30) : R(1e200)
        for z_in in (
            T(0, 0), T(1, 0), T(-1, 0),
            T(1, eps_near), T(1, -eps_near), T(-1, eps_near), T(-1, -eps_near),
            T(0.3, 0.4), T(0.3, -0.4), T(-0.3, 0.4), T(-0.3, -0.4),
            T(tiny_sc, tiny_sc), T(-tiny_sc, tiny_sc),
            T(huge_sc, huge_sc), T(-huge_sc, -huge_sc)
        )
            res_sq = SINDyResult(SINDy(ch_1d(sqrt)), T[z_in, one(T)])
            vf_sq = SINDyVectorField(res_sq)
            eq_sq = equations(res_sq)[1]
            dy_sq = zeros(T, 1)
            vf_sq(dy_sq, R[one(R)])
            sub1 = Dict(z_sym[1] => one(R))
            val_sq = T(
                R(Symbolics.value(substitute(real(eq_sq), sub1; fold = Val(true)))),
                R(Symbolics.value(substitute(imag(eq_sq), sub1; fold = Val(true)))))
            @test isapprox(val_sq, dy_sq[1]; rtol = 8 * eps(R), atol = zero(R))
        end
        for z_in in (T(tiny_sc, tiny_sc), T(huge_sc, huge_sc))
            res_lg = SINDyResult(SINDy(ch_1d(log)), T[z_in, one(T)])
            vf_lg = SINDyVectorField(res_lg)
            eq_lg = equations(res_lg)[1]
            dy_lg = zeros(T, 1)
            vf_lg(dy_lg, R[one(R)])
            sub1 = Dict(z_sym[1] => one(R))
            val_lg = T(
                R(Symbolics.value(substitute(real(eq_lg), sub1; fold = Val(true)))),
                R(Symbolics.value(substitute(imag(eq_lg), sub1; fold = Val(true)))))
            @test isfinite(val_lg)
            @test isapprox(val_lg, dy_lg[1]; rtol = 8 * eps(R), atol = 8 * eps(R))
        end
        for (op, z_in) in ((tan, T(0.5, 50.0)), (tanh, T(50.0, 0.5)),
            (inv, T(tiny_sc, tiny_sc)), (inv, T(huge_sc, huge_sc)))
            res_op = SINDyResult(SINDy(ch_1d(op)), T[z_in, one(T)])
            vf_op = SINDyVectorField(res_op)
            eq_op = equations(res_op)[1]
            dy_op = zeros(T, 1)
            vf_op(dy_op, R[one(R)])
            sub1 = Dict(z_sym[1] => one(R))
            val_op = T(
                R(Symbolics.value(substitute(real(eq_op), sub1; fold = Val(true)))),
                R(Symbolics.value(substitute(imag(eq_op), sub1; fold = Val(true)))))
            @test isfinite(val_op)
            @test isapprox(val_op, dy_op[1]; rtol = 8 * eps(R), atol = 8 * eps(R))
        end
        # `sinc` at zero evaluates to `1 + 0im` without `0 / 0 = NaN`.
        for (θ_sinc, z_eval) in ((T[zero(T), one(T)], one(R)), (T[one(T), one(T)], zero(R)))
            eq_sinc = equations(SINDyResult(SINDy(ch_1d(sinc)), θ_sinc))[1]
            sub_sinc = Dict(z_sym[1] => z_eval)
            val_sinc = T(
                R(Symbolics.value(substitute(real(eq_sinc), sub_sinc; fold = Val(true)))),
                R(Symbolics.value(substitute(imag(eq_sinc), sub_sinc; fold = Val(true)))))
            @test val_sinc == one(T)
        end
    end

    # Abstract-eltype Number containers holding complex entries return Vector{Complex{Num}}.
    eqs_num_c = equations(SINDyResult(
        SINDy(CompoundBasis(polyorder = 1)), Number[1.0 + 2.0im 0.0; 0.0 3.0; 0.0 0.0]))
    @test eqs_num_c isa Vector{Complex{Num}}
    @test length(eqs_num_c) == 2
    @test isequal(eqs_num_c[1], Complex{Num}(1.0, 2.0))
    @test isequal(eqs_num_c[2], Complex{Num}(3.0 * z_sym[1], 0))

    ch_nc = NestedSymbolicChain(PolynomialLayer(2, 1), Linear(2, 2))
    eqs_pnc = equations(SINDyResult(SINDy(ch_nc), Number[1 + im, 0, 2, 3 - im]))
    @test eqs_pnc isa Vector{Complex{Num}}
    @test length(eqs_pnc) == 2

    # Empty abstract Complex containers select Complex{Num} even when _element_type is Union{}.
    eqs_empty_c = equations(SINDyResult(
        SINDy(TrigonometricBasis(0)), Matrix{Complex}(undef, 0, 2)))
    @test eqs_empty_c isa Vector{Complex{Num}}
    @test length(eqs_empty_c) == 2
    @test all(e -> isequal(e, Complex{Num}(0, 0)), eqs_empty_c)

    # Heterogeneous abstract-eltype containers whose promoted type is not <: Complex still
    # select Complex{Num} when any entry is Complex.
    struct _EqsHeterogeneousNum <: Number
        v::Float64
    end
    Base.iszero(a::_EqsHeterogeneousNum) = iszero(a.v)
    Base.:*(a::_EqsHeterogeneousNum, b::Num) = a.v * b
    C_het_c = Number[1.0 + 2.0im 0.0; 0.0 _EqsHeterogeneousNum(3.0); 0.0 0.0]
    @test !(SparseIdentification._element_type(C_het_c) <: Complex)
    eqs_het_c = equations(SINDyResult(SINDy(CompoundBasis(polyorder = 1)), C_het_c))
    @test eqs_het_c isa Vector{Complex{Num}}
    @test length(eqs_het_c) == 2
    @test isequal(eqs_het_c[1], Complex{Num}(1.0, 2.0))
    @test isequal(eqs_het_c[2], Complex{Num}(3.0 * z_sym[1], 0))
end

@testset "Parametric Chain SINDy unit checks" begin
    # Case A with distractor: VariableProjection and sequential thresholding.
    chain_a = NestedSymbolicChain(
        PolynomialLayer(1, 1), Linear(1, 3), DictionaryLayer(3, (exp, sin, cos)), Linear(3, 1))
    x1 = reshape(collect(range(-1.5, 1.5; length = 50)), 1, :)
    dx1 = 2.5 .* exp.(-0.7 .* x1) .- 1.3 .* sin.(1.8 .* x1)
    res_a = identify(SINDyData(x1, dx1), SINDy(chain_a; λ = 0.1, nloops = 5);
        initial_params = [-0.5, 1.5, 0.9, 0.0, 0.0, 0.0])
    θ_a = parameters(res_a)
    @test isapprox(θ_a[1], -0.7; atol = 1e-8)
    @test isapprox(θ_a[2], 1.8; atol = 1e-8)
    @test isapprox(θ_a[4], 2.5; atol = 1e-8)
    @test isapprox(θ_a[5], -1.3; atol = 1e-8)
    @test θ_a[6] === 0.0

    # BigFloat Case-A VariableProjection with SVDFactorization() (#102).
    x1_bf = reshape(BigFloat.(collect(range(-1.5, 1.5; length = 50))), 1, :)
    dx1_bf = BigFloat(2.5) .* exp.(BigFloat(-0.7) .* x1_bf) .-
             BigFloat(1.3) .* sin.(BigFloat(1.8) .* x1_bf)
    res_bf = identify(
        SINDyData(x1_bf, dx1_bf), SINDy(chain_a; λ = BigFloat(0.1), nloops = 5);
        initial_params = BigFloat[-0.5, 1.5, 0.9, 0.0, 0.0, 0.0])
    θ_bf = parameters(res_bf)
    @test eltype(θ_bf) === BigFloat
    @test isapprox(θ_bf[1], BigFloat(-0.7); atol = BigFloat(1e-60))
    @test isapprox(θ_bf[2], BigFloat(1.8); atol = BigFloat(1e-60))
    @test isapprox(θ_bf[4], BigFloat(2.5); atol = BigFloat(1e-60))
    @test isapprox(θ_bf[5], BigFloat(-1.3); atol = BigFloat(1e-60))
    @test θ_bf[6] == zero(BigFloat)

    # Case C (empty linear partition).
    chain_c = NestedSymbolicChain(
        PolynomialLayer(1, 1), Linear(1, 1), DictionaryLayer(1, (sin,)))
    res_c = identify(SINDyData(x1, sin.(1.7 .* x1)), SINDy(chain_c; λ = 0.05);
        initial_params = [1.4])
    @test isapprox(parameters(res_c)[1], 1.7; atol = 1e-8)

    # Guards: linear solver, constraints, normalize_columns, initial_params, STALLED.
    data_1d = SINDyData(x1, dx1)
    @test_throws r"^ArgumentError: parametric Chain with nonlinear parameters requires a nonlinear solver" identify(
        data_1d, SINDy(chain_a; λ = 0.05); solver = JuliaLeastSquare())
    @test_throws r"^ArgumentError: constraints are not supported for parametric Chain with nonlinear parameters$" identify(
        data_1d, SINDy(chain_a; λ = 0.05); constraints = exclude(6, 1))
    @test_throws r"^ArgumentError: normalize_columns = true is not supported for parametric Chain with nonlinear parameters$" identify(
        data_1d, SINDy(chain_a; λ = 0.05, normalize_columns = true);
        initial_params = [-0.5, 1.5, 0.9, 0.0, 0.0, 0.0])
    @test_throws r"^ArgumentError: normalize_columns = true is not supported for parametric Chain with nonlinear parameters$" identify(
        SINDyData(x1, sin.(1.7 .* x1)),
        SINDy(chain_c; λ = 0.05, normalize_columns = true); initial_params = [1.4])
    @test_throws r"^ArgumentError: initial_params contains non-finite values$" identify(
        data_1d, SINDy(chain_a; λ = 0.05);
        initial_params = [NaN, 1.0, 1.0, 0.0, 0.0, 0.0])
    @test_throws r"^ArgumentError: initial_params contains non-finite values$" identify(
        data_1d, SINDy(chain_a; λ = 0.05);
        initial_params = Any["bad", 1.0, 1.0, 0.0, 0.0, 0.0])
    @test_throws r"^ArgumentError: initial_params overflows to non-finite values when converted to Float32$" identify(
        SINDyData(Float32.(x1), Float32.(dx1)), SINDy(chain_a; λ = 0.05f0);
        initial_params = [1e300, 1.0, 1.0, 0.0, 0.0, 0.0])
    @test_throws r"^ArgumentError: initial_params contains complex values for a real-valued \(Float64\) problem$" identify(
        data_1d, SINDy(chain_a; λ = 0.05);
        initial_params = ComplexF64[-0.5 + 1im, 1.5, 0.9, 0.0, 0.0, 0.0])

    # Case B non-finite design matrix rejected.
    x_sing = copy(x1)
    x_sing[1, 5] = 0.0
    c_sing = NestedSymbolicChain(DictionaryLayer(1, (u -> inv(u),)), Linear(1, 1))
    @test_throws r"^ArgumentError: parametric Chain design matrix contains non-finite values$" identify(
        SINDyData(x_sing, dx1), SINDy(c_sing; λ = 0.0))

    # Tiny-signal STALLED must throw ErrorException rather than accept fnorm > data_scale.
    f_tiny!(r, x, _) = (
        r[1] = x[1]^2 + 2.0f-6; r[2] = x[2]^2 + 2.0f-6; r[3] = x[1] * x[2]; r)
    ls_tiny = LeastSquaresProblem(f_tiny!, 3)
    s_nls = NonlinearLeastSquaresSolver()
    _, st_tiny = solve(
        ls_tiny, Float32[0.0, 0.0], s_nls.method, nothing; options = s_nls.options)
    @test st_tiny.code == STALLED
    @test_throws r"^NonlinearLeastSquaresSolver did not converge: code = STALLED" SparseIdentification._solve_parametric_step(
        ls_tiny, Float32[0.0, 0.0], s_nls, 1.0f-6)
end

@testset "Empty abstract-eltype SINDy preserves constraint and ridge precision" begin
    Θ_empty = Matrix{Real}(undef, 0, 3)
    ẋ_empty = Matrix{Real}(undef, 2, 0)
    c_f32 = fixed(3, 1 => 1.5f0)
    m_def = SINDy(CompoundBasis(polyorder = 1); λ = 0.05)

    # Single LinearConstraints{Float32} determines working precision Float32 instead of Float64.
    @test SparseIdentification._sindy_work_type(Θ_empty, ẋ_empty, 0.0, c_f32) === Float32
    Ξ_c = SparseIdentification.sparsify(
        m_def, Θ_empty, ẋ_empty, JuliaLeastSquare(); constraints = c_f32)
    @test Ξ_c isa Matrix{Float32}
    @test size(Ξ_c) == (3, 2)
    @test Ξ_c[1, 1] == 1.5f0 && Ξ_c[1, 2] == 1.5f0

    # Per-component constraint vector with Float32 entry also preserves Float32.
    c_vec = Union{Nothing, LinearConstraints}[nothing, c_f32]
    @test SparseIdentification._sindy_work_type(Θ_empty, ẋ_empty, 0.0, c_vec) === Float32
    Ξ_v = SparseIdentification.sparsify(
        m_def, Θ_empty, ẋ_empty, JuliaLeastSquare(); constraints = c_vec)
    @test Ξ_v isa Matrix{Float32}
    @test size(Ξ_v) == (3, 2)
    @test Ξ_v[1, 2] == 1.5f0

    # Nonzero Float32 ridge penalty γ on empty abstract operands preserves Float32.
    @test SparseIdentification._sindy_work_type(Θ_empty, ẋ_empty, 0.1f0, nothing) ===
          Float32
    Ξ_g = SparseIdentification.sparsify(
        SINDy(CompoundBasis(polyorder = 1); λ = 0.05f0, γ = 0.1f0),
        Θ_empty, ẋ_empty, JuliaLeastSquare())
    @test Ξ_g isa Matrix{Float32}
    @test size(Ξ_g) == (3, 2)

    # Without Float32 constraints or ridge, empty abstract operands default to Float64.
    @test SparseIdentification._sindy_work_type(Θ_empty, ẋ_empty, 0.0, nothing) === Float64
    @test SparseIdentification._sindy_work_type(
        Θ_empty, ẋ_empty, 0.0, exclude(3, 1)) === Float64
end
