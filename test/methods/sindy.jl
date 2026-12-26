using Random
using SparseIdentification
using Test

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
