using AbstractNeuralNetworks: AbstractNeuralNetworks, Chain, DictionaryLayer, FixedLinear,
                              NestedSymbolicChain, PolynomialLayer
using GeometricBase: StateVariable
using Random
using SparseIdentification
using Symbolics
using Test

Random.seed!(1234)

struct ZeroBasedBasisArray{T, N, A <: AbstractArray{T, N}} <: AbstractArray{T, N}
    parent::A
end
Base.size(a::ZeroBasedBasisArray) = size(a.parent)
Base.axes(a::ZeroBasedBasisArray) = map(n -> 0:(n - 1), size(a.parent))
function Base.getindex(a::ZeroBasedBasisArray{T, N}, I::Vararg{Int, N}) where {T, N}
    a.parent[(I .+ 1)...]
end

struct OneBasedVectorWrapper{T, V <: AbstractVector{T}} <: AbstractVector{T}
    parent::V
end
Base.size(a::OneBasedVectorWrapper) = size(a.parent)
Base.IndexStyle(::Type{<:OneBasedVectorWrapper}) = IndexLinear()
Base.getindex(a::OneBasedVectorWrapper, i::Int) = a.parent[i]

@testset "Polynomial basis" begin
    # Two degrees of freedom, degrees 0 through 3: 1 + 2 + 3 + 4 = 10 terms.
    basis = CompoundBasis(polyorder = 3, trigonometric = 0)
    x = randn(2, 7)
    Θ = evaluate(x, basis)

    @test size(Θ) == (7, 10)

    # Degree 0 is the constant column, degree 1 reproduces the state.
    @test all(Θ[:, 1] .== 1)
    @test Θ[:, 2] ≈ x[1, :]
    @test Θ[:, 3] ≈ x[2, :]

    # Degree 2 is q₁², q₁q₂, q₂² in that order.
    @test Θ[:, 4] ≈ x[1, :] .^ 2
    @test Θ[:, 5] ≈ x[1, :] .* x[2, :]
    @test Θ[:, 6] ≈ x[2, :] .^ 2
end

@testset "Trigonometric basis" begin
    # `evaluate` returns a matrix, and reads `data` in the same orientation for every basis:
    # one row per snapshot, one column per candidate function.
    basis = TrigonometricBasis(2)
    x = randn(2, 5)
    Θ = evaluate(x, basis)

    # 2 wavenumbers × {sin, cos} × 2 degrees of freedom
    @test size(Θ) == (5, 8)

    @test Θ[:, 1] ≈ sin.(x[1, :])
    @test Θ[:, 2] ≈ sin.(x[2, :])
    @test Θ[:, 3] ≈ cos.(x[1, :])
    @test Θ[:, 4] ≈ cos.(x[2, :])
    @test Θ[:, 5] ≈ sin.(2 .* x[1, :])
    @test Θ[:, 7] ≈ cos.(2 .* x[1, :])
end

@testset "Compound basis" begin
    # A compound basis mixes the two, which needs both to agree on the orientation.
    basis = CompoundBasis(polyorder = 2, trigonometric = 1)
    x = randn(2, 6)
    Θ = evaluate(x, basis)

    # 1 + 2 + 3 polynomial terms, then 1 wavenumber × {sin, cos} × 2 dof
    @test size(Θ) == (6, 10)
    @test all(isfinite, Θ)
end

@testset "Absent helper bindings and global evaluator cache" begin
    @test !isdefined(SparseIdentification, :calculate_nparams)
    @test !isdefined(SparseIdentification, :hamiltonian_poly)
    @test !isdefined(SparseIdentification, :EVALUATOR_CACHE)
    @test !isdefined(SparseIdentification, :EVALUATOR_CACHE_LOCK)
    @test !isdefined(SparseIdentification, :hamilGrad_func_builder)
end

@testset "PolynomialBasis monomial ordering and NaN isolation" begin
    z = Symbolics.variables(:z, 1:2)

    @test isequal(basis_functions(PolynomialBasis(0), z), [Num(1)])
    @test isequal(basis_functions(PolynomialBasis(1), z), [z[1], z[2]])
    @test isequal(basis_functions(PolynomialBasis(2), z), [z[1]^2, z[1] * z[2], z[2]^2])
    @test isequal(basis_functions(PolynomialBasis(3), z),
        [z[1]^3, z[1]^2 * z[2], z[1] * z[2]^2, z[2]^3])

    for p in 0:3
        @test nterms(PolynomialBasis(p), 2) == binomial(2 + p - 1, p)
    end

    # Degree-0 constant is isolated from NaN/Inf (`one(NaN) === 1.0`), and higher-degree
    # monomials only touch variables with positive exponents.
    for T in (Float32, Float64)
        for bad in (T(NaN), T(Inf), -T(Inf))
            x_bad = T[bad, T(2.0)]
            Θ0 = evaluate(x_bad, PolynomialBasis(0))
            @test eltype(Θ0) === T
            @test Θ0[1, 1] === one(T)

            Θ2 = evaluate(x_bad, PolynomialBasis(2))
            @test eltype(Θ2) === T
            @test !isfinite(Θ2[1, 1])
            @test !isfinite(Θ2[1, 2])
            @test Θ2[1, 3] === T(4.0)

            Θc = evaluate(x_bad, CompoundBasis(polyorder = 2))
            @test eltype(Θc) === T
            @test Θc[1, 1] === one(T)
            @test !isfinite(Θc[1, 2])
            @test Θc[1, 3] === T(2.0)
            @test !isfinite(Θc[1, 4])
            @test !isfinite(Θc[1, 5])
            @test Θc[1, 6] === T(4.0)
        end
    end
end

@testset "Basis precision preservation" begin
    x64 = randn(2, 7)
    basis = CompoundBasis(polyorder = 2, trigonometric = 1)
    for T in (Float32, Float64)
        Θ = evaluate(T.(x64), basis)
        @test eltype(Θ) === T
        @test size(Θ) == (7, 10)
        @test all(isfinite, Θ)
    end
end

@testset "Layer-backed evaluate inference, symbolic agreement, and hostile inputs" begin
    rng = MersenneTwister(2101)
    x_raw = 0.5 .+ rand(rng, 2, 5)
    xi_raw = 0.4 .+ rand(rng, 2, 5)
    z = Symbolics.variables(:z, 1:2)

    for T in (Float32, Float64, ComplexF32, ComplexF64)
        R = real(T)
        X = T <: Complex ? Complex{R}.(x_raw, xi_raw) : T.(x_raw)
        xv = X[:, 1]
        xvecs = [X[:, j] for j in axes(X, 2)]

        exp_rate = T <: Union{Float32, ComplexF32} ? R(-0.7) : R(-0.6)
        bases_list = (
            PolynomialBasis(0),
            PolynomialBasis(1),
            PolynomialBasis(2),
            TrigonometricBasis(2),
            ExponentialBasis(; rates = (exp_rate,)),
            LogarithmicBasis(),
            RationalBasis(; powers = (1, 2)),
            CompoundBasis(polyorder = 2, trigonometric = 1)
        )

        for b in bases_list
            n_b = @inferred nterms(b, 2)
            Θ_mat = @inferred evaluate(X, b)
            Θ_vec = @inferred evaluate(xv, b)
            Θ_vov = @inferred evaluate(xvecs, b)

            @test size(Θ_mat) == (5, n_b)
            @test size(Θ_vec) == (1, n_b)
            @test Θ_vov == Θ_mat
            @test vec(Θ_vec) == Θ_mat[1, :]
            if T <: Real
                @test evaluate(StateVariable(xv), b) == Θ_vec
            end

            # Match symbolic `basis_functions` to `8 * eps(real(T))`.
            φ = basis_functions(b, z)
            if T <: Real
                for j in axes(X, 2)
                    subs = Dict(z[1] => X[1, j], z[2] => X[2, j])
                    expected = [Symbolics.value(Symbolics.substitute(
                                    expr, subs; fold = Val(true))) for expr in φ]
                    @test isapprox(Θ_mat[j, :], expected; rtol = 8 * eps(R), atol = 8 *
                                                                                    eps(R))
                end
            else
                # Compare complex evaluation against compiled symbolic expressions.
                f_sym = Symbolics.build_function(φ, z; expression = Val(false))[1]
                for j in axes(X, 2)
                    expected = f_sym(X[:, j])
                    @test isapprox(Θ_mat[j, :], expected; rtol = 8 * eps(R), atol = 8 *
                                                                                    eps(R))
                end
            end
        end
    end

    # Int and Bool inputs evaluate cleanly.
    X_int = Int[1 2; 3 4]
    @test eltype(evaluate(X_int, PolynomialBasis(2))) === Int
    @test evaluate(X_int, PolynomialBasis(2)) == Int[1 3 9; 4 8 16]
    @test eltype(evaluate(X_int, RationalBasis(; powers = (1,)))) === Float64
    @test evaluate(X_int, RationalBasis(; powers = (1,))) ≈ [1.0 1 / 3; 0.5 0.25]

    X_bool = Bool[true false; true true]
    @test eltype(evaluate(X_bool, PolynomialBasis(1))) === Bool
    @test eltype(evaluate(X_bool, TrigonometricBasis(1))) === Float64

    # Non-power-of-2 scales at 1e±8 in Float32 and Float64.
    for T in (Float32, Float64)
        for k in (-8, 8)
            s = T(3.7) * T(10)^k
            Xs = s .* T[1.2 -0.8; 0.6 1.5]
            Θ_lin = evaluate(Xs, PolynomialBasis(1))
            @test eltype(Θ_lin) === T
            @test Θ_lin == transpose(Xs)
            Θ_rat = evaluate(Xs, RationalBasis(; powers = (1,)))
            @test eltype(Θ_rat) === T
            @test all(isfinite, Θ_rat)
            @test isapprox(Θ_rat, inv.(abs.(transpose(Xs))); rtol = 8 * eps(T))
        end
    end

    # Matrix{Real} and heterogeneous Matrix{Number} promote across ALL columns (#76).
    M_real = Matrix{Real}(undef, 2, 2)
    M_real[:, 1] = Float32[1.5f0, 2.5f0]
    M_real[:, 2] = Float64[1.0 + 1e-12, 2.0 + 1e-12]
    Θ_real = evaluate(M_real, PolynomialBasis(1))
    @test eltype(Θ_real) === Float64
    @test Θ_real[2, 1] === 1.0 + 1e-12
    @test Θ_real[2, 2] === 2.0 + 1e-12

    M_num = Matrix{Number}(undef, 2, 3)
    M_num[:, 1] = Float32[1.0f0, 2.0f0]
    M_num[:, 2] = ComplexF32[1.0f0 + 2.0f0im, 3.0f0 - 4.0f0im]
    M_num[:, 3] = Float64[1.0 + 1e-12, 2.0 + 1e-12]
    Θ_num = evaluate(M_num, PolynomialBasis(2))
    @test eltype(Θ_num) === ComplexF64
    @test Θ_num[1, :] == ComplexF64[1.0, 2.0, 4.0]
    @test Θ_num[2, 1] ≈ (1.0 + 2.0im)^2
    @test Θ_num[2, 2] ≈ (1.0 + 2.0im) * (3.0 - 4.0im)
    @test Θ_num[2, 3] ≈ (3.0 - 4.0im)^2
    @test Θ_num[3, 1] === ComplexF64((1.0 + 1e-12)^2, 0.0)
    @test Θ_num[3, 2] === ComplexF64((1.0 + 1e-12) * (2.0 + 1e-12), 0.0)
    @test Θ_num[3, 3] === ComplexF64((2.0 + 1e-12)^2, 0.0)

    Θ_num_cmp = evaluate(M_num, CompoundBasis(polyorder = 1))
    @test eltype(Θ_num_cmp) === ComplexF64
    @test Θ_num_cmp[3, 2] === ComplexF64(1.0 + 1e-12, 0.0)

    V_num = Vector{Vector{Number}}([
        Number[1.0f0, 2.0f0],
        Number[1.0f0 + 2.0f0im, 3.0f0 - 4.0f0im],
        Number[1.0 + 1e-12, 2.0 + 1e-12]
    ])
    Θ_vnum = evaluate(V_num, PolynomialBasis(2))
    @test eltype(Θ_vnum) === ComplexF64
    @test Θ_vnum == Θ_num
end

@testset "Zero-term bases" begin
    z = Symbolics.variables(:z, 1:2)
    zero_bases = (
        TrigonometricBasis(0),
        ExponentialBasis(; rates = ()),
        RationalBasis(; powers = ()),
        CompoundBasis(())
    )

    for b in zero_bases
        @test isempty(basis_functions(b, z))
        @test basis_functions(b, z) isa Vector{Num}
        @test nterms(b, 2) == 0

        for T in (Float32, Float64)
            X = T[1.0 2.0 3.0; 4.0 5.0 6.0]
            Θ_m = @inferred evaluate(X, b)
            @test eltype(Θ_m) === T
            @test size(Θ_m) == (3, 0)

            Θ_v = @inferred evaluate(X[:, 1], b)
            @test eltype(Θ_v) === T
            @test size(Θ_v) == (1, 0)

            Θ_vov = @inferred evaluate([X[:, j] for j in 1:3], b)
            @test eltype(Θ_vov) === T
            @test size(Θ_vov) == (3, 0)
        end
    end

    # CompoundBasis containing a 0-term child skips it cleanly.
    c1 = CompoundBasis(PolynomialBasis(1), TrigonometricBasis(0))
    c2 = CompoundBasis(TrigonometricBasis(0), PolynomialBasis(1))
    for T in (Float32, Float64)
        X = T[1.0 2.0; 3.0 4.0]
        ref = evaluate(X, PolynomialBasis(1))
        @test evaluate(X, c1) == ref
        @test evaluate(X, c2) == ref
        @test eltype(evaluate(X, c1)) === T
        @test eltype(evaluate(X, c2)) === T
    end
end

@testset "evaluate invalid-input guards" begin
    basis = PolynomialBasis(1)

    # Empty snapshot sets.
    @test_throws r"^ArgumentError: cannot evaluate a basis on an empty data set$" evaluate(
        Matrix{Float64}(undef, 2, 0), basis)
    @test_throws r"^ArgumentError: cannot evaluate a basis on an empty data set$" evaluate(
        Vector{Float64}[], basis)

    # 0-dimensional states.
    @test_throws r"^ArgumentError: cannot evaluate a basis on 0-dimensional states$" evaluate(
        Matrix{Float64}(undef, 0, 3), basis)
    @test_throws r"^ArgumentError: cannot evaluate a basis on 0-dimensional states$" evaluate(
        Float64[], basis)
    @test_throws r"^ArgumentError: cannot evaluate a basis on 0-dimensional states$" evaluate(
        [Float64[], Float64[]], basis)

    # Mismatched snapshot dimensions.
    @test_throws r"^DimensionMismatch: snapshot 2 has length 3, expected 2$" evaluate(
        [[1.0, 2.0], [1.0, 2.0, 3.0]], basis)

    # Offset arrays are rejected.
    @test_throws r"^ArgumentError: offset arrays are not supported" evaluate(
        ZeroBasedBasisArray([1.0 2.0; 3.0 4.0]), basis)
    @test_throws r"^ArgumentError: offset arrays are not supported" evaluate(
        ZeroBasedBasisArray([1.0, 2.0]), basis)
    @test_throws r"^ArgumentError: offset arrays are not supported" evaluate(
        ZeroBasedBasisArray([[1.0, 2.0], [3.0, 4.0]]), basis)
    @test_throws r"^ArgumentError: offset arrays are not supported" evaluate(
        [ZeroBasedBasisArray([1.0, 2.0])], basis)
end

@testset "Basis constructor validation" begin
    @test_throws r"^ArgumentError: polynomial degree p must be ≥ 0, got -1$" PolynomialBasis(-1)
    @test_throws r"^ArgumentError: polynomial degree p must be ≥ 0, got -1$" PolynomialBasis(
        Int32(-1))
    @test_throws r"^ArgumentError: polynomial degree p must not be Bool, got true$" PolynomialBasis(
        true)
    @test_throws r"^ArgumentError: polynomial degree p must not be Bool, got false$" PolynomialBasis(
        false)
    @test PolynomialBasis(Int32(2)) == PolynomialBasis(2)
    @test nterms(PolynomialBasis(0), 2) == 1

    @test_throws r"^ArgumentError: trigonometric order n must be ≥ 0, got -1$" TrigonometricBasis(-1)
    @test_throws r"^ArgumentError: trigonometric order n must be ≥ 0, got -1$" TrigonometricBasis(
        -1, Differences(1:2))
    @test nterms(TrigonometricBasis(0), 2) == 0

    @test_throws r"^ArgumentError: polyorder must be ≥ 0, got -1$" CompoundBasis(polyorder = -1)
    @test_throws r"^ArgumentError: trigonometric must be ≥ 0, got -1$" CompoundBasis(trigonometric = -1)
    @test nterms(CompoundBasis(polyorder = 0, trigonometric = 0), 2) == 1
end

@testset "Differences sign, unrelated NaN isolation, and Chain guards" begin
    # Consecutive Differences sign: z[i+1] - z[i].
    x_asym = [1.0, 4.0, 2.0]
    b_consec = ExponentialBasis(Differences(1:3; consecutive = true); rates = (1.0,))
    Θ_consec = evaluate(x_asym, b_consec)
    @test isapprox(vec(Θ_consec), [exp(3.0), exp(-2.0)]; rtol = 8 * eps(Float64))

    # All-pairs Differences sign: z[i] - z[j] for i > j.
    b_pairs = ExponentialBasis(Differences(1:3; consecutive = false); rates = (1.0,))
    Θ_pairs = evaluate(x_asym, b_pairs)
    @test isapprox(vec(Θ_pairs), [exp(3.0), exp(1.0), exp(-2.0)]; rtol = 8 * eps(Float64))

    # Unrelated non-finite components do not poison Differences outputs.
    for T in (Float32, Float64)
        for bad in (T(NaN), T(Inf), -T(Inf))
            z_bad = T[1.0, 3.0, bad]
            y_log = evaluate(reshape(z_bad, :, 1), LogarithmicBasis(Differences(1:2)))
            @test eltype(y_log) === T
            @test isfinite(y_log[1, 1]) &&
                  isapprox(y_log[1, 1], log(T(2)); rtol = 8 * eps(T))
            y_exp = evaluate(z_bad, ExponentialBasis(Differences(1:2); rates = (one(T),)))
            @test eltype(y_exp) === T
            @test isfinite(y_exp[1, 1]) &&
                  isapprox(y_exp[1, 1], exp(T(2)); rtol = 8 * eps(T))
            y_sv = evaluate(StateVariable(z_bad), LogarithmicBasis(Differences(1:2)))
            @test eltype(y_sv) === T
            @test isfinite(y_sv[1, 1]) && isapprox(y_sv[1, 1], log(T(2)); rtol = 8 * eps(T))

            # Non-strided SubArray and custom non-strided AbstractVector wrapper isolate NaN/Inf.
            v_fancy = view(z_bad, [1, 2, 3])
            @test SparseIdentification._snapshot(v_fancy) isa Vector
            @test SparseIdentification._snapshot(view(z_bad, 1:3)) === view(z_bad, 1:3)

            y_fancy_log = evaluate(v_fancy, LogarithmicBasis(Differences(1:2)))
            @test eltype(y_fancy_log) === T
            @test isfinite(y_fancy_log[1, 1]) &&
                  isapprox(y_fancy_log[1, 1], log(T(2)); rtol = 8 * eps(T))

            y_fancy_exp = evaluate(v_fancy, ExponentialBasis(Differences(1:2); rates = (one(T),)))
            @test eltype(y_fancy_exp) === T
            @test isfinite(y_fancy_exp[1, 1]) &&
                  isapprox(y_fancy_exp[1, 1], exp(T(2)); rtol = 8 * eps(T))

            y_fancy_vov = evaluate([v_fancy], LogarithmicBasis(Differences(1:2)))
            @test eltype(y_fancy_vov) === T
            @test isfinite(y_fancy_vov[1, 1]) &&
                  isapprox(y_fancy_vov[1, 1], log(T(2)); rtol = 8 * eps(T))

            w_bad = OneBasedVectorWrapper(z_bad)
            y_wrap_log = evaluate(w_bad, LogarithmicBasis(Differences(1:2)))
            @test eltype(y_wrap_log) === T
            @test isfinite(y_wrap_log[1, 1]) &&
                  isapprox(y_wrap_log[1, 1], log(T(2)); rtol = 8 * eps(T))

            # Direct FixedLinear(_DifferenceMatrix) on non-strided SubArray and view(StateVariable).
            D3 = SparseIdentification._difference_matrix(Differences(1:2), 3)
            fl = FixedLinear(D3)
            d_fancy = fl(v_fancy, NamedTuple())
            @test eltype(d_fancy) === T
            @test isfinite(d_fancy[1]) && isapprox(d_fancy[1], T(2); rtol = 8 * eps(T))

            d_sv_view = fl(view(StateVariable(z_bad), 1:3), NamedTuple())
            @test eltype(d_sv_view) === T
            @test isfinite(d_sv_view[1]) && isapprox(d_sv_view[1], T(2); rtol = 8 * eps(T))
        end

        # Non-power-of-2 scale probes for FixedLinear(_DifferenceMatrix) on non-strided SubArrays.
        D3 = SparseIdentification._difference_matrix(Differences(1:2), 3)
        fl = FixedLinear(D3)
        for z_scaled in (T[1.3e-8, 3.7e-8, NaN], T[1.3e8, 3.7e8, NaN])
            v_sc = view(z_scaled, [1, 2, 3])
            d_sc = fl(v_sc, NamedTuple())
            @test eltype(d_sc) === T
            @test isfinite(d_sc[1]) &&
                  isapprox(d_sc[1], z_scaled[2] - z_scaled[1]; rtol = 8 * eps(T))
        end
    end

    # ComplexF32 and ComplexF64 FixedLinear(_DifferenceMatrix) on non-strided SubArrays with NaN/Inf.
    for T in (ComplexF32, ComplexF64)
        R = real(T)
        D3 = SparseIdentification._difference_matrix(Differences(1:2), 3)
        fl = FixedLinear(D3)
        for bad in (Complex{R}(NaN, zero(R)), Complex{R}(Inf, zero(R)), Complex{R}(-Inf, zero(R)))
            z_bad = T[Complex{R}(1.3, -0.5), Complex{R}(3.7, 1.25), bad]
            v_fancy = view(z_bad, [1, 2, 3])
            d_c = fl(v_fancy, NamedTuple())
            @test eltype(d_c) === T
            @test isfinite(d_c[1]) &&
                  isapprox(d_c[1], z_bad[2] - z_bad[1]; rtol = 8 * eps(R))
        end
    end

    # Unsigned integer promotion in _DifferenceMatrix (matches Matrix{Int} * x, no wrap).
    D2 = SparseIdentification._difference_matrix(Differences(1:2), 2)
    du = D2 * UInt8[3, 1]
    @test eltype(du) === Int
    @test du == Int[-2]

    D3_u = SparseIdentification._difference_matrix(Differences(1:2), 3)
    du_fancy = FixedLinear(D3_u)(view(UInt8[3, 1, 0], [1, 2, 3]), NamedTuple())
    @test eltype(du_fancy) === Int
    @test du_fancy == Int[-2]

    # Abstract-eltype rates and powers containers promote from actual elements without narrowing.
    y_exp = evaluate(Float32[1.0f0; 1.0f0;;], ExponentialBasis(; rates = Any[1.0f0, 100.0]))
    @test eltype(y_exp) === Float64
    @test all(isfinite, y_exp)
    @test isapprox(y_exp[1, 3], exp(100.0); rtol = 8 * eps(Float64))

    y_prec = evaluate(Float32[1.0f0;;], ExponentialBasis(;
        rates = Real[1.0f0, 1.0 + 1e-12]))
    @test eltype(y_prec) === Float64
    @test isapprox(y_prec[1, 2], exp(1.0 + 1e-12); rtol = 8 * eps(Float64))

    y_cplx = evaluate(Float32[1.0f0;;], ExponentialBasis(;
        rates = Number[1.0f0, 1.0 + 2.0im]))
    @test eltype(y_cplx) === ComplexF64
    @test isapprox(y_cplx[1, 2], exp(1.0 + 2.0im); rtol = 8 * eps(Float64))

    y_rat = evaluate(Float32[2.0f0;;], RationalBasis(; powers = Any[1, 1.0 + 1e-12]))
    @test eltype(y_rat) === Float64
    @test isapprox(y_rat[1, 2], 2.0^(-(1.0 + 1e-12)); rtol = 8 * eps(Float64))

    y_empty_any = evaluate(Float32[1.0f0;;], ExponentialBasis(; rates = Any[]))
    @test eltype(y_empty_any) === Float32
    @test size(y_empty_any) == (1, 0)

    # RationalBasis with typemin across all five BitSigned types avoids signed negation wrap,
    # and BigInt powers do not call typemin(BigInt).
    z1 = Symbolics.variables(:z, 1:1)
    for IT in (Int8, Int16, Int32, Int64, Int128)
        p_min = typemin(IT)
        b_min = RationalBasis(; powers = (p_min,))
        bf_min = basis_functions(b_min, z1)
        @test isequal(bf_min, [abs(z1[1])^(-widen(p_min))])

        y_one = evaluate(Float64[1.0], b_min)
        @test eltype(y_one) === Float64
        @test y_one[1, 1] === 1.0

        y_pair = evaluate(Float64[2.0 0.5], b_min)
        @test eltype(y_pair) === Float64
        if IT === Int8
            @test isapprox(y_pair[1, 1], 2.0^(-widen(p_min)); rtol = 8 * eps(Float64))
            @test isapprox(y_pair[2, 1], 0.5^(-widen(p_min)); rtol = 8 * eps(Float64))
        else
            @test y_pair[1, 1] === Inf
            @test y_pair[2, 1] === 0.0
        end

        y_f32 = evaluate(Float32[2.0f0;;], b_min)
        @test eltype(y_f32) === Float32
        @test y_f32[1, 1] === Inf32
    end

    y_big = evaluate([big(2.0)], RationalBasis(; powers = (big(-1),)))
    @test eltype(y_big) === BigFloat
    @test y_big == transpose([big(2.0)])
    bf_big = basis_functions(RationalBasis(; powers = (big(-1),)), z1)
    @test isequal(bf_big, [abs(z1[1])])

    # Unsigned and Bool powers agree between symbolic `basis_functions` and numeric `evaluate`.
    for (p_u, p_s) in ((UInt8(1), 1), (UInt64(2), 2), (UInt128(1), 1), (true, 1))
        b_u = RationalBasis(; powers = (p_u,))
        b_s = RationalBasis(; powers = (p_s,))
        @test isequal(basis_functions(b_u, z1), basis_functions(b_s, z1))
        @test evaluate(Float64[2.0], b_u) == evaluate(Float64[2.0], b_s)
    end
    b_u8_pair = RationalBasis(; powers = (UInt8(1), UInt8(2)))
    b_s_pair = RationalBasis(; powers = (1, 2))
    @test isequal(basis_functions(b_u8_pair, z1), basis_functions(b_s_pair, z1))
    @test evaluate(Float64[2.0], b_u8_pair) == evaluate(Float64[2.0], b_s_pair)
    y_empty_rat = evaluate(Float32[2.0f0;;], RationalBasis(; powers = Any[]))
    @test eltype(y_empty_rat) === Float32
    @test size(y_empty_rat) == (1, 0)

    # Snapshot-dependent DictionaryLayer op promotes across all snapshots without InexactError.
    ch_mix1 = NestedSymbolicChain(DictionaryLayer(1, (x -> x > 0 ? x : 0,)))
    Θ_mix1 = evaluate(Float64[-0.5 0.5], ch_mix1)
    @test eltype(Θ_mix1) === Float64
    @test Θ_mix1 == reshape([0.0, 0.5], 2, 1)

    ch_mix2 = NestedSymbolicChain(DictionaryLayer(1, (x -> x > 0 ? x : 1.5,)))
    Θ_mix2 = evaluate(Int[1 -2], ch_mix2)
    @test eltype(Θ_mix2) === Float64
    @test Θ_mix2 == reshape([1.0, 1.5], 2, 1)

    # Abstract-eltype Vector{Any} outputs holding values compatible with T_cur do not trigger
    # repeated widening or stack overflow, while incompatible values widen once or fall back.
    struct _MixedAnyChainLayer <: AbstractNeuralNetworks.AbstractExplicitLayer{1, 1}
        mode::Symbol
    end
    function (l::_MixedAnyChainLayer)(x::AbstractVector, ps)
        if l.mode === :same_type
            return x[1] == 0.0 ? Float64[x[1]] : Any[Float64(x[1])]
        elseif l.mode === :widen_once
            return x[1] == 0.0 ? Int[0] : Any[Float64(x[1])]
        else
            return x[1] == 0.0 ? Float64[x[1]] : Any["s"]
        end
    end
    AbstractNeuralNetworks.parameterlength(::_MixedAnyChainLayer) = 0
    function AbstractNeuralNetworks.initialparameters(
            ::Random.AbstractRNG, ::AbstractNeuralNetworks.Initializer,
            ::_MixedAnyChainLayer, ::AbstractNeuralNetworks.NeuralNetworkBackend,
            ::Type{T}; kwargs...) where {T}
        return NamedTuple()
    end

    c_same = Chain(_MixedAnyChainLayer(:same_type))
    X_big = reshape(Float64[0.0; ones(20_000)], 1, :)
    Θ_big = evaluate(X_big, c_same)
    @test size(Θ_big) == (20_001, 1)
    @test eltype(Θ_big) === Float64
    @test Θ_big[1, 1] === 0.0
    @test Θ_big[end, 1] === 1.0

    c_widen = Chain(_MixedAnyChainLayer(:widen_once))
    Θ_widen = evaluate(reshape(Float64[0.0, 1.5, 2.5], 1, :), c_widen)
    @test eltype(Θ_widen) === Float64
    @test Θ_widen == reshape([0.0, 1.5, 2.5], 3, 1)

    c_het = Chain(_MixedAnyChainLayer(:het))
    Θ_het = evaluate(reshape(Float64[0.0, 1.0], 1, :), c_het)
    @test eltype(Θ_het) === Any
    @test Θ_het[1, 1] === 0.0
    @test Θ_het[2, 1] == "s"

    # `_chain_eval_matrix_widen` reuses `Θ_prev` directly without copying when `T_new === T_prev`.
    let
        ch_id = NestedSymbolicChain(PolynomialLayer(2, 1; include_constant = false))
        ps_id = AbstractNeuralNetworks.initialparameters(
            Random.Xoshiro(0), AbstractNeuralNetworks.GlorotUniform(),
            ch_id, AbstractNeuralNetworks.CPU(), Float64)
        Θ_prev = Float64[1.0 2.0; 0.0 0.0; 0.0 0.0]
        snaps_id = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        Θ_out = SparseIdentification._chain_eval_matrix_widen(
            ch_id, ps_id, snaps_id, Θ_prev, 2, Any[3.0, 4.0])
        @test Θ_out === Θ_prev
        @test Θ_out == Float64[1.0 2.0; 3.0 4.0; 5.0 6.0]
    end

    # Abstract-eltype inputs on AbstractBasis and parameterless Chain (Vector, Matrix, VoV).
    b_p1 = PolynomialBasis(1)
    b_z0 = TrigonometricBasis(0)
    @test evaluate(Number[1.0f0, 2.0], b_p1) == transpose([1.0, 2.0])
    @test eltype(evaluate(Number[1.0f0, 2.0], b_p1)) === Float64
    @test size(evaluate(Number[1.0f0, 2.0], b_z0)) == (1, 0)
    @test size(evaluate(Matrix{Number}(reshape(Number[1.0f0, 2.0], 2, 1)), b_z0)) == (1, 0)
    @test size(evaluate(Vector{Vector{Number}}([Number[1.0f0, 2.0]]), b_z0)) == (1, 0)

    M_any = Matrix{Any}(undef, 2, 2)
    M_any[:, 1] = Any[1.0, 2.0]
    M_any[:, 2] = Any[3.0, 4.0]
    @test evaluate(M_any, b_p1) == [1.0 2.0; 3.0 4.0]
    @test evaluate(Vector{Any}[Any[1.0, 2.0], Any[3.0, 4.0]], b_p1) == [1.0 2.0; 3.0 4.0]

    ch_p1 = NestedSymbolicChain(PolynomialLayer(2, 1; include_constant = false))
    @test evaluate(Number[1.0f0, 2.0], ch_p1) == transpose([1.0, 2.0])
    @test eltype(evaluate(Number[1.0f0, 2.0], ch_p1)) === Float64
    @test evaluate(Matrix{Number}(reshape(Number[1.0f0, 2.0, 3.0, 4.0], 2, 2)), ch_p1) ==
          [1.0 2.0; 3.0 4.0]
    @test evaluate([[1.0, 2.0], [3.0, 4.0]], ch_p1) == [1.0 2.0; 3.0 4.0]
    @test evaluate(Vector{Vector{Number}}([Number[1.0f0, 2.0], Number[3.0, 4.0]]), ch_p1) ==
          [1.0 2.0; 3.0 4.0]
    @test_throws r"^DimensionMismatch: Chain expects input dimension 2, got 3$" evaluate(
        zeros(3, 2), ch_p1)
    @test_throws r"^DimensionMismatch: Chain expects input dimension 2, got 3$" evaluate(
        zeros(3), ch_p1)
    @test_throws r"^DimensionMismatch: Chain expects input dimension 2, got 3$" evaluate(
        [zeros(3)], ch_p1)
    @test_throws r"^DimensionMismatch: Chain expects input dimension 2, got 3$" basis_functions(
        ch_p1, Symbolics.variables(:z, 1:3))
    @test_throws r"^DimensionMismatch: Chain expects input dimension 2, got 3$" nterms(
        ch_p1, 3)

    # _DifferenceMatrix indexing, copy, size, and dimension/offset guards; equality and hashing.
    D_chk = SparseIdentification._difference_matrix(Differences(1:3; consecutive = true), 3)
    @test size(D_chk) == (2, 3)
    @test Matrix(D_chk) == [-1 1 0; 0 -1 1]
    @test copy(D_chk) == D_chk
    @test_throws r"^DimensionMismatch: matrix has 3 columns, vector has length 2$" D_chk *
                                                                                   [
        1.0, 2.0]
    @test_throws r"^DimensionMismatch: matrix has 3 columns, vector has length 2$" D_chk *
                                                                                   view(
        [1.0, 2.0, 3.0], 1:2)
    @test_throws r"^DimensionMismatch: matrix has 3 columns, vector has length 4$" D_chk *
                                                                                   view(
        [1.0, 2.0, 3.0, 4.0], 1:4)
    @test_throws r"^ArgumentError: offset arrays are not supported" D_chk *
                                                                    view(
        ZeroBasedBasisArray([1.0, 2.0, 3.0]), :)
    @test Differences(1:3; consecutive = true) == Differences([1, 2, 3]; consecutive = true)
    @test hash(Differences(1:3; consecutive = true)) ==
          hash(Differences([1, 2, 3]; consecutive = true))
    @test ExponentialBasis(; rates = (1.0,)) == ExponentialBasis(; rates = (1.0,))
    @test hash(ExponentialBasis(; rates = (1.0,))) ==
          hash(ExponentialBasis(; rates = (1.0,)))
    @test RationalBasis(; powers = (1,)) == RationalBasis(; powers = (1,))
    @test hash(RationalBasis(; powers = (1,))) == hash(RationalBasis(; powers = (1,)))
    @test SparseIdentification.basis_arguments(StateComponents(), [1.0, 2.0]) == [1.0, 2.0]
    @test SparseIdentification.basis_arguments(Differences(1:2), [1.0, 4.0]) == [3.0]

    # Type-stable Chain stays @inferred.
    ch_stable = NestedSymbolicChain(PolynomialLayer(2, 2))
    @test eltype(@inferred evaluate(Float32[1.0 2.0; 3.0 4.0], ch_stable)) === Float32

    # Empty Chain and nested empty Chain guards.
    empty_ch = Chain()
    @test_throws r"^ArgumentError: Chain must contain at least one layer$" evaluate(
        [1.0; 2.0;;], empty_ch)
    @test_throws r"^ArgumentError: Chain must contain at least one layer$" evaluate(
        [1.0; 2.0;;], Chain(Chain()))
    @test_throws r"^ArgumentError: Chain must contain at least one layer$" basis_functions(
        empty_ch, Symbolics.variables(:z, 1:2))
    @test_throws r"^ArgumentError: Chain must contain at least one layer$" nterms(empty_ch, 2)

    # Docstring attached to SparseIdentification.evaluate.
    doc_eval = string(@doc SparseIdentification.evaluate)
    @test !occursin("No documentation found", doc_eval)
    @test occursin("Evaluate every candidate function", doc_eval)
end
