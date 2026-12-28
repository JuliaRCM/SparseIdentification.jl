using AbstractNeuralNetworks: CPU, Chain, ConcatLayer, DictionaryLayer, FixedLinear,
                              GlorotUniform, Linear, MaskedAffine, NestedSymbolicChain,
                              PolynomialLayer, initialparameters, parameter_partition,
                              parameterlength
using GeometricBase: equations
using LinearAlgebra
using NeuralNetworkParameters: NetworkParameters, flatten, unflatten
using Random
using SparseIdentification
using Symbolics: Symbolics, Num, substitute
using Test

using SparseIdentification: strip_constants

include(joinpath(@__DIR__, "..", "helpers", "allocations.jl"))

Random.seed!(1234)

@testset "Arguments" begin
    z = Symbolics.variables(:z, 1:4)

    @test length(SparseIdentification.basis_arguments(StateComponents(), z)) == 4

    # All pairs i > j over the named components.
    all_pairs = SparseIdentification.basis_arguments(Differences(1:3), z)
    @test length(all_pairs) == 3                       # (2,1), (3,1), (3,2)

    # Consecutive only: a nearest-neighbour lattice.
    consec = SparseIdentification.basis_arguments(Differences(1:4; consecutive = true), z)
    @test length(consec) == 3

    @test_throws ArgumentError Differences([1])        # need two to make a difference
    @test_throws ArgumentError Differences([1, 1, 2])  # duplicated index

    # An index below 1 names no state component. Rejecting it at construction gives an error that
    # says so, where deferring to the indexing gives a `BoundsError` from two layers down.
    @test_throws ArgumentError Differences([0, 1])
    @test_throws ArgumentError Differences([-1, 2])

    # Referencing a component the state does not have is caught, not silently truncated.
    @test_throws ArgumentError SparseIdentification.basis_arguments(Differences(1:6), z)
end

@testset "Bases built from the same parameters are equal and hash alike" begin
    # This is what makes a basis usable as the evaluator cache's key. `Differences` holds a
    # `Vector{Int}`, so the default identity comparison makes two structurally identical bases
    # distinct and every `evaluate` recompiles.
    mk() = ExponentialBasis(Differences(1:3; consecutive = true); rates = (-1.0,))

    @test mk() == mk()
    @test hash(mk()) == hash(mk())
    @test isequal(mk(), mk())

    # Different parameters must still compare unequal.
    @test mk() != ExponentialBasis(Differences(1:3); rates = (-1.0,))
    @test mk() != ExponentialBasis(Differences(1:3; consecutive = true); rates = (1.0,))
    @test PolynomialBasis(2) != PolynomialBasis(3)
    @test CompoundBasis(polyorder = 2) == CompoundBasis(polyorder = 2)

    # Repeated evaluation with freshly built equal bases produces identical results without any
    # global evaluator cache.
    @test !isdefined(SparseIdentification, :EVALUATOR_CACHE)
    data = randn(6, 20)
    ref = evaluate(data, mk())
    for _ in 1:5
        @test evaluate(data, mk()) == ref
    end
end

@testset "Differences FixedLinear sign pinning" begin
    # Asymmetric, non-monotonic state ensures flipping z[i] - z[j] to z[j] - z[i] fails.
    x = reshape([1.0, 4.0, 2.0, 9.0], 4, 1)

    b_consec = ExponentialBasis(Differences(1:4; consecutive = true); rates = (1.0,))
    Θ_consec = evaluate(x, b_consec)
    @test Θ_consec[1, :] ≈ [exp(4.0 - 1.0), exp(2.0 - 4.0), exp(9.0 - 2.0)]

    b_pairs = ExponentialBasis(Differences(1:4; consecutive = false); rates = (1.0,))
    Θ_pairs = evaluate(x, b_pairs)
    expected_pairs = [exp(4.0 - 1.0), exp(2.0 - 1.0), exp(2.0 - 4.0),
        exp(9.0 - 1.0), exp(9.0 - 4.0), exp(9.0 - 2.0)]
    @test Θ_pairs[1, :] ≈ expected_pairs
end

@testset "Exponential basis" begin
    # The Toda lattice interacts through exp(-(qₙ₊₁ - qₙ)).
    basis = ExponentialBasis(Differences(1:3; consecutive = true); rates = (-1.0,))
    @test nterms(basis, 6) == 2

    # Three components, two snapshots.
    data = [0.0 1.0
            1.0 3.0
            3.0 6.0]
    Θ = evaluate(data, basis)

    @test size(Θ) == (2, 2)
    @test Θ[1, 1] ≈ exp(-(1.0 - 0.0))
    @test Θ[1, 2] ≈ exp(-(3.0 - 1.0))
    @test Θ[2, 1] ≈ exp(-(3.0 - 1.0))
    @test Θ[2, 2] ≈ exp(-(6.0 - 3.0))

    # Several rates multiply the term count.
    @test nterms(ExponentialBasis(; rates = (-1.0, 1.0)), 3) == 6
end

@testset "Logarithmic basis" begin
    # A point-vortex Hamiltonian is built from log|qᵢ - qⱼ|.
    basis = LogarithmicBasis(Differences(1:3))
    @test nterms(basis, 6) == 3

    data = reshape([1.0, 3.0, 7.0], 3, 1)
    Θ = evaluate(data, basis)

    @test size(Θ) == (1, 3)
    @test sort(vec(Θ)) ≈ sort([log(2.0), log(6.0), log(4.0)])

    # `abs` inside the logarithm means the sign of the difference does not matter.
    flipped = reshape([7.0, 3.0, 1.0], 3, 1)
    @test sort(vec(evaluate(flipped, basis))) ≈ sort(vec(Θ))
end

@testset "Rational basis" begin
    # An N-body gravitational Hamiltonian is built from 1/|qᵢ - qⱼ|.
    basis = RationalBasis(Differences(1:3))
    @test nterms(basis, 6) == 3

    data = reshape([1.0, 3.0, 7.0], 3, 1)
    Θ = evaluate(data, basis)

    @test size(Θ) == (1, 3)
    @test sort(vec(Θ)) ≈ sort([1 / 2, 1 / 6, 1 / 4])

    # `abs` inside the power means the terms are positive and the sign of the difference does not
    # matter — a reciprocal distance, not a reciprocal signed difference.
    @test all(>(0), Θ)
    flipped = reshape([7.0, 3.0, 1.0], 3, 1)
    @test sort(vec(evaluate(flipped, basis))) ≈ sort(vec(Θ))

    @test nterms(RationalBasis(; powers = (1, 2)), 3) == 6
end

@testset "Composition" begin
    poly = CompoundBasis(polyorder = 2)                   # 1 + 2 + 3 = 6 terms in 2 dof
    expo = ExponentialBasis(; rates = (-1.0,))            # 2 terms in 2 dof
    combined = poly ⊕ expo

    @test nterms(combined, 2) == nterms(poly, 2) + nterms(expo, 2)

    x = randn(2, 5)
    @test evaluate(x, combined) ≈ hcat(evaluate(x, poly), evaluate(x, expo))
end

@testset "Constants are stripped from a Hamiltonian basis" begin
    z = Symbolics.variables(:z, 1:2)

    # `CompoundBasis` includes the constant; a Hamiltonian ansatz cannot identify it, because it
    # contributes an identically-zero column to J∇H.
    withconst = CompoundBasis(polyorder = 2)
    @test length(basis_functions(withconst, z)) == length(strip_constants(withconst, z)) + 1

    # `hamiltonian_basis` omits it in the first place.
    @test length(strip_constants(hamiltonian_basis(polyorder = 2), z)) ==
          length(basis_functions(hamiltonian_basis(polyorder = 2), z))

    # A basis with nothing identifiable in it is rejected rather than producing a singular fit.
    @test_throws ArgumentError SparseIdentification.hamiltonian_functions(PolynomialBasis(0), 1)
end

@testset "Hamiltonian identification with a custom basis" begin
    # H = ½p² + ½q², built from an explicitly supplied basis rather than a polyorder keyword.
    Δt = 0.01
    R = [cos(Δt) sin(Δt); -sin(Δt) cos(Δt)]
    x = [randn(2) for _ in 1:60]
    y = [R * xⱼ for xⱼ in x]

    basis = hamiltonian_basis(polyorder = 2)
    method = HamiltonianSINDy(basis; λ = 0.05, integrator_timestep = Δt)
    result = identify(TrajectoryData(x, y, Δt), method)

    vf = HamiltonianSINDyVectorField(result)
    dz = zeros(2)
    for _ in 1:5
        z = randn(2)
        vf(dz, z)
        @test dz≈[z[2], -z[1]] atol=1e-3
    end
end

@testset "The Hamiltonian path accepts the logarithmic and rational bases" begin
    # These two are the bases whose stated purpose is the Hamiltonian path — the point vortex and
    # the N-body problem — and both put `abs` inside, which `hamiltonian_functions` has to
    # differentiate symbolically to build `ż = J∇H`. Compiling and evaluating them is what pins
    # that, independently of whether a fit recovers anything.
    for args in (Differences(1:2), StateComponents())
        for b in (LogarithmicBasis(args), RationalBasis(args))
            basis = hamiltonian_basis(polyorder = 2) ⊕ b
            H = hamiltonian_functions(basis, 1)

            @test H.nparam == length(basis_functions(basis, Symbolics.variables(:z, 1:2)))

            # Away from the singularity at a vanishing argument, the field is finite.
            ż = zeros(2)
            H.ż(ż, [0.7, 1.3], 0.1 .* collect(1:(H.nparam)))
            @test all(isfinite, ż)
        end
    end
end

@testset "A Toda-type basis is expressible and identifiable" begin
    # Two particles with a Toda interaction: H = ½(p₁² + p₂²) + exp(-(q₂ - q₁)). Expressing it
    # needs an exponential of a *difference* of positions, not of a single state component.
    exact_H(z) = (z[3]^2 + z[4]^2) / 2 + exp(-(z[2] - z[1]))

    # ż = J∇H
    function grad_H(z)
        e = exp(-(z[2] - z[1]))
        [z[3], z[4], -e, e]           # (q̇₁, q̇₂, ṗ₁, ṗ₂)
    end

    basis = hamiltonian_basis(polyorder = 2) ⊕
            ExponentialBasis(Differences(1:2; consecutive = true); rates = (-1.0,))

    z = Symbolics.variables(:z, 1:4)
    φ = basis_functions(basis, z)

    # The interaction term is present in the library, which is the point.
    @test any(isequal(exp(z[1] - z[2])), φ)

    # And the compiled Hamiltonian machinery accepts it.
    hfuns = SparseIdentification.hamiltonian_functions(basis, 2)
    @test hfuns.nparam == length(φ)
    @test hfuns.d == 2

    # Evaluating J∇H with the coefficients of the exact Hamiltonian reproduces the true field.
    # Coefficient order follows the basis: [q₁,q₂,p₁,p₂, q₁²,q₁q₂,q₁p₁,q₁p₂,q₂²,…, exp(q₁-q₂)]
    a = zeros(hfuns.nparam)
    idx_p1sq = findfirst(isequal(z[3]^2), φ)
    idx_p2sq = findfirst(isequal(z[4]^2), φ)
    idx_exp = findfirst(isequal(exp(z[1] - z[2])), φ)
    @test all(!isnothing, (idx_p1sq, idx_p2sq, idx_exp))

    a[idx_p1sq] = 0.5
    a[idx_p2sq] = 0.5
    a[idx_exp] = 1.0

    out = zeros(4)
    for _ in 1:5
        zv = randn(4)
        hfuns.ż(out, zv, a)
        @test out≈grad_H(zv) atol=1e-10
    end
end

struct _TestSquareOp end
(::_TestSquareOp)(x) = x^2

struct _TestInvSqrtOp end
(::_TestInvSqrtOp)(r2) = inv(sqrt(r2))

struct _ZeroBasedChainVec{T, V <: AbstractVector{T}} <: AbstractVector{T}
    parent::V
end
Base.size(a::_ZeroBasedChainVec) = size(a.parent)
Base.axes(a::_ZeroBasedChainVec) = (0:(length(a.parent) - 1),)
Base.getindex(a::_ZeroBasedChainVec, i::Int) = a.parent[i + 1]

@testset "Parameterless Chain libraries and guards" begin
    rng = MersenneTwister(4101)
    empty_chain = Chain()
    param_chain = NestedSymbolicChain(PolynomialLayer(2, 1), Linear(2, 2))
    feat_chain = NestedSymbolicChain(PolynomialLayer(2, 2; include_constant = true))

    # Empty Chain rejected at every entry point.
    @test_throws r"^ArgumentError: Chain must contain at least one layer" SINDy(empty_chain)
    @test_throws r"^ArgumentError: Chain must contain at least one layer" HamiltonianSINDy(
        empty_chain)
    @test_throws r"^ArgumentError: Chain must contain at least one layer" evaluate(
        randn(rng, 2, 5), empty_chain)
    @test_throws r"^ArgumentError: Chain must contain at least one layer" basis_functions(
        empty_chain, Symbolics.variables(:z, 1:2))
    @test_throws r"^ArgumentError: Chain must contain at least one layer" nterms(
        empty_chain, 2)

    # Parametric Chain rejected by parameterless basis accessors.
    @test_throws r"^ArgumentError: evaluate requires a parameterless Chain" evaluate(
        randn(rng, 2, 5), param_chain)
    @test_throws r"^ArgumentError: basis_functions requires a parameterless Chain" basis_functions(
        param_chain, Symbolics.variables(:z, 1:2))
    @test_throws r"^ArgumentError: nterms requires a parameterless Chain" nterms(
        param_chain, 2)

    # Dimension mismatches rejected cleanly.
    @test_throws r"^DimensionMismatch: Chain expects input dimension 2, got 3$" evaluate(
        randn(rng, 3, 5), feat_chain)
    @test_throws r"^DimensionMismatch: Chain expects input dimension 2, got 3$" basis_functions(
        feat_chain, Symbolics.variables(:z, 1:3))
    @test_throws r"^DimensionMismatch: Chain expects input dimension 2, got 3$" nterms(
        feat_chain, 3)
    @test_throws r"^DimensionMismatch: Chain expects input dimension 2, got 3$" identify(
        SINDyData(randn(rng, 3, 20), randn(rng, 3, 20)), SINDy(feat_chain; λ = 0.05))
    @test_throws r"^DimensionMismatch: Chain expects input dimension 2, got 4$" identify(
        SINDyData(randn(rng, 4, 20), randn(rng, 4, 20)),
        HamiltonianSINDy(feat_chain; λ = 0.05))

    # Parameterless Chain works across SINDy (SINDyData + WeakData) and symbolic_chain/equations.
    # Also pin unavailable-symbolic guard on raw 3-arg HamiltonianSINDyVectorField.
    hf_raw3 = hamiltonian_functions(1, 2, 0)
    vf_raw3 = HamiltonianSINDyVectorField(ones(hf_raw3.nparam), hf_raw3.ż, 2)
    @test_throws r"^ArgumentError: symbolic equations are unavailable for this HamiltonianSINDyVectorField" equations(
        vf_raw3)
    A64 = [-0.3 1.7; -1.9 -0.2]
    X64 = randn(rng, 2, 200)
    for T in (Float32, Float64)
        res = identify(SINDyData(T.(X64), T.(A64 * X64)), SINDy(feat_chain; λ = T(0.05)))
        @test eltype(parameters(res)) === T
        @test nterms(res) == 4
        @test parameters(res)[2:3, :] ≈ transpose(T.(A64)) atol=(T === Float32 ? 1.0f-4 :
                                                                 1e-10)
        vf = SINDyVectorField(res)
        sc, ps = symbolic_chain(res)
        @test parameterlength(sc) == nterms(res)
        zv = T[0.5, -0.7]
        dy = zeros(T, 2)
        vf(dy, zv)
        @test isapprox(sc(zv, ps), dy; rtol = 8 * eps(T), atol = 8 * eps(T))
        @test length(equations(res)) == 2
        @test isequal(equations(vf), equations(res))
    end
end

@testset "3D gravitational two-body inverse-norm identification" begin
    rng = MersenneTwister(4201)
    # 12D phase space z = (q₁, q₂, p₁, p₂) with non-unit parameters.
    m1 = 1.3
    m2 = 0.7
    G = 1.5
    c_p1 = inv(2 * m1)
    c_p2 = inv(2 * m2)
    c_inv_r = -G * m1 * m2

    # Build D_diff mapping z ∈ ℝ¹² to q₁ - q₂ ∈ ℝ³.
    D_diff = zeros(Int, 3, 12)
    for i in 1:3
        D_diff[i, i] = 1
        D_diff[i, 3 + i] = -1
    end
    inv_norm_branch = NestedSymbolicChain(
        FixedLinear(D_diff),
        DictionaryLayer(3, (_TestSquareOp(), _TestSquareOp(), _TestSquareOp())),
        FixedLinear(ones(Int, 1, 3)),
        DictionaryLayer(1, (_TestInvSqrtOp(),))
    )
    two_body_chain = NestedSymbolicChain(
        ConcatLayer(PolynomialLayer(12, 2; include_constant = false), inv_norm_branch))

    # Expected number of terms: 12 linear + 78 quadratic + 1 inverse norm = 91.
    @test nterms(two_body_chain, 12) == 91
    @test parameterlength(two_body_chain) == 0

    function two_body_rhs(z)
        dq = z[1:3] .- z[4:6]
        r2 = sum(abs2, dq)
        r3 = r2 * sqrt(r2)
        force = -(G * m1 * m2 / r3) .* dq
        return vcat(z[7:9] ./ m1, z[10:12] ./ m2, force, -force)
    end

    # Generate well-separated 3D snapshots (avoiding collisions q₁ ≈ q₂).
    N = 400
    X64 = Matrix{Float64}(undef, 12, N)
    dX64 = Matrix{Float64}(undef, 12, N)
    for j in 1:N
        q1 = 0.5 .* randn(rng, 3) .+ [1.5, 0.0, 0.0]
        q2 = 0.5 .* randn(rng, 3) .- [1.5, 0.0, 0.0]
        p1 = randn(rng, 3)
        p2 = randn(rng, 3)
        z = vcat(q1, q2, p1, p2)
        X64[:, j] = z
        dX64[:, j] = two_body_rhs(z)
    end

    # Locate the exact 7 true term indices from basis_functions.
    q_s = Symbolics.variables(:q, 1:6)
    p_s = Symbolics.variables(:p, 1:6)
    φ_sym = strip_constants(two_body_chain, vcat(q_s, p_s))
    @test length(φ_sym) == 91
    idx_p1 = [findfirst(isequal(p_s[i]^2), φ_sym) for i in 1:3]
    idx_p2 = [findfirst(isequal(p_s[3 + i]^2), φ_sym) for i in 1:3]
    idx_invr = 91
    @test all(!isnothing, idx_p1) && all(!isnothing, idx_p2)

    # 1) SINDyData identification in Float32 and Float64.
    for T in (Float32, Float64)
        res = identify(SINDyData(T.(X64), T.(dX64)),
            HamiltonianSINDy(two_body_chain; λ = T(0.05), normalize_columns = true))
        a = parameters(res)
        @test eltype(a) === T
        @test nterms(res) == 7
        tol = T === Float32 ? 1.0f-3 : 1e-10
        for idx in idx_p1
            @test isapprox(a[idx], T(c_p1); rtol = tol)
        end
        for idx in idx_p2
            @test isapprox(a[idx], T(c_p2); rtol = tol)
        end
        @test isapprox(a[idx_invr], T(c_inv_r); rtol = tol)

        # Verify symbolic equations(res) and equations(vf) match true H and ż.
        vf = HamiltonianSINDyVectorField(res)
        H_eq = equations(res)
        ż_eq = equations(vf)
        @test H_eq isa Num
        @test ż_eq isa Vector{Num}
        @test length(ż_eq) == 12

        zv = T.(X64[:, 1])
        dz = zeros(T, 12)
        vf(dz, zv)
        subs = merge(
            Dict(q_s[i] => zv[i] for i in 1:6), Dict(p_s[i] => zv[6 + i] for i in 1:6))
        H_exact = T(c_p1 * sum(abs2, zv[7:9]) + c_p2 * sum(abs2, zv[10:12]) +
                    c_inv_r / norm(zv[1:3] - zv[4:6]))
        @test isapprox(
            T(Symbolics.value(substitute(H_eq, subs; fold = Val(true)))), H_exact;
            rtol = T === Float32 ? 1.0f-3 : 1e-10)
        ż_sub = [T(Symbolics.value(substitute(e, subs; fold = Val(true)))) for e in ż_eq]
        @test isapprox(ż_sub, dz; rtol = 8 * eps(T), atol = 8 * eps(T))
    end

    # 2) WeakData identification in Float32 and Float64 on an integrated 3D two-body orbit.
    function rk4_step(f, z, h)
        k1 = f(z)
        k2 = f(z .+ (h / 2) .* k1)
        k3 = f(z .+ (h / 2) .* k2)
        k4 = f(z .+ h .* k3)
        return z .+ (h / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
    end

    # Use a compact 2-body library (quadratic p² + 1/‖q₁-q₂‖₂ + distractors) for fast,
    # well-conditioned weak and flow-map trajectory fits on a single elliptical orbit.
    D_p = zeros(Int, 6, 12)
    for i in 1:6
        D_p[i, 6 + i] = 1
    end
    D_q = zeros(Int, 6, 12)
    for i in 1:6
        D_q[i, i] = 1
    end
    compact_chain = NestedSymbolicChain(
        ConcatLayer(
        NestedSymbolicChain(FixedLinear(D_p),
            DictionaryLayer(6, ntuple(_ -> _TestSquareOp(), 6))),
        NestedSymbolicChain(FixedLinear(D_q),
            DictionaryLayer(6, ntuple(_ -> _TestSquareOp(), 6))),
        inv_norm_branch
    ))
    @test nterms(compact_chain, 12) == 13

    h_orb = 0.005
    n_orb = 800
    t_orb = [k * h_orb for k in 0:(n_orb - 1)]
    Z_orb = Matrix{Float64}(undef, 12, n_orb)
    Z_orb[:, 1] = [1.2, 0.3, -0.4, -0.9, -0.2, 0.5, 0.2, 0.9, 0.3, -0.2, -0.7, 0.4]
    for k in 1:(n_orb - 1)
        Z_orb[:, k + 1] = rk4_step(two_body_rhs, Z_orb[:, k], h_orb)
    end

    for T in (Float32, Float64)
        res_w = identify(WeakData(T.(t_orb), T.(Z_orb)),
            HamiltonianSINDy(compact_chain; λ = T(0.05), normalize_columns = true);
            test_basis = WeakTestBasis(; order = 4, nsubdomains = 60,
                points_per_subdomain = 25))
        aw = parameters(res_w)
        @test eltype(aw) === T
        @test nterms(res_w) == 7
        tol_w = T === Float32 ? 2.0f-2 : 1e-3
        @test isapprox(aw[1:3], fill(T(c_p1), 3); rtol = tol_w)
        @test isapprox(aw[4:6], fill(T(c_p2), 3); rtol = tol_w)
        @test all(iszero, aw[7:12])
        @test isapprox(aw[13], T(c_inv_r); rtol = tol_w)
    end

    # 3) Canonical TrajectoryData check with parameterless Chain (compact 2-body library).
    Δt_tr = 0.01
    idx_sub = 1:10:400
    xs_tr = [Z_orb[:, k] for k in idx_sub]
    ys_tr = [rk4_step(two_body_rhs, z, Δt_tr) for z in xs_tr]
    res_tr = identify(TrajectoryData(xs_tr, ys_tr, Δt_tr),
        HamiltonianSINDy(compact_chain; λ = 0.05, integrator_timestep = Δt_tr,
            stepper = Gauss2Step()))
    atr = parameters(res_tr)
    @test eltype(atr) === Float64
    @test nterms(res_tr) == 7
    @test isapprox(atr[1:3], fill(c_p1, 3); rtol = 1e-3)
    @test isapprox(atr[4:6], fill(c_p2, 3); rtol = 1e-3)
    @test all(iszero, atr[7:12])
    @test isapprox(atr[13], c_inv_r; rtol = 1e-3)
end

@testset "Parametric Chain VariableProjection — Case A, B, C and guards" begin
    rng = MersenneTwister(4301)

    # ── Case A (SINDy on SINDyData and WeakData): ẋ = c₁ exp(α x) + c₂ sin(ω x) + 0 * cos(β x) ──
    α_true = -0.7
    ω_true = 1.8
    c1_true = 2.5
    c2_true = -1.3
    sindy_rhs(x) = c1_true * exp(α_true * x) + c2_true * sin(ω_true * x)

    chain_a_sindy = NestedSymbolicChain(
        PolynomialLayer(1, 1),
        Linear(1, 3),
        DictionaryLayer(3, (exp, sin, cos)),
        Linear(3, 1)
    )
    ps_a_tmpl = initialparameters(
        Xoshiro(0), GlorotUniform(), chain_a_sindy, CPU(), Float64)
    part_a = parameter_partition(chain_a_sindy, ps_a_tmpl)
    @test !isempty(part_a.nonlinear) && !isempty(part_a.linear)

    x1_64 = reshape(collect(range(-1.5, 1.5; length = 60)), 1, :)
    dx1_64 = reshape([sindy_rhs(x1_64[1, j]) for j in axes(x1_64, 2)], 1, :)

    for T in (Float32, Float64)
        data_a = SINDyData(T.(x1_64), T.(dx1_64))
        m_a = SINDy(chain_a_sindy; λ = T(0.1), nloops = 5)
        θ0 = T[-0.5, 1.5, 0.9, 0.0, 0.0, 0.0]

        res_a = identify(data_a, m_a; initial_params = θ0)
        θ_a = parameters(res_a)
        @test eltype(θ_a) === T
        tol = T === Float32 ? 2.0f-3 : 1e-8
        @test isapprox(θ_a[1], T(α_true); atol = tol)
        @test isapprox(θ_a[2], T(ω_true); atol = tol)
        @test isapprox(θ_a[4], T(c1_true); atol = tol)
        @test isapprox(θ_a[5], T(c2_true); atol = tol)
        # Distractor linear weight is thresholded to exact 0.
        @test θ_a[6] === zero(T)

        # SINDyVectorField, symbolic_chain, and equations all work and agree to 8 * eps(T).
        vf_a = SINDyVectorField(res_a)
        sc_a, ps_a = symbolic_chain(res_a)
        @test sc_a === chain_a_sindy
        @test ps_a isa NetworkParameters
        eqs_a = equations(res_a)
        @test eqs_a isa Vector{Num}
        @test length(eqs_a) == 1
        @test isequal(equations(vf_a), eqs_a)
        @test !occursin("cos", string(eqs_a[1]))

        z_test = T[0.45]
        dy_a = zeros(T, 1)
        vf_a(dy_a, z_test)
        @test min_allocated(vf_a, dy_a, z_test) == 0
        @test isapprox(dy_a[1], T(sindy_rhs(Float64(z_test[1]))); atol = tol)
        @test isapprox(sc_a(z_test, ps_a), dy_a; rtol = 8 * eps(T), atol = 8 * eps(T))

        z_s = Symbolics.variables(:z, 1:1)
        eq_val = T(Symbolics.value(substitute(eqs_a[1], Dict(z_s[1] => z_test[1]); fold = Val(true))))
        @test isapprox(eq_val, dy_a[1]; rtol = 8 * eps(T), atol = 8 * eps(T))

        # NetworkParameters accepted as initial_params.
        _, layout_a = flatten(T,
            initialparameters(Xoshiro(0), GlorotUniform(), chain_a_sindy, CPU(), T))
        res_a_np = identify(data_a, m_a; initial_params = unflatten(layout_a, θ0))
        @test parameters(res_a_np) ≈ θ_a rtol=(8 * eps(T))
    end

    # Determinism without initial_params (uses deterministic Xoshiro(0)).
    chain_det = NestedSymbolicChain(
        PolynomialLayer(1, 1), Linear(1, 1), DictionaryLayer(1, (exp,)), Linear(1, 1))
    data_det = SINDyData(x1_64, 2.5 .* exp.(-0.7 .* x1_64))
    m_det = SINDy(chain_det; λ = 0.05)
    @test parameters(identify(data_det, m_det)) == parameters(identify(data_det, m_det))

    # Case A SINDy on WeakData.
    function rk4_1d(f, x, h)
        k1 = f(x)
        k2 = f(x + (h / 2) * k1)
        k3 = f(x + (h / 2) * k2)
        k4 = f(x + h * k3)
        return x + (h / 6) * (k1 + 2k2 + 2k3 + k4)
    end
    t_w1 = collect(range(0.0, 1.0; length = 200))
    dt_w1 = t_w1[2] - t_w1[1]
    x_w1 = Matrix{Float64}(undef, 1, length(t_w1))
    x_w1[1, 1] = -0.8
    for k in 1:(length(t_w1) - 1)
        x_w1[1, k + 1] = rk4_1d(x -> 2.5 * exp(-0.7 * x), x_w1[1, k], dt_w1)
    end
    res_aw = identify(WeakData(t_w1, x_w1), SINDy(chain_det; λ = 0.05);
        initial_params = [-0.5, 1e8],
        test_basis = WeakTestBasis(; order = 4, nsubdomains = 30,
            points_per_subdomain = 21))
    @test eltype(parameters(res_aw)) === Float64
    @test isapprox(parameters(res_aw)[1], -0.7; atol = 1e-3)
    @test isapprox(parameters(res_aw)[2], 2.5; atol = 1e-3)

    # ── Case A (HamiltonianSINDy on SINDyData & TrajectoryData): H = ½p² + c cos(ω q) ──
    c_ham = 1.4
    ω_ham = 1.7
    ham_chain_a = NestedSymbolicChain(
        ConcatLayer(
            NestedSymbolicChain(FixedLinear([0 1]), DictionaryLayer(1, (_TestSquareOp(),))),
            NestedSymbolicChain(FixedLinear([1 0]), Linear(1, 2),
                DictionaryLayer(2, (cos, sin)))
        ),
        Linear(3, 1)
    )
    # Parameters: [ω, β, w_p2, w_cos, w_sin] (nonlinear = 1:2, linear = 3:5).
    X_h64 = vcat(
        transpose(collect(range(-1.4, 1.4; length = 60))),
        transpose(randn(rng, 60))
    )
    dX_h64 = vcat(
        X_h64[2:2, :],
        (c_ham * ω_ham) .* sin.(ω_ham .* X_h64[1:1, :])
    )

    for T in (Float32, Float64)
        θ0_h = T[1.4, 0.8, 0.0, 0.0, 0.0]
        res_ha = identify(SINDyData(T.(X_h64), T.(dX_h64)),
            HamiltonianSINDy(ham_chain_a; λ = T(0.1), nloops = 5);
            initial_params = θ0_h)
        θ_ha = parameters(res_ha)
        @test eltype(θ_ha) === T
        tol = T === Float32 ? 2.0f-3 : 1e-8
        @test isapprox(abs(θ_ha[1]), T(ω_ham); atol = tol)
        @test isapprox(θ_ha[3], T(0.5); atol = tol)
        @test isapprox(θ_ha[4], T(c_ham); atol = tol)
        # Distractor sin(β q) weight is thresholded to exact 0.
        @test θ_ha[5] === zero(T)

        vf_ha = HamiltonianSINDyVectorField(res_ha)
        H_ha = equations(res_ha)
        ż_ha = equations(vf_ha)
        @test H_ha isa Num
        @test ż_ha isa Vector{Num}
        @test length(ż_ha) == 2
        @test !occursin("sin", string(H_ha))

        zv = T[0.6, -0.5]
        dz = zeros(T, 2)
        vf_ha(dz, zv)
        @test isapprox(dz, T[zv[2], T(c_ham * ω_ham) * sin(T(ω_ham) * zv[1])]; atol = tol)
        q_s = Symbolics.variables(:q, 1:1)
        p_s = Symbolics.variables(:p, 1:1)
        subs = Dict(q_s[1] => zv[1], p_s[1] => zv[2])
        @test isapprox(
            [T(Symbolics.value(substitute(e, subs; fold = Val(true)))) for e in ż_ha], dz;
            rtol = 8 * eps(T), atol = 8 * eps(T))

        # Defensive copy of caller coefficients & dynamic synchronization of equations(vf).
        if T === Float64
            c_copy = copy(parameters(res_ha))
            res_copy = HamiltonianSINDyResult(res_ha.method, c_copy, res_ha.hamiltonian)
            vf_copy = HamiltonianSINDyVectorField(res_copy)
            eq_copy = equations(vf_copy)
            c_copy .= 0.0
            @test vf_copy.coefficients == parameters(res_ha)
            @test isequal(equations(vf_copy), eq_copy)
            vf_copy.coefficients .= 0.0
            @test all(e -> isequal(e, Num(0)), equations(vf_copy))
        end
    end

    # VP-vs-direct separating fixture on HamiltonianSINDy Case A: large linear initial guess
    # succeeds via VariableProjection elimination while direct LM stalls.
    res_ha_vpsep = identify(SINDyData(X_h64, dX_h64),
        HamiltonianSINDy(ham_chain_a; λ = 0.1, nloops = 5);
        initial_params = [0.6, 0.8, 1e6, -1e6, 1e6])
    @test isapprox(abs(parameters(res_ha_vpsep)[1]), ω_ham; atol = 1e-8)
    @test isapprox(parameters(res_ha_vpsep)[3], 0.5; atol = 1e-8)
    @test isapprox(parameters(res_ha_vpsep)[4], c_ham; atol = 1e-8)
    @test parameters(res_ha_vpsep)[5] === 0.0

    # Case A HamiltonianSINDy on WeakData (Float32 and Float64).
    t_wh = collect(range(0.0, 3.0; length = 240))
    dt_wh = t_wh[2] - t_wh[1]
    X_wh64 = Matrix{Float64}(undef, 2, length(t_wh))
    X_wh64[:, 1] = [0.8, 0.3]
    ham_rhs(z) = [z[2], c_ham * ω_ham * sin(ω_ham * z[1])]
    for k in 1:(length(t_wh) - 1)
        z = X_wh64[:, k]
        k1 = ham_rhs(z)
        k2 = ham_rhs(z .+ (dt_wh / 2) .* k1)
        k3 = ham_rhs(z .+ (dt_wh / 2) .* k2)
        k4 = ham_rhs(z .+ dt_wh .* k3)
        X_wh64[:, k + 1] = z .+ (dt_wh / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
    end
    tb_wh = WeakTestBasis(; order = 4, nsubdomains = 35, points_per_subdomain = 21)
    for T in (Float32, Float64)
        res_haw = identify(WeakData(T.(t_wh), T.(X_wh64)),
            HamiltonianSINDy(ham_chain_a; λ = T(0.1), nloops = 5);
            initial_params = T[1.4, 0.8, 0.0, 0.0, 0.0], test_basis = tb_wh)
        θ_haw = parameters(res_haw)
        @test eltype(θ_haw) === T
        tol_w = T === Float32 ? 5.0f-3 : 1e-3
        @test isapprox(abs(θ_haw[1]), T(ω_ham); atol = tol_w)
        @test isapprox(θ_haw[3], T(0.5); atol = tol_w)
        @test isapprox(θ_haw[4], T(c_ham); atol = tol_w)
        @test θ_haw[5] === zero(T)
    end

    # Case A HamiltonianSINDy on TrajectoryData (uses LeastSquaresProblem + linear thresholding).
    Δt_ha = 0.02
    function midpoint_step_2d(f, z, h)
        k = f(z)
        for _ in 1:30
            k_next = f(z .+ (h / 2) .* k)
            norm(k_next .- k) ≤ 1e-13 && return z .+ h .* k_next
            k = k_next
        end
        return z .+ h .* k
    end
    xs_ha = [X_h64[:, j] for j in 1:40]
    ys_ha = [midpoint_step_2d(ham_rhs, x, Δt_ha) for x in xs_ha]
    res_ha_tr = identify(TrajectoryData(xs_ha, ys_ha, Δt_ha),
        HamiltonianSINDy(ham_chain_a; λ = 0.1, integrator_timestep = Δt_ha, nloops = 5);
        initial_params = [1.5, 0.8, 0.5, 1.2, 0.05])
    θ_htr = parameters(res_ha_tr)
    @test eltype(θ_htr) === Float64
    @test isapprox(abs(θ_htr[1]), ω_ham; atol = 1e-4)
    @test isapprox(θ_htr[3], 0.5; atol = 1e-4)
    @test isapprox(θ_htr[4], c_ham; atol = 1e-4)
    @test θ_htr[5] === 0.0

    # ── Case B (isempty(part.nonlinear) && !isempty(part.linear)) ──────────────────────────────
    chain_b_sindy = NestedSymbolicChain(PolynomialLayer(2, 2), Linear(5, 2))
    ps_b_s = initialparameters(Xoshiro(0), GlorotUniform(), chain_b_sindy, CPU(), Float64)
    @test isempty(parameter_partition(chain_b_sindy, ps_b_s).nonlinear)

    chain_b_ham = NestedSymbolicChain(PolynomialLayer(2, 2), Linear(5, 1))
    ps_b_h = initialparameters(Xoshiro(0), GlorotUniform(), chain_b_ham, CPU(), Float64)
    @test isempty(parameter_partition(chain_b_ham, ps_b_h).nonlinear)

    A_b = [-0.3 1.7; -1.9 -0.2]
    X_b64 = randn(rng, 2, 120)
    dX_hb64 = vcat(2.6 .* X_b64[2:2, :], -1.4 .* X_b64[1:1, :])

    for T in (Float32, Float64)
        res_bs = identify(SINDyData(T.(X_b64), T.(A_b * X_b64)),
            SINDy(chain_b_sindy; λ = T(0.05)))
        @test eltype(parameters(res_bs)) === T
        @test nterms(res_bs) == 4
        vf_bs = SINDyVectorField(res_bs)
        dy_bs = zeros(T, 2)
        vf_bs(dy_bs, T[0.7, -0.4])
        @test isapprox(dy_bs, T.(A_b) * T[0.7, -0.4]; atol = T === Float32 ? 1.0f-4 : 1e-10)

        res_bh = identify(SINDyData(T.(X_b64), T.(dX_hb64)),
            HamiltonianSINDy(chain_b_ham; λ = T(0.05)))
        @test eltype(parameters(res_bh)) === T
        @test nterms(res_bh) == 2
        vf_bh = HamiltonianSINDyVectorField(res_bh)
        dz_bh = zeros(T, 2)
        vf_bh(dz_bh, T[0.7, -0.4])
        @test isapprox(dz_bh, T[2.6 * -0.4, -1.4 * 0.7];
            atol = T === Float32 ? 1.0f-4 : 1e-10)
    end

    # Case B HamiltonianSINDy on WeakData and TrajectoryData.
    t_bh = collect(range(0.0, 3.0; length = 200))
    dt_bh = t_bh[2] - t_bh[1]
    X_bh_w = Matrix{Float64}(undef, 2, length(t_bh))
    X_bh_w[:, 1] = [1.0, 0.2]
    lin_ham_rhs(z) = [2.6 * z[2], -1.4 * z[1]]
    for k in 1:(length(t_bh) - 1)
        z = X_bh_w[:, k]
        k1 = lin_ham_rhs(z)
        k2 = lin_ham_rhs(z .+ (dt_bh / 2) .* k1)
        k3 = lin_ham_rhs(z .+ (dt_bh / 2) .* k2)
        k4 = lin_ham_rhs(z .+ dt_bh .* k3)
        X_bh_w[:, k + 1] = z .+ (dt_bh / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
    end
    res_bh_w = identify(WeakData(t_bh, X_bh_w), HamiltonianSINDy(chain_b_ham; λ = 0.05);
        test_basis = tb_wh)
    @test eltype(parameters(res_bh_w)) === Float64
    @test nterms(res_bh_w) == 2
    dz_bh_w = zeros(2)
    HamiltonianSINDyVectorField(res_bh_w)(dz_bh_w, [0.7, -0.4])
    @test isapprox(dz_bh_w, [2.6 * -0.4, -1.4 * 0.7]; atol = 1e-3)

    Δt_bh_tr = 0.02
    xs_bh_tr = [X_b64[:, j] for j in 1:30]
    ys_bh_tr = [midpoint_step_2d(lin_ham_rhs, x, Δt_bh_tr) for x in xs_bh_tr]
    res_bh_tr = identify(TrajectoryData(xs_bh_tr, ys_bh_tr, Δt_bh_tr),
        HamiltonianSINDy(chain_b_ham; λ = 0.05, integrator_timestep = Δt_bh_tr))
    @test eltype(parameters(res_bh_tr)) === Float64
    @test nterms(res_bh_tr) == 2
    dz_bh_tr = zeros(2)
    HamiltonianSINDyVectorField(res_bh_tr)(dz_bh_tr, [0.7, -0.4])
    @test isapprox(dz_bh_tr, [2.6 * -0.4, -1.4 * 0.7]; atol = 1e-4)

    # ── Case C (!isempty(part.nonlinear) && isempty(part.linear)) ──────────────────────────────
    chain_c_sindy = NestedSymbolicChain(
        PolynomialLayer(1, 1), Linear(1, 1), DictionaryLayer(1, (sin,)))
    ps_c_s = initialparameters(Xoshiro(0), GlorotUniform(), chain_c_sindy, CPU(), Float64)
    @test isempty(parameter_partition(chain_c_sindy, ps_c_s).linear)

    chain_c_ham = NestedSymbolicChain(
        PolynomialLayer(2, 1),
        MaskedAffine(Bool[1 0; 0 1]; use_bias = false),
        DictionaryLayer(2, (cos, _TestSquareOp())),
        FixedLinear([1 1])
    )
    ps_c_h = initialparameters(Xoshiro(0), GlorotUniform(), chain_c_ham, CPU(), Float64)
    @test isempty(parameter_partition(chain_c_ham, ps_c_h).linear)

    ω_c = 1.7
    α_c = 0.8
    xc_64 = reshape(collect(range(-1.2, 1.2; length = 50)), 1, :)
    dxc_64 = sin.(ω_c .* xc_64)
    # H(q, p) = cos(ω_c * q) + (α_c * p)² => q̇ = 2 α_c² p, ṗ = ω_c sin(ω_c q).
    dX_hc64 = vcat((2 * α_c^2) .* X_h64[2:2, :], ω_c .* sin.(ω_c .* X_h64[1:1, :]))

    for T in (Float32, Float64)
        res_cs = identify(SINDyData(T.(xc_64), T.(dxc_64)),
            SINDy(chain_c_sindy; λ = T(0.05)); initial_params = T[1.4])
        @test eltype(parameters(res_cs)) === T
        @test isapprox(parameters(res_cs)[1], T(ω_c); atol = T === Float32 ? 1.0f-3 : 1e-8)

        res_ch = identify(SINDyData(T.(X_h64), T.(dX_hc64)),
            HamiltonianSINDy(chain_c_ham; λ = T(0.05)); initial_params = T[1.4, 0.6])
        @test eltype(parameters(res_ch)) === T
        @test isapprox(abs(parameters(res_ch)[1]), T(ω_c);
            atol = T === Float32 ? 1.0f-3 : 1e-8)
        @test isapprox(abs(parameters(res_ch)[2]), T(α_c);
            atol = T === Float32 ? 1.0f-3 : 1e-8)
    end

    # Case C HamiltonianSINDy on WeakData and TrajectoryData.
    ham_c_rhs(z) = [2 * α_c^2 * z[2], ω_c * sin(ω_c * z[1])]
    X_ch_w = Matrix{Float64}(undef, 2, length(t_bh))
    X_ch_w[:, 1] = [0.7, 0.25]
    for k in 1:(length(t_bh) - 1)
        z = X_ch_w[:, k]
        k1 = ham_c_rhs(z)
        k2 = ham_c_rhs(z .+ (dt_bh / 2) .* k1)
        k3 = ham_c_rhs(z .+ (dt_bh / 2) .* k2)
        k4 = ham_c_rhs(z .+ dt_bh .* k3)
        X_ch_w[:, k + 1] = z .+ (dt_bh / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
    end
    res_ch_w = identify(WeakData(t_bh, X_ch_w), HamiltonianSINDy(chain_c_ham; λ = 0.05);
        initial_params = [1.4, 0.6], test_basis = tb_wh)
    @test eltype(parameters(res_ch_w)) === Float64
    @test isapprox(abs(parameters(res_ch_w)[1]), ω_c; atol = 1e-3)
    @test isapprox(abs(parameters(res_ch_w)[2]), α_c; atol = 1e-3)

    xs_ch_tr = [X_h64[:, j] for j in 1:30]
    ys_ch_tr = [midpoint_step_2d(ham_c_rhs, x, Δt_ha) for x in xs_ch_tr]
    res_ch_tr = identify(TrajectoryData(xs_ch_tr, ys_ch_tr, Δt_ha),
        HamiltonianSINDy(chain_c_ham; λ = 0.05, integrator_timestep = Δt_ha);
        initial_params = [1.4, 0.6])
    @test eltype(parameters(res_ch_tr)) === Float64
    @test isapprox(abs(parameters(res_ch_tr)[1]), ω_c; atol = 1e-4)
    @test isapprox(abs(parameters(res_ch_tr)[2]), α_c; atol = 1e-4)

    # ── Guard tests for parametric Chain ───────────────────────────────────────────────────────
    data_1d = SINDyData(x1_64, dx1_64)
    data_2d = SINDyData(X_h64, dX_h64)

    # Wrong input_dimension / output_dimension for SINDy.
    @test_throws r"^DimensionMismatch: parametric Chain expects input dimension 1, got 2$" identify(
        data_2d, SINDy(chain_a_sindy; λ = 0.05))
    bad_out_sindy = NestedSymbolicChain(
        PolynomialLayer(1, 1), Linear(1, 2), DictionaryLayer(2, (exp, sin)), Linear(2, 2))
    @test_throws r"^DimensionMismatch: parametric Chain for SINDy expects output dimension 1, got 2$" identify(
        data_1d, SINDy(bad_out_sindy; λ = 0.05))

    # Wrong input_dimension / output_dimension / odd dimension for HamiltonianSINDy.
    @test_throws r"^DimensionMismatch: parametric Chain expects input dimension 2, got 4$" identify(
        SINDyData(randn(rng, 4, 20), randn(rng, 4, 20)),
        HamiltonianSINDy(ham_chain_a; λ = 0.05))
    bad_out_ham = NestedSymbolicChain(
        PolynomialLayer(2, 1), Linear(2, 2), DictionaryLayer(2, (cos, sin)), Linear(2, 2))
    @test_throws r"^DimensionMismatch: parametric Chain for HamiltonianSINDy expects output dimension 1, got 2$" identify(
        data_2d, HamiltonianSINDy(bad_out_ham; λ = 0.05))
    bad_odd_ham = NestedSymbolicChain(
        PolynomialLayer(3, 1), Linear(3, 2), DictionaryLayer(2, (cos, sin)), Linear(2, 1))
    @test_throws r"^ArgumentError: a Hamiltonian system needs an even state dimension, got 3$" identify(
        SINDyData(randn(rng, 3, 20), randn(rng, 3, 20)),
        HamiltonianSINDy(bad_odd_ham; λ = 0.05))

    # Wrong initial_params length, non-finite values, offset array, bad type.
    @test_throws r"^DimensionMismatch: initial_params has length 2, expected 6$" identify(
        data_1d, SINDy(chain_a_sindy; λ = 0.05); initial_params = [1.0, 2.0])
    @test_throws r"^ArgumentError: initial_params contains non-finite values$" identify(
        data_1d, SINDy(chain_a_sindy; λ = 0.05);
        initial_params = [NaN, 1.0, 1.0, 0.0, 0.0, 0.0])
    @test_throws r"^ArgumentError: initial_params contains non-finite values$" identify(
        data_1d, SINDy(chain_a_sindy; λ = 0.05);
        initial_params = [Inf, 1.0, 1.0, 0.0, 0.0, 0.0])
    @test_throws r"^ArgumentError: offset arrays are not supported" identify(
        data_1d, SINDy(chain_a_sindy; λ = 0.05);
        initial_params = _ZeroBasedChainVec(zeros(6)))
    @test_throws r"^ArgumentError: initial_params must be nothing, a NetworkParameters, or an AbstractVector" identify(
        data_1d, SINDy(chain_a_sindy; λ = 0.05); initial_params = :bad)
    @test_throws r"^ArgumentError: initial_params contains non-finite values$" identify(
        data_2d, HamiltonianSINDy(ham_chain_a; λ = 0.05);
        initial_params = [NaN, 1.0, 0.0, 0.0, 0.0])

    # Non-finite training data rejected.
    x_nan = copy(x1_64)
    x_nan[1, 1] = NaN
    dx_inf = copy(dx1_64)
    dx_inf[1, 1] = Inf
    @test_throws r"^ArgumentError: state data x contains non-finite values$" identify(
        SINDyData(x_nan, dx1_64), SINDy(chain_a_sindy; λ = 0.05))
    @test_throws r"^ArgumentError: derivative data ẋ contains non-finite values$" identify(
        SINDyData(x1_64, dx_inf), SINDy(chain_a_sindy; λ = 0.05))

    # Linear-only solvers rejected when !isempty(part.nonlinear).
    for lin_solver in (JuliaLeastSquare(), LinearLeastSquaresSolver())
        @test_throws r"^ArgumentError: parametric Chain with nonlinear parameters requires a nonlinear solver" identify(
            data_1d, SINDy(chain_a_sindy; λ = 0.05); solver = lin_solver)
        @test_throws r"^ArgumentError: parametric Chain with nonlinear parameters requires a nonlinear solver" identify(
            data_2d, HamiltonianSINDy(ham_chain_a; λ = 0.05); solver = lin_solver)
    end

    # Non-nothing constraints rejected when !isempty(part.nonlinear).
    @test_throws r"^ArgumentError: constraints are not supported for parametric Chain with nonlinear parameters$" identify(
        data_1d, SINDy(chain_a_sindy; λ = 0.05); constraints = exclude(6, 1))
    @test_throws r"^ArgumentError: constraints are not supported for parametric Chain with nonlinear parameters$" identify(
        data_2d, HamiltonianSINDy(ham_chain_a; λ = 0.05); constraints = exclude(5, 1))

    # normalize_columns = true rejected across all nonlinear parametric Chain paths.
    @test_throws r"^ArgumentError: normalize_columns = true is not supported for parametric Chain with nonlinear parameters$" identify(
        data_1d, SINDy(chain_a_sindy; λ = 0.05, normalize_columns = true))
    @test_throws r"^ArgumentError: normalize_columns = true is not supported for parametric Chain with nonlinear parameters$" identify(
        data_2d, HamiltonianSINDy(ham_chain_a; λ = 0.05, normalize_columns = true))
    @test_throws r"^ArgumentError: normalize_columns = true is not supported for parametric Chain with nonlinear parameters$" identify(
        TrajectoryData(xs_ha, ys_ha, Δt_ha),
        HamiltonianSINDy(ham_chain_a; λ = 0.05, integrator_timestep = Δt_ha,
            normalize_columns = true))

    # Small-scale Float32 STALLED with fnorm ≈ data_norm must throw ErrorException.
    c_h_stall = NestedSymbolicChain(
        FixedLinear([1 0]), Linear(1, 1), DictionaryLayer(1, (cos,)), Linear(1, 1))
    Xh32_s = Float32.(vcat(
        transpose(collect(range(-1.0, 1.0; length = 50))),
        transpose(collect(range(-0.5, 0.5; length = 50)))))
    dXh32_s = Float32.(1e-8 .* vcat(
        transpose(sin.(20.0 .* Xh32_s[1, :])),
        transpose(cos.(20.0 .* Xh32_s[1, :]))))
    @test_throws r"^NonlinearLeastSquaresSolver did not converge: code = STALLED" identify(
        SINDyData(Xh32_s, dXh32_s),
        HamiltonianSINDy(c_h_stall; λ = 0.0f0);
        initial_params = Float32[0.0, 0.0])
end
