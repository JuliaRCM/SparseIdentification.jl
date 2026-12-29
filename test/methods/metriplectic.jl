using AbstractNeuralNetworks: NestedSymbolicChain, PolynomialLayer, Linear
using GeometricBase: GeometricBase, NullParameters, interface_violations
using GeometricEquations: GeometricEquations, MetriplecticODEProblem, ODEProblem,
                          PoissonODEProblem, hasentropy, hashamiltonian, hasinvariants,
                          hasmetric, haspoisson, hasvectorfield, invariants,
                          isconstantbracket, isconstantmetric
using GeometricIntegrators: GeometricSolution, ImplicitMidpoint, integrate
using LinearAlgebra
using Random
using SparseIdentification
using Symbolics: Symbolics, Num, substitute
using Test

using SparseIdentification: isenergypreserving, isexplicit, isimplicit, issymplectic

include(joinpath(@__DIR__, "..", "helpers", "allocations.jl"))

# Minimal 0-based matrix wrapper for testing 1-based indexing guards without extra test deps.
struct ZeroBasedMatrix{T} <: AbstractMatrix{T}
    data::Matrix{T}
end
Base.size(A::ZeroBasedMatrix) = size(A.data)
Base.axes(A::ZeroBasedMatrix) = (0:(size(A.data, 1) - 1), 0:(size(A.data, 2) - 1))
Base.getindex(A::ZeroBasedMatrix, i::Int, j::Int) = A.data[i + 1, j + 1]

# 3D GENERIC damped nonlinear oscillator:
#   z = (q, p, S)
#   H = 0.5 p² - 3 cos(q) + S,   S_ent = S
#   P = [0 1 0; -1 0 0; 0 0 0],  G(z) = 0.04 [0 0 0; 0 1 -p; 0 -p p²]
#   ż = (p, -3 sin(q) - 0.04 p, 0.04 p²)
const DAMPED_OSC_P = [0.0 1.0 0.0; -1.0 0.0 0.0; 0.0 0.0 0.0]

function damped_osc_G(z)
    p = z[2]
    γ = oftype(p, 0.04)
    z0 = zero(p)
    z1 = one(p)
    return γ .* [z0 z0 z0; z0 z1 -p; z0 -p p^2]
end

function damped_osc_f(z)
    T = eltype(z)
    return T[z[2], -T(3) * sin(z[1]) - T(0.04) * z[2], T(0.04) * z[2] ^ 2]
end

function midpoint_step(f, z, dt)
    T = eltype(z)
    k = f(z)
    tol = T(16) * eps(T)
    for _ in 1:60
        kn = f(z .+ (dt / T(2)) .* k)
        norm(kn .- k) ≤ tol * max(one(T), norm(kn)) && return z .+ dt .* kn
        k = kn
    end
    return z .+ dt .* k
end

function max_degeneracy_residuals(res::MetriplecticSINDyResult, X::AbstractMatrix, P_fn, G_fn)
    mf = functions(res)
    T = eltype(X)
    nd = size(X, 1)
    gH = Vector{T}(undef, nd)
    gS = Vector{T}(undef, nd)
    params = (a = parameters(res),)
    max_GH = zero(real(T))
    max_PS = zero(real(T))
    for j in axes(X, 2)
        z = view(X, :, j)
        mf.∇H(gH, zero(real(T)), z, params)
        mf.∇S(gS, zero(real(T)), z, params)
        max_GH = max(max_GH, norm(G_fn(z) * gH))
        max_PS = max(max_PS, norm(P_fn(z) * gS))
    end
    return (max_GH, max_PS)
end

@testset "Metric structures: ConstantMetric and MetricStructure" begin
    # Valid constant metrics: SPD, rank-deficient PSD, zero, 1×1, small negative roundoff.
    G_spd = [1.5 -0.3; -0.3 0.8]
    cm = ConstantMetric(G_spd)
    @test cm isa AbstractMetricStructure
    @test cm.G == G_spd
    # Defensive copy: mutating original matrix must not affect stored copy.
    G_spd[1, 1] = 99.0
    @test cm.G[1, 1] == 1.5

    @test ConstantMetric([1.0 1.0; 1.0 1.0]).G == [1.0 1.0; 1.0 1.0]
    @test ConstantMetric(zeros(2, 2)).G == zeros(2, 2)
    @test ConstantMetric(reshape([2.5], 1, 1)).G == reshape([2.5], 1, 1)
    @test ConstantMetric([1.0 0.0; 0.0 -1e-15]).G[1, 1] == 1.0
    @test ConstantMetric(Float32[2.0 0.0; 0.0 1.0]).G isa Matrix{Float32}
    @test ConstantMetric(Int[2 0; 0 1]).G isa Matrix{Int}

    # Invalid ConstantMetric inputs.
    @test_throws r"^DimensionMismatch: ConstantMetric must be square, got size \(2, 3\)" ConstantMetric(
        [1.0 0.0 0.0; 0.0 1.0 0.0])
    @test_throws r"^ArgumentError: ConstantMetric must have dimension ≥ 1, got 0" ConstantMetric(
        zeros(0, 0))
    @test_throws r"^ArgumentError: ConstantMetric must be symmetric" ConstantMetric(
        [1.0 0.5; 0.0 1.0])
    @test_throws r"^ArgumentError: ConstantMetric must be positive semidefinite" ConstantMetric(
        [1.0 0.0; 0.0 -0.1])
    @test_throws r"^ArgumentError: ConstantMetric must be positive semidefinite" ConstantMetric(
        [1.0 2.0; 2.0 1.0])
    @test_throws r"^ArgumentError: ConstantMetric must be positive semidefinite" ConstantMetric(
        -1e-20 .* [1.0 0.0; 0.0 1.0])
    @test_throws r"^ArgumentError: ConstantMetric must be positive semidefinite" ConstantMetric(
        reshape([-nextfloat(0.0)], 1, 1))
    @test_throws r"^ArgumentError: ConstantMetric must be positive semidefinite" ConstantMetric(
        reshape([-nextfloat(0.0f0)], 1, 1))
    @test_throws r"^ArgumentError: ConstantMetric contains non-finite entries" ConstantMetric(
        [1.0 NaN; NaN 1.0])
    @test_throws r"^ArgumentError: ConstantMetric contains non-finite entries" ConstantMetric(
        [Inf 0.0; 0.0 1.0])
    @test_throws r"^ArgumentError: ConstantMetric must have real numeric entries" ConstantMetric(
        ComplexF64[1.0 0.0; 0.0 1.0])
    @test_throws r"^ArgumentError: offset arrays are not supported" ConstantMetric(
        ZeroBasedMatrix([1.0 0.0; 0.0 1.0]))

    # MetricStructure validation.
    @test_throws r"^ArgumentError: MetricStructure expects a callable G\(z\)" MetricStructure(
        42)
    ms = MetricStructure(damped_osc_G)
    @test ms isa AbstractMetricStructure

    # Runtime validation of MetricStructure on snapshots.
    rng = Random.Xoshiro(11)
    X2 = randn(rng, 2, 10)
    dX2 = randn(rng, 2, 10)
    sb = hamiltonian_basis(polyorder = 2)
    @test_throws r"^ArgumentError: MetricStructure G\(z\) at snapshot 1 must be symmetric" identify(
        SINDyData(X2, dX2),
        MetriplecticSINDy(sb; metric = MetricStructure(z -> [1.0 0.5; 0.0 1.0])))
    @test_throws r"^ArgumentError: MetricStructure G\(z\) at snapshot 1 must be positive semidefinite" identify(
        SINDyData(X2, dX2),
        MetriplecticSINDy(sb; metric = MetricStructure(z -> [1.0 0.0; 0.0 -0.2])))
    @test_throws r"^ArgumentError: MetricStructure G\(z\) at snapshot 1 must be positive semidefinite" identify(
        SINDyData(X2, dX2),
        MetriplecticSINDy(sb;
            metric = MetricStructure(z -> [-nextfloat(0.0) 0.0; 0.0 0.0])))
    @test_throws r"^DimensionMismatch: MetricStructure G\(z\) returned size \(3, 3\), expected \(2, 2\)" identify(
        SINDyData(X2, dX2),
        MetriplecticSINDy(sb; metric = MetricStructure(z -> Matrix{Float64}(I, 3, 3))))
    @test_throws r"^ArgumentError: MetricStructure G\(z\) at snapshot 1 contains non-finite entries" identify(
        SINDyData(X2, dX2),
        MetriplecticSINDy(sb; metric = MetricStructure(z -> [1.0 NaN; NaN 1.0])))
end

@testset "MetriplecticSINDy constructor, traits, and validation" begin
    hb = hamiltonian_basis(polyorder = 2)
    sb = hamiltonian_basis(polyorder = 2)
    G2 = [1.0 0.0; 0.0 1.0]

    # Bare matrix normalisation for both poisson and metric.
    m_bare = MetriplecticSINDy(hb, sb;
        poisson = [0.0 1.0; -1.0 0.0], metric = G2, λ = 0.05)
    @test m_bare.poisson isa ConstantStructure
    @test m_bare.metric isa ConstantMetric
    @test basis(m_bare) == (H = hb, S = sb)
    @test name(m_bare) == "MetriplecticSINDy"
    @test !isempty(description(m_bare))
    @test occursin("10.1016/0167-2789(86)90209-5", reference(m_bare))
    @test !issymplectic(m_bare)
    @test !isenergypreserving(m_bare)
    @test !isexplicit(m_bare)
    @test isimplicit(m_bare)
    @test isempty(interface_violations(m_bare))

    m_deg = MetriplecticSINDy(hb, sb;
        poisson = CanonicalSymplectic(), metric = ConstantMetric(G2),
        enforce_degeneracy = true)
    @test !isenergypreserving(m_deg)
    @test isempty(interface_violations(m_deg))

    m_diss = MetriplecticSINDy(sb; metric = G2)
    @test m_diss.poisson === nothing
    @test m_diss.H_basis === nothing
    @test !isenergypreserving(m_diss)
    @test basis(m_diss) == (H = nothing, S = sb)
    @test isempty(interface_violations(m_diss))

    # Guard checks.
    @test_throws r"^ArgumentError: poisson and H_basis must either both be provided or both be nothing" MetriplecticSINDy(
        hb, sb; poisson = nothing, metric = G2)
    @test_throws r"^ArgumentError: poisson and H_basis must either both be provided or both be nothing" MetriplecticSINDy(
        nothing, sb; poisson = CanonicalSymplectic(), metric = G2)
    @test_throws r"^ArgumentError: enforce_degeneracy = true requires both poisson and H_basis to be provided" MetriplecticSINDy(
        sb; metric = G2, enforce_degeneracy = true)
    @test_throws r"^ArgumentError: sparsity threshold λ must be finite and ≥ 0" MetriplecticSINDy(
        sb; metric = G2, λ = -0.1)
    @test_throws r"^ArgumentError: ridge penalty γ must be finite and ≥ 0" MetriplecticSINDy(
        sb; metric = G2, γ = -0.1)
    @test_throws r"^ArgumentError: integrator_timestep must be finite and > 0" MetriplecticSINDy(
        sb; metric = G2, integrator_timestep = 0.0)
    @test_throws r"^ArgumentError: nloops must be ≥ 0" MetriplecticSINDy(
        sb; metric = G2, nloops = -1)
    @test_throws r"^ArgumentError: stepper must be an AbstractFlowMapStepper" MetriplecticSINDy(
        sb; metric = G2, stepper = :bad)
    @test_throws r"^ArgumentError: metric must be an AbstractMetricStructure" MetriplecticSINDy(
        sb; metric = :bad)

    # Reject parametric Chain, accept parameterless Chain.
    pchain = NestedSymbolicChain(Linear(2, 2))
    @test_throws r"^ArgumentError: MetriplecticSINDy requires a parameterless Chain" MetriplecticSINDy(
        pchain; metric = G2)
    plchain = NestedSymbolicChain(PolynomialLayer(2, 2))
    @test metriplectic_functions(plchain, 2; metric = G2).nparam_S == 5

    # Reject constant-only bases and incompatible dimensions.
    @test_throws r"^ArgumentError: S_basis has no identifiable terms" metriplectic_functions(
        PolynomialBasis(0), 2; metric = G2)
    @test_throws r"^ArgumentError: H_basis has no identifiable terms" metriplectic_functions(
        PolynomialBasis(0), sb, 2; poisson = CanonicalSymplectic(), metric = G2)
    @test_throws r"^ArgumentError: CanonicalSymplectic poisson structure requires an even state dimension ≥ 2, got 3" metriplectic_functions(
        hb, sb, 3; poisson = CanonicalSymplectic(),
        metric = ConstantMetric(Matrix{Float64}(I, 3, 3)))
    @test_throws r"^DimensionMismatch: state dimension 3 does not match ConstantMetric matrix size \(2, 2\)" metriplectic_functions(
        sb, 3; metric = G2)
end

@testset "3D GENERIC damped nonlinear oscillator (SINDyData, WeakData, TrajectoryData)" begin
    rng = Random.Xoshiro(1234)
    H_basis = hamiltonian_basis(polyorder = 2, trigonometric = 1)
    S_basis = hamiltonian_basis(polyorder = 2)

    # Snapshot data for SINDyData (drawn in Float64, rounded to T).
    X64 = randn(rng, 3, 80)
    dX64 = reduce(hcat, [damped_osc_f(X64[:, j]) for j in axes(X64, 2)])

    # Expected indices in strip_constants(H_basis, z) and strip_constants(S_basis, z):
    # H_basis (15 terms): z₁, z₂, z₃, z₁², z₁z₂, z₁z₃, z₂², z₂z₃, z₃², sin(z₁..3), cos(z₁..3)
    #   z₃ => idx 3 (coeff 1.0), z₂² => idx 7 (coeff 0.5), cos(z₁) => idx 13 (coeff -3.0)
    # S_basis (9 terms): z₁, z₂, z₃, ...
    #   z₃ => idx 3 (coeff 1.0)
    @testset "SINDyData ($T)" for T in (Float32, Float64)
        X = T.(X64)
        dX = T.(dX64)
        atol = T === Float32 ? 1.0f-4 : 1e-12

        # Without degeneracy: vector field is still recovered accurately.
        m_plain = MetriplecticSINDy(H_basis, S_basis;
            poisson = ConstantStructure(DAMPED_OSC_P),
            metric = MetricStructure(damped_osc_G), λ = 0.05)
        res_plain = identify(SINDyData(X, dX), m_plain)
        @test eltype(parameters(res_plain)) === T
        @test datatype(res_plain) === T
        @test statedimension(res_plain) == 3
        @test parameters(res_plain) ==
              vcat(res_plain.H_coefficients, res_plain.S_coefficients)
        vf_plain = MetriplecticSINDyVectorField(res_plain)
        z_probe = T[0.6, -0.8, 0.4]
        @test vf_plain(z_probe) ≈ damped_osc_f(z_probe) atol = atol

        # With degeneracy: recovers full H = 0.5 p² - 3 cos(q) + S and S_ent = S.
        m_deg = MetriplecticSINDy(H_basis, S_basis;
            poisson = ConstantStructure(DAMPED_OSC_P),
            metric = MetricStructure(damped_osc_G), λ = 0.05,
            enforce_degeneracy = true)
        res_deg = identify(SINDyData(X, dX), m_deg)
        @test eltype(parameters(res_deg)) === T
        @test nterms(res_deg) == 4
        @test res_deg.H_coefficients[3] ≈ T(1.0) atol = atol
        @test res_deg.H_coefficients[7] ≈ T(0.5) atol = atol
        @test res_deg.H_coefficients[13] ≈ T(-3.0) atol = atol
        @test all(iszero, res_deg.H_coefficients[setdiff(1:15, (3, 7, 13))])
        @test res_deg.S_coefficients[3] ≈ T(1.0) atol = atol
        @test all(iszero, res_deg.S_coefficients[setdiff(1:9, (3,))])

        max_GH, max_PS = max_degeneracy_residuals(res_deg, X, _ -> DAMPED_OSC_P, damped_osc_G)
        deg_tol = T === Float32 ? 1.0f-5 : 1e-12
        @test max_GH ≤ deg_tol
        @test max_PS ≤ deg_tol

        # Check normalize_columns = true, ridge γ > 0 (dyadic Float64 preserves Float32),
        # and LinearLeastSquaresSolver.
        m_norm = MetriplecticSINDy(H_basis, S_basis;
            poisson = ConstantStructure(DAMPED_OSC_P),
            metric = MetricStructure(damped_osc_G), λ = 0.05,
            normalize_columns = true, γ = 2.0^-20, enforce_degeneracy = true,
            solver = LinearLeastSquaresSolver())
        res_norm = identify(SINDyData(X, dX), m_norm)
        @test eltype(parameters(res_norm)) === T
        ridge_atol = T === Float32 ? 1.0f-3 : 1e-4
        @test res_norm.H_coefficients[3] ≈ T(1.0) atol = ridge_atol
        @test res_norm.H_coefficients[7] ≈ T(0.5) atol = ridge_atol
        @test res_norm.H_coefficients[13] ≈ T(-3.0) atol = ridge_atol
        @test res_norm.S_coefficients[3] ≈ T(1.0) atol = ridge_atol

        # Non-dyadic Float64 ridge γ widens Float32 cleanly without corrupting degeneracy.
        if T === Float32
            m_wide = MetriplecticSINDy(H_basis, S_basis;
                poisson = ConstantStructure(DAMPED_OSC_P),
                metric = MetricStructure(damped_osc_G), λ = 0.05,
                normalize_columns = true, γ = 1e-6, enforce_degeneracy = true,
                solver = LinearLeastSquaresSolver())
            res_wide = identify(SINDyData(X, dX), m_wide)
            @test eltype(parameters(res_wide)) === Float64
            @test res_wide.H_coefficients[3] ≈ 1.0 atol = 1e-3
            @test res_wide.H_coefficients[7] ≈ 0.5 atol = 1e-3
            @test res_wide.H_coefficients[13] ≈ -3.0 atol = 1e-3
            @test res_wide.S_coefficients[3] ≈ 1.0 atol = 1e-3
        end
    end

    # Trajectory for WeakData and TrajectoryData.
    dt = 0.02
    N_steps = 200
    ts64 = collect(0.0:dt:(N_steps * dt))
    Z64 = Matrix{Float64}(undef, 3, N_steps + 1)
    Z64[:, 1] = [1.2, 0.8, 0.0]
    for k in 1:N_steps
        Z64[:, k + 1] = midpoint_step(damped_osc_f, Z64[:, k], dt)
    end

    m_deg = MetriplecticSINDy(H_basis, S_basis;
        poisson = ConstantStructure(DAMPED_OSC_P),
        metric = MetricStructure(damped_osc_G), λ = 0.05,
        enforce_degeneracy = true)

    @testset "WeakData ($T)" for T in (Float32, Float64)
        res_w = identify(WeakData(T.(ts64), T.(Z64)), m_deg)
        @test eltype(parameters(res_w)) === T
        @test nterms(res_w) == 4
        @test res_w.H_coefficients[3] ≈ T(1.0) atol = T(5e-3)
        @test res_w.H_coefficients[7] ≈ T(0.5) atol = T(5e-3)
        @test res_w.H_coefficients[13] ≈ T(-3.0) atol = T(5e-3)
        @test res_w.S_coefficients[3] ≈ T(1.0) atol = T(5e-3)
        max_GH, max_PS = max_degeneracy_residuals(res_w, T.(Z64), _ -> DAMPED_OSC_P, damped_osc_G)
        deg_tol = T === Float32 ? 1.0f-5 : 1e-12
        @test max_GH ≤ deg_tol
        @test max_PS ≤ deg_tol
    end

    # State pairs for TrajectoryData (well-conditioned across all 3 state coordinates).
    X_pair64 = randn(rng, 3, 50)
    Y_pair64 = reduce(hcat, [midpoint_step(damped_osc_f, X_pair64[:, j], dt)
                             for j in axes(X_pair64, 2)])

    @testset "TrajectoryData ($T)" for T in (Float32, Float64)
        res_t = identify(TrajectoryData(T.(X_pair64), T.(Y_pair64), T(dt)), m_deg)
        @test eltype(parameters(res_t)) === T
        @test nterms(res_t) == 4
        atol = T === Float32 ? 5.0f-3 : 1e-6
        @test res_t.H_coefficients[3] ≈ T(1.0) atol = atol
        @test res_t.H_coefficients[7] ≈ T(0.5) atol = atol
        @test res_t.H_coefficients[13] ≈ T(-3.0) atol = atol
        @test res_t.S_coefficients[3] ≈ T(1.0) atol = atol
    end

    # TrajectoryData with Gauss2Step, normalize_columns = true, and user constraints.
    m_gauss = MetriplecticSINDy(H_basis, S_basis;
        poisson = ConstantStructure(DAMPED_OSC_P),
        metric = MetricStructure(damped_osc_G), λ = 0.05,
        normalize_columns = true, stepper = Gauss2Step(),
        enforce_degeneracy = true)
    c_fix = fixed(24, 13 => -3.0)
    res_gauss = identify(
        TrajectoryData(X_pair64[:, 1:25], Y_pair64[:, 1:25], dt),
        m_gauss; constraints = c_fix)
    @test res_gauss.H_coefficients[13] ≈ -3.0 atol = 1e-12
    @test res_gauss.H_coefficients[3] ≈ 1.0 atol = 1e-3
    @test res_gauss.H_coefficients[7] ≈ 0.5 atol = 1e-3
    @test res_gauss.S_coefficients[3] ≈ 1.0 atol = 1e-3

    # WeakData with user constraints combined with enforce_degeneracy = true.
    res_wc = identify(WeakData(ts64, Z64), m_deg; constraints = c_fix)
    @test res_wc.H_coefficients[13] ≈ -3.0 atol = 1e-12
    @test res_wc.H_coefficients[3] ≈ 1.0 atol = 5e-3
    @test res_wc.S_coefficients[3] ≈ 1.0 atol = 5e-3

    # Mismatched integrator_timestep is rejected on TrajectoryData.
    m_fixed_dt = MetriplecticSINDy(H_basis, S_basis;
        poisson = ConstantStructure(DAMPED_OSC_P),
        metric = MetricStructure(damped_osc_G),
        integrator_timestep = 0.05)
    @test_throws r"^ArgumentError: the step of the data is 0.02, but MetriplecticSINDy integrates at" identify(
        TrajectoryData(X_pair64[:, 1:10], Y_pair64[:, 1:10], dt), m_fixed_dt)
end

@testset "Purely dissipative gradient flow (2D and 1D)" begin
    rng = Random.Xoshiro(2025)
    # 2D gradient flow: ż = G ∇S(z) with non-diagonal SPD G and cubic+quadratic S:
    #   S(z₁, z₂) = -0.7 z₁² + 0.3 z₁ z₂ - 0.5 z₂² - 0.25 z₁³
    #   ∇S(z) = [-1.4 z₁ + 0.3 z₂ - 0.75 z₁², 0.3 z₁ - 1.0 z₂]
    G2 = [1.3 -0.4; -0.4 0.8]
    gradS_true(z) = [
        -1.4 * z[1] + 0.3 * z[2] - 0.75 * z[1]^2,
        0.3 * z[1] - 1.0 * z[2]
    ]
    f_grad(z) = eltype(z).(G2) * eltype(z).(gradS_true(z))

    S_basis = hamiltonian_basis(polyorder = 3)
    # strip_constants(polyorder=3, 2D) order:
    # 1: z₁, 2: z₂, 3: z₁², 4: z₁z₂, 5: z₂², 6: z₁³, 7: z₁²z₂, 8: z₁z₂², 9: z₂³
    expected_S = [0.0, 0.0, -0.7, 0.3, -0.5, -0.25, 0.0, 0.0, 0.0]

    X64 = randn(rng, 2, 70)
    dX64 = reduce(hcat, [f_grad(X64[:, j]) for j in axes(X64, 2)])

    m_diss = MetriplecticSINDy(S_basis; metric = ConstantMetric(G2), λ = 0.05)

    @testset "SINDyData ($T)" for T in (Float32, Float64)
        res = identify(SINDyData(T.(X64), T.(dX64)), m_diss)
        @test eltype(parameters(res)) === T
        @test isempty(res.H_coefficients)
        @test res.H_expr === nothing
        @test equations(res).H === nothing
        @test nterms(res) == 4
        atol = T === Float32 ? 1.0f-4 : 1e-12
        @test res.S_coefficients ≈ T.(expected_S) atol = atol
    end

    # Trajectory for WeakData and TrajectoryData.
    dt = 0.01
    N_steps = 250
    ts64 = collect(0.0:dt:(N_steps * dt))
    Z64 = Matrix{Float64}(undef, 2, N_steps + 1)
    Z64[:, 1] = [1.1, -0.9]
    for k in 1:N_steps
        Z64[:, k + 1] = midpoint_step(f_grad, Z64[:, k], dt)
    end

    @testset "WeakData ($T)" for T in (Float32, Float64)
        res_w = identify(WeakData(T.(ts64), T.(Z64)), m_diss)
        @test eltype(parameters(res_w)) === T
        @test nterms(res_w) == 4
        @test res_w.S_coefficients ≈ T.(expected_S) atol = T(5e-3)
    end

    X_p64 = 0.8 .* randn(rng, 2, 40)
    Y_p64 = reduce(hcat, [midpoint_step(f_grad, X_p64[:, j], dt) for j in axes(X_p64, 2)])

    @testset "TrajectoryData ($T)" for T in (Float32, Float64)
        res_t = identify(TrajectoryData(T.(X_p64), T.(Y_p64), T(dt)), m_diss)
        @test eltype(parameters(res_t)) === T
        @test nterms(res_t) == 4
        atol = T === Float32 ? 5.0f-3 : 1e-6
        @test res_t.S_coefficients ≈ T.(expected_S) atol = atol
    end

    # Non-zero ridge penalty widens Float32 TrajectoryData working precision so large finite γ
    # does not overflow to Inf -> NaN in the nonlinear flow-map solver.
    m_ridge_big = MetriplecticSINDy(
        S_basis; metric = ConstantMetric(G2), λ = 0.0, γ = 1e40, nloops = 1)
    res_big_γ = identify(
        TrajectoryData(Float32.(X_p64[:, 1:15]), Float32.(Y_p64[:, 1:15]), Float32(dt)),
        m_ridge_big)
    @test eltype(parameters(res_big_γ)) === Float64
    @test all(isfinite, parameters(res_big_γ))

    # 1D purely dissipative gradient flow: ż = 2.0 * d/dz(-0.6 z²) = -2.4 z.
    X1 = reshape(collect(range(-1.5, 1.5; length = 30)), 1, :)
    dX1 = -2.4 .* X1
    res1 = identify(SINDyData(X1, dX1),
        MetriplecticSINDy(hamiltonian_basis(polyorder = 2);
            metric = ConstantMetric(reshape([2.0], 1, 1)), λ = 0.05))
    @test statedimension(res1) == 1
    @test res1.S_coefficients ≈ [0.0, -0.6] atol = 1e-12
end

@testset "Degeneracy enforcement under noise, redundant basis, and rotated coordinates" begin
    rng = Random.Xoshiro(77)
    H_basis = hamiltonian_basis(polyorder = 2, trigonometric = 1)
    S_basis = hamiltonian_basis(polyorder = 2, trigonometric = 1)

    X = randn(rng, 3, 120)
    dX_clean = reduce(hcat, [damped_osc_f(X[:, j]) for j in axes(X, 2)])
    dX_noisy = dX_clean .+ 1e-2 .* randn(rng, size(dX_clean))

    # Without degeneracy enforcement, noise + redundant basis leaks H and S across brackets.
    m_no_deg = MetriplecticSINDy(H_basis, S_basis;
        poisson = ConstantStructure(DAMPED_OSC_P),
        metric = MetricStructure(damped_osc_G), λ = 0.05,
        enforce_degeneracy = false)
    res_no_deg = identify(SINDyData(X, dX_noisy), m_no_deg)
    gh_no, ps_no = max_degeneracy_residuals(res_no_deg, X, _ -> DAMPED_OSC_P, damped_osc_G)
    @test gh_no > 1e-2
    @test ps_no > 1e-2

    # With degeneracy enforcement, both G ∇H = 0 and P ∇S = 0 hold to near machine precision.
    m_deg = MetriplecticSINDy(H_basis, S_basis;
        poisson = ConstantStructure(DAMPED_OSC_P),
        metric = MetricStructure(damped_osc_G), λ = 0.05,
        enforce_degeneracy = true)
    res_deg = identify(SINDyData(X, dX_noisy), m_deg)
    gh_yes, ps_yes = max_degeneracy_residuals(res_deg, X, _ -> DAMPED_OSC_P, damped_osc_G)
    @test gh_yes < 1e-12
    @test ps_yes < 1e-12
    @test res_deg.H_coefficients[3] ≈ 1.0 atol = 2e-2
    @test res_deg.H_coefficients[7] ≈ 0.5 atol = 2e-2
    @test res_deg.H_coefficients[13] ≈ -3.0 atol = 2e-2
    @test res_deg.S_coefficients[3] ≈ 1.0 atol = 5e-2

    # User LinearConstraints combined with enforce_degeneracy = true.
    nparam_tot = functions(res_deg).nparam
    c_user = fixed(nparam_tot, 13 => -3.0)
    res_both = identify(SINDyData(X, dX_noisy), m_deg; constraints = c_user)
    @test res_both.H_coefficients[13] ≈ -3.0 atol = 1e-12
    gh_both, ps_both = max_degeneracy_residuals(res_both, X, _ -> DAMPED_OSC_P, damped_osc_G)
    @test gh_both < 1e-12
    @test ps_both < 1e-12

    # Dense rotated coordinate system: Q = orthogonal rotation of a 3D quadratic metriplectic system.
    # Original: P₀ = [0 1 0; -1 0 0; 0 0 0], G₀ = diag(0, 0, 0.5), H₀ = 0.5(u₁² + u₂²), S₀ = 0.8 u₃².
    Q = Matrix(qr(randn(rng, 3, 3)).Q)
    P_rot = Q * DAMPED_OSC_P * transpose(Q)
    G_rot = Q * Diagonal([0.0, 0.0, 0.5]) * transpose(Q)
    f_rot(z) = begin
        u = transpose(Q) * z
        Q * [u[2], -u[1], 0.8 * u[3]]
    end
    X_rot = randn(rng, 3, 90)
    dX_rot = reduce(hcat, [f_rot(X_rot[:, j]) for j in axes(X_rot, 2)])
    b_quad = hamiltonian_basis(polyorder = 2)
    res_rot = identify(SINDyData(X_rot, dX_rot),
        MetriplecticSINDy(b_quad, b_quad;
            poisson = ConstantStructure(P_rot), metric = ConstantMetric(G_rot),
            λ = 1e-3, enforce_degeneracy = true))
    gh_rot, ps_rot = max_degeneracy_residuals(res_rot, X_rot, _ -> P_rot, _ -> G_rot)
    @test gh_rot < 1e-12
    @test ps_rot < 1e-12
    vf_rot = MetriplecticSINDyVectorField(res_rot)
    z_rot_probe = [0.4, -0.7, 0.9]
    @test vf_rot(z_rot_probe) ≈ f_rot(z_rot_probe) atol = 1e-11

    # Multi-scale libraries: exponential terms must not mask polynomial degeneracy constraints
    # (full-rank and rank-deficient cases, in Float64 and Float32).
    G_diag3 = Diagonal([0.0, 0.0, 1.0]) |> Matrix
    X_ms = randn(rng, 3, 80)
    dX_ms = vcat(X_ms[2:2, :], -X_ms[1:1, :] .- 0.5 .* X_ms[3:3, :], zeros(1, 80))
    for (T, rate) in ((Float64, 5.0), (Float32, 2.0))
        hb_ms = hamiltonian_basis(polyorder = 2) ⊕ ExponentialBasis(; rates = (rate,))
        sb_ms = hamiltonian_basis(polyorder = 2)
        m_ms = MetriplecticSINDy(hb_ms, sb_ms;
            poisson = ConstantStructure(DAMPED_OSC_P),
            metric = ConstantMetric(G_diag3), λ = 0.05, enforce_degeneracy = true)
        res_ms = identify(SINDyData(T.(X_ms), T.(dX_ms)), m_ms)
        @test iszero(res_ms.H_coefficients[6])
        gh_ms, ps_ms = max_degeneracy_residuals(
            res_ms, T.(X_ms), _ -> Matrix{T}(DAMPED_OSC_P), _ -> Matrix{T}(G_diag3))
        @test gh_ms ≤ (T === Float32 ? 1.0f-5 : 1e-12)
        @test ps_ms ≤ (T === Float32 ? 1.0f-5 : 1e-12)
    end

    # Rank-deficient multi-scale degeneracy on the noisy 3D damped oscillator.
    hb_ms_osc = H_basis ⊕ ExponentialBasis(; rates = (5.0,))
    sb_ms_osc = hamiltonian_basis(polyorder = 2) ⊕ ExponentialBasis(; rates = (5.0,))
    res_ms_osc = identify(SINDyData(X, dX_noisy),
        MetriplecticSINDy(hb_ms_osc, sb_ms_osc;
            poisson = ConstantStructure(DAMPED_OSC_P),
            metric = MetricStructure(damped_osc_G), λ = 0.05,
            enforce_degeneracy = true))
    gh_ms_osc, ps_ms_osc = max_degeneracy_residuals(
        res_ms_osc, X, _ -> DAMPED_OSC_P, damped_osc_G)
    @test gh_ms_osc < 1e-12
    @test ps_ms_osc < 1e-12
    @test nterms(res_ms_osc) == 4

    # Empty active support under enforce_degeneracy = true must still validate constraint
    # feasibility on both SINDyData and TrajectoryData.
    X_zero = randn(rng, 2, 10)
    dX_zero = zeros(2, 10)
    m_zero = MetriplecticSINDy(hamiltonian_basis(polyorder = 1),
        hamiltonian_basis(polyorder = 1);
        poisson = ConstantStructure(zeros(2, 2)),
        metric = ConstantMetric(zeros(2, 2)),
        normalize_columns = true, enforce_degeneracy = true)
    c_infeas = LinearConstraints(zeros(1, 4), [1.0])
    c_feas = LinearConstraints(zeros(1, 4), [0.0])
    @test_throws r"^ArgumentError: linear constraints C a = d are inconsistent" identify(
        SINDyData(X_zero, dX_zero), m_zero; constraints = c_infeas)
    @test_throws r"^ArgumentError: linear constraints C a = d are inconsistent" identify(
        TrajectoryData(X_zero, X_zero, 0.01), m_zero; constraints = c_infeas)
    @test iszero(parameters(identify(SINDyData(X_zero, dX_zero), m_zero; constraints = c_feas)))
    @test iszero(parameters(identify(
        TrajectoryData(X_zero, X_zero, 0.01), m_zero; constraints = c_feas)))
end

@testset "Numeric fallback when MetricStructure cannot be traced symbolically" begin
    rng = Random.Xoshiro(33)
    # Branching on `z[1]` prevents Symbolics tracing, exercising `_NumericMetriplecticField`.
    G_branch(z) = z[1] >= 0 ? [1.0 0.0; 0.0 0.5] : [0.5 0.0; 0.0 1.0]
    f_branch(z) = G_branch(z) * [-1.2 * z[1], -0.8 * z[2]]
    X = randn(rng, 2, 60)
    dX = reduce(hcat, [f_branch(X[:, j]) for j in axes(X, 2)])

    res = identify(SINDyData(X, dX),
        MetriplecticSINDy(hamiltonian_basis(polyorder = 2);
            metric = MetricStructure(G_branch), λ = 0.05))
    @test functions(res).ż_expr === nothing
    @test res.S_coefficients ≈ [0.0, 0.0, -0.6, 0.0, -0.4] atol = 1e-12
    vf = MetriplecticSINDyVectorField(res)
    @test_throws r"^ArgumentError: symbolic equations are unavailable" equations(vf)
    for z in ([0.7, -0.3], [-0.7, 0.3])
        @test vf(z) ≈ f_branch(z) atol = 1e-12
    end

    # Coupled `_NumericMetriplecticField{<:AbstractSymplecticStructure}` with CanonicalSymplectic
    # and state-dependent PoissonStructure through `identify`.
    f_coupled_num(z) = [z[2], -z[1]] .+ G_branch(z) * [-0.6 * z[1], -0.4 * z[2]]
    dX_cn = reduce(hcat, [f_coupled_num(X[:, j]) for j in axes(X, 2)])
    res_cn = identify(SINDyData(X, dX_cn),
        MetriplecticSINDy(hamiltonian_basis(polyorder = 2),
            hamiltonian_basis(polyorder = 2);
            poisson = CanonicalSymplectic(), metric = MetricStructure(G_branch),
            λ = 0.05))
    @test functions(res_cn).ż_expr === nothing
    vf_cn = MetriplecticSINDyVectorField(res_cn)
    for z in ([0.6, -0.4], [-0.5, 0.8])
        @test vf_cn(z) ≈ f_coupled_num(z) atol = 1e-12
    end

    # State-dependent PoissonStructure (rigid body + quadratic damping) through `identify`.
    B_rb(z) = [zero(z[1]) -z[3] z[2]; z[3] zero(z[1]) -z[1]; -z[2] z[1] zero(z[1])]
    G_rb = [0.2 0.0 0.0; 0.0 0.2 0.0; 0.0 0.0 0.2]
    f_rb_m(z) = B_rb(z) * ([1.0, 2.0, 3.0] .* z) .+ G_rb * (-0.5 .* z)
    X3 = randn(rng, 3, 90)
    dX3 = reduce(hcat, [f_rb_m(X3[:, j]) for j in axes(X3, 2)])
    res_rb_m = identify(SINDyData(X3, dX3),
        MetriplecticSINDy(hamiltonian_basis(polyorder = 2),
            hamiltonian_basis(polyorder = 2);
            poisson = PoissonStructure(B_rb), metric = ConstantMetric(G_rb),
            λ = 0.05))
    vf_rb_m = MetriplecticSINDyVectorField(res_rb_m)
    @test vf_rb_m([0.5, -0.7, 0.3]) ≈ f_rb_m([0.5, -0.7, 0.3]) atol = 1e-12
end

@testset "MetriplecticSINDyVectorField: zero allocations, aliasing, equations, and show" begin
    rng = Random.Xoshiro(99)
    H_basis = hamiltonian_basis(polyorder = 2, trigonometric = 1)
    S_basis = hamiltonian_basis(polyorder = 2)
    X = randn(rng, 3, 60)
    dX = reduce(hcat, [damped_osc_f(X[:, j]) for j in axes(X, 2)])
    res = identify(SINDyData(X, dX),
        MetriplecticSINDy(H_basis, S_basis;
            poisson = ConstantStructure(DAMPED_OSC_P),
            metric = MetricStructure(damped_osc_G), λ = 0.05,
            enforce_degeneracy = true))
    vf = MetriplecticSINDyVectorField(res)

    # Symbolic equations of vf match numeric evaluation.
    eqs_vf = equations(vf)
    @test length(eqs_vf) == 3
    z_sym = Symbolics.variables(:z, 1:3)
    z0 = [0.7, -0.5, 0.9]
    subs = Dict(z_sym[i] => z0[i] for i in 1:3)
    num_from_eqs = [Float64(Symbolics.value(substitute(e, subs; fold = Val(true))))
                    for e in eqs_vf]
    @test num_from_eqs ≈ vf(z0) atol = 1e-12

    # Aliasing safety on both 2-arg and 4-arg call forms.
    dz_ref = vf(z0)
    z_alias = copy(z0)
    vf(z_alias, z_alias)
    @test z_alias ≈ dz_ref atol = 1e-14

    params = (a = parameters(res),)
    z_alias4 = copy(z0)
    vf(z_alias4, 0.0, z_alias4, params)
    @test z_alias4 ≈ dz_ref atol = 1e-14

    # NullParameters and nothing use stored coefficients.
    dz_null = zeros(3)
    vf(dz_null, 0.0, z0, NullParameters())
    @test dz_null ≈ dz_ref atol = 1e-14
    dz_none = zeros(3)
    vf(dz_none, 0.0, z0, nothing)
    @test dz_none ≈ dz_ref atol = 1e-14

    # Allocation check (skipped where a run forces --check-bounds=yes).
    if Base.JLOptions().check_bounds == 0
        dz = zeros(3)
        @test min_allocated(vf, dz, z0) == 0
        @test min_allocated(vf, dz, 0.0, z0, params) == 0
        # Positive control verifying the barrier detects real allocations.
        @test min_allocated(vf, z0) > 0
    end

    # Coefficient aliasing on 2-arg call form (both symbolic and numeric fallback paths).
    G_al = [1.0 0.5; 0.5 2.0]
    mf_al = metriplectic_functions(hamiltonian_basis(polyorder = 1), 2; metric = G_al)
    vf_al = MetriplecticSINDyVectorField(
        [1.0, -2.0], mf_al.ż, 2, mf_al.ż_expr, mf_al.a_vars)
    ref_al = vf_al([0.3, -0.4])
    vf_al(vf_al.coefficients, [0.3, -0.4])
    @test vf_al.coefficients ≈ ref_al atol = 1e-14

    G_id_num(z) = z[1] >= -1e9 ? [1.0 0.0; 0.0 1.0] : [1.0 0.0; 0.0 1.0]
    mf_cn = metriplectic_functions(
        hamiltonian_basis(polyorder = 1), hamiltonian_basis(polyorder = 1), 2;
        poisson = CanonicalSymplectic(), metric = MetricStructure(G_id_num))
    vf_cn = MetriplecticSINDyVectorField([3.0, 4.0, 1.0, 2.0], mf_cn.ż, 2, nothing, nothing)
    ref_cn = vf_cn([1.0, 0.0])
    out_view = view(vf_cn.coefficients, 3:4)
    vf_cn(out_view, [1.0, 0.0])
    @test out_view ≈ ref_cn atol = 1e-14

    # Result representations stay consistent if `parameters(res)` is mutated in place.
    res_mut = MetriplecticSINDyResult(res.method, copy(parameters(res)), functions(res))
    parameters(res_mut) .= 0.0
    @test nterms(res_mut) == 0
    @test all(iszero, res_mut.H_coefficients)
    @test all(iszero, res_mut.S_coefficients)
    @test isequal(res_mut.H_expr, Num(0))
    @test isequal(res_mut.S_expr, Num(0))
    eqs_mut = equations(res_mut)
    @test isequal(eqs_mut.H, Num(0))
    @test isequal(eqs_mut.S, Num(0))
    @test occursin("0 of 15 H terms and 0 of 9 S terms retained", sprint(show, res_mut))

    # Ensemble identification supports MetriplecticSINDy.
    X2_ens = randn(rng, 2, 50)
    dX2_ens = [-1.0 0.0; 0.0 -2.0] * X2_ens
    er_m = ensemble_identify(SINDyData(X2_ens, dX2_ens),
        MetriplecticSINDy(hamiltonian_basis(polyorder = 2);
            metric = ConstantMetric([1.0 0.0; 0.0 1.0]), λ = 0.05);
        nmodels = 5, fraction = 0.8, rng = Random.Xoshiro(42))
    @test er_m.result isa MetriplecticSINDyResult
    @test nterms(er_m) == 2
    @test er_m.result.S_coefficients ≈ [0.0, 0.0, -0.5, 0.0, -1.0] atol = 1e-12

    # Pretty-printing coverage.
    @test occursin("Metriplectic SINDy result:", sprint(show, res))
    @test occursin(repr(parameters(res)), repr("text/plain", vf))
end

@testset "GeometricEquations bridges: MetriplecticODEProblem, ODEProblem, PoissonODEProblem" begin
    rng = Random.Xoshiro(55)

    # 1. Coupled MetriplecticODEProblem + ODEProblem integration round-trip.
    H_basis = hamiltonian_basis(polyorder = 2, trigonometric = 1)
    S_basis = hamiltonian_basis(polyorder = 2)
    X = randn(rng, 3, 80)
    dX = reduce(hcat, [damped_osc_f(X[:, j]) for j in axes(X, 2)])
    res_m = identify(SINDyData(X, dX),
        MetriplecticSINDy(H_basis, S_basis;
            poisson = ConstantStructure(DAMPED_OSC_P),
            metric = MetricStructure(damped_osc_G), λ = 0.05,
            enforce_degeneracy = true))

    z0 = [1.0, 0.5, 0.0]
    m_prob = MetriplecticODEProblem(res_m, (0.0, 0.5), 0.01, z0)
    @test m_prob isa GeometricEquations.MetriplecticODEProblem
    @test haspoisson(m_prob)
    @test hashamiltonian(m_prob)
    @test hasmetric(m_prob)
    @test hasentropy(m_prob)
    @test hasvectorfield(m_prob)
    @test isconstantbracket(m_prob)
    @test !isconstantmetric(m_prob)
    @test !hasinvariants(m_prob)

    # Callers may still supply invariants explicitly.
    m_prob_inv = MetriplecticODEProblem(res_m, (0.0, 0.5), 0.01, z0;
        invariants = (H = functions(res_m).H,))
    @test hasinvariants(m_prob_inv)
    @test haskey(invariants(m_prob_inv), :H)

    mfuns = GeometricEquations.functions(m_prob)
    mparams = GeometricEquations.parameters(m_prob)
    z_check = [0.6, -0.7, 0.3]
    gH = zeros(3)
    gS = zeros(3)
    vp = zeros(3)
    vm = zeros(3)
    vv = zeros(3)
    mfuns.∇H(gH, 0.0, z_check, mparams)
    mfuns.∇S(gS, 0.0, z_check, mparams)
    mfuns.poisson(vp, 0.0, z_check, gH, mparams)
    mfuns.metric(vm, 0.0, z_check, gS, mparams)
    mfuns.v(vv, 0.0, z_check, mparams)
    @test (vp .+ vm) ≈ vv atol = 1e-13
    @test vv ≈ damped_osc_f(z_check) atol = 1e-12
    @test mfuns.h(0.0, z_check, mparams) ≈
          0.5 * z_check[2]^2 - 3.0 * cos(z_check[1]) + z_check[3] atol = 1e-12
    @test mfuns.s(0.0, z_check, mparams) ≈ z_check[3] atol = 1e-12

    # SINDyData from a MetriplecticODEProblem GeometricSolution works cleanly.
    m_sol_init = GeometricSolution(m_prob)
    @test SINDyData(m_sol_init) isa SINDyData

    # ODEProblem(res_m, ...) defaults to NullInvariants and integrates end-to-end.
    ode_m = ODEProblem(res_m, (0.0, 0.5), 0.01, z0)
    @test !hasinvariants(ode_m)
    sol_m = integrate(ode_m, ImplicitMidpoint())
    @test sol_m isa GeometricSolution
    # Check thermodynamic properties along the integrated solution: H conserved, S non-decreasing.
    idx_m = collect(eachindex(sol_m.q))
    H_vals = [mfuns.h(sol_m.t[n], collect(sol_m.q[n]), mparams) for n in idx_m]
    S_vals = [mfuns.s(sol_m.t[n], collect(sol_m.q[n]), mparams) for n in idx_m]
    @test maximum(abs.(H_vals .- first(H_vals))) < 1e-3
    @test all(diff(S_vals) .≥ -1e-12)
    @test last(S_vals) > first(S_vals) + 1e-3

    # Round-trip SINDyData(sol_m), WeakData(sol_m), TrajectoryData(sol_m).
    @test SINDyData(sol_m) isa SINDyData
    @test WeakData(sol_m) isa WeakData
    @test TrajectoryData(sol_m) isa TrajectoryData

    # 2. Purely dissipative MetriplecticODEProblem + ODEProblem integration.
    G2 = [1.2 0.0; 0.0 0.7]
    X2 = randn(rng, 2, 40)
    dX2 = G2 * ([-1.0 0.0; 0.0 -1.6] * X2)
    res_d = identify(SINDyData(X2, dX2),
        MetriplecticSINDy(hamiltonian_basis(polyorder = 2);
            metric = ConstantMetric(G2), λ = 0.05))
    @test occursin("purely dissipative", sprint(show, res_d))
    md_prob = MetriplecticODEProblem(res_d, (0.0, 0.5), 0.01, [1.0, -0.5])
    @test !haspoisson(md_prob)
    @test !hashamiltonian(md_prob)
    @test hasmetric(md_prob)
    @test hasentropy(md_prob)
    @test !isconstantbracket(md_prob)
    @test isconstantmetric(md_prob)

    sol_d = integrate(ODEProblem(res_d, (0.0, 0.5), 0.01, [1.0, -0.5]), ImplicitMidpoint())
    @test collect(sol_d.q[end]) ≈ [exp(-1.2 * 0.5), -0.5 * exp(-0.7 * 1.6 * 0.5)] atol = 1e-3

    # 3. PoissonODEProblem for CanonicalSymplectic, ConstantStructure, and PoissonStructure.
    # 3a. Canonical harmonic oscillator.
    dX2_h = vcat(X2[2:2, :], -X2[1:1, :])
    h_canon = identify(SINDyData(X2, dX2_h), HamiltonianSINDy(λ = 0.05, polyorder = 2))
    p_canon = PoissonODEProblem(h_canon, (0.0, 0.5), 0.01, [1.0, 0.0])
    @test p_canon isa GeometricEquations.PoissonODEProblem
    @test isconstantbracket(p_canon)
    @test hasvectorfield(p_canon)

    # 3b. Constant noncanonical 3D structure.
    B3 = [0.0 2.0 0.0; -2.0 0.0 0.0; 0.0 0.0 0.0]
    X3 = randn(rng, 3, 50)
    dX3_c = reduce(hcat, [B3 * [X3[1, j], X3[2, j], 0.0] for j in axes(X3, 2)])
    h_const = identify(SINDyData(X3, dX3_c),
        HamiltonianSINDy(hamiltonian_basis(polyorder = 2);
            λ = 0.05, structure = ConstantStructure(B3)))
    p_const = PoissonODEProblem(h_const, (0.0, 0.5), 0.01, [1.0, 0.5, 0.2])
    @test p_const isa GeometricEquations.PoissonODEProblem
    @test isconstantbracket(p_const)

    # 3c. State-dependent Poisson structure (rigid body).
    B_rb(z) = [zero(z[1]) -z[3] z[2]; z[3] zero(z[1]) -z[1]; -z[2] z[1] zero(z[1])]
    dX3_rb = reduce(hcat, [B_rb(X3[:, j]) * ([1.0, 2.0, 3.0] .* X3[:, j])
                           for j in axes(X3, 2)])
    h_pois = identify(SINDyData(X3, dX3_rb),
        HamiltonianSINDy(hamiltonian_basis(polyorder = 2);
            λ = 0.05, structure = PoissonStructure(B_rb)))
    p_pois = PoissonODEProblem(h_pois, (0.0, 0.5), 0.01, [1.0, 0.5, 0.2])
    @test p_pois isa GeometricEquations.PoissonODEProblem
    @test !isconstantbracket(p_pois)

    # Verify callback consistency (P ∇H == v) and SINDyData(GeometricSolution(p)) on all three.
    for (prob, zt) in ((p_canon, [0.4, -0.7]), (p_const, [0.4, -0.7, 0.3]),
        (p_pois, [0.4, -0.7, 0.3]))
        pf = GeometricEquations.functions(prob)
        pp = GeometricEquations.parameters(prob)
        g = zeros(length(zt))
        vp_out = zeros(length(zt))
        vv_out = zeros(length(zt))
        pf.∇H(g, 0.0, zt, pp)
        pf.poisson(vp_out, 0.0, zt, g, pp)
        pf.v(vv_out, 0.0, zt, pp)
        @test vp_out ≈ vv_out atol = 1e-13
        @test SINDyData(GeometricSolution(prob)) isa SINDyData
    end
end
