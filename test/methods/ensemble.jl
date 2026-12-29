using AbstractNeuralNetworks: ConcatLayer, DictionaryLayer, FixedLinear, Linear,
                              NestedSymbolicChain, PolynomialLayer
using GeometricSolvers: QRFactorization
using LinearAlgebra
using Random
using SparseIdentification
using Test

# ── helper integrators for deterministic test trajectories ───────────────────────────────────

function rk4_integrate(rhs, x0::Vector{Float64}, t::Vector{Float64}; nsub::Int = 4)
    d = length(x0)
    N = length(t)
    X = Matrix{Float64}(undef, d, N)
    x = copy(x0)
    X[:, 1] .= x
    for j in 1:(N - 1)
        h = (t[j + 1] - t[j]) / nsub
        for _ in 1:nsub
            k1 = rhs(x)
            k2 = rhs(x .+ (h / 2) .* k1)
            k3 = rhs(x .+ (h / 2) .* k2)
            k4 = rhs(x .+ h .* k3)
            x = x .+ (h / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
        end
        X[:, j + 1] .= x
    end
    return X
end

function nonuniform_grid(T_end::Float64, N::Int)
    s = collect(range(0.0, 1.0; length = N))
    return T_end .* (0.35 .* s .+ 0.65 .* s .^ 2 .+ 0.03 .* sin.(4π .* s))
end

# Damped nonlinear oscillator with distinct non-unit coefficients:
#   ẋ₁ = -0.15 x₁ + 1.8 x₂
#   ẋ₂ = -1.8 x₁ - 0.15 x₂ - 0.45 x₁³
function damped_duffing_rhs(x)
    return [-0.15 * x[1] + 1.8 * x[2], -1.8 * x[1] - 0.15 * x[2] - 0.45 * x[1]^3]
end

# Anharmonic Hamiltonian H(q, p) = 0.6 p² + 0.85 q² + 0.3 q⁴
#   q̇ =  1.2 p
#   dp/dt = -1.7 q - 1.2 q³
function anharmonic_ham_rhs(z)
    q, p = z[1], z[2]
    return [1.2 * p, -1.7 * q - 1.2 * q^3]
end

# ── 1. Ensemble validation and guards ────────────────────────────────────────────────────────

struct _UnsupportedEnsembleProblem <: SparseIdentification.IdentificationProblem end

@testset "ensemble_identify validation and guards" begin
    rng_data = MersenneTwister(101)
    X = randn(rng_data, 2, 40)
    A = [-0.2 1.7; -1.7 -0.2]
    prob = SINDyData(X, A * X)
    method = SINDy(CompoundBasis(polyorder = 2); λ = 0.05)

    # nmodels ≥ 1 and ≤ typemax(Int) guard (including Bool and Int overflow rejection).
    for bad_n in (0, -1, -10, false, true, big(typemax(Int)) + 1)
        @test_throws r"^ArgumentError: nmodels must be an integer ≥ 1" ensemble_identify(
            prob, method; nmodels = bad_n)
    end

    # Unsupported IdentificationProblem subtype rejected before nsamples dispatch.
    @test_throws r"^ArgumentError: ensemble_identify supports SINDyData, TrajectoryData, and WeakData" ensemble_identify(
        _UnsupportedEnsembleProblem(), method; nmodels = 2)

    # Non-finite SINDyData, TrajectoryData, and WeakData inputs rejected at entry.
    for bad_val in (NaN, Inf, -Inf)
        X_bad = copy(X)
        X_bad[1, 1] = bad_val
        dX_bad = A * X
        dX_bad[2, 3] = bad_val
        @test_throws r"^ArgumentError: SINDyData contains non-finite values" ensemble_identify(
            SINDyData(X_bad, A * X), method; nmodels = 2, rng = MersenneTwister(1))
        @test_throws r"^ArgumentError: SINDyData contains non-finite values" ensemble_identify(
            SINDyData(X, dX_bad), method; nmodels = 2, rng = MersenneTwister(1))
        @test_throws r"^ArgumentError: SINDyData contains non-finite values" ensemble_identify(
            SINDyData([X_bad[:, j] for j in axes(X_bad, 2)],
                [(A * X)[:, j] for j in axes(X, 2)]),
            method; nmodels = 2, rng = MersenneTwister(1))
        @test_throws r"^ArgumentError: TrajectoryData contains non-finite values" ensemble_identify(
            TrajectoryData(X_bad[:, 1:10], X[:, 2:11], 0.01),
            HamiltonianSINDy(polyorder = 2, λ = 0.05, integrator_timestep = 0.01);
            nmodels = 2, rng = MersenneTwister(1))
        Y_bad = copy(X[:, 2:11])
        Y_bad[2, 4] = bad_val
        @test_throws r"^ArgumentError: TrajectoryData contains non-finite values" ensemble_identify(
            TrajectoryData(X[:, 1:10], Y_bad, 0.01),
            HamiltonianSINDy(polyorder = 2, λ = 0.05, integrator_timestep = 0.01);
            nmodels = 2, rng = MersenneTwister(1))
        @test_throws r"^ArgumentError: TrajectoryData contains non-finite values" ensemble_identify(
            TrajectoryData([X[:, j] for j in 1:10], [Y_bad[:, j] for j in 1:10], 0.01),
            HamiltonianSINDy(polyorder = 2, λ = 0.05, integrator_timestep = 0.01);
            nmodels = 2, rng = MersenneTwister(1))
        t10 = collect(range(0.0, 1.0; length = 10))
        @test_throws r"^ArgumentError: WeakData contains non-finite values" ensemble_identify(
            WeakData(t10, X_bad[:, 1:10]), method; nmodels = 2, rng = MersenneTwister(1))
        # Single-draw WeakData case where the draw omits the non-finite column so only
        # _check_problem_finite(::WeakData) can reject it.
        draw_w = SparseIdentification._draw_indices(10, 6, false, MersenneTwister(1))
        omitted_col = findfirst(j -> !(j in draw_w), 1:10)
        @test omitted_col !== nothing && !(omitted_col in draw_w)
        X_weak_omit = copy(X[:, 1:10])
        X_weak_omit[1, omitted_col] = bad_val
        @test_throws r"^ArgumentError: WeakData contains non-finite values" ensemble_identify(
            WeakData(t10, X_weak_omit), method;
            nmodels = 1, fraction = 0.6, rng = MersenneTwister(1))
    end

    # Finite 0 < fraction ≤ 1 guard.
    for bad_f in (0.0, -0.0, -0.2, 1.1, NaN, Inf, -Inf, 0.0f0, nextfloat(1.0f0), false,
        true)
        @test_throws r"^ArgumentError: fraction must be finite with 0 < fraction ≤ 1" ensemble_identify(
            prob, method; nmodels = 3, fraction = bad_f)
    end

    # Finite 0 ≤ inclusion_threshold ≤ 1 guard.
    for bad_t in (-0.1, -nextfloat(0.0), 1.1, NaN, Inf, -Inf, -eps(Float32),
        nextfloat(1.0f0), false, true)
        @test_throws r"^ArgumentError: inclusion_threshold must be finite with 0 ≤ inclusion_threshold ≤ 1" ensemble_identify(
            prob, method; nmodels = 3, inclusion_threshold = bad_t)
    end

    # Invalid rng argument.
    @test_throws r"^ArgumentError: rng must be a Random\.AbstractRNG" ensemble_identify(
        prob, method; nmodels = 3, rng = 42)

    # WeakData subsample size k < 4 rejected cleanly.
    t6 = collect(range(0.0, 1.0; length = 6))
    wprob6 = WeakData(t6, [cos.(t6)'; -sin.(t6)'])
    @test_throws r"^ArgumentError: WeakData ensemble subsampling requires at least 4 samples" ensemble_identify(
        wprob6, method; nmodels = 3, fraction = 0.5, rng = MersenneTwister(1))
    t3 = collect(range(0.0, 1.0; length = 3))
    wprob3 = WeakData(t3, [cos.(t3)'; -sin.(t3)'])
    @test_throws r"^ArgumentError: WeakData ensemble subsampling requires at least 4 samples" ensemble_identify(
        wprob3, method; nmodels = 3, fraction = 1.0, rng = MersenneTwister(1))

    # Unsupported (problem, method) pair rejected cleanly.
    tprob = TrajectoryData(X[:, 1:10], X[:, 2:11], 0.01)
    @test_throws r"^ArgumentError: SINDy cannot be applied to TrajectoryData" ensemble_identify(
        tprob, method; nmodels = 3, rng = MersenneTwister(1))

    # Caller's input arrays are never mutated.
    X_orig = copy(X)
    dX_orig = copy(A * X)
    prob_imm = SINDyData(copy(X_orig), copy(dX_orig))
    ensemble_identify(prob_imm, method; nmodels = 5, fraction = 0.7,
        rng = MersenneTwister(7))
    @test prob_imm.x == X_orig
    @test prob_imm.ẋ == dX_orig
end

# ── 2. ensemble_identify reproducibility, precisions, and problem/method coverage ────────────

@testset "ensemble_identify reproducibility, precisions, and coverage" begin
    for T in (Float32, Float64)
        rng_d = MersenneTwister(202)
        X64 = randn(rng_d, 2, 120)
        A64 = [-0.2 1.7; -1.7 -0.2]
        noise64 = 0.03 .* randn(rng_d, 2, 120)
        X = T.(X64)
        dX = T.(A64 * X64 .+ noise64)

        prob_mat = SINDyData(X, dX)
        prob_vec = SINDyData([X[:, j] for j in axes(X, 2)], [dX[:, j] for j in axes(dX, 2)])
        method_s = SINDy(CompoundBasis(polyorder = 2); λ = T(0.08))

        # Deterministic seeded reproducibility, independent of default_rng state.
        er1 = ensemble_identify(prob_mat, method_s; nmodels = 12, fraction = 0.75,
            inclusion_threshold = 0.5, rng = MersenneTwister(42))
        rand(Random.default_rng(), 17)
        er2 = ensemble_identify(prob_mat, method_s; nmodels = 12, fraction = 0.75,
            inclusion_threshold = 0.5, rng = MersenneTwister(42))
        er3 = ensemble_identify(prob_mat, method_s; nmodels = 12, fraction = 0.75,
            inclusion_threshold = 0.5, rng = MersenneTwister(99))

        @test er1 isa EnsembleResult
        @test er1.coefficients == er2.coefficients
        @test er1.median_coefficients == er2.median_coefficients
        @test er1.mean_coefficients == er2.mean_coefficients
        @test er1.std_coefficients == er2.std_coefficients
        @test er1.inclusion_probabilities == er2.inclusion_probabilities
        @test er1.samples == er2.samples
        @test er1.samples != er3.samples

        # Precision and accessor checks.
        @test eltype(parameters(er1)) === T
        @test parameters(er1) === er1.coefficients
        @test datatype(er1) === T
        @test basis(er1) === basis(method_s)
        @test eltype(er1.median_coefficients) === T
        @test eltype(er1.mean_coefficients) === T
        @test eltype(er1.std_coefficients) === real(T)
        @test eltype(er1.inclusion_probabilities) === real(T)
        @test er1.result isa SINDyResult
        @test eltype(parameters(er1.result)) === T
        @test parameters(er1.result) == er1.coefficients
        @test nterms(er1) == count(!iszero, er1.coefficients) == nterms(er1.result)
        @test all(p -> zero(real(T)) ≤ p ≤ one(real(T)), er1.inclusion_probabilities)
        @test all(s -> isfinite(s) && s ≥ zero(real(T)), er1.std_coefficients)
        @test er1.coefficients == ifelse.(
            er1.inclusion_probabilities .>= er1.inclusion_threshold,
            er1.median_coefficients, zero(T))
        @test occursin("EnsembleResult", sprint(show, er1))

        # Independent check of mean, median, std, and inclusion probabilities over samples.
        for idx in eachindex(er1.coefficients)
            vals = [s[idx] for s in er1.samples]
            μ_ref = sum(vals) / T(length(vals))
            sorted_vals = sort(vals)
            mid = length(vals) ÷ 2
            med_ref = (sorted_vals[mid] + sorted_vals[mid + 1]) / T(2)
            σ_ref = sqrt(sum(v -> abs2(v - μ_ref), vals) / real(T)(length(vals) - 1))
            p_ref = real(T)(count(!iszero, vals)) / real(T)(length(vals))
            @test isapprox(er1.mean_coefficients[idx], μ_ref; rtol = 8 * eps(T),
                atol = 8 * eps(T))
            @test isapprox(er1.median_coefficients[idx], med_ref; rtol = 8 * eps(T),
                atol = 8 * eps(T))
            @test isapprox(er1.std_coefficients[idx], σ_ref; rtol = 16 * eps(T),
                atol = 16 * eps(T))
            @test er1.inclusion_probabilities[idx] == p_ref
        end

        # Vector-of-states SINDyData gives identical result with the same seed.
        er_vec = ensemble_identify(prob_vec, method_s; nmodels = 12, fraction = 0.75,
            inclusion_threshold = 0.5, rng = MersenneTwister(42))
        @test er_vec.coefficients == er1.coefficients

        # SINDyData + HamiltonianSINDy.
        Z64 = randn(rng_d, 2, 120)
        dZ64 = reduce(hcat, [anharmonic_ham_rhs(Z64[:, j]) for j in axes(Z64, 2)])
        prob_hs = SINDyData(T.(Z64), T.(dZ64))
        method_h = HamiltonianSINDy(polyorder = 4, λ = T(0.08))
        er_h1 = ensemble_identify(prob_hs, method_h; nmodels = 10, fraction = 0.75,
            inclusion_threshold = 0.5, rng = MersenneTwister(55))
        er_h2 = ensemble_identify(prob_hs, method_h; nmodels = 10, fraction = 0.75,
            inclusion_threshold = 0.5, rng = MersenneTwister(55))
        @test er_h1.coefficients == er_h2.coefficients
        @test eltype(parameters(er_h1)) === T
        @test datatype(er_h1) === T
        @test er_h1.result isa HamiltonianSINDyResult
        @test eltype(parameters(er_h1.result)) === T
        @test nterms(er_h1) == 3

        # WeakData + SINDy and WeakData + HamiltonianSINDy on a non-uniform grid.
        t_nu64 = nonuniform_grid(4.0, 150)
        X_w64 = rk4_integrate(
            x -> [-0.2 * x[1] + 1.7 * x[2], -1.7 * x[1] - 0.2 * x[2]], [1.1, -0.4], t_nu64)
        wprob_s = WeakData(T.(t_nu64), T.(X_w64))
        er_ws = ensemble_identify(
            wprob_s, SINDy(CompoundBasis(polyorder = 2); λ = T(0.08));
            nmodels = 8, fraction = 0.85, inclusion_threshold = 0.5,
            rng = MersenneTwister(77))
        @test eltype(parameters(er_ws)) === T
        @test nterms(er_ws) == 4
        @test all(isfinite, er_ws.coefficients)

        Z_w64 = rk4_integrate(anharmonic_ham_rhs, [0.9, 0.35], t_nu64)
        wprob_h = WeakData(T.(t_nu64), T.(Z_w64))
        er_wh = ensemble_identify(wprob_h, HamiltonianSINDy(polyorder = 4, λ = T(0.08));
            nmodels = 8, fraction = 0.85, inclusion_threshold = 0.5,
            rng = MersenneTwister(88))
        @test eltype(parameters(er_wh)) === T
        @test er_wh.result isa HamiltonianSINDyResult
        @test nterms(er_wh) == 3

        # TrajectoryData + HamiltonianSINDy (flow-map matching).
        dt = T(0.02)
        t_tr64 = collect(0.0:0.02:1.6)
        Z_tr64 = rk4_integrate(z -> [1.4 * z[2], -1.4 * z[1]], [1.0, 0.2], t_tr64; nsub = 8)
        Z_tr = T.(Z_tr64)
        tr_prob = TrajectoryData(Z_tr[:, 1:(end - 1)], Z_tr[:, 2:end], dt)
        method_tr = HamiltonianSINDy(polyorder = 2, λ = T(0.08), integrator_timestep = dt)
        er_tr1 = ensemble_identify(tr_prob, method_tr; nmodels = 5, fraction = 0.8,
            inclusion_threshold = 0.5, rng = MersenneTwister(61))
        er_tr2 = ensemble_identify(tr_prob, method_tr; nmodels = 5, fraction = 0.8,
            inclusion_threshold = 0.5, rng = MersenneTwister(61))
        @test er_tr1.coefficients == er_tr2.coefficients
        @test eltype(parameters(er_tr1)) === T
        @test er_tr1.result isa HamiltonianSINDyResult
        @test nterms(er_tr1) == 2
    end
end

# ── 3. ensemble_identify edge cases, thresholding, constraints, STRidge, non-concrete ────────

@testset "ensemble_identify edge cases and consensus thresholding" begin
    rng_d = MersenneTwister(303)
    X64 = randn(rng_d, 2, 80)
    A64 = [-0.2 1.7; -1.7 -0.2]
    dX64 = A64 * X64 .+ 0.22 .* randn(rng_d, 2, 80)
    prob = SINDyData(X64, dX64)
    method = SINDy(CompoundBasis(polyorder = 2); λ = 0.04)

    # Explicit test where at least one entry has 0 < p_inc < inclusion_threshold AND
    # median != 0, so unthresholded median_coefficients differs from thresholded coefficients.
    er_base = ensemble_identify(prob, method; nmodels = 30, fraction = 0.5,
        inclusion_threshold = 0.95, rng = MersenneTwister(304))
    @test er_base.coefficients == ifelse.(
        er_base.inclusion_probabilities .>= er_base.inclusion_threshold,
        er_base.median_coefficients, 0.0)
    has_partial_median = any(eachindex(er_base.coefficients)) do i
        p = er_base.inclusion_probabilities[i]
        return 0.0 < p < 0.95 && !iszero(er_base.median_coefficients[i])
    end
    @test has_partial_median
    @test er_base.coefficients != er_base.median_coefficients
    @test nterms(er_base) < count(!iszero, er_base.median_coefficients)

    # inclusion_threshold = 0.0 retains all median entries; 1.0 retains only 100%-present ones.
    er_t0 = ensemble_identify(prob, method; nmodels = 30, fraction = 0.5,
        inclusion_threshold = 0.0, rng = MersenneTwister(304))
    er_t1 = ensemble_identify(prob, method; nmodels = 30, fraction = 0.5,
        inclusion_threshold = 1.0, rng = MersenneTwister(304))
    @test er_t0.coefficients == er_t0.median_coefficients
    @test er_t1.coefficients == ifelse.(
        er_t1.inclusion_probabilities .>= 1.0, er_t1.median_coefficients, 0.0)
    @test nterms(er_t1) ≤ nterms(er_base) ≤ nterms(er_t0)

    # nmodels = 1: zero std_coefficients and exact match with the single draw.
    er_one = ensemble_identify(prob, method; nmodels = 1, fraction = 0.8,
        inclusion_threshold = 0.5, rng = MersenneTwister(11))
    @test all(iszero, er_one.std_coefficients)
    @test er_one.median_coefficients == er_one.samples[1]
    @test er_one.mean_coefficients == er_one.samples[1]
    @test er_one.coefficients == er_one.samples[1]
    @test all(p -> p == 0.0 || p == 1.0, er_one.inclusion_probabilities)

    # fraction = 1.0 on SINDyData performs bootstrap WITH replacement (draws differ on noisy data).
    er_boot = ensemble_identify(prob, method; nmodels = 10, fraction = 1.0,
        inclusion_threshold = 0.5, rng = MersenneTwister(22))
    @test any(s -> s != er_boot.samples[1], er_boot.samples[2:end])

    # Rational fraction strictly < 1 that rounds to 1.0 in Float64 must still sample without
    # replacement (all draws equal the full dataset in sorted order).
    frac_rat = 999999999999999999 // 1000000000000000000
    @test frac_rat < 1 && Float64(frac_rat) == 1.0
    er_rat = ensemble_identify(prob, method; nmodels = 6, fraction = frac_rat,
        inclusion_threshold = 0.5, rng = MersenneTwister(22))
    @test all(s -> s == er_rat.samples[1], er_rat.samples)
    @test all(iszero, er_rat.std_coefficients)

    # fraction = 1.0 on WeakData succeeds (sorted without replacement, never duplicates times).
    t_w = collect(range(0.0, 2.0; length = 40))
    X_w = rk4_integrate(damped_duffing_rhs, [1.0, -0.3], t_w)
    er_w1 = ensemble_identify(WeakData(t_w, X_w),
        SINDy(CompoundBasis(polyorder = 3); λ = 0.08);
        nmodels = 4, fraction = 1.0, rng = MersenneTwister(23))
    @test all(s -> s == er_w1.samples[1], er_w1.samples)
    @test all(iszero, er_w1.std_coefficients)

    # LinearConstraints, normalize_columns, γ > 0, and custom solver forwarded cleanly.
    n_basis = size(evaluate(X64, CompoundBasis(polyorder = 2)), 2)
    c_excl = exclude(n_basis, 1, n_basis)
    method_stridge = SINDy(CompoundBasis(polyorder = 2);
        λ = 0.05, normalize_columns = true, γ = 0.01)
    er_c = ensemble_identify(prob, method_stridge; nmodels = 8, fraction = 0.8,
        rng = MersenneTwister(33), constraints = c_excl,
        solver = LinearLeastSquaresSolver(; linsolve = QRFactorization()))
    @test all(iszero, er_c.coefficients[1, :])
    @test all(iszero, er_c.coefficients[n_basis, :])
    for s in er_c.samples
        @test all(iszero, s[1, :])
        @test all(iszero, s[n_basis, :])
    end

    # Focused comparison confirming normalize_columns and γ take effect in ensemble_identify.
    rng_ms_e = MersenneTwister(331)
    X_ms_e = vcat(1e-2 .* randn(rng_ms_e, 1, 80), 1e2 .* randn(rng_ms_e, 1, 80))
    dX_ms_e = vcat(0.5 .* X_ms_e[1:1, :] .+ 0.02 .* X_ms_e[2:2, :],
        -2.0 .* X_ms_e[1:1, :] .+ 0.1 .* X_ms_e[2:2, :])
    prob_ms_e = SINDyData(X_ms_e, dX_ms_e)
    er_ms_plain = ensemble_identify(prob_ms_e,
        SINDy(PolynomialBasis(1); λ = 0.05, normalize_columns = false, γ = 0.0);
        nmodels = 6, fraction = 0.8, rng = MersenneTwister(332))
    er_ms_norm = ensemble_identify(prob_ms_e,
        SINDy(PolynomialBasis(1); λ = 0.05, normalize_columns = true, γ = 0.25);
        nmodels = 6, fraction = 0.8, rng = MersenneTwister(332))
    @test er_ms_norm.coefficients != er_ms_plain.coefficients

    # Non-concrete Matrix{Real} and Vector{Vector{Real}} inputs, including heterogeneous draws.
    prob_real = SINDyData(Matrix{Real}(X64), Matrix{Real}(A64 * X64))
    er_real = ensemble_identify(prob_real, SINDy(CompoundBasis(polyorder = 2); λ = 0.08);
        nmodels = 6, fraction = 0.8, rng = MersenneTwister(44))
    @test eltype(parameters(er_real)) === Float64
    @test nterms(er_real) == 4

    prob_vreal = SINDyData(
        [Vector{Real}(X64[:, j]) for j in axes(X64, 2)],
        [Vector{Real}((A64 * X64)[:, j]) for j in axes(X64, 2)])
    er_vreal = ensemble_identify(prob_vreal, SINDy(CompoundBasis(polyorder = 2); λ = 0.08);
        nmodels = 6, fraction = 0.8, rng = MersenneTwister(44))
    @test eltype(parameters(er_vreal)) === Float64
    @test er_vreal.coefficients == er_real.coefficients

    # Heterogeneous Matrix{Real} mixing Float32 and Float64 columns across draws must promote
    # to Float64 without narrowing later Float64 draws into Float32.
    # Only column 40 is Float64; with MersenneTwister(333) and fraction = 0.25, draw 1 omits
    # column 40 (Float32) while a later draw includes it (Float64).
    X_het = Matrix{Real}(undef, 2, 40)
    dX_het = Matrix{Real}(undef, 2, 40)
    for j in 1:39
        X_het[:, j] .= Float32.(X64[:, j])
        dX_het[:, j] .= Float32.((A64 * X64)[:, j])
    end
    X_het[:, 40] .= X64[:, 40]
    dX_het[:, 40] .= (A64 * X64)[:, 40]
    er_het = ensemble_identify(SINDyData(X_het, dX_het),
        SINDy(PolynomialBasis(1); λ = 0.05f0);
        nmodels = 15, fraction = 0.25, rng = MersenneTwister(333))
    @test eltype(parameters(er_het)) === Float64
    @test all(s -> eltype(s) === Float64, er_het.samples)
    @test nterms(er_het) == 4

    # HamiltonianSINDy heterogeneous Matrix{Real} widening check (Float32 first draw -> Float64).
    dZ_het64 = vcat(1.2 .* X64[2:2, 1:40], -1.7 .* X64[1:1, 1:40])
    dZ_het = Matrix{Real}(undef, 2, 40)
    for j in 1:39
        dZ_het[:, j] .= Float32.(dZ_het64[:, j])
    end
    dZ_het[:, 40] .= dZ_het64[:, 40]
    draw1_het = SparseIdentification._draw_indices(40, 10, false, MersenneTwister(333))
    @test !(40 in draw1_het)
    er_het_h = ensemble_identify(SINDyData(X_het, dZ_het),
        HamiltonianSINDy(polyorder = 2, λ = 0.05f0);
        nmodels = 15, fraction = 0.25, rng = MersenneTwister(333))
    @test eltype(parameters(er_het_h)) === Float64
    @test er_het_h.result isa HamiltonianSINDyResult
    @test eltype(parameters(er_het_h.result)) === Float64
    @test all(s -> eltype(s) === Float64, er_het_h.samples)
    @test nterms(er_het_h) == 2

    # Heterogeneous Matrix{Real} where draw 1 already has Float64 and later draws return
    # Float32: narrower draws convert in place without dropping Float64 precision.
    seed_f64_first = findfirst(1:200) do s
        40 in SparseIdentification._draw_indices(40, 10, false, MersenneTwister(s))
    end
    @test seed_f64_first !== nothing
    er_het_narrow = ensemble_identify(SINDyData(X_het, dX_het),
        SINDy(PolynomialBasis(1); λ = 0.05f0);
        nmodels = 15, fraction = 0.25, rng = MersenneTwister(seed_f64_first))
    @test eltype(parameters(er_het_narrow)) === Float64
    @test all(s -> eltype(s) === Float64, er_het_narrow.samples)
    @test nterms(er_het_narrow) == 4

    # Finite overflowing inputs produce NaN fits for both rectangular (fraction = 0.8) and
    # square (fraction = 0.6 -> 6×6) design matrices; consensus and inclusion probabilities
    # must propagate NaN rather than throwing or collapsing NaN entries to zero.
    for (T_ov, scale_ov) in ((Float32, 1.0f25), (Float64, 1.0e200))
        for frac_ov in (0.8, 0.6)
            er_ov = ensemble_identify(
                SINDyData(fill(scale_ov, 2, 10), fill(scale_ov, 2, 10)),
                SINDy(CompoundBasis(polyorder = 2); λ = T_ov(0.05));
                nmodels = 3, fraction = frac_ov, rng = MersenneTwister(1))
            @test all(isnan, er_ov.inclusion_probabilities)
            @test all(isnan, er_ov.coefficients)
        end
    end

    # Generic BigFloat precision in ensemble_identify.
    prob_bf = SINDyData(BigFloat.(X64[:, 1:25]), BigFloat.((A64 * X64)[:, 1:25]))
    er_bf = ensemble_identify(prob_bf, SINDy(PolynomialBasis(1); λ = big"0.05");
        nmodels = 3, fraction = 0.8, rng = MersenneTwister(334))
    @test eltype(parameters(er_bf)) === BigFloat
    @test nterms(er_bf) == 4

    # Pure-Julia ensemble aggregation helper edge cases (NaN, Inf, identical, near-floatmax).
    for R in (Float32, Float64)
        @test isnan(SparseIdentification._median_real!(R[NaN, 1, 2]))
        @test isnan(SparseIdentification._median_real!(R[1, NaN]))
        @test all(isnan, SparseIdentification._ensemble_std([R[NaN], R[1]], R[NaN]))
        @test all(isnan, SparseIdentification._ensemble_std([R[NaN], R[1]], R[1]))
        @test all(isnan, SparseIdentification._ensemble_std([R[1], R[2]], R[NaN]))
        @test all(isnan, SparseIdentification._ensemble_std([R[Inf], R[1]], R[Inf]))
        @test all(isnan, SparseIdentification._inclusion_probabilities([R[NaN], R[1]]))

        # Three identical non-dyadic values must give exact 0.0 std (no 3.4e-17 drift).
        v_id = R[R(0.1)]
        μ_id = SparseIdentification._ensemble_mean([v_id, v_id, v_id])
        σ_id = SparseIdentification._ensemble_std([v_id, v_id, v_id], μ_id)
        @test σ_id == R[zero(R)]

        # Near-floatmax values where s[i] - μ[i] would overflow without power-of-2 scaling.
        big_v = R(0.8) * floatmax(R)
        big_samples = [R[-big_v], R[big_v], R[big_v]]
        μ_big = SparseIdentification._ensemble_mean(big_samples)
        σ_big = SparseIdentification._ensemble_std(big_samples, μ_big)
        @test isfinite(σ_big[1])
        @test isapprox(σ_big[1], R(0.8) * sqrt(R(4) / R(3)) * floatmax(R); rtol = 16 *
                                                                                  eps(R))

        # Overflow-safe component-wise _ensemble_mean extreme probes.
        s_pos_max = [R[floatmax(R)] for _ in 1:3]
        μ_pos_max = SparseIdentification._ensemble_mean(s_pos_max)
        @test eltype(μ_pos_max) === R
        @test μ_pos_max == R[floatmax(R)]
        @test SparseIdentification._ensemble_std(s_pos_max, μ_pos_max) == R[zero(R)]

        s_neg_max = [R[-floatmax(R)] for _ in 1:3]
        μ_neg_max = SparseIdentification._ensemble_mean(s_neg_max)
        @test μ_neg_max == R[-floatmax(R)]
        @test SparseIdentification._ensemble_std(s_neg_max, μ_neg_max) == R[zero(R)]

        s_09_max = [R[R(0.9) * floatmax(R)] for _ in 1:3]
        μ_09_max = SparseIdentification._ensemble_mean(s_09_max)
        @test isapprox(μ_09_max[1], R(0.9) * floatmax(R); rtol = 16 * eps(R))

        s_signed_max = [R[floatmax(R)], R[floatmax(R)], R[-floatmax(R)]]
        μ_signed_max = SparseIdentification._ensemble_mean(s_signed_max)
        @test isapprox(μ_signed_max[1], floatmax(R) / R(3); rtol = 16 * eps(R))

        s_cplx_imag = [Complex{R}[Complex{R}(zero(R), floatmax(R))] for _ in 1:3]
        μ_cplx_imag = SparseIdentification._ensemble_mean(s_cplx_imag)
        @test eltype(μ_cplx_imag) === Complex{R}
        @test μ_cplx_imag == Complex{R}[Complex{R}(zero(R), floatmax(R))]
        @test SparseIdentification._ensemble_std(s_cplx_imag, μ_cplx_imag) == R[zero(R)]

        s_cplx_mix = [Complex{R}[Complex{R}(floatmax(R), one(R))] for _ in 1:3]
        μ_cplx_mix = SparseIdentification._ensemble_mean(s_cplx_mix)
        @test eltype(μ_cplx_mix) === Complex{R}
        @test μ_cplx_mix == Complex{R}[Complex{R}(floatmax(R), one(R))]
        @test SparseIdentification._ensemble_std(s_cplx_mix, μ_cplx_mix) == R[zero(R)]

        s_cplx_inf = [Complex{R}[Complex{R}(one(R), R(Inf))],
            Complex{R}[Complex{R}(one(R), zero(R))],
            Complex{R}[Complex{R}(one(R), zero(R))]]
        μ_cplx_inf = SparseIdentification._ensemble_mean(s_cplx_inf)
        @test eltype(μ_cplx_inf) === Complex{R}
        @test μ_cplx_inf == Complex{R}[Complex{R}(one(R), R(Inf))]

        for p in (-8, 8)
            val_sc = R(3) * R(10)^p
            μ_sc = SparseIdentification._ensemble_mean([R[val_sc] for _ in 1:3])
            @test isapprox(μ_sc[1], val_sc; rtol = 16 * eps(R))
        end

        @test SparseIdentification._ensemble_mean([R[floatmin(R)] for _ in 1:3]) ==
              R[floatmin(R)]
        @test SparseIdentification._ensemble_mean([R[zero(R)] for _ in 1:3]) == R[zero(R)]
        @test all(isnan, SparseIdentification._ensemble_mean([R[R(NaN)], R[one(R)]]))
        @test SparseIdentification._ensemble_mean([R[R(Inf)], R[one(R)]]) == R[R(Inf)]
        @test all(isnan, SparseIdentification._ensemble_mean([R[R(Inf)], R[R(-Inf)]]))
        # Order-independent mean when finite entries overflow beside an opposite-signed Inf.
        @test SparseIdentification._ensemble_mean(
            [R[floatmax(R)], R[floatmax(R)], R[R(-Inf)]]) == R[R(-Inf)]
        @test SparseIdentification._ensemble_mean(
            [R[R(-Inf)], R[floatmax(R)], R[floatmax(R)]]) == R[R(-Inf)]
        @test SparseIdentification._ensemble_mean(
            [R[-floatmax(R)], R[-floatmax(R)], R[R(Inf)]]) == R[R(Inf)]
        @test SparseIdentification._ensemble_mean(
            [R[R(Inf)], R[-floatmax(R)], R[-floatmax(R)]]) == R[R(Inf)]
        @test all(isnan,
            SparseIdentification._ensemble_mean(
                [R[floatmax(R)], R[floatmax(R)], R[R(-Inf)], R[R(Inf)]]))
        @test all(isnan,
            SparseIdentification._ensemble_mean(
                [R[floatmax(R)], R[floatmax(R)], R[R(NaN)]]))
        @test SparseIdentification._ensemble_mean([
            Complex{R}[Complex{R}(floatmax(R), -floatmax(R))],
            Complex{R}[Complex{R}(floatmax(R), -floatmax(R))],
            Complex{R}[Complex{R}(R(-Inf), R(Inf))]]) ==
              Complex{R}[Complex{R}(R(-Inf), R(Inf))]
        @test SparseIdentification._ensemble_mean([R[floatmax(R)]]) == R[floatmax(R)]
        μ_empty = SparseIdentification._ensemble_mean(Vector{R}[R[], R[]])
        @test isempty(μ_empty) && eltype(μ_empty) === R
    end

    # BigFloat eltype preservation in _ensemble_mean.
    μ_bf_m = SparseIdentification._ensemble_mean([BigFloat[1], BigFloat[2], BigFloat[3]])
    @test eltype(μ_bf_m) === BigFloat
    @test μ_bf_m == BigFloat[2]
    μ_cbf_m = SparseIdentification._ensemble_mean(
        [Complex{BigFloat}[1 + 2im], Complex{BigFloat}[3 + 4im]])
    @test eltype(μ_cbf_m) === Complex{BigFloat}
    @test μ_cbf_m == Complex{BigFloat}[2 + 3im]

    # ComplexF64 inputs exercise component-wise median and complex std.
    Xc = complex.(randn(MersenneTwister(50), 2, 60), randn(MersenneTwister(51), 2, 60))
    Ac = [-0.2 + 0.5im 1.6 - 0.3im; -1.6 + 0.2im -0.2 - 0.4im]
    dXc = Ac * Xc .+
          0.02 .* complex.(
        randn(MersenneTwister(52), 2, 60), randn(MersenneTwister(53), 2, 60))
    er_cplx = ensemble_identify(SINDyData(Xc, dXc),
        SINDy(PolynomialBasis(1); λ = 0.05);
        nmodels = 7, fraction = 0.8, rng = MersenneTwister(54))
    @test eltype(parameters(er_cplx)) === ComplexF64
    @test eltype(er_cplx.std_coefficients) === Float64
    @test eltype(er_cplx.inclusion_probabilities) === Float64
    @test isapprox(parameters(er_cplx), transpose(Ac); rtol = 0.05)
end

# ── 4. 10% noise benchmark: ensemble_identify vs single-shot SINDy ───────────────────────────

@testset "ensemble_identify improves support precision at 10% noise" begin
    for T in (Float32, Float64)
        rng_n = MersenneTwister(404)
        N = 100
        X64 = randn(rng_n, 2, N)
        dX_clean64 = reduce(hcat, [damped_duffing_rhs(X64[:, j]) for j in 1:N])
        # 10% relative additive Gaussian noise on derivatives.
        σ_noise = 0.10 * norm(dX_clean64) / sqrt(length(dX_clean64))
        dX_noisy64 = dX_clean64 .+ σ_noise .* randn(rng_n, 2, N)

        basis_3 = CompoundBasis(polyorder = 3)
        # True support for damped_duffing_rhs in CompoundBasis(polyorder = 3):
        # monomials are [1, x₁, x₂, x₁², x₁x₂, x₂², x₁³, x₁²x₂, x₁x₂², x₂³]
        # comp 1: x₁ (-0.15), x₂ (1.8) -> indices 2, 3
        # comp 2: x₁ (-1.8), x₂ (-0.15), x₁³ (-0.45) -> indices 2, 3, 7
        true_support = falses(10, 2)
        true_support[2, 1] = true
        true_support[3, 1] = true
        true_support[2, 2] = true
        true_support[3, 2] = true
        true_support[7, 2] = true

        prob_noisy = SINDyData(T.(X64), T.(dX_noisy64))
        # Moderate threshold λ where single-shot SINDy admits spurious false positives at 10% noise.
        method_n = SINDy(basis_3; λ = T(0.04))

        res_single = identify(prob_noisy, method_n)
        er_ens = ensemble_identify(prob_noisy, method_n; nmodels = 50, fraction = 0.55,
            inclusion_threshold = 0.75, rng = MersenneTwister(2026))

        supp_single = .!iszero.(parameters(res_single))
        supp_ens = .!iszero.(parameters(er_ens))

        tp_single = count(supp_single .& true_support)
        fp_single = count(supp_single .& .!true_support)
        tp_ens = count(supp_ens .& true_support)
        fp_ens = count(supp_ens .& .!true_support)

        prec_single = tp_single / max(1, tp_single + fp_single)
        prec_ens = tp_ens / max(1, tp_ens + fp_ens)

        @test eltype(parameters(er_ens)) === T
        @test tp_ens == count(true_support)
        @test fp_single > 0
        @test fp_ens < fp_single
        @test prec_ens > prec_single
    end
end

# ── 5. pareto_sweep validation and guards ────────────────────────────────────────────────────

@testset "pareto_sweep validation and guards" begin
    rng_d = MersenneTwister(505)
    X = randn(rng_d, 2, 40)
    A = [-0.2 1.7; -1.7 -0.2]
    prob = SINDyData(X, A * X)
    method = SINDy(CompoundBasis(polyorder = 2); λ = 0.05)

    # Empty λs, scalar λs, and multi-dimensional arrays/generators rejected.
    @test_throws r"^ArgumentError: λs must be non-empty" pareto_sweep(
        prob, method, Float64[])
    @test_throws r"^ArgumentError: λs must be non-empty" pareto_sweep(
        prob, method, Float32[])
    for bad_shape in (
        [0.0 0.05; 1.0 10.0],
        fill(0.05),
        0.05,
        0.05f0,
        1,
        Ref(0.05),
        (0.1 * (i + j) for i in 1:2, j in 1:2))
        @test_throws r"^ArgumentError: λs must be a 1-dimensional collection" pareto_sweep(
            prob, method, bad_shape)
    end
    # Valid 1D generator and Tuple λs accepted.
    psr_gen = pareto_sweep(prob, method, (0.05 * i for i in 0:2); criterion = :bic)
    @test psr_gen.lambdas == [0.0, 0.05, 0.1]
    psr_tup = pareto_sweep(prob, method, (0.0, 0.05, 0.1); criterion = :bic)
    @test psr_tup.lambdas == [0.0, 0.05, 0.1]

    # Non-finite training problem rejected at entry even with a finite validation set.
    t20_val = collect(range(0.0, 1.0; length = 20))
    wval_fin = WeakData(t20_val, X[:, 1:20])
    for bad_val in (NaN, Inf, -Inf)
        X_bad = copy(X)
        X_bad[1, 1] = bad_val
        @test_throws r"^ArgumentError: SINDyData contains non-finite values" pareto_sweep(
            SINDyData(X_bad, A * X), method, [0.0, 0.1];
            criterion = :bic, validation = prob)
        @test_throws r"^ArgumentError: SINDyData contains non-finite values" pareto_sweep(
            SINDyData(X_bad, A * X), method, [0.0, 0.1];
            criterion = :rollout, validation = wval_fin)
        @test_throws r"^ArgumentError: TrajectoryData contains non-finite values" pareto_sweep(
            TrajectoryData(X_bad[:, 1:10], X[:, 2:11], 0.01),
            HamiltonianSINDy(polyorder = 2, λ = 0.05, integrator_timestep = 0.01),
            [0.0, 0.1]; criterion = :bic, validation = prob)
        @test_throws r"^ArgumentError: WeakData contains non-finite values" pareto_sweep(
            WeakData(t20_val, X_bad[:, 1:20]), method, [0.0, 0.1];
            criterion = :bic, validation = prob)
    end

    # Negative, non-finite, or Bool λ rejected.
    for bad_λs in ([-0.1, 0.1], [0.0, NaN], [0.0, Inf], [0.0, -Inf], [true, false],
        Any[0.0, "bad"])
        @test_throws r"^ArgumentError: every λ in λs must be a finite non-negative real number" pareto_sweep(
            prob, method, bad_λs)
    end

    # Unknown or non-Symbol criterion rejected.
    for bad_crit in (:bad, :aic, :l2, :mse, missing, "aicc")
        @test_throws r"^ArgumentError: criterion must be :aicc, :bic, or :rollout" pareto_sweep(
            prob, method, [0.0, 0.1]; criterion = bad_crit)
    end

    # criterion = :rollout without validation rejected.
    @test_throws r"^ArgumentError: criterion = :rollout requires a validation dataset" pareto_sweep(
        prob, method, [0.0, 0.1]; criterion = :rollout)

    # criterion = :rollout with SINDyData validation rejected (no time grid).
    @test_throws r"^ArgumentError: criterion = :rollout requires validation to be WeakData or TrajectoryData" pareto_sweep(
        prob, method, [0.0, 0.1]; criterion = :rollout, validation = prob)

    # Non-IdentificationProblem validation rejected.
    @test_throws r"^ArgumentError: validation must be nothing or an IdentificationProblem" pareto_sweep(
        prob, method, [0.0, 0.1]; criterion = :aicc, validation = "bad")

    # Mismatched validation state dimension throws DimensionMismatch.
    X3 = randn(rng_d, 3, 20)
    prob3 = SINDyData(X3, X3)
    @test_throws r"^DimensionMismatch: validation has state dimension 3, expected 2" pareto_sweep(
        prob, method, [0.0, 0.1]; criterion = :aicc, validation = prob3)
    t20 = collect(range(0.0, 1.0; length = 20))
    @test_throws r"^DimensionMismatch: validation has state dimension 3, expected 2" pareto_sweep(
        prob, method, [0.0, 0.1]; criterion = :rollout, validation = WeakData(t20, X3))

    # SINDy with TrajectoryData validation under :aicc/:bic rejected cleanly.
    tprob = TrajectoryData(X[:, 1:10], X[:, 2:11], 0.01)
    @test_throws r"^ArgumentError: SINDy cannot evaluate :aicc residual loss on TrajectoryData" pareto_sweep(
        prob, method, [0.0, 0.1]; criterion = :aicc, validation = tprob)
end

# ── 6. pareto_sweep :aicc and :bic analytic formulas, model selection, and options ───────────

@testset "pareto_sweep :aicc and :bic formulas, selection, and method preservation" begin
    for T in (Float32, Float64)
        rng_d = MersenneTwister(606)
        N = 120
        X64 = randn(rng_d, 2, N)
        dX_clean64 = reduce(hcat, [damped_duffing_rhs(X64[:, j]) for j in 1:N])
        dX_noisy64 = dX_clean64 .+ 0.05 .* randn(rng_d, 2, N)
        X = T.(X64)
        dX = T.(dX_noisy64)
        prob = SINDyData(X, dX)
        basis_3 = CompoundBasis(polyorder = 3)
        method_s = SINDy(basis_3; λ = T(0.05))

        # Deliberately unsorted λs to verify user order is preserved.
        λs = T[10.0, 0.0, 0.12, 0.05]

        # Independent analytic reference for :aicc and :bic in log-RMS space.
        Θ_ref = evaluate(X, basis_3)
        n_obs = length(dX)
        target_rms = norm(dX) / sqrt(T(n_obs))
        log_rms_floor = log(eps(T)) + log(target_rms)

        for crit in (:aicc, :bic)
            psr = pareto_sweep(prob, method_s, λs; criterion = crit)
            @test psr isa ParetoSweepResult
            @test psr.lambdas == λs
            @test psr.criterion === crit
            @test length(psr.lambdas) == length(psr.results) == length(psr.nterms) ==
                  length(psr.losses) == length(psr.scores) == length(λs)
            @test eltype(psr.losses) === T
            @test eltype(psr.scores) === T
            @test all(r -> eltype(parameters(r)) === T, psr.results)
            @test eltype(parameters(psr)) === T
            @test datatype(psr) === T
            @test nterms(psr) == psr.nterms[psr.best_index]
            @test occursin("ParetoSweepResult", sprint(show, psr))

            # Verify analytic formula for each λ to 64 * eps(T).
            for i in eachindex(λs)
                res_i = psr.results[i]
                k_i = nterms(res_i)
                @test psr.nterms[i] == k_i
                R_i = Θ_ref * parameters(res_i) - transpose(dX)
                res_rms_i = norm(R_i) / sqrt(T(n_obs))
                mse_i = res_rms_i * res_rms_i
                @test isapprox(psr.losses[i], mse_i; rtol = 64 * eps(T), atol = 64 * eps(T))
                log_mse_eff = T(2) *
                              (iszero(res_rms_i) ? log_rms_floor :
                               max(log(res_rms_i), log_rms_floor))
                expected_score = if crit === :aicc
                    if k_i == 0
                        T(n_obs) * log_mse_eff
                    else
                        T(n_obs) * log_mse_eff + T(2 * k_i) +
                        T(2 * k_i * (k_i + 1)) / T(n_obs - k_i - 1)
                    end
                else
                    T(n_obs) * log_mse_eff + T(k_i) * log(T(n_obs))
                end
                @test isapprox(psr.scores[i], expected_score; rtol = 64 * eps(T))
            end

            # Model selection rejects both overfit (λ = 0) and empty (λ = 10.0).
            @test psr.best_index in (3, 4)
            @test psr.nterms[psr.best_index] == 5
            @test psr.nterms[2] > 5   # λ = 0 is overfit
            @test psr.nterms[1] == 0  # λ = 10.0 is empty
        end

        # Zero-residual noiseless data: no NaN / -Inf, exact sparse support selected.
        X_exact = T[1.0 -1.0 0.5 2.0 -0.5 1.5 -2.0 0.25 1.25 -1.5 0.75 -0.25;
                    0.5 1.5 -1.0 0.25 2.0 -0.5 0.75 -1.5 0.5 1.0 -1.25 2.0]
        A_exact = T[-0.5 2.0; -2.0 -0.5]
        prob_clean = SINDyData(X_exact, A_exact * X_exact)
        method_clean = SINDy(CompoundBasis(polyorder = 2); λ = T(0.05))
        λs_clean = T[0.0, 0.1, 0.2, 10.0]
        psr_clean_aicc = pareto_sweep(prob_clean, method_clean, λs_clean; criterion = :aicc)
        psr_clean_bic = pareto_sweep(prob_clean, method_clean, λs_clean; criterion = :bic)
        @test all(isfinite, psr_clean_aicc.scores)
        @test all(isfinite, psr_clean_bic.scores)
        @test psr_clean_aicc.nterms[psr_clean_aicc.best_index] == 4
        @test psr_clean_bic.nterms[psr_clean_bic.best_index] == 4

        # HamiltonianSINDy on SINDyData, WeakData, and TrajectoryData.
        Z64 = randn(rng_d, 2, 120)
        dZ64 = reduce(hcat, [anharmonic_ham_rhs(Z64[:, j]) for j in 1:120]) .+
               0.02 .* randn(rng_d, 2, 120)
        prob_hs = SINDyData(T.(Z64), T.(dZ64))
        method_h = HamiltonianSINDy(polyorder = 4, λ = T(0.05))
        psr_hs = pareto_sweep(prob_hs, method_h, T[0.0, 0.15, 10.0]; criterion = :bic)
        @test all(r -> eltype(parameters(r)) === T, psr_hs.results)
        @test psr_hs.best_index == 2
        @test psr_hs.nterms[psr_hs.best_index] == 3

        t_w64 = nonuniform_grid(4.0, 150)
        X_w64 = rk4_integrate(
            x -> [-0.2 * x[1] + 1.7 * x[2], -1.7 * x[1] - 0.2 * x[2]], [1.1, -0.4], t_w64) .+
                0.015 .* randn(rng_d, 2, 150)
        wprob_s = WeakData(T.(t_w64), T.(X_w64))
        wtb_s = WeakTestBasis(; order = 4, nsubdomains = 30, points_per_subdomain = 21)
        for crit in (:aicc, :bic)
            psr_ws = pareto_sweep(
                wprob_s, SINDy(CompoundBasis(polyorder = 2); λ = T(0.05)),
                T[0.0, 0.15, 10.0]; criterion = crit, test_basis = wtb_s)
            @test all(r -> eltype(parameters(r)) === T, psr_ws.results)
            @test psr_ws.best_index == 2
            @test psr_ws.nterms[psr_ws.best_index] == 4
        end

        Z_w64 = rk4_integrate(anharmonic_ham_rhs, [0.9, 0.35], t_w64) .+
                0.03 .* randn(rng_d, 2, 150)
        wprob_h = WeakData(T.(t_w64), T.(Z_w64))
        wtb_h = WeakTestBasis(; order = 4, nsubdomains = 25, points_per_subdomain = 21)
        for crit in (:aicc, :bic)
            psr_wh = pareto_sweep(wprob_h, method_h, T[0.0, 0.15, 10.0];
                criterion = crit, test_basis = wtb_h)
            @test all(r -> eltype(parameters(r)) === T, psr_wh.results)
            @test psr_wh.best_index == 2
            @test psr_wh.nterms[psr_wh.best_index] == 3
        end

        # Noncanonical WeakData + HamiltonianSINDy with ConstantStructure and odd-dimensional
        # 3D rigid body PoissonStructure under :aicc and :bic.
        B_nc64 = [0.0 1.5; -1.5 0.0]
        Z_nc64 = rk4_integrate(z -> 1.5 .* anharmonic_ham_rhs(z), [0.9, 0.35], t_w64) .+
                 0.01 .* randn(rng_d, 2, 150)
        wprob_nc = WeakData(T.(t_w64), T.(Z_nc64))
        method_h_cs = HamiltonianSINDy(
            polyorder = 4, λ = T(0.05), structure = ConstantStructure(T.(B_nc64)))
        for crit in (:aicc, :bic)
            psr_cs = pareto_sweep(wprob_nc, method_h_cs, T[0.0, 0.15, 10.0];
                criterion = crit, test_basis = wtb_h)
            @test all(r -> eltype(parameters(r)) === T, psr_cs.results)
            @test all(isfinite, psr_cs.scores)
            @test psr_cs.best_index == 2
            @test psr_cs.nterms[psr_cs.best_index] == 3
            @test isapprox(parameters(psr_cs)[[3, 5, 10]], T[0.85, 0.6, 0.3];
                atol = T(0.05))
        end

        # Odd-dimensional 3D free rigid body on so(3)*: L̇ = B(L) ∇H(L) with
        # H = 0.5 L₁² + 0.25 L₂² + 0.125 L₃² (Casimir gauge fixed at L₃² = 0.125).
        rb_B(L) = [zero(L[1]) -L[3] L[2]; L[3] zero(L[1]) -L[1]; -L[2] L[1] zero(L[1])]
        rb_rhs(L) = rb_B(L) * [L[1], 0.5 * L[2], 0.25 * L[3]]
        Z_rb64 = rk4_integrate(rb_rhs, [0.9, 0.6, 0.7], t_w64) .+
                 0.01 .* randn(rng_d, 3, 150)
        wprob_rb = WeakData(T.(t_w64), T.(Z_rb64))
        method_h_ps = HamiltonianSINDy(
            PolynomialBasis(2); λ = T(0.05), structure = PoissonStructure(rb_B))
        for crit in (:aicc, :bic)
            psr_ps = pareto_sweep(wprob_rb, method_h_ps, T[0.0, 0.05, 10.0];
                criterion = crit, test_basis = wtb_h, constraints = fixed(6, 6 => T(0.125)))
            @test all(r -> eltype(parameters(r)) === T, psr_ps.results)
            @test all(isfinite, psr_ps.scores)
            @test psr_ps.best_index == 2
            @test psr_ps.nterms[psr_ps.best_index] == 3
            @test isapprox(parameters(psr_ps), T[0.5, 0.0, 0.0, 0.25, 0.0, 0.125];
                atol = T(0.05))
        end

        dt = T(0.02)
        t_tr64 = collect(0.0:0.02:1.6)
        Z_tr64 = rk4_integrate(z -> [1.4 * z[2], -1.4 * z[1]], [1.0, 0.2], t_tr64; nsub = 8)
        Z_tr0 = T.(Z_tr64[:, 1:(end - 1)])
        Z_tr1 = T.(Z_tr64[:, 2:end] .+ 1e-3 .* randn(rng_d, 2, size(Z_tr64, 2) - 1))
        tr_prob = TrajectoryData(Z_tr0, Z_tr1, dt)
        method_tr = HamiltonianSINDy(polyorder = 2, λ = T(0.05), integrator_timestep = dt)
        for crit in (:aicc, :bic)
            psr_tr = pareto_sweep(tr_prob, method_tr, T[0.0, 0.15, 10.0]; criterion = crit)
            @test all(r -> eltype(parameters(r)) === T, psr_tr.results)
            @test psr_tr.best_index == 2
            @test psr_tr.nterms[psr_tr.best_index] == 2
            @test psr_tr.nterms[3] == 0
            expected_zero_mse = sum(abs2, Z_tr1 .- Z_tr0) / T(length(Z_tr0))
            @test isapprox(psr_tr.losses[3], expected_zero_mse; rtol = T(1e-5))
        end
    end

    # WeakData validation with wider time-grid precision promotes evaluation type via
    # _eval_problem_eltype even when the training problem and fitted parameters are Float32.
    t_mixed = collect(range(0.0, 2.0; length = 40))
    A_mix32 = Float32[-0.2 1.7; -1.7 -0.2]
    X_mixed32 = Float32.(rk4_integrate(
        x -> [-0.2 * x[1] + 1.7 * x[2], -1.7 * x[1] - 0.2 * x[2]], [1.0, -0.3], t_mixed))
    prob_tr32 = SINDyData(X_mixed32, A_mix32 * X_mixed32)
    psr_wmix = pareto_sweep(prob_tr32,
        SINDy(PolynomialBasis(1); λ = 0.05f0), Float32[0.0, 0.1, 10.0];
        criterion = :bic, validation = WeakData(t_mixed, X_mixed32))
    @test all(r -> eltype(parameters(r)) === Float32, psr_wmix.results)
    @test eltype(psr_wmix.losses) === Float64
    @test eltype(psr_wmix.scores) === Float64

    # Passing test_basis with non-WeakData training problem and WeakData validation applies
    # test_basis to validation without forwarding it to identify(::SINDyData / ::TrajectoryData).
    wtb_val1 = WeakTestBasis(; order = 4, nsubdomains = 10, points_per_subdomain = 15)
    wtb_val2 = WeakTestBasis(; order = 4, nsubdomains = 15, points_per_subdomain = 11)
    c_val_ex = exclude(size(evaluate(X_mixed32, PolynomialBasis(1)), 2), 1)
    psr_stb1 = pareto_sweep(prob_tr32,
        SINDy(PolynomialBasis(1); λ = 0.05f0), Float32[0.0, 0.1, 10.0];
        criterion = :bic, validation = WeakData(t_mixed, X_mixed32),
        test_basis = wtb_val1, constraints = c_val_ex)
    psr_stb2 = pareto_sweep(prob_tr32,
        SINDy(PolynomialBasis(1); λ = 0.05f0), Float32[0.0, 0.1, 10.0];
        criterion = :bic, validation = WeakData(t_mixed, X_mixed32),
        test_basis = wtb_val2, constraints = c_val_ex)
    @test all(r -> all(iszero, parameters(r)[1, :]), psr_stb1.results)
    @test psr_stb1.scores != psr_stb2.scores
    @test_throws r"^ArgumentError: test_basis must be a WeakTestBasis" pareto_sweep(
        prob_tr32, SINDy(PolynomialBasis(1); λ = 0.05f0), Float32[0.0, 0.1];
        criterion = :bic, validation = WeakData(t_mixed, X_mixed32), test_basis = "bad")

    # Same for HamiltonianSINDy trained on SINDyData or TrajectoryData with WeakData validation.
    Z_htb = rk4_integrate(anharmonic_ham_rhs, [0.9, 0.35], t_mixed)
    dZ_htb = reduce(hcat, [anharmonic_ham_rhs(Z_htb[:, j]) for j in axes(Z_htb, 2)])
    wval_htb = WeakData(t_mixed, Z_htb)
    psr_htb_s = pareto_sweep(SINDyData(Z_htb, dZ_htb),
        HamiltonianSINDy(polyorder = 4, λ = 0.05), [0.0, 0.15, 10.0];
        criterion = :bic, validation = wval_htb, test_basis = wtb_val1)
    @test psr_htb_s.best_index == 2
    @test psr_htb_s.nterms[psr_htb_s.best_index] == 3

    t_tr_tb = collect(0.0:0.02:1.6)
    Z_tr_tb = rk4_integrate(z -> [1.4 * z[2], -1.4 * z[1]], [1.0, 0.2], t_tr_tb; nsub = 8)
    psr_htb_t = pareto_sweep(
        TrajectoryData(Z_tr_tb[:, 1:(end - 1)], Z_tr_tb[:, 2:end], 0.02),
        HamiltonianSINDy(polyorder = 2, λ = 0.05, integrator_timestep = 0.02),
        [0.0, 0.15, 10.0];
        criterion = :bic, validation = WeakData(t_tr_tb, Z_tr_tb), test_basis = wtb_val1)
    @test psr_htb_t.best_index == 2
    @test psr_htb_t.nterms[psr_htb_t.best_index] == 2

    # Saturated regime (n_obs ≤ k + 1) assigns +Inf rather than NaN or negative penalty.
    rng_sat = MersenneTwister(607)
    X_sat = randn(rng_sat, 2, 6)   # n_obs = 12; polyorder = 2 has 12 entries at λ = 0
    A_sat = [-0.2 1.7; -1.7 -0.2]
    prob_sat = SINDyData(X_sat, A_sat * X_sat .+ 1e-3 .* randn(rng_sat, 2, 6))
    psr_sat = pareto_sweep(prob_sat, SINDy(CompoundBasis(polyorder = 2); λ = 0.05),
        [0.0, 0.1, 10.0]; criterion = :aicc)
    @test !any(isnan, psr_sat.scores)
    @test isinf(psr_sat.scores[1]) && psr_sat.scores[1] > 0  # k = 12 => n_obs - k - 1 = -1 ≤ 0
    @test isfinite(psr_sat.scores[2])
    @test psr_sat.best_index == 2

    # Tie-breaking selects strictly fewer nterms when scores are identical (including +Inf ties).
    X_tie = randn(MersenneTwister(608), 2, 4)  # n_obs = 8
    dX_tie = [-0.2 1.7; -1.7 -0.2] * X_tie .+ 1e-2 .* randn(MersenneTwister(618), 2, 4)
    # At λ = 0.0 and λ = 0.2 on polyorder = 3, both are saturated (+Inf) with different k.
    psr_inf_tie = pareto_sweep(SINDyData(X_tie, dX_tie),
        SINDy(CompoundBasis(polyorder = 3); λ = 0.05), [0.0, 0.2]; criterion = :aicc)
    @test all(s -> isinf(s) && s > 0, psr_inf_tie.scores)
    @test psr_inf_tie.nterms[2] < psr_inf_tie.nterms[1]
    @test psr_inf_tie.best_index == 2

    # When k = 0 and n_obs = 1, empty model is NOT saturated (finite score).
    psr_n1 = pareto_sweep(SINDyData(ones(1, 1), fill(2.0, 1, 1)),
        SINDy(PolynomialBasis(1); λ = 0.05), [0.0, 10.0]; criterion = :aicc)
    @test isinf(psr_n1.scores[1]) && psr_n1.scores[1] > 0  # k = 1, n_obs = 1 => saturated
    @test isfinite(psr_n1.scores[2])                       # k = 0, n_obs = 1 => finite
    @test psr_n1.best_index == 2

    # _with_lambda preserves normalize_columns and γ for both SINDy and HamiltonianSINDy.
    rng_ms = MersenneTwister(609)
    # Multi-scale states: x₁ ~ O(1e-2), x₂ ~ O(1e2) so column norms differ by ~1e4.
    X_ms = vcat(1e-2 .* randn(rng_ms, 1, 100), 1e2 .* randn(rng_ms, 1, 100))
    dX_ms = vcat(0.5 .* X_ms[1:1, :] .+ 0.02 .* X_ms[2:2, :],
        -2.0 .* X_ms[1:1, :] .+ 0.1 .* X_ms[2:2, :])
    prob_ms = SINDyData(X_ms, dX_ms)

    method_norm = SINDy(PolynomialBasis(1); λ = 0.05, normalize_columns = true, γ = 0.25)
    psr_norm = pareto_sweep(prob_ms, method_norm, [0.0, 0.2]; criterion = :bic)
    for (i, λ) in enumerate([0.0, 0.2])
        @test psr_norm.results[i].method.normalize_columns === true
        @test psr_norm.results[i].method.γ == 0.25
        expected_res = identify(prob_ms,
            SINDy(PolynomialBasis(1); λ = λ, normalize_columns = true, γ = 0.25))
        plain_res = identify(prob_ms,
            SINDy(PolynomialBasis(1); λ = λ, normalize_columns = false, γ = 0.0))
        @test parameters(psr_norm.results[i]) == parameters(expected_res)
        @test parameters(psr_norm.results[i]) != parameters(plain_res)
    end

    # _with_lambda preserves nloops for SINDy (nloops = 0 differs from default nloops = 10).
    method_n0 = SINDy(PolynomialBasis(1); λ = 0.05, nloops = 0)
    psr_n0 = pareto_sweep(prob_ms, method_n0, [0.5, 10.0]; criterion = :bic)
    for (i, λ) in enumerate([0.5, 10.0])
        @test psr_n0.results[i].method.nloops == 0
        expected_n0 = identify(prob_ms, SINDy(PolynomialBasis(1); λ = λ, nloops = 0))
        default_n10 = identify(prob_ms, SINDy(PolynomialBasis(1); λ = λ, nloops = 10))
        @test parameters(psr_n0.results[i]) == parameters(expected_n0)
        @test parameters(psr_n0.results[i]) != parameters(default_n10)
    end

    # Also verify HamiltonianSINDy preserves normalize_columns, γ, nloops, stepper, structure.
    Z_ms = vcat(1e-2 .* randn(rng_ms, 1, 80), 1e2 .* randn(rng_ms, 1, 80))
    dZ_ms = vcat(1.2 .* Z_ms[2:2, :], -1.7 .* Z_ms[1:1, :])
    prob_hms = SINDyData(Z_ms, dZ_ms)
    g2_sub2 = Gauss2Step(; nsubsteps = 2)
    B_alt = ConstantStructure([0.0 1.0; -1.0 0.0])
    method_hnorm = HamiltonianSINDy(polyorder = 2, λ = 0.05,
        nloops = 6, stepper = g2_sub2, structure = B_alt, normalize_columns = true, γ = 0.5)
    psr_hnorm = pareto_sweep(prob_hms, method_hnorm, [0.0, 0.2]; criterion = :bic)
    for (i, λ) in enumerate([0.0, 0.2])
        m_i = psr_hnorm.results[i].method
        @test m_i.normalize_columns === true
        @test m_i.γ == 0.5
        @test m_i.nloops == 6
        @test m_i.stepper == g2_sub2
        @test m_i.structure === B_alt
        expected_h = identify(prob_hms,
            HamiltonianSINDy(polyorder = 2, λ = λ, nloops = 6, stepper = g2_sub2,
                structure = B_alt, normalize_columns = true, γ = 0.5))
        plain_h = identify(prob_hms,
            HamiltonianSINDy(polyorder = 2, λ = λ, nloops = 6, stepper = g2_sub2,
                structure = B_alt, normalize_columns = false, γ = 0.0))
        @test parameters(psr_hnorm.results[i]) == parameters(expected_h)
        @test parameters(psr_hnorm.results[i]) != parameters(plain_h)
    end

    # LinearConstraints forwarded cleanly in pareto_sweep.
    c_ex = exclude(size(evaluate(X_ms, PolynomialBasis(1)), 2), 1)
    psr_con = pareto_sweep(prob_ms, SINDy(PolynomialBasis(1); λ = 0.05),
        [0.0, 0.05]; criterion = :bic, constraints = c_ex)
    for r in psr_con.results
        @test all(iszero, parameters(r)[1, :])
    end

    # Non-concrete Matrix{Real}, Vector{Vector{Real}}, and BigFloat in pareto_sweep.
    prob_real = SINDyData(Matrix{Real}(X_ms), Matrix{Real}(dX_ms))
    psr_real = pareto_sweep(prob_real, SINDy(PolynomialBasis(1); λ = 0.05),
        [0.0, 0.05, 10.0]; criterion = :bic)
    @test all(r -> eltype(parameters(r)) === Float64, psr_real.results)

    prob_vreal_p = SINDyData(
        [Vector{Real}(X_ms[:, j]) for j in axes(X_ms, 2)],
        [Vector{Real}(dX_ms[:, j]) for j in axes(dX_ms, 2)])
    psr_vreal_p = pareto_sweep(prob_vreal_p, SINDy(PolynomialBasis(1); λ = 0.05),
        [0.0, 0.05, 10.0]; criterion = :bic)
    @test all(r -> eltype(parameters(r)) === Float64, psr_vreal_p.results)
    @test psr_vreal_p.scores == psr_real.scores

    prob_bf_p = SINDyData(BigFloat.(X_ms[:, 1:25]), BigFloat.(dX_ms[:, 1:25]))
    psr_bf_p = pareto_sweep(prob_bf_p, SINDy(PolynomialBasis(1); λ = big"0.05"),
        BigFloat[0.0, 0.05, 10.0]; criterion = :bic)
    @test all(r -> eltype(parameters(r)) === BigFloat, psr_bf_p.results)
    @test eltype(psr_bf_p.scores) === BigFloat
    @test all(isfinite, psr_bf_p.scores)

    # Unit probes of _rms_norm and _information_criterion across the full floating-point range.
    for R in (Float32, Float64)
        @test SparseIdentification._rms_norm(R[], R) == zero(R)
        @test SparseIdentification._rms_norm(zeros(R, 4), R) == zero(R)
        @test SparseIdentification._rms_norm(R[3], R) == R(3)
        @test isapprox(SparseIdentification._rms_norm(R[3, 4], R),
            sqrt(R(12.5)); rtol = 8 * eps(R))
        @test SparseIdentification._rms_norm(Complex{R}[Complex{R}(3, 4)], R) == R(5)
        @test SparseIdentification._rms_norm(Complex{R}[Complex{R}(0, 4)], R) == R(4)
        @test SparseIdentification._rms_norm(Complex{R}[Complex{R}(0, Inf)], R) == R(Inf)
        for p in (-8, 8)
            val = R(3) * R(10)^p
            @test isapprox(SparseIdentification._rms_norm(fill(val, 4), R), val;
                rtol = 16 * eps(R))
        end
        @test SparseIdentification._rms_norm(fill(floatmin(R), 4), R) == floatmin(R)
        @test SparseIdentification._rms_norm(fill(nextfloat(zero(R)), 4), R) ==
              nextfloat(zero(R))
        @test SparseIdentification._rms_norm(fill(floatmax(R), 4), R) == floatmax(R)
        for nf in (R(NaN), R(Inf), R(-Inf))
            @test SparseIdentification._rms_norm(R[nf], R) == R(Inf)
            @test SparseIdentification._rms_norm(R[one(R), nf], R) == R(Inf)
        end

        for crit in (:aicc, :bic)
            for (r_rms, t_rms) in (
                (zero(R), zero(R)),
                (zero(R), nextfloat(zero(R))),
                (zero(R), floatmin(R)),
                (zero(R), floatmax(R)),
                (one(R), zero(R)))
                sc = SparseIdentification._information_criterion(crit, r_rms, 2, 20, t_rms)
                @test isfinite(sc)
            end
            # Exact log_rms_floor check for (0, 0) vs (0, floatmax).
            expected_00_k0 = R(20) * (R(2) * log(eps(R)))
            @test isapprox(
                SparseIdentification._information_criterion(
                    crit, zero(R), 0, 20, zero(R)),
                expected_00_k0; rtol = 16 * eps(R))
            expected_0max_k0 = R(20) * (R(2) * (log(eps(R)) + log(floatmax(R))))
            @test isapprox(
                SparseIdentification._information_criterion(
                    crit, zero(R), 0, 20, floatmax(R)),
                expected_0max_k0; rtol = 16 * eps(R))

            # Small n_obs = 0, 1 cases.
            for n_small in (0, 1)
                @test isfinite(SparseIdentification._information_criterion(
                    crit, one(R), 0, n_small, one(R)))
                sc_k1 = SparseIdentification._information_criterion(
                    crit, one(R), 1, n_small, one(R))
                if crit === :aicc
                    @test sc_k1 == R(Inf)
                else
                    @test isfinite(sc_k1)
                end
            end

            # Non-finite res_rms or target_rms always returns +Inf.
            for (r_nf, t_nf) in (
                (R(NaN), one(R)), (R(Inf), one(R)),
                (one(R), R(NaN)), (one(R), R(Inf)))
                @test SparseIdentification._information_criterion(
                    crit, r_nf, 2, 20, t_nf) == R(Inf)
            end
        end
    end
end

# ── 7. pareto_sweep :rollout on WeakData & TrajectoryData + divergence guard ─────────────────

@testset "pareto_sweep :rollout on WeakData, TrajectoryData, and divergence guard" begin
    for T in (Float32, Float64)
        # Training data with noise + clean held-out WeakData and TrajectoryData validation sets.
        rng_r = MersenneTwister(707)
        t_tr64 = collect(range(0.0, 5.0; length = 250))
        X_tr64 = rk4_integrate(damped_duffing_rhs, [1.2, -0.5], t_tr64)
        dX_tr64 = reduce(hcat, [damped_duffing_rhs(X_tr64[:, j]) for j in axes(X_tr64, 2)]) .+
                  0.06 .* randn(rng_r, 2, size(X_tr64, 2))
        prob_train = SINDyData(T.(X_tr64), T.(dX_tr64))

        # Held-out WeakData (different IC, non-uniform grid).
        t_val64 = nonuniform_grid(4.0, 120)
        X_val64 = rk4_integrate(damped_duffing_rhs, [-0.8, 1.1], t_val64)
        val_weak = WeakData(T.(t_val64), T.(X_val64))

        method_s = SINDy(CompoundBasis(polyorder = 3); λ = T(0.05))
        psr_rw = pareto_sweep(prob_train, method_s, T[0.0, 0.12, 10.0];
            criterion = :rollout, validation = val_weak)
        @test psr_rw.criterion === :rollout
        @test psr_rw.scores == psr_rw.losses
        @test eltype(psr_rw.scores) === T
        @test all(r -> eltype(parameters(r)) === T, psr_rw.results)
        @test psr_rw.best_index == 2
        @test psr_rw.scores[2] < psr_rw.scores[3]

        # Held-out contiguous TrajectoryData validation for SINDy and HamiltonianSINDy.
        t_vt64 = collect(0.0:0.02:2.0)
        X_vt64 = rk4_integrate(damped_duffing_rhs, [0.7, 0.9], t_vt64; nsub = 4)
        X_vt = T.(X_vt64)
        val_traj_contig = TrajectoryData(X_vt[:, 1:(end - 1)], X_vt[:, 2:end], T(0.02))
        psr_rt = pareto_sweep(prob_train, method_s, T[0.0, 0.12, 10.0];
            criterion = :rollout, validation = val_traj_contig)
        @test psr_rt.best_index == 2
        @test psr_rt.scores[2] < psr_rt.scores[3]

        # Contiguous multi-step rollout accuracy check: empty model stays at X_vt[:, 1],
        # and fitted model matches an independent multi-step RK4 rollout from X_vt[:, 1].
        empty_multi_mse = sum(abs2, X_vt[:, 1] .- X_vt[:, 2:end]) /
                          T(2 * (size(X_vt, 2) - 1))
        @test isapprox(psr_rt.losses[3], empty_multi_mse; rtol = 64 * eps(T))
        vf_rt = SINDyVectorField(psr_rt.results[2])
        u_ref = copy(X_vt[:, 1])
        h_rt = T(0.02)
        k1_r = zeros(T, 2)
        k2_r = zeros(T, 2)
        k3_r = zeros(T, 2)
        k4_r = zeros(T, 2)
        sq_ref = zero(T)
        for j in 1:(size(X_vt, 2) - 1)
            vf_rt(k1_r, u_ref)
            vf_rt(k2_r, u_ref .+ (h_rt / T(2)) .* k1_r)
            vf_rt(k3_r, u_ref .+ (h_rt / T(2)) .* k2_r)
            vf_rt(k4_r, u_ref .+ h_rt .* k3_r)
            u_ref .= u_ref .+
                     (h_rt / T(6)) .* (k1_r .+ T(2) .* k2_r .+ T(2) .* k3_r .+ k4_r)
            sq_ref += sum(abs2, u_ref .- X_vt[:, j + 1])
        end
        @test isapprox(psr_rt.losses[2], sq_ref / T(2 * (size(X_vt, 2) - 1));
            rtol = 64 * eps(T))

        # Held-out non-contiguous (scattered) TrajectoryData validation.
        X_sc0 = T.(randn(MersenneTwister(708), 2, 20))
        X_sc1 = Matrix{T}(undef, 2, 20)
        for j in 1:20
            seg = rk4_integrate(damped_duffing_rhs, Float64.(X_sc0[:, j]), [0.0, 0.02];
                nsub = 4)
            X_sc1[:, j] .= T.(seg[:, 2])
        end
        val_traj_scat = TrajectoryData(X_sc0, X_sc1, T(0.02))
        psr_rs = pareto_sweep(prob_train, method_s, T[0.0, 0.12, 10.0];
            criterion = :rollout, validation = val_traj_scat)
        @test psr_rs.best_index == 2
        @test psr_rs.scores[2] < T(1e-3)
        @test psr_rs.scores[2] < psr_rs.scores[3]

        # Small-scale scattered TrajectoryData must stay non-contiguous.
        small_scales = T === Float32 ? (1.0f-4, 1.0f-8) : (1.0e-8, 1.0e-9)
        A_lin = T[-0.5 1.7; -1.7 -0.5]
        X_lin_tr = T.(randn(MersenneTwister(711), 2, 60))
        prob_lin_tr = SINDyData(X_lin_tr, A_lin * X_lin_tr)
        for s_sc in small_scales
            X0_sm = s_sc .* T.(randn(MersenneTwister(712), 2, 10))
            dt_sm = T(0.02)
            X1_sm = Matrix{T}(undef, 2, 10)
            for j in 1:10
                x = X0_sm[:, j]
                k1s = A_lin * x
                k2s = A_lin * (x .+ (dt_sm / T(2)) .* k1s)
                k3s = A_lin * (x .+ (dt_sm / T(2)) .* k2s)
                k4s = A_lin * (x .+ dt_sm .* k3s)
                X1_sm[:, j] .= x .+
                               (dt_sm / T(6)) .* (k1s .+ T(2) .* k2s .+ T(2) .* k3s .+ k4s)
            end
            psr_sm = pareto_sweep(prob_lin_tr,
                SINDy(PolynomialBasis(1); λ = T(0.05)), T[0.05, 10.0];
                criterion = :rollout, validation = TrajectoryData(X0_sm, X1_sm, dt_sm))
            @test psr_sm.scores[1] < s_sc^2 * T(1e-4)
            @test psr_sm.best_index == 1
        end

        # Orthogonal small-scale scattered pairs must remain non-contiguous.
        X_dec = T[1 -0.5 -0.3 0.7; -0.5 0.8 0.4 -0.2]
        prob_dec = SINDyData(X_dec, T(-2) .* X_dec)
        s_orth = T === Float32 ? 1.0f-4 : 1.0e-8
        X_orth = hcat(T[1, 0] .* s_orth, T[0, 1] .* s_orth)
        Y_orth = exp(T(-2) * T(0.05)) .* X_orth
        psr_orth = pareto_sweep(prob_dec, SINDy(PolynomialBasis(1); λ = T(0.05)), T[0.0];
            criterion = :rollout, validation = TrajectoryData(X_orth, Y_orth, T(0.05)))
        @test psr_orth.losses[1] / s_orth^2 < T(1e-6)

        # Mixed-scale scattered pairs (large outlier + unit state) must remain non-contiguous.
        big_out = T === Float32 ? 1.0f4 : 1.0e9
        dt_ms2 = T(0.05)
        X_ms2 = T[big_out one(T); zero(T) zero(T)]
        Y_ms2 = T[zero(T) exp(T(-2) * dt_ms2); zero(T) zero(T)]
        psr_ms2 = pareto_sweep(prob_dec, SINDy(PolynomialBasis(1); λ = T(0.05)),
            T[0.0, 10.0]; criterion = :rollout,
            validation = TrajectoryData(X_ms2, Y_ms2, dt_ms2))
        expected_ms2 = (big_out^2 + (one(T) - exp(T(-2) * dt_ms2))^2) / T(4)
        @test isapprox(psr_ms2.losses[2], expected_ms2; rtol = 64 * eps(T))

        # Contiguous rollout scaled by 3 * 10^±8 stays contiguous and matches multi-step RK4.
        for p_sc in (-8, 8)
            s_c = T(3) * T(10)^p_sc
            X_cs = s_c .* X_vt
            val_cs = TrajectoryData(X_cs[:, 1:(end - 1)], X_cs[:, 2:end], T(0.02))
            psr_cs = pareto_sweep(prob_lin_tr,
                SINDy(PolynomialBasis(1); λ = T(0.05)), T[0.05, 10.0];
                criterion = :rollout, validation = val_cs)
            empty_cs_mse = sum(abs2, X_cs[:, 1] .- X_cs[:, 2:end]) /
                           T(2 * (size(X_cs, 2) - 1))
            @test isapprox(psr_cs.losses[2], empty_cs_mse; rtol = 64 * eps(T))
        end

        # Exact-zero contiguous pair, floatmin/floatmax pair, and N = 1 single-pair checks.
        val_zero_t = TrajectoryData(zeros(T, 2, 2), zeros(T, 2, 2), T(0.05))
        psr_zero_t = pareto_sweep(prob_dec, SINDy(PolynomialBasis(1); λ = T(0.05)),
            T[0.0, 10.0]; criterion = :rollout, validation = val_zero_t)
        @test psr_zero_t.losses == zeros(T, 2)

        for ext_v in (floatmin(T), floatmax(T))
            X_ext_t = T[ext_v ext_v; zero(T) zero(T)]
            val_ext_t = TrajectoryData(X_ext_t, copy(X_ext_t), T(0.05))
            psr_ext_t = pareto_sweep(prob_dec, SINDy(PolynomialBasis(1); λ = T(0.05)),
                T[0.0, 10.0]; criterion = :rollout, validation = val_ext_t)
            @test all(s -> isfinite(s) || (isinf(s) && s > 0), psr_ext_t.scores)
        end

        X_n1 = reshape(T[1.2, -0.7], 2, 1)
        Y_n1 = exp(T(-2) * T(0.05)) .* X_n1
        psr_n1_t = pareto_sweep(prob_dec, SINDy(PolynomialBasis(1); λ = T(0.05)),
            T[0.0, 10.0]; criterion = :rollout,
            validation = TrajectoryData(X_n1, Y_n1, T(0.05)))
        @test psr_n1_t.losses[1] < T(1e-6)
        @test isapprox(psr_n1_t.losses[2], sum(abs2, X_n1 .- Y_n1) / T(2);
            rtol = 64 * eps(T))

        # HamiltonianSINDy with :rollout on held-out WeakData and TrajectoryData.
        Z_tr64 = randn(MersenneTwister(709), 2, 120)
        dZ_tr64 = reduce(hcat, [anharmonic_ham_rhs(Z_tr64[:, j]) for j in 1:120]) .+
                  0.03 .* randn(MersenneTwister(710), 2, 120)
        prob_htrain = SINDyData(T.(Z_tr64), T.(dZ_tr64))
        Z_val64 = rk4_integrate(anharmonic_ham_rhs, [1.0, -0.4], t_val64)
        val_hweak = WeakData(T.(t_val64), T.(Z_val64))
        psr_hr = pareto_sweep(prob_htrain, HamiltonianSINDy(polyorder = 4, λ = T(0.05)),
            T[0.0, 0.15, 10.0]; criterion = :rollout, validation = val_hweak)
        @test all(r -> eltype(parameters(r)) === T, psr_hr.results)
        @test psr_hr.best_index == 2
        @test psr_hr.scores[2] < psr_hr.scores[3]

        Z_vt64 = rk4_integrate(anharmonic_ham_rhs, [0.85, 0.3], t_vt64; nsub = 4)
        Z_vt = T.(Z_vt64)
        val_htraj = TrajectoryData(Z_vt[:, 1:(end - 1)], Z_vt[:, 2:end], T(0.02))
        psr_htr = pareto_sweep(prob_htrain, HamiltonianSINDy(polyorder = 4, λ = T(0.05)),
            T[0.0, 0.15, 10.0]; criterion = :rollout, validation = val_htraj)
        @test all(r -> eltype(parameters(r)) === T, psr_htr.results)
        @test psr_htr.best_index == 2
        @test psr_htr.scores[2] < psr_htr.scores[3]

        # Unstable / diverging model returns +Inf without crashing.
        # Training points on [-0.2, 0.2] fit ẋ = -1.5 x + 15 x³ at λ = 0 (explodes on x₀ = 1.5
        # -> +Inf), prune x³ to keep stable -1.5 x at λ = 0.6, and return empty model at λ = 10.
        x_small = reshape(collect(range(-0.2, 0.2; length = 60)), 1, :)
        dx_expl = -1.5 .* x_small .+ 15.0 .* (x_small .^ 3)
        prob_expl = SINDyData(T.(x_small), T.(dx_expl))
        t_expl = T.(collect(range(0.0, 1.0; length = 40)))
        x_stable_val = reshape(T(1.5) .* exp.(T(-1.5) .* t_expl), 1, :)
        val_expl = WeakData(t_expl, x_stable_val)
        method_expl = SINDy(CompoundBasis(polyorder = 3); λ = T(0.6),
            normalize_columns = true)
        psr_expl = pareto_sweep(prob_expl, method_expl, T[0.0, 0.6, 10.0];
            criterion = :rollout, validation = val_expl)
        @test isinf(psr_expl.scores[1]) && psr_expl.scores[1] > 0
        @test isfinite(psr_expl.scores[2])
        @test isfinite(psr_expl.scores[3])
        @test psr_expl.best_index == 2
        @test psr_expl.scores[2] < psr_expl.scores[3]

        # Also verify TrigonometricBasis rollout guard prevents DomainError from sin(Inf).
        psr_expl_trig = pareto_sweep(prob_expl,
            SINDy(CompoundBasis(polyorder = 3, trigonometric = 1); λ = T(0.0)),
            T[0.0, 100.0]; criterion = :rollout, validation = val_expl)
        @test isinf(psr_expl_trig.scores[1]) && psr_expl_trig.scores[1] > 0
        @test isfinite(psr_expl_trig.scores[2])
        @test psr_expl_trig.best_index == 2

        # Exponentially growing linear model (1.5 * exp(16) ≈ 1.3e7 > div_bound = 1.5e6,
        # still finite in Float32/Float64) must trip the divergence bound and return +Inf
        # on both WeakData and TrajectoryData.
        prob_grow = SINDyData(T.(x_small), T(16.0) .* T.(x_small))
        psr_grow = pareto_sweep(prob_grow, SINDy(PolynomialBasis(1); λ = T(0.0)),
            T[0.0, 20.0]; criterion = :rollout, validation = val_expl)
        @test isinf(psr_grow.scores[1]) && psr_grow.scores[1] > 0
        @test isfinite(psr_grow.scores[2])
        @test psr_grow.best_index == 2

        val_traj_expl = TrajectoryData(
            x_stable_val[:, 1:(end - 1)], x_stable_val[:, 2:end],
            T(t_expl[2] - t_expl[1]))
        psr_grow_traj = pareto_sweep(prob_grow, SINDy(PolynomialBasis(1); λ = T(0.0)),
            T[0.0, 20.0]; criterion = :rollout, validation = val_traj_expl)
        @test isinf(psr_grow_traj.scores[1]) && psr_grow_traj.scores[1] > 0
        @test isfinite(psr_grow_traj.scores[2])
        @test psr_grow_traj.best_index == 2

        # Single-step rollout where u and all intermediate RK4 stages stay ≤ div_bound = 1e6
        # while the final u update exceeds div_bound (still finite).
        # ẋ = 0.6e6 + 6e-12 x³ with u₀ = 0, h = 1 gives k1=0.6e6, tmp2=0.3e6, k2=0.762e6,
        # tmp3=0.381e6, k3≈0.9318e6, tmp4≈0.9318e6 ≤ 1e6, and final u ≈ 1.57e6 > 1e6.
        x_1s = reshape(T.(collect(range(-1e5, 1e5; length = 20))), 1, :)
        dx_1s = T(0.6e6) .+ T(6e-12) .* (x_1s .^ 3)
        prob_1s = SINDyData(x_1s, dx_1s)
        val_1s = WeakData(T[0.0, 1.0], zeros(T, 1, 2))
        psr_1s = pareto_sweep(prob_1s,
            SINDy(CompoundBasis(polyorder = 3); λ = T(0.0), normalize_columns = true),
            T[0.0, 1e12]; criterion = :rollout, validation = val_1s)
        @test isinf(psr_1s.scores[1]) && psr_1s.scores[1] > 0
        @test isfinite(psr_1s.scores[2])

        # Stage-2 tmp divergence before vf(k2, tmp): vf(x) = c * (1 - (x / b)^2) with
        # b = 0.8e6 and c = 2 * r * b (r^3 - r - 1 = 0, r ≈ 1.32471796) gives |tmp2| ≈ 1.06e6
        # > div_bound = 1e6 while |tmp3| = 0.8e6, |tmp4| ≈ 0, and |u_new| ≈ 0.173e6 stay ≤ 1e6.
        b_k2 = 0.8e6
        r_k2 = 1.324717957244746
        c_k2 = 2.0 * r_k2 * b_k2
        x_k2 = reshape(T.(collect(range(-1e6, 1e6; length = 20))), 1, :)
        dx_k2 = T(c_k2) .* (one(T) .- (x_k2 ./ T(b_k2)) .^ 2)
        prob_k2 = SINDyData(x_k2, dx_k2)
        val_k2 = WeakData(T[0.0, 1.0], zeros(T, 1, 2))
        psr_k2 = pareto_sweep(prob_k2,
            SINDy(CompoundBasis(polyorder = 2); λ = T(0.0), normalize_columns = true),
            T[0.0, 1e12]; criterion = :rollout, validation = val_k2)
        @test isinf(psr_k2.scores[1]) && psr_k2.scores[1] > 0
        @test isfinite(psr_k2.scores[2])
    end

    # RK4 scales each stage derivative before summing so large derivatives with small h do
    # not overflow the unscaled sum (k1 + 2k2 + 2k3 + k4) when the increment is finite.
    u_bigk = Float32[0.0f0]
    k1_b, k2_b, k3_b, k4_b, tmp_b = SparseIdentification._rk4_workspace(Float32, 1)
    ok_bigk = SparseIdentification._rk4_step!(
        u_bigk, (du, _) -> (du[1] = 1.0f38; du), 1.0f-12, 1.0f32,
        k1_b, k2_b, k3_b, k4_b, tmp_b)
    @test ok_bigk
    @test isapprox(u_bigk[1], 1.0f26; rtol = 8 * eps(Float32))

    # DomainError in any RK4 stage returns false (scoring +Inf in :rollout) instead of aborting,
    # while non-DomainError exceptions still propagate.
    ws_de = SparseIdentification._rk4_workspace(Float64, 1)
    @test !SparseIdentification._rk4_step!(
        [1.0e308], (du, u) -> (du[1] = sin(2.0 * u[1]); du), 1.0, Inf, ws_de...)
    for fail_stage in 1:4
        stage_calls = Ref(0)
        vf_stage = (du, u) -> begin
            stage_calls[] += 1
            stage_calls[] == fail_stage && throw(DomainError(u[1], "stage $fail_stage"))
            du[1] = 0.0
            return du
        end
        @test !SparseIdentification._rk4_step!([0.5], vf_stage, 0.1, 1.0e6, ws_de...)
        @test stage_calls[] == fail_stage
    end
    @test_throws r"^ArgumentError: non-domain failure$" SparseIdentification._rk4_step!(
        [0.5], (_, _) -> throw(ArgumentError("non-domain failure")), 0.1, 1.0e6, ws_de...)

    # Trigonometric basis and DomainError-raising PoissonStructure at u = 1e308 score +Inf.
    x_tr308 = reshape(collect(range(-1.0, 1.0; length = 20)), 1, :)
    prob_tr308 = SINDyData(x_tr308, -x_tr308)
    val_tr308 = WeakData([0.0, 1.0], [1.0e308 1.0e308])
    psr_tr308 = pareto_sweep(
        prob_tr308, SINDy(CompoundBasis(polyorder = 1, trigonometric = 2); λ = 0.0), [0.0];
        criterion = :rollout, validation = val_tr308)
    @test isinf(psr_tr308.scores[1]) && psr_tr308.scores[1] > 0

    B_trig308(z) = [0.0 (z[1] > -Inf ? sin(2.0 * z[1]) : 0.0);
                    -(z[1] > -Inf ? sin(2.0 * z[1]) : 0.0) 0.0]
    t_p308 = collect(range(0.0, 2.0; length = 30))
    Z_p308 = [cos.(t_p308)'; -sin.(t_p308)']
    dZ_p308 = [-sin.(t_p308)'; -cos.(t_p308)']
    val_p308 = WeakData([0.0, 1.0], [1.0e308 1.0e308; 0.0 0.0])
    psr_p308 = pareto_sweep(SINDyData(Z_p308, dZ_p308),
        HamiltonianSINDy(polyorder = 2, structure = PoissonStructure(B_trig308), λ = 0.0),
        [0.0]; criterion = :rollout, validation = val_p308)
    @test isinf(psr_p308.scores[1]) && psr_p308.scores[1] > 0

    # Narrow integer WeakData timestamps (e.g. Int8[-100, 100]) must widen before
    # subtraction so valid increasing grids do not wrap negative.
    prob_zero1d = SINDyData(reshape([1.0, 2.0, 3.0, 4.0], 1, :), zeros(1, 4))
    val_int8 = WeakData(Int8[-100, 100], ones(1, 2))
    psr_int8 = pareto_sweep(prob_zero1d, SINDy(PolynomialBasis(1); λ = 0.0), [0.0];
        criterion = :rollout, validation = val_int8)
    @test psr_int8.losses == [0.0]

    # Scaled rollout sum-of-squares preserves finite MSE when the unnormalized sum overflows.
    val_large_traj = TrajectoryData(zeros(1, 100), fill(2.0e153, 1, 100), 1.0)
    psr_large_traj = pareto_sweep(prob_zero1d, SINDy(PolynomialBasis(1); λ = 0.0), [0.0];
        criterion = :rollout, validation = val_large_traj)
    @test isfinite(psr_large_traj.losses[1])
    @test isapprox(psr_large_traj.losses[1], 4.0e306; rtol = 8 * eps(Float64))

    val_large_weak = WeakData(
        collect(0.0:100.0), hcat(zeros(1, 1), fill(2.0e153, 1, 100)))
    psr_large_weak = pareto_sweep(prob_zero1d, SINDy(PolynomialBasis(1); λ = 0.0), [0.0];
        criterion = :rollout, validation = val_large_weak)
    @test isfinite(psr_large_weak.losses[1])
    @test isapprox(psr_large_weak.losses[1], 4.0e306; rtol = 8 * eps(Float64))

    # Exact snapshot-equality contiguity check: 100 independent Float32 pairs with small steps
    # Δt = 1f-5 and Δt = 1f-7 must stay non-contiguous so the true decaying model beats the
    # empty model.
    X_dec32 = Float32[1.0f0 -0.5f0 -0.3f0 0.7f0]
    prob_dec32 = SINDyData(X_dec32, -2.0f0 .* X_dec32)
    for (dt_small32, y_small32) in (
        (1.0f-5, exp(-2.0f0 * 1.0f-5)),
        (1.0f-7, 0.9999998f0))
        val_indep32 = TrajectoryData(
            ones(Float32, 1, 100), fill(y_small32, 1, 100), dt_small32)
        psr_indep32 = pareto_sweep(prob_dec32, SINDy(PolynomialBasis(1); λ = 0.05f0),
            Float32[0.05, 10.0]; criterion = :rollout, validation = val_indep32)
        @test psr_indep32.best_index == 1
        @test psr_indep32.scores[1] < psr_indep32.scores[2]
    end
end

# ── 8. Hostile inputs and scale invariance ───────────────────────────────────────────────────

@testset "Hostile inputs for ensemble_identify and pareto_sweep" begin
    for T in (Float32, Float64)
        rng_h = MersenneTwister(808)
        X64 = randn(rng_h, 2, 60)
        A64 = [-0.2 1.7; -1.7 -0.2]
        dX64 = A64 * X64

        # Scale family across small, moderate, and extreme scales: exact noiseless selection
        # stays scale-invariant and finite for both :aicc and :bic.
        method_lin = SINDy(PolynomialBasis(1); λ = T(0.05))
        scale_list = T === Float32 ?
                     T[
            3.0f-8, 3.0f8, 1.0f-4, 1.0f0, 1.0f4, 1.0f-8, 1.0f-23, 1.0f20, 1.0f27] :
                     T[3.0e-8, 3.0e8, 1.0e-4, 1.0e0, 1.0e4, 1.0e-16, 1.0e-165, 1.0e155,
            1.0e165]
        for s in scale_list
            prob_s = SINDyData(s .* T.(X64), s .* T.(dX64))
            if s in (T(1e-4), one(T), T(1e4))
                er_s = ensemble_identify(prob_s, method_lin; nmodels = 6, fraction = 0.8,
                    rng = MersenneTwister(809))
                @test eltype(parameters(er_s)) === T
                @test all(isfinite, parameters(er_s))
                @test isapprox(parameters(er_s), T.(transpose(A64)); rtol = T(1e-3))
            end

            for crit in (:aicc, :bic)
                psr_s = pareto_sweep(prob_s, method_lin, T[0.0, 0.05, 10.0];
                    criterion = crit)
                @test all(isfinite, psr_s.scores)
                @test psr_s.nterms[psr_s.best_index] == 4
                if (T === Float32 && s == 1.0f20) || (T === Float64 && s == 1.0e155)
                    @test all(isfinite, psr_s.losses[1:2])
                end
            end
        end

        # Extreme valid boundary parameters: -zero(T), eps(T), floatmin(T), floatmax(T).
        prob = SINDyData(T.(X64), T.(dX64))
        psr_ext = pareto_sweep(prob, method_lin,
            T[-zero(T), zero(T), floatmin(T), eps(T), one(T), floatmax(T)];
            criterion = :bic)
        @test all(isfinite, psr_ext.scores)
        @test psr_ext.nterms[end] == 0  # floatmax(T) prunes everything

        er_ext = ensemble_identify(prob, method_lin; nmodels = 4, fraction = one(T),
            inclusion_threshold = -zero(T), rng = MersenneTwister(810))
        @test eltype(parameters(er_ext)) === T
        @test er_ext.coefficients == er_ext.median_coefficients

        er_tiny_t = ensemble_identify(prob, method_lin; nmodels = 4, fraction = T(0.8),
            inclusion_threshold = nextfloat(zero(T)), rng = MersenneTwister(811))
        @test eltype(parameters(er_tiny_t)) === T
        @test all(isfinite, parameters(er_tiny_t))
    end

    # Mixed Float64 keyword arguments on Float32 SINDyData preserve Float32 parameters.
    rng_m = MersenneTwister(812)
    X32 = Float32.(randn(rng_m, 2, 60))
    dX32 = Float32.([-0.2 1.7; -1.7 -0.2] * Float64.(X32))
    prob32 = SINDyData(X32, dX32)
    er_mix = ensemble_identify(prob32, SINDy(PolynomialBasis(1); λ = 0.05);
        nmodels = 5, fraction = 0.8, inclusion_threshold = 0.5, rng = MersenneTwister(813))
    @test eltype(parameters(er_mix)) === Float32
    psr_mix = pareto_sweep(prob32, SINDy(PolynomialBasis(1); λ = 0.05),
        [0.0, 0.05, 10.0]; criterion = :bic)
    @test all(r -> eltype(parameters(r)) === Float32, psr_mix.results)

    # Float64 fraction near 0 and 1 on Float32 data must not narrow to 0.0f0 or 1.0f0.
    er_tiny_f = ensemble_identify(prob32, SINDy(PolynomialBasis(1); λ = 0.05f0);
        nmodels = 3, fraction = nextfloat(0.0), inclusion_threshold = 0.5,
        rng = MersenneTwister(814))
    @test er_tiny_f.fraction === nextfloat(0.0)
    @test er_tiny_f.fraction > 0
    er_prev1_f = ensemble_identify(prob32, SINDy(PolynomialBasis(1); λ = 0.05f0);
        nmodels = 3, fraction = prevfloat(1.0), inclusion_threshold = 0.5,
        rng = MersenneTwister(815))
    @test er_prev1_f.fraction === prevfloat(1.0)
    @test er_prev1_f.fraction < 1
    @test all(iszero, er_prev1_f.std_coefficients)

    # Float16 fraction with N > floatmax(Float16) (65504) must not overflow N to Inf16.
    x_large_f16 = reshape(collect(Float64, 1:70_000), 1, :)
    er_f16_large = ensemble_identify(
        SINDyData(x_large_f16, 2.0 .* x_large_f16), SINDy(PolynomialBasis(1); λ = 0.05);
        nmodels = 1, fraction = Float16(0.5), rng = MersenneTwister(816))
    @test er_f16_large.fraction === Float16(0.5)
    @test isapprox(parameters(er_f16_large)[1, 1], 2.0; rtol = 1e-10)

    # Non-dyadic Float64 inclusion_threshold (0.7) on Float32 data must retain terms whose
    # empirical inclusion probability equals 7/10 = 0.7f0 (no Float32→Float64 rounding drop).
    rng_f32t = MersenneTwister(42)
    X32_t = Float32.(randn(rng_f32t, 2, 80))
    dX32_t = Float32[-0.2 1.7; -1.7 -0.2] * X32_t .+
             0.22f0 .* Float32.(randn(rng_f32t, 2, 80))
    er_f32t = ensemble_identify(SINDyData(X32_t, dX32_t),
        SINDy(CompoundBasis(polyorder = 2); λ = 0.04f0);
        nmodels = 10, fraction = 0.5, inclusion_threshold = 0.7, rng = MersenneTwister(304))
    counts_f32t = [count(!iszero, [s[i] for s in er_f32t.samples])
                   for i in eachindex(er_f32t.coefficients)]
    @test any(==(7), counts_f32t)
    for i in eachindex(er_f32t.coefficients)
        if counts_f32t[i] == 7
            @test er_f32t.inclusion_probabilities[i] == 0.7f0
            @test er_f32t.coefficients[i] == er_f32t.median_coefficients[i]
            @test !iszero(er_f32t.coefficients[i])
        end
    end
end

@testset "pareto_sweep with parametric Chain (SINDyData and WeakData)" begin
    # 1) Parametric SINDy Chain on SINDyData and WeakData.
    ch_s = NestedSymbolicChain(
        PolynomialLayer(1, 1), Linear(1, 2), DictionaryLayer(2, (exp, sin)), Linear(2, 1))
    x1 = reshape(collect(range(-1.2, 1.2; length = 50)), 1, :)
    dx1 = 2.5 .* exp.(-0.7 .* x1)
    psr_s = pareto_sweep(SINDyData(x1, dx1), SINDy(ch_s; nloops = 5), [0.0, 0.2];
        criterion = :bic, initial_params = [-0.5, 1.5, 0.0, 0.0])
    @test all(isfinite, psr_s.losses)
    @test psr_s.losses[2] < 1e-12
    @test psr_s.best_index == 2

    ch_sw = NestedSymbolicChain(
        PolynomialLayer(1, 1), Linear(1, 1), DictionaryLayer(1, (exp,)), Linear(1, 1))
    t_w = collect(range(0.0, 1.0; length = 120))
    x_w = rk4_integrate(u -> [2.5 * exp(-0.7 * u[1])], [-0.8], t_w)
    tb = WeakTestBasis(; order = 4, nsubdomains = 25, points_per_subdomain = 21)
    psr_sw = pareto_sweep(WeakData(t_w, x_w), SINDy(ch_sw; nloops = 5), [0.0, 10.0];
        criterion = :aicc, test_basis = tb, initial_params = [-0.5, 0.0])
    @test all(isfinite, psr_sw.losses)
    @test psr_sw.losses[1] < 1e-4
    @test psr_sw.losses[2] > 1e-1
    @test psr_sw.best_index == 1

    # 2) Parametric HamiltonianSINDy Chain on SINDyData and WeakData (nonlinear parameter-aware residual).
    ch_h = NestedSymbolicChain(
        ConcatLayer(
            NestedSymbolicChain(FixedLinear([0 1]), DictionaryLayer(1, (u -> u^2,))),
            NestedSymbolicChain(FixedLinear([1 0]), Linear(1, 1), DictionaryLayer(1, (cos,)))),
        Linear(2, 1))
    rng_p = MersenneTwister(9101)
    Xh = vcat(transpose(collect(range(-1.4, 1.4; length = 50))), transpose(randn(rng_p, 50)))
    dXh = vcat(Xh[2:2, :], (1.4 * 1.7) .* sin.(1.7 .* Xh[1:1, :]))
    psr_h = pareto_sweep(
        SINDyData(Xh, dXh), HamiltonianSINDy(ch_h; nloops = 5), [0.0, 0.1];
        criterion = :bic, initial_params = [1.4, 0.0, 0.0])
    @test all(isfinite, psr_h.losses)
    @test psr_h.losses[1] < 1e-12
    @test psr_h.losses[2] < 1e-12

    t_hw = collect(range(0.0, 3.0; length = 200))
    x_hw = rk4_integrate(z -> [z[2], (1.4 * 1.7) * sin(1.7 * z[1])], [0.7, 0.2], t_hw)
    psr_hw = pareto_sweep(
        WeakData(t_hw, x_hw), HamiltonianSINDy(ch_h; nloops = 5), [0.0, 0.1];
        criterion = :bic, test_basis = tb, initial_params = [1.4, 0.0, 0.0])
    @test all(isfinite, psr_hw.losses)
    @test psr_hw.losses[2] < 1e-4
end

@testset "pareto_sweep validates PoissonStructure on held-out sets" begin
    # Skew-symmetric on training states (z[1] < 5), non-skew on held-out states (z[1] >= 5).
    B_cond(z) = z[1] < 5.0 ? [0.0 1.0; -1.0 0.0] : [0.0 1.0; 1.0 0.0]
    ps_cond = PoissonStructure(B_cond)

    t_tr = collect(range(0.0, 2.0; length = 40))
    Z_tr = [cos.(t_tr)'; -sin.(t_tr)']
    dZ_tr = [-sin.(t_tr)'; -cos.(t_tr)']
    dt_tr = t_tr[2] - t_tr[1]

    # 1) SINDyData held-out validation (linear basis and parametric Chain).
    val_sindy_bad = SINDyData([6.0 0.0; 0.0 1.0], [0.0 1.0; -6.0 0.0])
    m_lin = HamiltonianSINDy(polyorder = 2, structure = ps_cond, λ = 0.0)
    @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 1 must be skew-symmetric" pareto_sweep(
        SINDyData(Z_tr, dZ_tr), m_lin, [0.0];
        criterion = :bic, validation = val_sindy_bad)

    ch_val = NestedSymbolicChain(
        ConcatLayer(
            NestedSymbolicChain(FixedLinear([0 1]), DictionaryLayer(1, (u -> u^2,))),
            NestedSymbolicChain(FixedLinear([1 0]), Linear(1, 1), DictionaryLayer(1, (cos,)))),
        Linear(2, 1))
    m_ch = HamiltonianSINDy(ch_val; structure = ps_cond, λ = 0.0, nloops = 2)
    @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 1 must be skew-symmetric" pareto_sweep(
        SINDyData(Z_tr, dZ_tr), m_ch, [0.0];
        criterion = :bic, validation = val_sindy_bad, initial_params = [1.0, 0.5, 0.0])

    # 2) WeakData held-out validation (linear basis and parametric Chain).
    tb_val = WeakTestBasis(; order = 2, nsubdomains = 5, points_per_subdomain = 11)
    Z_w_bad = copy(Z_tr)
    Z_w_bad[1, 3] = 6.0
    val_weak_bad = WeakData(t_tr, Z_w_bad)
    @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 3 must be skew-symmetric" pareto_sweep(
        WeakData(t_tr, Z_tr), m_lin, [0.0];
        criterion = :bic, test_basis = tb_val, validation = val_weak_bad)
    @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 3 must be skew-symmetric" pareto_sweep(
        WeakData(t_tr, Z_tr), m_ch, [0.0];
        criterion = :bic, test_basis = tb_val, validation = val_weak_bad,
        initial_params = [1.0, 0.5, 0.0])

    # 3) TrajectoryData held-out validation (non-skew on x and on y).
    tr_ok = TrajectoryData(Z_tr[:, 1:(end - 1)], Z_tr[:, 2:end], dt_tr)
    m_tr = HamiltonianSINDy(polyorder = 2, structure = ps_cond,
        integrator_timestep = dt_tr, λ = 0.0, nloops = 2)
    val_tr_bad_x = TrajectoryData([6.0 0.5; 0.0 0.5], [0.5 0.5; 0.0 0.5], dt_tr)
    val_tr_bad_y = TrajectoryData([0.5 0.5; 0.0 0.5], [0.5 6.0; 0.0 0.5], dt_tr)
    @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 1 must be skew-symmetric" pareto_sweep(
        tr_ok, m_tr, [0.0]; criterion = :bic, validation = val_tr_bad_x)
    @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 2 must be skew-symmetric" pareto_sweep(
        tr_ok, m_tr, [0.0]; criterion = :bic, validation = val_tr_bad_y)
end
