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

@testset "ensemble_identify validation and guards" begin
    rng_data = MersenneTwister(101)
    X = randn(rng_data, 2, 40)
    A = [-0.2 1.7; -1.7 -0.2]
    prob = SINDyData(X, A * X)
    method = SINDy(CompoundBasis(polyorder = 2); λ = 0.05)

    # nmodels ≥ 1 guard (including Bool rejection).
    for bad_n in (0, -1, -10, false, true)
        @test_throws r"^ArgumentError: nmodels must be an integer ≥ 1" ensemble_identify(
            prob, method; nmodels = bad_n)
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

    # Non-concrete Matrix{Real} inputs.
    prob_real = SINDyData(Matrix{Real}(X64), Matrix{Real}(A64 * X64))
    er_real = ensemble_identify(prob_real, SINDy(CompoundBasis(polyorder = 2); λ = 0.08);
        nmodels = 6, fraction = 0.8, rng = MersenneTwister(44))
    @test eltype(parameters(er_real)) === Float64
    @test nterms(er_real) == 4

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

    # Empty λs rejected.
    @test_throws r"^ArgumentError: λs must be non-empty" pareto_sweep(
        prob, method, Float64[])
    @test_throws r"^ArgumentError: λs must be non-empty" pareto_sweep(
        prob, method, Float32[])

    # Negative, non-finite, or Bool λ rejected.
    for bad_λs in ([-0.1, 0.1], [0.0, NaN], [0.0, Inf], [0.0, -Inf], [true, false],
        Any[0.0, "bad"])
        @test_throws r"^ArgumentError: every λ in λs must be a finite non-negative real number" pareto_sweep(
            prob, method, bad_λs)
    end

    # Unknown criterion rejected.
    for bad_crit in (:bad, :aic, :l2, :mse)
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

        # Independent analytic reference for :aicc and :bic.
        Θ_ref = evaluate(X, basis_3)
        n_obs = length(dX)
        target_scale = sum(abs2, dX) / T(n_obs)
        mse_floor = eps(T)^2 * max(one(T), target_scale)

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
                mse_i = sum(abs2, R_i) / T(n_obs)
                @test isapprox(psr.losses[i], mse_i; rtol = 64 * eps(T), atol = 64 * eps(T))
                mse_eff = max(mse_i, mse_floor)
                expected_score = if crit === :aicc
                    T(n_obs) * log(mse_eff) + T(2 * k_i) +
                    T(2 * k_i * (k_i + 1)) / T(n_obs - k_i - 1)
                else
                    T(n_obs) * log(mse_eff) + T(k_i) * log(T(n_obs))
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
        psr_ws = pareto_sweep(wprob_s, SINDy(CompoundBasis(polyorder = 2); λ = T(0.05)),
            T[0.0, 0.15, 10.0]; criterion = :aicc,
            test_basis = WeakTestBasis(; order = 4, nsubdomains = 30,
                points_per_subdomain = 21))
        @test all(r -> eltype(parameters(r)) === T, psr_ws.results)
        @test psr_ws.best_index == 2
        @test psr_ws.nterms[psr_ws.best_index] == 4

        Z_w64 = rk4_integrate(anharmonic_ham_rhs, [0.9, 0.35], t_w64) .+
                0.03 .* randn(rng_d, 2, 150)
        wprob_h = WeakData(T.(t_w64), T.(Z_w64))
        psr_wh = pareto_sweep(wprob_h, method_h, T[0.0, 0.15, 10.0]; criterion = :bic,
            test_basis = WeakTestBasis(; order = 4, nsubdomains = 25,
                points_per_subdomain = 21))
        @test all(r -> eltype(parameters(r)) === T, psr_wh.results)
        @test psr_wh.best_index == 2
        @test psr_wh.nterms[psr_wh.best_index] == 3

        dt = T(0.02)
        t_tr64 = collect(0.0:0.02:1.6)
        Z_tr64 = rk4_integrate(z -> [1.4 * z[2], -1.4 * z[1]], [1.0, 0.2], t_tr64; nsub = 8)
        Z_tr0 = T.(Z_tr64[:, 1:(end - 1)])
        Z_tr1 = T.(Z_tr64[:, 2:end] .+ 1e-3 .* randn(rng_d, 2, size(Z_tr64, 2) - 1))
        tr_prob = TrajectoryData(Z_tr0, Z_tr1, dt)
        method_tr = HamiltonianSINDy(polyorder = 2, λ = T(0.05), integrator_timestep = dt)
        psr_tr = pareto_sweep(tr_prob, method_tr, T[0.0, 0.15, 10.0]; criterion = :bic)
        @test all(r -> eltype(parameters(r)) === T, psr_tr.results)
        @test psr_tr.best_index == 2
        @test psr_tr.nterms[psr_tr.best_index] == 2
    end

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

    # Also verify HamiltonianSINDy preserves normalize_columns, γ, nloops, picard_iterations.
    Z_ms = vcat(1e-2 .* randn(rng_ms, 1, 80), 1e2 .* randn(rng_ms, 1, 80))
    dZ_ms = vcat(1.2 .* Z_ms[2:2, :], -1.7 .* Z_ms[1:1, :])
    prob_hms = SINDyData(Z_ms, dZ_ms)
    method_hnorm = HamiltonianSINDy(polyorder = 2, λ = 0.05,
        nloops = 6, picard_iterations = 3, normalize_columns = true, γ = 0.5)
    psr_hnorm = pareto_sweep(prob_hms, method_hnorm, [0.0, 0.2]; criterion = :bic)
    for (i, λ) in enumerate([0.0, 0.2])
        m_i = psr_hnorm.results[i].method
        @test m_i.normalize_columns === true
        @test m_i.γ == 0.5
        @test m_i.nloops == 6
        @test m_i.picard_iterations == 3
        expected_h = identify(prob_hms,
            HamiltonianSINDy(polyorder = 2, λ = λ, nloops = 6, picard_iterations = 3,
                normalize_columns = true, γ = 0.5))
        plain_h = identify(prob_hms,
            HamiltonianSINDy(polyorder = 2, λ = λ, nloops = 6, picard_iterations = 3,
                normalize_columns = false, γ = 0.0))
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

    # Non-concrete Matrix{Real} in pareto_sweep.
    prob_real = SINDyData(Matrix{Real}(X_ms), Matrix{Real}(dX_ms))
    psr_real = pareto_sweep(prob_real, SINDy(PolynomialBasis(1); λ = 0.05),
        [0.0, 0.05, 10.0]; criterion = :bic)
    @test all(r -> eltype(parameters(r)) === Float64, psr_real.results)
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
        # still finite in Float32/Float64) must trip the divergence bound and return +Inf.
        prob_grow = SINDyData(T.(x_small), T(16.0) .* T.(x_small))
        psr_grow = pareto_sweep(prob_grow, SINDy(PolynomialBasis(1); λ = T(0.0)),
            T[0.0, 20.0]; criterion = :rollout, validation = val_expl)
        @test isinf(psr_grow.scores[1]) && psr_grow.scores[1] > 0
        @test isfinite(psr_grow.scores[2])
        @test psr_grow.best_index == 2
    end
end

# ── 8. Hostile inputs and scale invariance ───────────────────────────────────────────────────

@testset "Hostile inputs for ensemble_identify and pareto_sweep" begin
    for T in (Float32, Float64)
        rng_h = MersenneTwister(808)
        X64 = randn(rng_h, 2, 60)
        A64 = [-0.2 1.7; -1.7 -0.2]
        dX64 = A64 * X64

        # Scale family s = 10^k (k ∈ {-4, 0, 4}) on linear basis: coefficients are scale-invariant.
        method_lin = SINDy(PolynomialBasis(1); λ = T(0.05))
        for k in (-4, 0, 4)
            s = T(10.0^k)
            prob_s = SINDyData(s .* T.(X64), s .* T.(dX64))
            er_s = ensemble_identify(prob_s, method_lin; nmodels = 6, fraction = 0.8,
                rng = MersenneTwister(809))
            @test eltype(parameters(er_s)) === T
            @test all(isfinite, parameters(er_s))
            @test isapprox(parameters(er_s), T.(transpose(A64)); rtol = T(1e-3))

            psr_s = pareto_sweep(prob_s, method_lin, T[0.0, 0.05, 10.0]; criterion = :aicc)
            @test all(isfinite, psr_s.scores)
            @test all(isfinite, psr_s.losses)
            @test psr_s.nterms[psr_s.best_index] == 4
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
