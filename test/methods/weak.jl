using AbstractNeuralNetworks: ConcatLayer, DictionaryLayer, FixedLinear, Linear,
                              NestedSymbolicChain, PolynomialLayer
using GeometricEquations: HODEProblem, ODEProblem
using GeometricIntegrators: ExplicitMidpoint, ImplicitMidpoint, integrate
using GeometricProblems.HarmonicOscillator: hodeproblem, odeproblem
using GeometricSolvers: QRFactorization, SVDFactorization
using LinearAlgebra
using Random
using SparseIdentification
using Test

struct NonNumericWeakBasis <: SparseIdentification.AbstractBasis end
function SparseIdentification.evaluate(x::AbstractMatrix, ::NonNumericWeakBasis)
    fill(
        "bad", size(x, 2), 1)
end

# ── helper integrators for clean test trajectories ───────────────────────────────────────────

function rk4_trajectory(rhs, x0::Vector{Float64}, t::Vector{Float64}; nsub::Int = 4)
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

function lorenz_rhs(u; σ = 10.0, ρ = 28.0, β = 8.0 / 3.0)
    return [σ * (u[2] - u[1]), u[1] * (ρ - u[3]) - u[2], u[1] * u[2] - β * u[3]]
end

# Strongly non-uniform strictly increasing grid on [0, T_end] where local panel widths vary by ~5x.
function nonuniform_grid(T_end::Float64, N::Int)
    s = collect(range(0.0, 1.0; length = N))
    return T_end .* (0.3 .* s .+ 0.7 .* s .^ 2 .+ 0.04 .* sin.(4π .* s))
end

# Central finite-difference derivative estimate on a uniform grid for high-noise comparison.
function finite_diff_derivatives(X::Matrix{T}, dt::T) where {T}
    d, N = size(X)
    dX = Matrix{T}(undef, d, N)
    dX[:, 1] .= (X[:, 2] .- X[:, 1]) ./ dt
    for j in 2:(N - 1)
        dX[:, j] .= (X[:, j + 1] .- X[:, j - 1]) ./ (T(2) * dt)
    end
    dX[:, N] .= (X[:, N] .- X[:, N - 1]) ./ dt
    return dX
end

# ── WeakTestBasis validation and quadrature accuracy ─────────────────────────────────────────

@testset "WeakTestBasis validation and quadrature properties" begin
    # Default and explicit valid construction.
    tb_def = WeakTestBasis()
    @test tb_def.order == 4
    @test tb_def.nsubdomains == 0
    @test tb_def.points_per_subdomain == 0

    tb_custom = WeakTestBasis(; order = 6, nsubdomains = 12, points_per_subdomain = 15)
    @test tb_custom.order == 6
    @test tb_custom.nsubdomains == 12
    @test tb_custom.points_per_subdomain == 15

    tb_min = WeakTestBasis(; order = 2, nsubdomains = 1, points_per_subdomain = 4)
    @test tb_min.order == 2

    # Test function order < 2 is rejected.
    for bad_order in (-2, 0, 1)
        @test_throws r"^ArgumentError: test function order must be ≥ 2, got " WeakTestBasis(;
            order = bad_order)
    end

    # Negative nsubdomains and invalid points_per_subdomain (including 3) are rejected.
    @test_throws r"^ArgumentError: nsubdomains must be ≥ 0, got -1$" WeakTestBasis(;
        nsubdomains = -1)
    for bad_pts in (-3, -1, 1, 2, 3)
        @test_throws r"^ArgumentError: points_per_subdomain must be 0 \(auto\) or ≥ 4, got " WeakTestBasis(;
            points_per_subdomain = bad_pts)
    end

    # Short grids (N < 4), points_per_subdomain > N, and nsubdomains > N - K + 1 are rejected.
    method_s = SINDy(CompoundBasis(polyorder = 1); λ = 0.05)
    @test_throws r"^ArgumentError: weak formulation requires at least 4 time points, got 2$" identify(
        WeakData([0.0, 1.0], [1.0 2.0; 3.0 4.0]), method_s)
    @test_throws r"^ArgumentError: weak formulation requires at least 4 time points, got 3$" identify(
        WeakData(collect(range(0.0, 1.0; length = 3)), ones(2, 3)), method_s)
    @test_throws r"^ArgumentError: points_per_subdomain \(10\) exceeds number of time points \(6\)$" identify(
        WeakData(collect(range(0.0, 1.0; length = 6)), ones(2, 6)), method_s;
        test_basis = WeakTestBasis(; points_per_subdomain = 10))
    @test_throws r"^ArgumentError: nsubdomains \(5\) exceeds maximum distinct subdomains \(3\)" identify(
        WeakData(collect(range(0.0, 1.0; length = 6)), ones(2, 6)), method_s;
        test_basis = WeakTestBasis(; points_per_subdomain = 4, nsubdomains = 5))

    # Minimum grid N = 4, K = 4, M = 1 (order = 2 and order = 4) and K = 4 on uniform grids
    # succeed in Float32 and Float64; order = 2 converges accurately on finer subdomains.
    for T in (Float32, Float64)
        t_min4 = T.(collect(range(0.0, 0.3; length = 4)))
        X_min4 = reshape(exp.(T(2.0) .* t_min4), 1, :)
        res_min4_p2 = identify(WeakData(t_min4, X_min4),
            SINDy(PolynomialBasis(1); λ = T(0.05)); test_basis = tb_min)
        @test eltype(parameters(res_min4_p2)) === T
        @test all(isfinite, parameters(res_min4_p2))
        @test isapprox(parameters(res_min4_p2)[1, 1], T(10 * tanh(0.1)); rtol = T(1e-3))

        res_min4 = identify(WeakData(t_min4, X_min4),
            SINDy(PolynomialBasis(1); λ = T(0.05));
            test_basis = WeakTestBasis(; order = 4, nsubdomains = 1,
                points_per_subdomain = 4))
        @test eltype(parameters(res_min4)) === T
        @test isapprox(parameters(res_min4)[1, 1], T(2.0); rtol = T(0.01))

        t_k4 = T.(collect(range(0.0, 2.0; length = 81)))
        X_k4 = reduce(hcat, [T[exp(2.0 * Float64(tk)), exp(-1.0 * Float64(tk))]
                             for tk in t_k4])
        res_k4 = identify(WeakData(t_k4, X_k4),
            SINDy(CompoundBasis(polyorder = 1); λ = T(0.05));
            test_basis = WeakTestBasis(; order = 4, points_per_subdomain = 4))
        Ξ_k4 = parameters(res_k4)
        @test eltype(Ξ_k4) === T
        @test isapprox(Ξ_k4[2, 1], T(2.0); rtol = T === Float32 ? 5.0f-3 : 2e-3)
        @test isapprox(Ξ_k4[3, 2], T(-1.0); rtol = T === Float32 ? 5.0f-3 : 2e-3)

        # order = 2 with K = 41 has Δt / h_m = 0.05 => O((Δt / h_m)^2) ≈ 2.5e-3 truncation error.
        res_o2 = identify(WeakData(t_k4, X_k4),
            SINDy(CompoundBasis(polyorder = 1); λ = T(0.05));
            test_basis = WeakTestBasis(; order = 2, nsubdomains = 10,
                points_per_subdomain = 41))
        Ξ_o2 = parameters(res_o2)
        @test eltype(Ξ_o2) === T
        @test isapprox(Ξ_o2[2, 1], T(2.0); rtol = T(1e-2))
        @test isapprox(Ξ_o2[3, 2], T(-1.0); rtol = T(1e-2))
    end

    # Scaled-L1 derivative weight guard catches underflow and clustered interior nodes,
    # while admitting valid fine grids (order = 2, K = 10_000) and extreme scales.
    for T in (Float32, Float64)
        t5 = T.(collect(range(0.0, 1.0; length = 5)))
        @test_throws r"^ArgumentError: weak subdomain 1 has degenerate derivative weights" SparseIdentification._weak_quadrature(
            WeakTestBasis(; order = 1000, points_per_subdomain = 5), t5, T)

        t10k = T.(collect(range(0.0, 1.0; length = 10_000)))
        _, _, wψ_10k, wdψ_10k = SparseIdentification._weak_quadrature(
            WeakTestBasis(; order = 2, points_per_subdomain = 10_000), t10k, T)
        s_10k = sum(x -> abs(x) * T(0.5), view(wdψ_10k, :, 1))
        @test all(isfinite, wψ_10k) && all(isfinite, wdψ_10k)
        @test isapprox(s_10k, T(1.875); atol = T(1e-3))

        for sc in (T(3.7e-8), T(3.7e8))
            t_sc = sc .* t5
            _, _, _, wd_sc = SparseIdentification._weak_quadrature(
                WeakTestBasis(; order = 4, points_per_subdomain = 5), t_sc, T)
            h_sc = (t_sc[end] - t_sc[1]) / T(2)
            @test isapprox(sum(x -> abs(x) * h_sc, view(wd_sc, :, 1)), T(2.067);
                atol = T(5e-3))
        end

        # Wide symmetric grid near ±0.6 * floatmax(T) where tb - ta overflows but h_m is finite,
        # and an asymmetric wide grid where prev_dt + next_dt overflows while their half-sum is finite.
        fm = floatmax(T)
        t_wide = T[-T(0.6) * fm, -T(0.2) * fm, T(0.2) * fm, T(0.6) * fm]
        _, _, wψ_w, wdψ_w = SparseIdentification._weak_quadrature(
            WeakTestBasis(; order = 4, points_per_subdomain = 4), t_wide, T)
        @test all(isfinite, wψ_w) && all(isfinite, wdψ_w)
        @test isapprox(sum(view(wψ_w, :, 1)), one(T); atol = 16 * eps(T))

        t_wide_dt = T[-T(0.6) * fm, -T(0.45) * fm, T(0.45) * fm, T(0.6) * fm]
        _, _, wψ_wdt, wdψ_wdt = SparseIdentification._weak_quadrature(
            WeakTestBasis(; order = 4, points_per_subdomain = 4), t_wide_dt, T)
        @test all(isfinite, wψ_wdt) && all(isfinite, wdψ_wdt)
        @test isapprox(sum(view(wψ_wdt, :, 1)), one(T); atol = 16 * eps(T))
    end

    # Precision-sensitive order = 50, K = 5 throws in Float32 (s_dψ ≈ 7.55e-5 < √eps(Float32))
    # and succeeds in Float64; clustered interior nodes throw in Float64.
    @test_throws r"^ArgumentError: weak subdomain 1 has degenerate derivative weights" SparseIdentification._weak_quadrature(
        WeakTestBasis(; order = 50, points_per_subdomain = 5),
        Float32.(collect(range(0.0, 1.0; length = 5))), Float32)
    let (_, _, wψ50, wdψ50) = SparseIdentification._weak_quadrature(
            WeakTestBasis(; order = 50, points_per_subdomain = 5),
            collect(range(0.0, 1.0; length = 5)), Float64)
        @test all(isfinite, wψ50) && all(isfinite, wdψ50)
    end
    @test_throws r"^ArgumentError: weak subdomain 1 has degenerate derivative weights" SparseIdentification._weak_quadrature(
        WeakTestBasis(; order = 4, points_per_subdomain = 4),
        [0.0, 1.0, 1.0 + 1e-15, 2.0], Float64)

    # Extreme finite scales (1e±305 in Float64, 1f±37 in Float32) succeed with s_dψ ≈ 3.0;
    # order = 1000 at 3.7e-8 and subnormal 1e-308 in Float64 are rejected.
    for sc in (1e-305, 1e305)
        t_ex = sc .* Float64.(0:3)
        _, _, _, wd_ex = SparseIdentification._weak_quadrature(
            WeakTestBasis(; order = 4, points_per_subdomain = 4), t_ex, Float64)
        @test isapprox(sum(x -> abs(x) * (t_ex[end] - t_ex[1]) / 2.0, view(wd_ex, :, 1)),
            3.0; rtol = 1e-12)
    end
    for sc in (1.0f-37, 1.0f37)
        t_ex = sc .* Float32.(0:3)
        _, _, _, wd_ex = SparseIdentification._weak_quadrature(
            WeakTestBasis(; order = 4, points_per_subdomain = 4), t_ex, Float32)
        @test isapprox(sum(x -> abs(x) * (t_ex[end] - t_ex[1]) / 2.0f0, view(wd_ex, :, 1)),
            3.0f0; rtol = 1.0f-5)
    end
    @test_throws r"^ArgumentError: weak subdomain 1 has degenerate derivative weights" SparseIdentification._weak_quadrature(
        WeakTestBasis(; order = 1000, points_per_subdomain = 5),
        3.7e-8 .* collect(range(0.0, 1.0; length = 5)), Float64)
    @test_throws r"^ArgumentError: weak quadrature weights overflowed Float64 on subdomain 1$" SparseIdentification._weak_quadrature(
        WeakTestBasis(; order = 4, points_per_subdomain = 4),
        1e-308 .* Float64.(0:3), Float64)

    # Very large order p > typemax(Int) ÷ 2 does not overflow `2 * p` in Int.
    let
        t_ovp = [0.0, 1.0 - 1e-9, 1.0, 2.0]
        p_ov = typemax(Int) ÷ 2 + 1
        _, dψ_ov, h_ov = SparseIdentification._weak_test_values(p_ov, t_ovp)
        τ_ov = (t_ovp[2] - (t_ovp[1] + h_ov)) / h_ov
        u_ov = (1.0 - τ_ov) * (1.0 + τ_ov)
        expected_ov = -(2.0 * Float64(p_ov) / h_ov) * τ_ov * u_ov^(p_ov - 1)
        @test sign(dψ_ov[2]) == sign(expected_ov)
        @test isapprox(dψ_ov[2], expected_ov; rtol = 16 * eps(Float64))
    end

    # `_weak_time_grid`: BigInt shift for built-in integers, guarded AbstractFloat shift,
    # direct conversion fallback for Rational and overflowing spans, and extreme-scale probes.
    let
        t_big_int = [2^25, 2^25 + 2, 2^25 + 5, 2^25 + 10, 2^25 + 14]
        t_zero_int = t_big_int .- first(t_big_int)
        _, _, wψ_bi, wdψ_bi = SparseIdentification._weak_quadrature(
            WeakTestBasis(; order = 4, points_per_subdomain = 5), t_big_int, Float32)
        _, _, wψ_zi, wdψ_zi = SparseIdentification._weak_quadrature(
            WeakTestBasis(; order = 4, points_per_subdomain = 5), t_zero_int, Float32)
        @test wψ_bi == wψ_zi
        @test wdψ_bi == wdψ_zi

        g_i128 = SparseIdentification._weak_time_grid(
            Int128[-1, 0, typemax(Int128) - 1, typemax(Int128)], Float64)
        @test g_i128 == Float64[0.0, 1.0, ldexp(1.0, 127), ldexp(1.0, 127)]

        g_u128 = SparseIdentification._weak_time_grid(
            UInt128[0, 1, 2, typemax(UInt128)], Float64)
        @test g_u128 == Float64[0.0, 1.0, 2.0, ldexp(1.0, 128)]

        g_bi = SparseIdentification._weak_time_grid(
            BigInt[BigInt(10)^40 + k for k in 0:3], Float64)
        @test g_bi == Float64[0, 1, 2, 3]

        g_rat = SparseIdentification._weak_time_grid(
            Rational{Int}[typemin(Int) // 1, 0 // 1, 1 // 1, typemax(Int) // 1], Float64)
        @test g_rat == Float64[Float64(typemin(Int) // 1), 0.0, 1.0,
            Float64(typemax(Int) // 1)]

        g_mix_int = SparseIdentification._weak_time_grid(
            Real[Int64(2^25), UInt128(2^25 + 2), Int128(2^25 + 5), BigInt(2^25 + 9)],
            Float32)
        @test g_mix_int == Float32[0, 2, 5, 9]

        for R in (Float32, Float64)
            g_i64 = SparseIdentification._weak_time_grid(
                Int64[typemin(Int64), 0, 1, typemax(Int64)], R)
            @test g_i64[1] == zero(R) && issorted(g_i64) && all(isfinite, g_i64)
        end

        t_bi_ov = BigInt[0, 1, 2, BigInt(10) ^ 400]
        g_bi_ov = SparseIdentification._weak_time_grid(t_bi_ov, Float64)
        @test g_bi_ov == [0.0, 1.0, 2.0, Inf]
        @test_throws r"^ArgumentError: weak subdomain has non-positive or non-finite half-width" SparseIdentification._weak_quadrature(
            WeakTestBasis(; order = 4, points_per_subdomain = 4), t_bi_ov, Float64)

        g_bool = SparseIdentification._weak_time_grid(Bool[false, true], Float32)
        @test g_bool == Float32[0, 1]
        g_mix_bool = SparseIdentification._weak_time_grid(
            Real[true, Int64(2^24 + 1), Int64(2^24 + 3), Int64(2^24 + 5)], Float32)
        @test g_mix_bool == Float32[0, 2 ^ 24, 2 ^ 24 + 2, 2 ^ 24 + 4]
        @test all(>(0.0f0), diff(g_mix_bool))

        # AbstractFloat shift preserves local panel widths when narrowing Float64 -> Float32.
        t_f64_off = Float64[1.0e8, 1.0e8 + 0.3, 1.0e8 + 0.7, 1.0e8 + 1.1]
        g_f64_off = SparseIdentification._weak_time_grid(t_f64_off, Float32)
        @test isapprox(g_f64_off, Float32[0.0, 0.3, 0.7, 1.1]; rtol = 8 * eps(Float32))
        @test all(>(0.0f0), diff(g_f64_off))

        # Extreme-scale AbstractFloat probes on _weak_time_grid.
        for sc in (3.7e-8, 3.7e8)
            g_sc = SparseIdentification._weak_time_grid(
                Float64[sc * k for k in 0:3], Float32)
            @test isapprox(g_sc, Float32.(sc .* (0:3)); rtol = 8 * eps(Float32))
        end

        t_span_ov32 = Float64[-0.6 * floatmax(Float32), -0.2 * floatmax(Float32),
            0.2 * floatmax(Float32), 0.6 * floatmax(Float32)]
        g_span_ov32 = SparseIdentification._weak_time_grid(t_span_ov32, Float32)
        @test all(isfinite, g_span_ov32) && issorted(g_span_ov32)
        @test g_span_ov32[1] == -Float32(0.6 * floatmax(Float32))

        t_span_ov64 = Vector{Real}(Float64[-0.6 * floatmax(Float64),
            -0.2 * floatmax(Float64), 0.2 * floatmax(Float64), 0.6 * floatmax(Float64)])
        g_span_ov64 = SparseIdentification._weak_time_grid(t_span_ov64, Float64)
        @test all(isfinite, g_span_ov64) && issorted(g_span_ov64)
        @test g_span_ov64[1] == -0.6 * floatmax(Float64)

        t_fmin = Vector{Real}(Float64[0.0, floatmin(Float64), 2 * floatmin(Float64),
            3 * floatmin(Float64)])
        g_fmin64 = SparseIdentification._weak_time_grid(t_fmin, Float64)
        @test g_fmin64 == Float64[0.0, floatmin(Float64), 2 * floatmin(Float64),
            3 * floatmin(Float64)]
        @test all(>(0.0), diff(g_fmin64))
        g_fmin32 = SparseIdentification._weak_time_grid(t_fmin, Float32)
        @test g_fmin32 == zeros(Float32, 4)
        @test_throws r"^ArgumentError: weak subdomain has non-positive or non-finite half-width" SparseIdentification._weak_quadrature(
            WeakTestBasis(; order = 4, points_per_subdomain = 4), t_fmin, Float32)
    end

    # Test function endpoint vanishing, analytic derivative, integration by parts,
    # unit constant integral, and O(h_max^2) convergence on non-uniform grids.
    for T in (Float32, Float64)
        # Uniform grid with h_m != 1 (here subdomain width = 1.6 => h_m = 0.8, K = 161 so
        # Euler-Maclaurin O((Δt / h_m)^4) is well below 1e-7 in Float64).
        t_u = T.(collect(range(0.0, 4.0; length = 401)))
        tb = WeakTestBasis(; order = 4, nsubdomains = 25, points_per_subdomain = 161)
        starts, K, w_ψ, w_dψ = SparseIdentification._weak_quadrature(tb, t_u, T)
        @test length(starts) == 25
        @test allunique(starts)
        @test K == 161
        @test eltype(w_ψ) === T
        @test eltype(w_dψ) === T

        # Endpoint values vanish identically and interior weights are strictly positive.
        for m in 1:25
            t_sub = view(t_u, starts[m]:(starts[m] + K - 1))
            ψ, dψ, _ = SparseIdentification._weak_test_values(tb.order, t_sub)
            @test ψ[1] === zero(T)
            @test ψ[end] === zero(T)
            @test dψ[1] === zero(T)
            @test dψ[end] === zero(T)
            @test all(>(zero(T)), ψ[2:(end - 1)])
            @test all(>(zero(T)), w_ψ[2:(end - 1), m])
            @test isapprox(sum(view(w_ψ, :, m)), one(T); atol = 16 * eps(T))

            # Verify analytic derivative formula at interior node with h_m != 1 in wider precision.
            l_mid = 11
            ta_b, tb_b, tl_b = BigFloat(t_sub[1]), BigFloat(t_sub[end]),
            BigFloat(t_sub[l_mid])
            h_b = (tb_b - ta_b) / 2
            τ_b = (tl_b - (ta_b + tb_b) / 2) / h_b
            expected_dψ = T(-(2 * tb.order / h_b) * τ_b * (1 - τ_b^2)^(tb.order - 1))
            @test isapprox(dψ[l_mid], expected_dψ; rtol = 16 * eps(T))
        end

        # Integration by parts on f(t) = sin(2.3 t) + 0.5 cos(1.7 t) on uniform grid.
        f_vals = sin.(T(2.3) .* t_u) .+ T(0.5) .* cos.(T(1.7) .* t_u)
        df_vals = T(2.3) .* cos.(T(2.3) .* t_u) .- T(0.85) .* sin.(T(1.7) .* t_u)
        ibp_err = zero(T)
        for m in 1:25
            sl = starts[m]:(starts[m] + K - 1)
            lhs = sum(w_ψ[l, m] * df_vals[sl[l]] for l in 1:K)
            rhs = -sum(w_dψ[l, m] * f_vals[sl[l]] for l in 1:K)
            ibp_err = max(ibp_err, abs(lhs - rhs))
        end
        @test ibp_err < (T === Float32 ? 1.0f-4 : 1e-7)

        # Non-uniform grid: unit normalisation and O(h_max^2) convergence.
        errs = Float64[]
        for N_nu in (101, 201, 401)
            t_nu = T.(nonuniform_grid(4.0, N_nu))
            K_nu = (N_nu - 1) ÷ 4 + 1
            tb_nu = WeakTestBasis(; order = 4, nsubdomains = 10,
                points_per_subdomain = K_nu)
            st_nu, K_use, wψ_nu, wdψ_nu = SparseIdentification._weak_quadrature(
                tb_nu, t_nu, T)
            @test all(m -> isapprox(sum(view(wψ_nu, :, m)), one(T); atol = 32 * eps(T)),
                1:10)
            @test all(m -> all(>(zero(T)), wψ_nu[2:(end - 1), m]), 1:10)
            f_nu = sin.(T(2.3) .* t_nu) .+ T(0.5) .* cos.(T(1.7) .* t_nu)
            df_nu = T(2.3) .* cos.(T(2.3) .* t_nu) .- T(0.85) .* sin.(T(1.7) .* t_nu)
            e_max = 0.0
            for m in 1:10
                sl = st_nu[m]:(st_nu[m] + K_use - 1)
                lhs = sum(wψ_nu[l, m] * df_nu[sl[l]] for l in 1:K_use)
                rhs = -sum(wdψ_nu[l, m] * f_nu[sl[l]] for l in 1:K_use)
                e_max = max(e_max, abs(Float64(lhs - rhs)))
            end
            push!(errs, e_max)
        end
        # Halving h_max reduces trapezoidal error by ~4x (O(h_max^2)).
        @test errs[1] / errs[2] > 3.2
        @test errs[2] / errs[3] > 3.2
    end

    # Large time offset in Float32: clamping prevents 1 - τ² < 0 or NaN, preserves unit
    # normalisation, and retains integration-by-parts accuracy.
    t_off32 = Float32(1000) .+ Float32.(0:100) .* 0.01f0
    st_off, K_off, wψ_off, wdψ_off = SparseIdentification._weak_quadrature(
        WeakTestBasis(), t_off32, Float32)
    @test all(isfinite, wψ_off)
    @test all(isfinite, wdψ_off)
    @test all(>=(0.0f0), wψ_off)
    @test all(m -> isapprox(sum(view(wψ_off, :, m)), 1.0f0; atol = 32 * eps(Float32)),
        axes(wψ_off, 2))
    let
        f_off = sin.(t_off32 .- 1000.0f0)
        df_off = cos.(t_off32 .- 1000.0f0)
        ibp_off = maximum(axes(wψ_off, 2)) do m
            sl = st_off[m]:(st_off[m] + K_off - 1)
            lhs = sum(wψ_off[l, m] * df_off[sl[l]] for l in 1:K_off)
            rhs = -sum(wdψ_off[l, m] * f_off[sl[l]] for l in 1:K_off)
            abs(lhs - rhs)
        end
        @test ibp_off < 1.0f-3
    end

    # Translated grids at the ULP boundary (where `ta + h_m` would round away the half-step):
    # local-difference midpoint evaluation keeps `∑ w_l ψ'_m(t_l) = 0` and matches `0:3`.
    for (T, offset) in ((Float64, Float64(2^52)), (Float32, Float32(2^23)))
        t_zero = T.(0:3)
        t_shift = offset .+ t_zero
        X_const = ones(T, 1, 4)
        method_const = SINDy(PolynomialBasis(0); λ = T(0.05))
        res_zero = identify(WeakData(t_zero, X_const), method_const)
        res_shift = identify(WeakData(t_shift, X_const), method_const)
        @test iszero(parameters(res_zero))
        @test iszero(parameters(res_shift))

        _, _, wψ_z, wdψ_z = SparseIdentification._weak_quadrature(
            WeakTestBasis(; order = 4, points_per_subdomain = 4), t_zero, T)
        _, _, wψ_s, wdψ_s = SparseIdentification._weak_quadrature(
            WeakTestBasis(; order = 4, points_per_subdomain = 4), t_shift, T)
        @test wψ_s == wψ_z
        @test wdψ_s == wdψ_z
        @test isapprox(sum(view(wdψ_s, :, 1)), zero(T); atol = 8 * eps(T))

        X_lin = reshape(one(T) .+ T(2) .* t_zero, 1, :)
        res_lin_z = identify(WeakData(t_zero, X_lin), method_const)
        res_lin_s = identify(WeakData(t_shift, X_lin), method_const)
        @test isapprox(parameters(res_lin_s), parameters(res_lin_z); rtol = 8 * eps(T))
        @test isapprox(parameters(res_lin_s)[1, 1], T(2); rtol = 8 * eps(T))
    end

    # Extreme time-span scales (t scaled by 10^±6) in Float32 and Float64.
    A_base = [-0.1 2.0; -2.0 -0.1]
    x0_base = [1.5, -0.4]
    for T in (Float32, Float64)
        for scale in (1.0e-6, 1.0e6)
            t_s = T.(collect(range(0.0, 4.0 * scale; length = 201)))
            A_scaled = A_base ./ scale
            X_s = reduce(hcat, [T.(exp(Float64(tk) .* A_scaled) * x0_base) for tk in t_s])
            λ_s = T(0.05 / scale)
            res_s = identify(WeakData(t_s, X_s),
                SINDy(CompoundBasis(polyorder = 2); λ = λ_s))
            Ξ_s = parameters(res_s)
            @test eltype(Ξ_s) === T
            @test all(isfinite, Ξ_s)
            @test isapprox(Ξ_s[2:3, :], T.(A_scaled'); rtol = T === Float32 ? 2.0f-3 : 1e-5)
            @test all(iszero, Ξ_s[[1, 4, 5, 6], :])
        end
    end
end

# ── Weak SINDy ───────────────────────────────────────────────────────────────────────────────

@testset "Weak SINDy — clean, non-uniform, complex, solvers, and constraints" begin
    A64 = [-0.1 2.0; -2.0 -0.1]
    x0_64 = [1.5, -0.4]
    solvers = (
        JuliaLeastSquare(),
        LinearLeastSquaresSolver(; linsolve = QRFactorization()),
        LinearLeastSquaresSolver(; linsolve = SVDFactorization())
    )

    for T in (Float32, Float64)
        # Clean uniform damped oscillator across solvers, matrix and vector-of-vector inputs.
        t_u64 = collect(range(0.0, 10.0; length = 501))
        X_u64 = reduce(hcat, [exp(tk .* A64) * x0_64 for tk in t_u64])
        t_u = T.(t_u64)
        X_u = T.(X_u64)
        wd_mat = WeakData(t_u, X_u)
        wd_vec = WeakData(t_u, [X_u[:, j] for j in axes(X_u, 2)])
        method = SINDy(CompoundBasis(polyorder = 3); λ = T(0.05))
        rtol_u = T === Float32 ? 1.0f-3 : 1e-5

        for solver in solvers
            for wd in (wd_mat, wd_vec)
                res = identify(wd, method; solver)
                @test res isa SINDyResult
                Ξ = parameters(res)
                @test eltype(Ξ) === T
                @test nterms(res) == 4
                @test isapprox(Ξ[2:3, :], T.(A64'); rtol = rtol_u)
                @test all(iszero, Ξ[setdiff(1:size(Ξ, 1), [2, 3]), :])
            end
        end

        # Non-uniform grid damped oscillator.
        t_nu64 = nonuniform_grid(10.0, 501)
        X_nu64 = reduce(hcat, [exp(tk .* A64) * x0_64 for tk in t_nu64])
        res_nu = identify(WeakData(T.(t_nu64), T.(X_nu64)), method)
        Ξ_nu = parameters(res_nu)
        @test eltype(Ξ_nu) === T
        @test nterms(res_nu) == 4
        @test isapprox(Ξ_nu[2:3, :], T.(A64'); atol = T === Float32 ? 1.0f-2 : 5e-3)
        @test all(iszero, Ξ_nu[setdiff(1:size(Ξ_nu, 1), [2, 3]), :])

        # Non-unit subdomain half-width (h_m = 0.8 != 1).
        res_h = identify(wd_mat, method;
            test_basis = WeakTestBasis(; order = 4, nsubdomains = 30,
                points_per_subdomain = 81))
        @test isapprox(parameters(res_h)[2:3, :], T.(A64');
            atol = T === Float32 ? 1.0f-3 : 1e-5)

        # Clean Lorenz-63 on uniform and non-uniform grids.
        t_lor64 = collect(range(0.0, 10.0; length = 2001))
        X_lor64 = rk4_trajectory(lorenz_rhs, [-8.0, 7.0, 27.0], t_lor64; nsub = 4)
        res_lor = identify(WeakData(T.(t_lor64), T.(X_lor64)),
            SINDy(CompoundBasis(polyorder = 2); λ = T(0.5)))
        Ξ_lor = parameters(res_lor)
        @test eltype(Ξ_lor) === T
        # Basis order for 3D polyorder=2: 1(1), x(2), y(3), z(4), x²(5), xy(6), xz(7), y²(8), yz(9), z²(10)
        Ξ_lor_true = zeros(T, 10, 3)
        Ξ_lor_true[2, 1] = T(-10.0)
        Ξ_lor_true[3, 1] = T(10.0)
        Ξ_lor_true[2, 2] = T(28.0)
        Ξ_lor_true[3, 2] = T(-1.0)
        Ξ_lor_true[7, 2] = T(-1.0)
        Ξ_lor_true[4, 3] = T(-8.0 / 3.0)
        Ξ_lor_true[6, 3] = T(1.0)
        @test nterms(res_lor) == 7
        @test isapprox(Ξ_lor, Ξ_lor_true; rtol = T === Float32 ? 1.0f-3 : 1e-5,
            atol = T === Float32 ? 1.0f-3 : 1e-5)

        t_lor_nu64 = nonuniform_grid(10.0, 2001)
        X_lor_nu64 = rk4_trajectory(lorenz_rhs, [-8.0, 7.0, 27.0], t_lor_nu64; nsub = 4)
        res_lor_nu = identify(WeakData(T.(t_lor_nu64), T.(X_lor_nu64)),
            SINDy(CompoundBasis(polyorder = 2); λ = T(0.5)))
        Ξ_lor_nu = parameters(res_lor_nu)
        @test eltype(Ξ_lor_nu) === T
        @test nterms(res_lor_nu) == 7
        @test isapprox(Ξ_lor_nu, Ξ_lor_true; rtol = T === Float32 ? 1.0f-2 : 5e-3,
            atol = T === Float32 ? 1.0f-2 : 5e-3)

        # Non-concrete Matrix{Real} and Vector{Vector{Real}} WeakData.
        res_real = identify(
            WeakData(Vector{Real}(t_u), Matrix{Real}(X_u)), method)
        @test eltype(parameters(res_real)) === T
        @test isapprox(parameters(res_real)[2:3, :], T.(A64'); rtol = rtol_u)

        res_real_v = identify(
            WeakData(Vector{Real}(t_u), [Vector{Real}(X_u[:, j]) for j in axes(X_u, 2)]),
            method)
        @test eltype(parameters(res_real_v)) === T
        @test isapprox(parameters(res_real_v)[2:3, :], T.(A64'); rtol = rtol_u)

        # Column normalisation, STRidge γ > 0, and LinearConstraints (single and per-component).
        # Multi-scale linear system: x1 ~ 1e4, x2 ~ 1, A = [0 1e4; -1e-4 0] so the unnormalised
        # coefficient -1e-4 < λ = 0.05 is deleted while ‖G[:, 2]‖₂ * 1e-4 ≫ λ is preserved.
        A_ms64 = [0.0 1.0e4; -1.0e-4 0.0]
        X_ms64 = reduce(hcat, [exp(tk .* A_ms64) * [1.0e4, 0.0] for tk in t_u64])
        wd_ms = WeakData(t_u, T.(X_ms64))
        res_ms_raw = identify(wd_ms,
            SINDy(CompoundBasis(polyorder = 2); λ = T(0.05), normalize_columns = false))
        @test parameters(res_ms_raw)[2, 2] == zero(T)

        res_ms_norm = identify(wd_ms,
            SINDy(CompoundBasis(polyorder = 2); λ = T(0.05), normalize_columns = true))
        Ξ_ms = parameters(res_ms_norm)
        @test eltype(Ξ_ms) === T
        @test isapprox(Ξ_ms[3, 1], T(1.0e4); rtol = T === Float32 ? 2.0f-3 : 1e-5)
        @test isapprox(Ξ_ms[2, 2], T(-1.0e-4); rtol = T === Float32 ? 2.0f-3 : 1e-5)

        # STRidge γ > 0 matches exact ridge solution (G' G + γ I) \ (G' B') on nloops = 0.
        tb_def = WeakTestBasis()
        st_r, K_r, wψ_r, wdψ_r = SparseIdentification._weak_quadrature(tb_def, t_u, T)
        G_r = SparseIdentification._weak_integrate_basis(
            evaluate(X_u, CompoundBasis(polyorder = 2)), st_r, K_r, wψ_r, T)
        B_r = SparseIdentification._weak_integrate_rhs(X_u, st_r, K_r, wdψ_r)
        γ_r = T(4.0)
        Ξ_ridge_exact = (G_r' * G_r + γ_r * I) \ (G_r' * transpose(B_r))
        res_g4 = identify(wd_mat,
            SINDy(CompoundBasis(polyorder = 2); λ = T(0.05), nloops = 0, γ = γ_r))
        Ξ_g4 = parameters(res_g4)
        @test eltype(Ξ_g4) === T
        @test isapprox(Ξ_g4, Ξ_ridge_exact; atol = 64 * eps(T) * (1 + cond(G_r)))

        # Single LinearConstraints (coupled & fixed) and per-component constraints.
        c_fix = fixed(6, 1 => T(0.01))
        res_cfix = identify(wd_mat, SINDy(CompoundBasis(polyorder = 2); λ = T(0.05));
            constraints = c_fix)
        Ξ_cfix = parameters(res_cfix)
        @test eltype(Ξ_cfix) === T
        @test isapprox(Ξ_cfix[1, 1], T(0.01); atol = 64 * eps(T))
        @test isapprox(Ξ_cfix[1, 2], T(0.01); atol = 64 * eps(T))
        @test isapprox(Ξ_cfix[2:3, :], T.(A64'); atol = T === Float32 ? 2.0f-2 : 2e-2)

        C_cpl = T[0 1 1 0 0 0]
        d_cpl = T[T(1.9)]
        res_ccpl = identify(wd_mat, SINDy(CompoundBasis(polyorder = 2); λ = T(0.05));
            constraints = LinearConstraints(C_cpl, d_cpl))
        Ξ_ccpl = parameters(res_ccpl)
        @test eltype(Ξ_ccpl) === T
        for j in 1:2
            @test norm(C_cpl * Ξ_ccpl[:, j] - d_cpl) ≤ 64 * eps(T) * (1 + norm(d_cpl))
        end
        @test isapprox(Ξ_ccpl[2:3, 1], T.(A64[1, :]); rtol = rtol_u)

        c_vec = Union{Nothing, LinearConstraints}[fixed(6, 2 => T(-0.1)), exclude(6, 1, 4)]
        res_cvec = identify(wd_mat, SINDy(CompoundBasis(polyorder = 2); λ = T(0.05));
            constraints = c_vec)
        Ξ_cvec = parameters(res_cvec)
        @test eltype(Ξ_cvec) === T
        @test isapprox(Ξ_cvec[2, 1], T(-0.1); atol = 64 * eps(T))
        @test Ξ_cvec[1, 2] == zero(T) && Ξ_cvec[4, 2] == zero(T)
        @test isapprox(Ξ_cvec[2:3, :], T.(A64'); rtol = rtol_u)
    end

    # ComplexF32 and ComplexF64 weak SINDy (unconstrained and constrained).
    for CT in (ComplexF32, ComplexF64)
        RT = real(CT)
        α = CT(-0.2 + 1.5im)
        t_c = RT.(collect(range(0.0, 8.0; length = 401)))
        x_c = reshape(CT.(exp.(ComplexF64(α) .* Float64.(t_c)) .* (1.2 - 0.5im)), 1, :)
        res_c = identify(WeakData(t_c, x_c), SINDy(CompoundBasis(polyorder = 2); λ = RT(0.05)))
        Ξ_c = parameters(res_c)
        @test eltype(Ξ_c) === CT
        @test nterms(res_c) == 1
        @test isapprox(Ξ_c[2, 1], α; rtol = RT === Float32 ? 1.0f-3 : 1e-5)

        C_cmplx = CT[1 1 0]
        d_cmplx = CT[α + CT(0.01 - 0.02im)]
        res_cc = identify(WeakData(t_c, x_c),
            SINDy(CompoundBasis(polyorder = 2); λ = RT(0.05));
            constraints = LinearConstraints(C_cmplx, d_cmplx))
        Ξ_cc = parameters(res_cc)
        @test eltype(Ξ_cc) === CT
        @test norm(C_cmplx * Ξ_cc[:, 1] - d_cmplx) ≤ 64 * eps(RT) * (1 + norm(d_cmplx))
        @test isapprox(Ξ_cc[2, 1], α; atol = RT(0.05))
    end

    # Error handling: non-finite states, non-finite basis outputs, non-finite quadrature,
    # non-finite regression output, non-numeric basis output, and invalid test_basis.
    t_e = collect(range(0.0, 2.0; length = 21))
    X_nan = ones(2, 21)
    X_nan[1, 5] = NaN
    @test_throws r"^ArgumentError: WeakData state data x contains non-finite values$" identify(
        WeakData(t_e, X_nan), SINDy(CompoundBasis(polyorder = 1); λ = 0.05))
    @test_throws r"^ArgumentError: WeakData state data x contains non-finite values$" identify(
        WeakData(t_e, X_nan), SINDy(PolynomialBasis(0); λ = 0.05))
    X_inf = ones(2, 21)
    X_inf[2, 3] = Inf
    @test_throws r"^ArgumentError: WeakData state data x contains non-finite values$" identify(
        WeakData(t_e, X_inf), SINDy(CompoundBasis(polyorder = 1); λ = 0.05))
    @test_throws r"^ArgumentError: test_basis must be a WeakTestBasis" identify(
        WeakData(t_e, ones(2, 21)), SINDy(CompoundBasis(polyorder = 1));
        test_basis = :invalid)

    # Finite X producing non-finite Θ (LogarithmicBasis at 0.0).
    X_log0 = [0.0 1.0 2.0 3.0 4.0; 1.0 2.0 3.0 4.0 5.0]
    @test_throws r"^ArgumentError: basis evaluation on WeakData produced non-finite values$" identify(
        WeakData([0.0, 0.25, 0.5, 0.75, 1.0], X_log0), SINDy(LogarithmicBasis(); λ = 0.05))

    # Finite X and Θ overflowing inside weak quadrature (G / B).
    t_tiny = [0.0, 1e-20, 2e-20, 3e-20, 4e-20]
    X_huge = [isodd(j) ? 1e300 : -1e300 for i in 1:2, j in 1:5]
    @test_throws r"^ArgumentError: weak quadrature produced non-finite values$" identify(
        WeakData(t_tiny, X_huge), SINDy(CompoundBasis(polyorder = 1); λ = 0.05))

    # Finite G and B whose true least-squares solution overflows Float64 are rejected rather
    # than returning non-finite coefficients.
    t_ov = [0.0, 1e-250, 2e-250, 3e-250, 4e-250]
    X_ov = 1e-100 .* Float64[1 2 3 4 5; -1 0 1 2 3]
    @test_throws r"^ArgumentError: weak SINDy regression produced non-finite coefficients$" identify(
        WeakData(t_ov, X_ov), SINDy(PolynomialBasis(2); λ = 0.05))

    # Non-numeric Matrix{Any} returned by a custom AbstractBasis throws ArgumentError.
    @test_throws r"^ArgumentError: cannot determine a concrete numeric element type" identify(
        WeakData([0.0, 0.25, 0.5, 0.75, 1.0], ones(2, 5)),
        SINDy(NonNumericWeakBasis(); λ = 0.05))
end

# ── High-noise (5%–10%) Weak SINDy vs finite-difference SINDy ────────────────────────────────

@testset "Weak SINDy — high noise (5%–10%) vs finite-difference SINDy" begin
    rng = MersenneTwister(4201)

    # 1) Harmonic oscillator at 10% Gaussian state noise.
    ω = 1.7
    A_ho = [0.0 ω; -ω 0.0]
    t_ho64 = collect(range(0.0, 20.0; length = 2001))
    dt_ho64 = t_ho64[2] - t_ho64[1]
    X_ho_clean = reduce(hcat, [exp(tk .* A_ho) * [1.5, 0.0] for tk in t_ho64])
    σ_ho = 0.10 * norm(X_ho_clean) / sqrt(length(X_ho_clean))
    noise_ho64 = σ_ho .* randn(rng, size(X_ho_clean))

    # 2) Lorenz-63 at 5% Gaussian state noise.
    t_lor64 = collect(range(0.0, 20.0; length = 4001))
    dt_lor64 = t_lor64[2] - t_lor64[1]
    X_lor_clean = rk4_trajectory(lorenz_rhs, [-8.0, 7.0, 27.0], t_lor64; nsub = 4)
    σ_lor = 0.05 * norm(X_lor_clean) / sqrt(length(X_lor_clean))
    noise_lor64 = σ_lor .* randn(rng, size(X_lor_clean))

    for T in (Float32, Float64)
        # Harmonic oscillator (10% noise)
        X_ho_noisy = T.(X_ho_clean .+ noise_ho64)
        t_ho = T.(t_ho64)
        basis_ho = CompoundBasis(polyorder = 2)
        tb_ho = WeakTestBasis(; order = 6, nsubdomains = 120, points_per_subdomain = 121)
        res_w = identify(WeakData(t_ho, X_ho_noisy), SINDy(basis_ho; λ = T(0.2));
            test_basis = tb_ho)
        Ξ_w = parameters(res_w)
        Ξ_ho_true = zeros(T, 6, 2)
        Ξ_ho_true[3, 1] = T(ω)
        Ξ_ho_true[2, 2] = T(-ω)
        @test eltype(Ξ_w) === T
        @test nterms(res_w) == 2
        @test all(iszero, Ξ_w[setdiff(1:6, [2, 3]), :])
        err_w = norm(Ξ_w .- Ξ_ho_true) / norm(Ξ_ho_true)
        @test err_w < T(0.1)

        # Direct finite-difference SINDy on the exact same 10%-noisy trajectory fails badly.
        dX_fd = finite_diff_derivatives(X_ho_noisy, T(dt_ho64))
        Ξ_fd = parameters(identify(SINDyData(X_ho_noisy, dX_fd),
            SINDy(basis_ho; λ = T(0.2))))
        err_fd = norm(Ξ_fd .- Ξ_ho_true) / norm(Ξ_ho_true)
        @test err_w < T(0.2) * err_fd

        # Lorenz-63 (5% noise)
        X_lor_noisy = T.(X_lor_clean .+ noise_lor64)
        t_lor = T.(t_lor64)
        basis_lor = CompoundBasis(polyorder = 2)
        tb_lor = WeakTestBasis(; order = 6, nsubdomains = 200, points_per_subdomain = 81)
        res_lw = identify(WeakData(t_lor, X_lor_noisy), SINDy(basis_lor; λ = T(0.5));
            test_basis = tb_lor)
        Ξ_lw = parameters(res_lw)
        Ξ_lor_true = zeros(T, 10, 3)
        Ξ_lor_true[2, 1] = T(-10.0)
        Ξ_lor_true[3, 1] = T(10.0)
        Ξ_lor_true[2, 2] = T(28.0)
        Ξ_lor_true[3, 2] = T(-1.0)
        Ξ_lor_true[7, 2] = T(-1.0)
        Ξ_lor_true[4, 3] = T(-8.0 / 3.0)
        Ξ_lor_true[6, 3] = T(1.0)
        @test eltype(Ξ_lw) === T
        @test nterms(res_lw) == 7
        err_lw = norm(Ξ_lw .- Ξ_lor_true) / norm(Ξ_lor_true)
        @test err_lw < T(0.1)

        dX_lor_fd = finite_diff_derivatives(X_lor_noisy, T(dt_lor64))
        Ξ_lor_fd = parameters(identify(SINDyData(X_lor_noisy, dX_lor_fd),
            SINDy(basis_lor; λ = T(0.5))))
        err_lor_fd = norm(Ξ_lor_fd .- Ξ_lor_true) / norm(Ξ_lor_true)
        @test err_lw < T(0.2) * err_lor_fd
    end
end

# ── Weak HamiltonianSINDy ────────────────────────────────────────────────────────────────────

@testset "Weak HamiltonianSINDy — clean, non-uniform, high noise, constraints, and bridges" begin
    rng = MersenneTwister(4301)

    # Nonlinear oscillator H = 0.5 p² + 0.5 q² + 0.25 q⁴ => q̇ = p, ṗ = -q - q³.
    nl_rhs(z) = [z[2], -z[1] - z[1]^3]

    # Harmonic oscillator H = 0.5 q² + 0.5 p² => q̇ = p, ṗ = -q.
    t_ho64 = collect(range(0.0, 12.0; length = 601))
    X_ho64 = reduce(hcat, [[1.3 * cos(tk) + 0.4 * sin(tk), -1.3 * sin(tk) + 0.4 * cos(tk)]
                           for tk in t_ho64])
    t_ho_nu64 = nonuniform_grid(12.0, 2401)
    X_ho_nu64 = reduce(hcat,
        [[1.3 * cos(tk) + 0.4 * sin(tk), -1.3 * sin(tk) + 0.4 * cos(tk)]
         for tk in t_ho_nu64])

    t_nl64 = collect(range(0.0, 12.0; length = 1201))
    X_nl64 = rk4_trajectory(nl_rhs, [1.2, 0.3], t_nl64; nsub = 4)
    t_nl_nu64 = nonuniform_grid(12.0, 2401)
    X_nl_nu64 = rk4_trajectory(nl_rhs, [1.2, 0.3], t_nl_nu64; nsub = 4)
    tb_nu_can = WeakTestBasis(; points_per_subdomain = 81)

    # 8% Gaussian noise for harmonic oscillator and 5% Gaussian noise for nonlinear oscillator.
    t_ho_n64 = collect(range(0.0, 25.0; length = 2501))
    X_ho_n64 = reduce(hcat, [[1.5 * cos(tk), -1.5 * sin(tk)] for tk in t_ho_n64])
    σ_hho = 0.08 * norm(X_ho_n64) / sqrt(length(X_ho_n64))
    noise_hho64 = σ_hho .* randn(rng, size(X_ho_n64))

    t_nl_n64 = collect(range(0.0, 30.0; length = 3001))
    X_nl_n64 = rk4_trajectory(nl_rhs, [1.3, 0.2], t_nl_n64; nsub = 4)
    σ_hnl = 0.05 * norm(X_nl_n64) / sqrt(length(X_nl_n64))
    noise_hnl64 = σ_hnl .* randn(rng, size(X_nl_n64))

    solvers = (
        JuliaLeastSquare(),
        LinearLeastSquaresSolver(; linsolve = QRFactorization()),
        LinearLeastSquaresSolver(; linsolve = SVDFactorization())
    )

    for T in (Float32, Float64)
        atol_u = T === Float32 ? 1.0f-3 : 1e-5
        atol_nu = T === Float32 ? 1.0f-3 : 1e-5

        # Clean uniform harmonic oscillator across solvers, matrix and vector-of-vector inputs.
        t_ho_T = T.(t_ho64)
        X_ho_T = T.(X_ho64)
        wd_ho = WeakData(t_ho_T, X_ho_T)
        wd_ho_vec = WeakData(t_ho_T, [X_ho_T[:, j] for j in axes(X_ho_T, 2)])
        for solver in solvers
            res = identify(wd_ho, HamiltonianSINDy(λ = T(0.05), polyorder = 2); solver)
            @test res isa HamiltonianSINDyResult
            a = parameters(res)
            @test eltype(a) === T
            @test nterms(res) == 2
            @test all(iszero, a[[1, 2, 4]])
            @test isapprox(a, T[0, 0, 0.5, 0, 0.5]; atol = atol_u)
        end
        res_hvec = identify(wd_ho_vec, HamiltonianSINDy(λ = T(0.05), polyorder = 2))
        @test eltype(parameters(res_hvec)) === T
        @test isapprox(parameters(res_hvec), T[0, 0, 0.5, 0, 0.5]; atol = atol_u)

        # Extreme time-span scales (10^±6) for Weak HamiltonianSINDy.
        for scale in (1.0e-6, 1.0e6)
            t_hs = T.(collect(range(0.0, 6.0 * scale; length = 301)))
            ω_hs = 1.0 / scale
            X_hs = reduce(hcat,
                [T[1.2 * cos(ω_hs * Float64(tk)), -1.2 * sin(ω_hs * Float64(tk))]
                 for tk in t_hs])
            res_hs = identify(WeakData(t_hs, X_hs),
                HamiltonianSINDy(λ = T(0.05 * ω_hs), polyorder = 2))
            a_hs = parameters(res_hs)
            @test eltype(a_hs) === T
            @test nterms(res_hs) == 2
            @test isapprox(a_hs, T[0, 0, 0.5 * ω_hs, 0, 0.5 * ω_hs];
                rtol = T === Float32 ? 2.0f-3 : 1e-5)
        end

        # Clean non-uniform harmonic oscillator.
        res_hnu = identify(WeakData(T.(t_ho_nu64), T.(X_ho_nu64)),
            HamiltonianSINDy(λ = T(0.05), polyorder = 2); test_basis = tb_nu_can)
        a_hnu = parameters(res_hnu)
        @test eltype(a_hnu) === T
        @test nterms(res_hnu) == 2
        @test isapprox(a_hnu, T[0, 0, 0.5, 0, 0.5]; atol = atol_nu)

        # Clean uniform and non-uniform nonlinear oscillator (polyorder = 4).
        a_nl_true = zeros(T, 14)
        a_nl_true[3] = T(0.5)
        a_nl_true[5] = T(0.5)
        a_nl_true[10] = T(0.25)

        res_nl = identify(WeakData(T.(t_nl64), T.(X_nl64)),
            HamiltonianSINDy(λ = T(0.05), polyorder = 4))
        a_nl = parameters(res_nl)
        @test eltype(a_nl) === T
        @test nterms(res_nl) == 3
        @test all(iszero, a_nl[setdiff(1:14, [3, 5, 10])])
        @test isapprox(a_nl, a_nl_true; atol = atol_u)

        res_nlnu = identify(WeakData(T.(t_nl_nu64), T.(X_nl_nu64)),
            HamiltonianSINDy(λ = T(0.05), polyorder = 4); test_basis = tb_nu_can)
        a_nlnu = parameters(res_nlnu)
        @test eltype(a_nlnu) === T
        @test nterms(res_nlnu) == 3
        @test isapprox(a_nlnu, a_nl_true; atol = atol_nu)

        # High-noise (8%) harmonic oscillator and (5%) nonlinear oscillator.
        tb_hn = WeakTestBasis(; order = 6, nsubdomains = 150, points_per_subdomain = 121)
        res_hho_n = identify(WeakData(T.(t_ho_n64), T.(X_ho_n64 .+ noise_hho64)),
            HamiltonianSINDy(λ = T(0.15), polyorder = 2); test_basis = tb_hn)
        a_hho_n = parameters(res_hho_n)
        @test eltype(a_hho_n) === T
        @test nterms(res_hho_n) == 2
        @test isapprox(a_hho_n, T[0, 0, 0.5, 0, 0.5]; atol = T(0.1))

        res_hnl_n = identify(WeakData(T.(t_nl_n64), T.(X_nl_n64 .+ noise_hnl64)),
            HamiltonianSINDy(λ = T(0.1), polyorder = 4); test_basis = tb_hn)
        a_hnl_n = parameters(res_hnl_n)
        @test eltype(a_hnl_n) === T
        @test nterms(res_hnl_n) == 3
        @test all(iszero, a_hnl_n[setdiff(1:14, [3, 5, 10])])
        @test norm(a_hnl_n .- a_nl_true) / norm(a_nl_true) < T(0.1)

        # Column normalisation, STRidge γ > 0, and LinearConstraints.
        # Multi-scale harmonic oscillator: H = 5e-5 q² + 5e3 p² (ratio 1e8; q ~ 100, p ~ 0.01).
        X_ms_h64 = reduce(hcat,
            [[100.0 * cos(tk), -0.01 * sin(tk)] for tk in t_ho64])
        wd_ms_h = WeakData(T.(t_ho64), T.(X_ms_h64))
        res_hm_raw = identify(wd_ms_h,
            HamiltonianSINDy(λ = T(0.05), polyorder = 2, normalize_columns = false))
        @test parameters(res_hm_raw)[3] == zero(T)

        res_hm_norm = identify(wd_ms_h,
            HamiltonianSINDy(λ = T(0.05), polyorder = 2, normalize_columns = true))
        a_hm = parameters(res_hm_norm)
        @test eltype(a_hm) === T
        @test nterms(res_hm_norm) == 2
        @test isapprox(a_hm[3], T(5.0e-5); rtol = T === Float32 ? 2.0f-3 : 1e-5)
        @test isapprox(a_hm[5], T(5.0e3); rtol = T === Float32 ? 2.0f-3 : 1e-5)

        # STRidge γ > 0 matches exact ridge solution (G_H' G_H + γ I) \ (G_H' b_H) on nloops = 0.
        hf_ho = hamiltonian_functions(hamiltonian_basis(polyorder = 2), 1)
        st_h, K_h, wψ_h, wdψ_h = SparseIdentification._weak_quadrature(
            WeakTestBasis(), t_ho_T, T)
        Θ_H_ho = SparseIdentification._hamiltonian_design_matrix(hf_ho, eachcol(X_ho_T), T)
        M_h = length(st_h)
        G_H_ho = Matrix{T}(undef, 2 * M_h, hf_ho.nparam)
        for k in 1:hf_ho.nparam, m in 1:M_h, i in 1:2
            G_H_ho[(m - 1) * 2 + i, k] = sum(
                wψ_h[l, m] * Θ_H_ho[(st_h[m] + l - 2) * 2 + i, k] for l in 1:K_h)
        end
        b_H_ho = vec(SparseIdentification._weak_integrate_rhs(X_ho_T, st_h, K_h, wdψ_h))
        γ_h = T(4.0)
        a_hridge_exact = (G_H_ho' * G_H_ho + γ_h * I) \ (G_H_ho' * b_H_ho)
        a_hg4 = parameters(identify(wd_ho,
            HamiltonianSINDy(λ = T(0.05), polyorder = 2, nloops = 0, γ = γ_h)))
        @test eltype(a_hg4) === T
        @test isapprox(a_hg4, a_hridge_exact; atol = 64 * eps(T) * (1 + cond(G_H_ho)))

        # LinearConstraints: fixed, exclude, exchange symmetry, below-threshold protection,
        # combined normalize_columns + γ + LinearConstraints KKT identity, and inconsistent error.
        tol_c = 64 * eps(T)
        res_hfix = identify(wd_ho, HamiltonianSINDy(λ = T(0.05), polyorder = 2);
            constraints = fixed(5, 5 => T(0.5)))
        a_hfix = parameters(res_hfix)
        @test eltype(a_hfix) === T
        @test isapprox(a_hfix[5], T(0.5); atol = tol_c)
        @test isapprox(a_hfix, T[0, 0, 0.5, 0, 0.5]; atol = atol_u)

        res_hexc = identify(wd_ho, HamiltonianSINDy(λ = T(0.05), polyorder = 2);
            constraints = exclude(5, 1, 2))
        a_hexc = parameters(res_hexc)
        @test eltype(a_hexc) === T
        @test a_hexc[1] == zero(T) && a_hexc[2] == zero(T)
        @test isapprox(a_hexc, T[0, 0, 0.5, 0, 0.5]; atol = atol_u)

        C_sym = T[0 0 1 0 -1]
        d_sym = T[0]
        res_hsym = identify(wd_ho, HamiltonianSINDy(λ = T(0.05), polyorder = 2);
            constraints = LinearConstraints(C_sym, d_sym))
        a_hsym = parameters(res_hsym)
        @test eltype(a_hsym) === T
        @test norm(C_sym * a_hsym - d_sym) ≤ tol_c * (1 + norm(d_sym))
        @test nterms(res_hsym) == 2
        @test isapprox(a_hsym, T[0, 0, 0.5, 0, 0.5]; atol = atol_u)

        res_hprot = identify(wd_ho, HamiltonianSINDy(λ = T(0.05), polyorder = 2);
            constraints = fixed(5, 1 => T(0.01)))
        a_hprot = parameters(res_hprot)
        @test isapprox(a_hprot[1], T(0.01); atol = tol_c)
        @test isapprox(a_hprot[[3, 5]], T[0.5, 0.5]; atol = T === Float32 ? 2.0f-2 : 2e-2)
        @test a_hprot[2] == zero(T) && a_hprot[4] == zero(T)

        # Combined normalize_columns = true + γ = 4.0 + LinearConstraints exact KKT identity.
        s_h = [norm(view(G_H_ho, :, k)) for k in axes(G_H_ho, 2)]
        G_H_n = G_H_ho ./ transpose(s_h)
        C_hsum = T[0 0 1 0 1]
        d_hsum = T[T(1.0)]
        ã_hp, Z_hn = SparseIdentification._nullspace_parametrization(
            C_hsum ./ transpose(s_h), d_hsum)
        w_hkkt = ((G_H_n * Z_hn)' * (G_H_n * Z_hn) + γ_h * I) \
                 ((G_H_n * Z_hn)' * (b_H_ho .- G_H_n * ã_hp))
        a_hkkt_exact = (ã_hp .+ Z_hn * w_hkkt) ./ s_h
        res_hkkt = identify(wd_ho,
            HamiltonianSINDy(λ = T(0.05), polyorder = 2, nloops = 0,
                normalize_columns = true, γ = γ_h);
            constraints = LinearConstraints(C_hsum, d_hsum))
        a_hkkt = parameters(res_hkkt)
        @test eltype(a_hkkt) === T
        @test norm(C_hsum * a_hkkt - d_hsum) ≤ tol_c * (1 + norm(d_hsum))
        @test isapprox(a_hkkt, a_hkkt_exact; atol = 64 * eps(T) * (1 + cond(G_H_n)))

        @test_throws r"^ArgumentError: .*inconsistent" identify(
            wd_ho, HamiltonianSINDy(λ = T(0.05), polyorder = 2);
            constraints = LinearConstraints(T[1 0 0 0 0; 1 0 0 0 0], T[1, 2]))

        # Non-concrete Matrix{Real} and Vector{Vector{Real}} WeakData.
        res_hr = identify(WeakData(Vector{Real}(t_ho_T), Matrix{Real}(X_ho_T)),
            HamiltonianSINDy(λ = T(0.05), polyorder = 2))
        @test eltype(parameters(res_hr)) === T
        @test isapprox(parameters(res_hr), T[0, 0, 0.5, 0, 0.5]; atol = atol_u)

        res_hrv = identify(
            WeakData(Vector{Real}(t_ho_T), [Vector{Real}(X_ho_T[:, j])
                                            for j in axes(X_ho_T, 2)]),
            HamiltonianSINDy(λ = T(0.05), polyorder = 2))
        @test eltype(parameters(res_hrv)) === T
        @test isapprox(parameters(res_hrv), T[0, 0, 0.5, 0, 0.5]; atol = atol_u)

        # HODEProblem round-trip from Weak HamiltonianSINDy result.
        prob_rt = HODEProblem(res_nl, (zero(T), T(1.0)), T(0.01), T[0.8], T[0.0])
        sol_rt = integrate(prob_rt, ImplicitMidpoint())
        @test all(n -> all(isfinite, sol_rt.q[n]) && all(isfinite, sol_rt.p[n]),
            eachindex(sol_rt.q))
    end

    # BigFloat ridge penalty stays BigFloat through Weak HamiltonianSINDy (unconstrained).
    let
        γ_big = big"1.2345678901234567890123456789"
        m_big = HamiltonianSINDy(λ = 0.05, γ = γ_big, polyorder = 2)
        res_wbig = identify(WeakData(t_ho64[1:25], X_ho64[:, 1:25]), m_big;
            test_basis = WeakTestBasis(; nsubdomains = 6, points_per_subdomain = 5))
        @test eltype(parameters(res_wbig)) === BigFloat
        @test all(isfinite, parameters(res_wbig))
    end

    # Odd state dimension is rejected.
    @test_throws r"^ArgumentError: a Hamiltonian system needs an even state dimension, got 3$" identify(
        WeakData(collect(range(0.0, 2.0; length = 21)), randn(rng, 3, 21)),
        HamiltonianSINDy(polyorder = 2))

    # Non-finite state data and invalid constraints / test_basis rejected.
    X_bad = copy(X_ho64)
    X_bad[1, 10] = NaN
    @test_throws r"^ArgumentError: WeakData state data x contains non-finite values$" identify(
        WeakData(t_ho64, X_bad), HamiltonianSINDy(polyorder = 2))
    @test_throws r"^ArgumentError: WeakData state data x contains non-finite values$" identify(
        WeakData(t_ho64, X_bad), HamiltonianSINDy(polyorder = 1))
    @test_throws r"^DimensionMismatch: LinearConstraints has 4 columns, expected 5$" identify(
        WeakData(t_ho64, X_ho64), HamiltonianSINDy(polyorder = 2);
        constraints = exclude(4, 1))
    @test_throws r"^ArgumentError: constraints must be nothing or a LinearConstraints" identify(
        WeakData(t_ho64, X_ho64), HamiltonianSINDy(polyorder = 2);
        constraints = :bad)
    @test_throws r"^ArgumentError: test_basis must be a WeakTestBasis" identify(
        WeakData(t_ho64, X_ho64), HamiltonianSINDy(polyorder = 2);
        test_basis = :bad)

    # Finite X producing non-finite Θ_H (singular RationalBasis at q1 == q2).
    rb_wsing = hamiltonian_basis(polyorder = 1) ⊕
               RationalBasis(Differences(1:2; consecutive = true); powers = (1,))
    z_weq = [1.0 1.0 1.0 1.0 1.0; 1.0 1.0 1.0 1.0 1.0; 0.5 0.6 0.7 0.8 0.9;
             -0.5 -0.6 -0.7 -0.8 -0.9]
    @test_throws r"^ArgumentError: symplectic-gradient design matrix Θ_H contains non-finite values$" identify(
        WeakData([0.0, 0.25, 0.5, 0.75, 1.0], z_weq), HamiltonianSINDy(rb_wsing; λ = 0.05))

    # Finite X and Θ_H overflowing inside weak Hamiltonian quadrature (G_H / b_H).
    @test_throws r"^ArgumentError: weak Hamiltonian quadrature produced non-finite values$" identify(
        WeakData([0.0, 1e-20, 2e-20, 3e-20, 4e-20],
            [isodd(j) ? 1e300 : -1e300 for i in 1:2, j in 1:5]),
        HamiltonianSINDy(λ = 0.05, polyorder = 2))

    # Default HamiltonianSINDy (Float64 defaults for λ, γ = 0, integrator_timestep) preserves
    # Float32 precision on Float32 WeakData.
    let
        wd_ho32_def = WeakData(Float32.(t_ho64), Float32.(X_ho64))
        res_def = identify(wd_ho32_def, HamiltonianSINDy(polyorder = 2))
        a_def = parameters(res_def)
        @test eltype(a_def) === Float32
        @test nterms(res_def) == 2
        @test isapprox(a_def, Float32[0, 0, 0.5, 0, 0.5]; atol = 1.0f-3)

        res_def_nc = identify(wd_ho32_def,
            HamiltonianSINDy(polyorder = 2, normalize_columns = true);
            constraints = exclude(5, 1))
        @test eltype(parameters(res_def_nc)) === Float32
        @test isapprox(parameters(res_def_nc), Float32[0, 0, 0.5, 0, 0.5]; atol = 1.0f-3)
    end

    # Finite G_H and b_H whose true least-squares solution overflows Float64 are rejected rather
    # than returning non-finite coefficients.
    @test_throws r"^ArgumentError: weak Hamiltonian SINDy regression produced non-finite coefficients$" identify(
        WeakData([0.0, 1e-250, 2e-250, 3e-250, 4e-250],
            1e-100 .* Float64[1 2 3 4 5; -1 0 1 2 3]),
        HamiltonianSINDy(PolynomialBasis(3); λ = 0.05, nloops = 0))

    # WeakData(::GeometricSolution) for both ODE and partitioned HODE solutions in Float32 and
    # Float64 (including non-uniformly perturbed times and length(idx) < 2 rejection).
    prob_ode64 = odeproblem(; timespan = (0.0, 10.0), timestep = 0.02)
    sol_ode = integrate(prob_ode64, ExplicitMidpoint())
    wd_ode = WeakData(sol_ode)
    @test wd_ode isa WeakData
    @test datatype(wd_ode) === Float64
    @test nsamples(wd_ode) == length(eachindex(sol_ode.t))
    @test statedimension(wd_ode) == 2
    res_ode = identify(wd_ode, SINDy(CompoundBasis(polyorder = 2); λ = 0.05))
    @test res_ode isa SINDyResult
    Ξ_ode = parameters(res_ode)
    k_ode = parameters(prob_ode64).k
    @test eltype(Ξ_ode) === Float64
    @test nterms(res_ode) == 2
    @test isapprox(Ξ_ode[3, 1], 1.0; atol = 1e-3)
    @test isapprox(Ξ_ode[2, 2], -k_ode; atol = 1e-3)

    prob_hode = hodeproblem(; timespan = (0.0, 10.0), timestep = 0.02)
    sol_hode = integrate(prob_hode, ImplicitMidpoint())
    wd_hode = WeakData(sol_hode)
    @test wd_hode isa WeakData
    @test datatype(wd_hode) === Float64
    @test nsamples(wd_hode) == length(eachindex(sol_hode.t))
    @test statedimension(wd_hode) == 2   # z = (q, p)
    res_hode = identify(wd_hode, HamiltonianSINDy(λ = 0.05, polyorder = 2))
    a_hode = parameters(res_hode)
    k_ref = parameters(prob_hode).k
    @test eltype(a_hode) === Float64
    @test nterms(res_hode) == 2
    @test isapprox(a_hode[3], k_ref / 2; atol = 1e-3)
    @test isapprox(a_hode[5], 0.5; atol = 1e-3)

    # Float32 WeakData(::GeometricSolution) for ODE and partitioned HODE solutions.
    let
        v_o32!(v, t, q, params) = (v[1] = q[2]; v[2] = -params.k * q[1]; v)
        prob_o32 = ODEProblem(v_o32!, (0.0f0, 6.0f0), 0.02f0, Float32[1.2, 0.0];
            parameters = (k = 1.5f0,))
        sol_o32 = integrate(prob_o32, ExplicitMidpoint())
        wd_o32 = WeakData(sol_o32)
        @test datatype(wd_o32) === Float32
        res_o32 = identify(wd_o32, SINDy(CompoundBasis(polyorder = 2); λ = 0.05f0))
        Ξ_o32 = parameters(res_o32)
        @test eltype(Ξ_o32) === Float32
        @test nterms(res_o32) == 2
        @test isapprox(Ξ_o32[3, 1], 1.0f0; atol = 5.0f-3)
        @test isapprox(Ξ_o32[2, 2], -1.5f0; atol = 5.0f-3)

        v_h32!(v, t, q, p, params) = (v[1] = p[1]; v)
        f_h32!(f, t, q, p, params) = (f[1] = -params.k * q[1]; f)
        H_h32(t, q, p, params) = (p[1]^2 + params.k * q[1]^2) / 2.0f0
        prob_h32 = HODEProblem(v_h32!, f_h32!, H_h32, (0.0f0, 6.0f0), 0.02f0,
            Float32[1.2], Float32[0.0]; parameters = (k = 1.5f0,))
        sol_h32 = integrate(prob_h32, ImplicitMidpoint())
        wd_h32 = WeakData(sol_h32)
        @test datatype(wd_h32) === Float32
        @test statedimension(wd_h32) == 2
        res_h32 = identify(wd_h32, HamiltonianSINDy(λ = 0.05f0, polyorder = 2))
        a_h32 = parameters(res_h32)
        @test eltype(a_h32) === Float32
        @test nterms(res_h32) == 2
        @test isapprox(a_h32[3], 0.75f0; atol = 5.0f-3)
        @test isapprox(a_h32[5], 0.5f0; atol = 5.0f-3)
    end

    # Non-uniform GeometricSolution grid is accepted by WeakData(::GeometricSolution).
    sol_nu = deepcopy(sol_hode)
    dt_h = sol_nu.t[1] - sol_nu.t[0]
    sol_nu.t[2] += 0.25 * dt_h
    wd_nu_sol = WeakData(sol_nu)
    @test wd_nu_sol isa WeakData
    @test nsamples(wd_nu_sol) == length(eachindex(sol_nu.t))
    @test statedimension(wd_nu_sol) == 2
    @test wd_nu_sol.t[3] == sol_nu.t[2]

    # Single-state GeometricSolution (length(idx) < 2) is rejected.
    sol_1pt = SparseIdentification.GeometricSolutions.GeometricSolution(
        odeproblem(; timespan = (0.0, 0.0), timestep = 0.1))
    @test_throws r"^ArgumentError: need at least two stored states to form a WeakData problem$" WeakData(
        sol_1pt)
end

# ── Noncanonical and Poisson Weak HamiltonianSINDy ───────────────────────────────────────────

@testset "Weak HamiltonianSINDy — noncanonical charged particle and 3D rigid body" begin
    E0_64 = 0.5
    B0_64 = 1.0
    B1_64 = 0.5
    B_const_64 = [0.0 0.0 1.0 0.0; 0.0 0.0 0.0 1.0; -1.0 0.0 0.0 B0_64;
                  0.0 -1.0 -B0_64 0.0]

    cp_rhs(z, B1; kx2 = 0.0) = begin
        b3 = B0_64 + B1 * z[1]
        [z[3], z[4], E0_64 + b3 * z[4], -kx2 * z[2] - b3 * z[3]]
    end
    cp_B_sym(z, B0, B1) = begin
        b3 = B0 + B1 * z[1]
        z0 = zero(b3)
        o1 = one(b3)
        [z0 z0 o1 z0; z0 z0 z0 o1; -o1 z0 z0 b3; z0 -o1 -b3 z0]
    end
    cp_B_num(z::AbstractVector{<:Real}, B0, B1) = begin
        b3 = z[1] > -Inf ? (B0 + B1 * z[1]) : (B0 + B1 * z[1])
        z0 = zero(b3)
        o1 = one(b3)
        [z0 z0 o1 z0; z0 z0 z0 o1; -o1 z0 z0 b3; z0 -o1 -b3 z0]
    end

    # Charged particle trajectories on uniform and non-uniform grids.
    # For uniform B₃ = B₀ and H = (v₁² + v₂²)/2 - E₀ x₁, P₂ = v₂ + B₀ x₁ is conserved along a
    # single trajectory so (P₂ - P₂(0))² has vanishing gradient on that trajectory; we test both
    # gauge-fixed recovery of H itself and unconstrained recovery with x₂ confinement (kx2 = 0.8).
    t_cp_u64 = collect(range(0.0, 12.0; length = 1201))
    t_cp_nu64 = nonuniform_grid(12.0, 2401)
    tb_nu = WeakTestBasis(; points_per_subdomain = 81)
    z0_cp64 = [0.3, -0.4, 1.1, 0.6]
    X_cpu_unif64 = rk4_trajectory(z -> cp_rhs(z, 0.0), z0_cp64, t_cp_u64; nsub = 4)
    X_cpnu_unif64 = rk4_trajectory(z -> cp_rhs(z, 0.0), z0_cp64, t_cp_nu64; nsub = 4)
    X_cpu_conf64 = rk4_trajectory(
        z -> cp_rhs(z, 0.0; kx2 = 0.8), z0_cp64, t_cp_u64; nsub = 4)
    X_cpnu_conf64 = rk4_trajectory(
        z -> cp_rhs(z, 0.0; kx2 = 0.8), z0_cp64, t_cp_nu64; nsub = 4)
    X_cpu_grad64 = rk4_trajectory(z -> cp_rhs(z, B1_64), z0_cp64, t_cp_u64; nsub = 4)
    X_cpnu_grad64 = rk4_trajectory(z -> cp_rhs(z, B1_64), z0_cp64, t_cp_nu64; nsub = 4)

    # 3D free rigid body trajectories on uniform and non-uniform grids.
    invI64 = (1.0, 0.5, 0.25)
    rb_rhs(L) = begin
        Ω1, Ω2, Ω3 = L[1] * invI64[1], L[2] * invI64[2], L[3] * invI64[3]
        [L[2] * Ω3 - L[3] * Ω2, L[3] * Ω1 - L[1] * Ω3, L[1] * Ω2 - L[2] * Ω1]
    end
    rb_B(L) = begin
        z0 = zero(L[1])
        [z0 -L[3] L[2]; L[3] z0 -L[1]; -L[2] L[1] z0]
    end
    t_rb_u64 = collect(range(0.0, 14.0; length = 1401))
    t_rb_nu64 = nonuniform_grid(14.0, 1401)
    L0_64 = [1.2, 0.7, -0.5]
    X_rbu64 = rk4_trajectory(rb_rhs, L0_64, t_rb_u64; nsub = 4)
    X_rbnu64 = rk4_trajectory(rb_rhs, L0_64, t_rb_nu64; nsub = 4)

    for T in (Float32, Float64)
        E0, B0, B1 = T(E0_64), T(B0_64), T(B1_64)
        a_cp_true = zeros(T, 14)
        a_cp_true[1] = -E0
        a_cp_true[12] = T(0.5)
        a_cp_true[14] = T(0.5)
        a_conf_true = copy(a_cp_true)
        a_conf_true[9] = T(0.4)
        atol_u = T === Float32 ? 1.0f-3 : 1e-5
        atol_nu = T === Float32 ? 1.0f-3 : 1e-5

        # (a) Charged particle with uniform magnetic field (ConstantStructure and bare matrix).
        wd_cpu_u = WeakData(T.(t_cp_u64), T.(X_cpu_unif64))
        wd_cpnu_u = WeakData(T.(t_cp_nu64), T.(X_cpnu_unif64))
        for st in (ConstantStructure(T.(B_const_64)), T.(B_const_64))
            res_u = identify(wd_cpu_u,
                HamiltonianSINDy(λ = T(0.05), polyorder = 2; structure = st);
                constraints = fixed(14, 14 => T(0.5)))
            a_u = parameters(res_u)
            @test eltype(a_u) === T
            @test nterms(res_u) == 3
            @test all(iszero, a_u[setdiff(1:14, [1, 12, 14])])
            @test isapprox(a_u, a_cp_true; atol = atol_u)
        end
        res_nu = identify(wd_cpnu_u,
            HamiltonianSINDy(λ = T(0.05), polyorder = 2;
                structure = ConstantStructure(T.(B_const_64)));
            constraints = fixed(14, 14 => T(0.5)), test_basis = tb_nu)
        @test eltype(parameters(res_nu)) === T
        @test nterms(res_nu) == 3
        @test isapprox(parameters(res_nu), a_cp_true; atol = atol_nu)

        # Unconstrained uniform-B WeakData when x₂ confinement breaks conserved P₂.
        wd_cpu_c = WeakData(T.(t_cp_u64), T.(X_cpu_conf64))
        wd_cpnu_c = WeakData(T.(t_cp_nu64), T.(X_cpnu_conf64))
        for st in (ConstantStructure(T.(B_const_64)), T.(B_const_64))
            res_c = identify(wd_cpu_c,
                HamiltonianSINDy(λ = T(0.05), polyorder = 2; structure = st))
            a_c = parameters(res_c)
            @test eltype(a_c) === T
            @test nterms(res_c) == 4
            @test all(iszero, a_c[setdiff(1:14, [1, 9, 12, 14])])
            @test isapprox(a_c, a_conf_true; atol = atol_u)
        end
        res_cnu = identify(wd_cpnu_c,
            HamiltonianSINDy(λ = T(0.05), polyorder = 2;
                structure = ConstantStructure(T.(B_const_64)));
            test_basis = tb_nu)
        @test eltype(parameters(res_cnu)) === T
        @test nterms(res_cnu) == 4
        @test isapprox(parameters(res_cnu), a_conf_true; atol = atol_nu)

        # (b) Charged particle with graded magnetic field (symbolic & numeric PoissonStructure).
        wd_cpu_g = WeakData(T.(t_cp_u64), T.(X_cpu_grad64))
        wd_cpnu_g = WeakData(T.(t_cp_nu64), T.(X_cpnu_grad64))
        ps_sym = PoissonStructure(z -> cp_B_sym(z, B0, B1))
        ps_num = PoissonStructure(z -> cp_B_num(z, B0, B1))
        for ps in (ps_sym, ps_num)
            res_g = identify(wd_cpu_g,
                HamiltonianSINDy(λ = T(0.05), polyorder = 2; structure = ps))
            a_g = parameters(res_g)
            @test eltype(a_g) === T
            @test nterms(res_g) == 3
            @test all(iszero, a_g[setdiff(1:14, [1, 12, 14])])
            @test isapprox(a_g, a_cp_true; atol = atol_u)
        end
        for ps in (ps_sym, ps_num)
            res_gnu = identify(wd_cpnu_g,
                HamiltonianSINDy(λ = T(0.05), polyorder = 2; structure = ps);
                test_basis = tb_nu)
            @test eltype(parameters(res_gnu)) === T
            @test nterms(res_gnu) == 3
            @test isapprox(parameters(res_gnu), a_cp_true; atol = atol_nu)
        end

        # Must-fail canonical control on WeakData charged particle.
        res_can_w = identify(wd_cpu_g, HamiltonianSINDy(λ = T(0.05), polyorder = 2))
        vf_can_w = HamiltonianSINDyVectorField(res_can_w)
        X_g_T = T.(X_cpu_grad64)
        pred_w = reduce(hcat, [vf_can_w(zeros(T, 4), X_g_T[:, j])
                               for j in 1:10:size(X_g_T, 2)])
        true_w = reduce(hcat, [T.(cp_rhs(X_cpu_grad64[:, j], B1_64))
                               for j in 1:10:size(X_g_T, 2)])
        @test norm(pred_w .- true_w) / norm(true_w) > T(0.1)

        # (c) 3D free rigid body on WeakData (uniform & non-uniform, unconstrained & gauge-fixed).
        a_rb_true = T[0.5, 0.0, 0.0, 0.25, 0.0, 0.125]
        wd_rbu = WeakData(T.(t_rb_u64), T.(X_rbu64))
        wd_rbnu = WeakData(T.(t_rb_nu64), T.(X_rbnu64))
        ps_rb = PoissonStructure(rb_B)

        res_rb_unc = identify(wd_rbu,
            HamiltonianSINDy(PolynomialBasis(2); λ = T(0.05), structure = ps_rb))
        a_rbu = parameters(res_rb_unc)
        @test eltype(a_rbu) === T
        @test statedimension(res_rb_unc) == 3
        @test all(iszero, a_rbu[[2, 3, 5]])
        @test isapprox(a_rbu[1] - a_rbu[6], T(0.375); atol = atol_u)
        @test isapprox(a_rbu[4] - a_rbu[6], T(0.125); atol = atol_u)

        res_rb_fix = identify(wd_rbu,
            HamiltonianSINDy(PolynomialBasis(2); λ = T(0.05), structure = ps_rb);
            constraints = fixed(6, 6 => T(0.125)))
        a_rbf = parameters(res_rb_fix)
        @test eltype(a_rbf) === T
        @test nterms(res_rb_fix) == 3
        @test isapprox(a_rbf, a_rb_true; atol = atol_u)

        res_rb_nu = identify(wd_rbnu,
            HamiltonianSINDy(PolynomialBasis(2); λ = T(0.05), structure = ps_rb);
            constraints = fixed(6, 6 => T(0.125)))
        @test eltype(parameters(res_rb_nu)) === T
        @test nterms(res_rb_nu) == 3
        @test isapprox(parameters(res_rb_nu), a_rb_true; atol = atol_nu)

        # Non-concrete Matrix{Real} WeakData with PoissonStructure.
        res_rb_real = identify(
            WeakData(Vector{Real}(T.(t_rb_u64)), Matrix{Real}(T.(X_rbu64))),
            HamiltonianSINDy(PolynomialBasis(2); λ = T(0.05), structure = ps_rb);
            constraints = fixed(6, 6 => T(0.125)))
        @test eltype(parameters(res_rb_real)) === T
        @test isapprox(parameters(res_rb_real), a_rb_true; atol = atol_u)
    end

    # Runtime error handling on WeakData: non-skew, late-snapshot non-skew, and NaN
    # PoissonStructure, plus mismatched ConstantStructure.
    t_err = collect(range(0.0, 1.0; length = 10))
    X_err = clamp.(randn(MersenneTwister(5301), 2, 10), -5.0, 5.0)
    wd_err = WeakData(t_err, X_err)
    @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 1 must be skew-symmetric" identify(
        wd_err, HamiltonianSINDy(polyorder = 2; structure = PoissonStructure(z -> [0.0 1.0;
                                                                                   1.0 0.0])))
    X_err_late = copy(X_err)
    X_err_late[1, 5] = 20.0
    ps_w_late = PoissonStructure(z -> (z[1] > 10.0 ? [0.0 1.0; 1.0 0.0] :
                                       [0.0 1.0; -1.0 0.0]))
    @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 5 must be skew-symmetric" identify(
        WeakData(t_err, X_err_late), HamiltonianSINDy(polyorder = 2; structure = ps_w_late))
    ps_w_nan = PoissonStructure(z -> (z[1] > -Inf ? [0.0 NaN; -NaN 0.0] :
                                      [0.0 1.0; -1.0 0.0]))
    @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 1 contains non-finite entries$" identify(
        wd_err, HamiltonianSINDy(polyorder = 2; structure = ps_w_nan))
    @test_throws r"^DimensionMismatch: state dimension 2 does not match ConstantStructure matrix size \(3, 3\)$" identify(
        wd_err,
        HamiltonianSINDy(polyorder = 2;
            structure = ConstantStructure([0.0 1.0 0.0; -1.0 0.0 0.0; 0.0 0.0 0.0])))

    # Complex ConstantStructure with real WeakData, plus Float32 precision preservation with
    # real Float64/Int ConstantStructure.
    t_ho64 = collect(range(0.0, 4.0; length = 101))
    X_ho64 = reduce(hcat, [[cos(tk), -sin(tk)] for tk in t_ho64])
    for (T_real, T_struct, T_exp) in (
        (Float64, ComplexF64, ComplexF64),
        (Float32, ComplexF32, ComplexF32),
        (Float32, ComplexF64, ComplexF32)
    )
        B_c = T_struct[0 im; -im 0]
        a_expected = T_exp[0, 0, -T_exp(0.5im), 0, -T_exp(0.5im)]
        wd_c = WeakData(T_real.(t_ho64), T_real.(X_ho64))
        res_c = identify(wd_c,
            HamiltonianSINDy(λ = T_real(0.05), polyorder = 2;
                structure = ConstantStructure(B_c)))
        @test eltype(parameters(res_c)) === T_exp
        @test isapprox(
            parameters(res_c), a_expected; atol = T_real === Float32 ? 2.0f-3 : 1e-3)
    end

    wd_ho32 = WeakData(Float32.(t_ho64), Float32.(X_ho64))
    a32_ho = Float32[0.0, 0.0, 0.5, 0.0, 0.5]
    for B_real in (Float64[0 1; -1 0], Int[0 1; -1 0])
        res_r32 = identify(wd_ho32,
            HamiltonianSINDy(λ = 0.05f0, polyorder = 2;
                structure = ConstantStructure(B_real)))
        @test eltype(parameters(res_r32)) === Float32
        @test isapprox(parameters(res_r32), a32_ho; atol = 2.0f-3)
    end
end

@testset "Parametric Chain WeakData guards" begin
    # Case B non-finite snapshot design matrix must throw ArgumentError instead of returning NaN.
    t_w = collect(range(0.0, 1.0; length = 20))
    x_w = reshape(collect(range(-0.5, 0.5; length = 20)), 1, :)
    x_w[1, 5] = 0.0
    c_sing = NestedSymbolicChain(DictionaryLayer(1, (u -> inv(u),)), Linear(1, 1))
    @test_throws r"^ArgumentError: parametric Chain design matrix contains non-finite values$" identify(
        WeakData(t_w, x_w), SINDy(c_sing; λ = 0.0))

    # normalize_columns = true rejected on nonlinear parametric Chain WeakData (SINDy & HamiltonianSINDy).
    x_ok = reshape(collect(range(0.2, 1.2; length = 40)), 1, :)
    t_ok = collect(range(0.0, 1.0; length = 40))
    c_nl = NestedSymbolicChain(
        PolynomialLayer(1, 1), Linear(1, 1), DictionaryLayer(1, (exp,)), Linear(1, 1))
    @test_throws r"^ArgumentError: normalize_columns = true is not supported for parametric Chain with nonlinear parameters$" identify(
        WeakData(t_ok, x_ok), SINDy(c_nl; λ = 0.05, normalize_columns = true))

    c_hnl = NestedSymbolicChain(
        FixedLinear([1 0]), Linear(1, 1), DictionaryLayer(1, (cos,)), Linear(1, 1))
    X2_ok = vcat(x_ok, x_ok)
    @test_throws r"^ArgumentError: normalize_columns = true is not supported for parametric Chain with nonlinear parameters$" identify(
        WeakData(t_ok, X2_ok), HamiltonianSINDy(c_hnl; λ = 0.05, normalize_columns = true))
end

@testset "Parametric Chain Case B WeakData SINDy" begin
    # Linear-in-parameters Chain on WeakData: ẋ₁ = -0.7 x₁ + 1.3 x₂, ẋ₂ = -1.9 x₁ - 0.4 x₂.
    A_true = [-0.7 1.3; -1.9 -0.4]
    t_b = collect(range(0.0, 3.0; length = 161))
    X_b64 = rk4_trajectory(u -> A_true * u, [1.2, -0.8], t_b)
    c_lin = NestedSymbolicChain(
        PolynomialLayer(2, 2; include_constant = false), Linear(5, 2))
    # Linear(5, 2) parameters are column-major 2×5: cols 1..2 are linear terms z₁, z₂.
    θ_expected = Float64[-0.7, -1.9, 1.3, -0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    for T in (Float32, Float64)
        wd = WeakData(T.(t_b), T.(X_b64))
        res = identify(wd, SINDy(c_lin; λ = T(0.05)))
        @test eltype(parameters(res)) === T
        @test isapprox(
            parameters(res), T.(θ_expected); atol = T === Float32 ? 2.0f-3 : 1e-4)
    end

    # LinearConstraints supported on Case B parametric Chain WeakData; bad type/columns rejected.
    wd64 = WeakData(t_b, X_b64)
    # Fix θ[1] + θ[4] == -1.1 (trace of A_true).
    C_tr = zeros(Float64, 1, 10)
    C_tr[1, 1] = 1.0
    C_tr[1, 4] = 1.0
    res_con = identify(wd64, SINDy(c_lin; λ = 0.05);
        constraints = LinearConstraints(C_tr, [-1.1]))
    @test isapprox(parameters(res_con), θ_expected; atol = 1e-4)
    @test isapprox(parameters(res_con)[1] + parameters(res_con)[4], -1.1; atol = 1e-10)

    @test_throws r"^ArgumentError: constraints must be nothing or a LinearConstraints for parametric Chain" identify(
        wd64, SINDy(c_lin; λ = 0.05); constraints = "invalid")
    @test_throws r"^DimensionMismatch: LinearConstraints has 4 columns, expected 10$" identify(
        wd64, SINDy(c_lin; λ = 0.05);
        constraints = LinearConstraints(zeros(1, 4), [0.0]))
end
