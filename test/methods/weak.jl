using GeometricEquations: HODEProblem
using GeometricIntegrators: Gauss, ImplicitMidpoint, integrate
using GeometricProblems.HarmonicOscillator: hodeproblem, odeproblem
using GeometricSolvers: QRFactorization, SVDFactorization
using LinearAlgebra
using Random
using SparseIdentification
using Test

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

    tb_min = WeakTestBasis(; order = 2, nsubdomains = 1, points_per_subdomain = 3)
    @test tb_min.order == 2

    # Test function order < 2 is rejected.
    for bad_order in (-2, 0, 1)
        @test_throws r"^ArgumentError: test function order must be ≥ 2, got " WeakTestBasis(;
            order = bad_order)
    end

    # Negative nsubdomains and invalid points_per_subdomain are rejected.
    @test_throws r"^ArgumentError: nsubdomains must be ≥ 0, got -1$" WeakTestBasis(;
        nsubdomains = -1)
    for bad_pts in (-3, -1, 1, 2)
        @test_throws r"^ArgumentError: points_per_subdomain must be 0 \(auto\) or ≥ 3, got " WeakTestBasis(;
            points_per_subdomain = bad_pts)
    end

    # Short grids (N < 3), points_per_subdomain > N, and nsubdomains > N - K + 1 are rejected.
    method_s = SINDy(CompoundBasis(polyorder = 1); λ = 0.05)
    @test_throws r"^ArgumentError: weak formulation requires at least 3 time points, got 2$" identify(
        WeakData([0.0, 1.0], [1.0 2.0; 3.0 4.0]), method_s)
    @test_throws r"^ArgumentError: points_per_subdomain \(10\) exceeds number of time points \(6\)$" identify(
        WeakData(collect(range(0.0, 1.0; length = 6)), ones(2, 6)), method_s;
        test_basis = WeakTestBasis(; points_per_subdomain = 10))
    @test_throws r"^ArgumentError: nsubdomains \(5\) exceeds maximum distinct subdomains \(3\)" identify(
        WeakData(collect(range(0.0, 1.0; length = 6)), ones(2, 6)), method_s;
        test_basis = WeakTestBasis(; points_per_subdomain = 4, nsubdomains = 5))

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
            ψ, dψ, h_m = SparseIdentification._weak_test_values(tb.order, t_sub)
            @test ψ[1] === zero(T)
            @test ψ[end] === zero(T)
            @test dψ[1] === zero(T)
            @test dψ[end] === zero(T)
            @test all(>(zero(T)), ψ[2:(end - 1)])
            @test all(>(zero(T)), w_ψ[2:(end - 1), m])
            @test isapprox(sum(view(w_ψ, :, m)), one(T); atol = 16 * eps(T))

            # Verify analytic derivative formula at interior node with h_m != 1.
            l_mid = 11
            c_m = t_sub[1] + h_m
            τ = (t_sub[l_mid] - c_m) / h_m
            expected_dψ = -(T(2 * tb.order) / h_m) * τ * (one(T) - τ^2)^(tb.order - 1)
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

    # Large time offset in Float32: clamping prevents 1 - τ² < 0 or NaN.
    t_off32 = Float32(1000) .+ Float32.(0:100) .* 0.01f0
    _, _, wψ_off, wdψ_off = SparseIdentification._weak_quadrature(
        WeakTestBasis(), t_off32, Float32)
    @test all(isfinite, wψ_off)
    @test all(isfinite, wdψ_off)
    @test all(>=(0.0f0), wψ_off)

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

        # Non-concrete Matrix{Real} / Vector{Real} WeakData.
        res_real = identify(
            WeakData(Vector{Real}(t_u), Matrix{Real}(X_u)), method)
        @test eltype(parameters(res_real)) === T
        @test isapprox(parameters(res_real)[2:3, :], T.(A64'); rtol = rtol_u)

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

        # STRidge γ > 0 shrinks norm strictly on nloops = 0.
        res_g0 = identify(wd_mat,
            SINDy(CompoundBasis(polyorder = 2); λ = T(0.05), nloops = 0, γ = zero(T)))
        res_g4 = identify(wd_mat,
            SINDy(CompoundBasis(polyorder = 2); λ = T(0.05), nloops = 0, γ = T(4.0)))
        @test eltype(parameters(res_g4)) === T
        @test norm(parameters(res_g4)) < norm(parameters(res_g0))

        # Single LinearConstraints and per-component constraints.
        c_fix = fixed(6, 1 => T(0.01))
        res_cfix = identify(wd_mat, SINDy(CompoundBasis(polyorder = 2); λ = T(0.05));
            constraints = c_fix)
        Ξ_cfix = parameters(res_cfix)
        @test eltype(Ξ_cfix) === T
        @test isapprox(Ξ_cfix[1, 1], T(0.01); atol = 64 * eps(T))
        @test isapprox(Ξ_cfix[1, 2], T(0.01); atol = 64 * eps(T))

        c_vec = Union{Nothing, LinearConstraints}[fixed(6, 2 => T(-0.1)), exclude(6, 1, 4)]
        res_cvec = identify(wd_mat, SINDy(CompoundBasis(polyorder = 2); λ = T(0.05));
            constraints = c_vec)
        Ξ_cvec = parameters(res_cvec)
        @test eltype(Ξ_cvec) === T
        @test isapprox(Ξ_cvec[2, 1], T(-0.1); atol = 64 * eps(T))
        @test Ξ_cvec[1, 2] == zero(T) && Ξ_cvec[4, 2] == zero(T)
    end

    # ComplexF32 and ComplexF64 weak SINDy.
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
    end

    # Error handling: non-finite states, bad test_basis, wrong constraint shape.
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
    t_ho_nu64 = nonuniform_grid(12.0, 601)
    X_ho_nu64 = reduce(hcat,
        [[1.3 * cos(tk) + 0.4 * sin(tk), -1.3 * sin(tk) + 0.4 * cos(tk)]
         for tk in t_ho_nu64])

    t_nl64 = collect(range(0.0, 12.0; length = 1201))
    X_nl64 = rk4_trajectory(nl_rhs, [1.2, 0.3], t_nl64; nsub = 4)
    t_nl_nu64 = nonuniform_grid(12.0, 1201)
    X_nl_nu64 = rk4_trajectory(nl_rhs, [1.2, 0.3], t_nl_nu64; nsub = 4)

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
        atol_nu = T === Float32 ? 1.0f-2 : 5e-3

        # Clean uniform harmonic oscillator across solvers.
        wd_ho = WeakData(T.(t_ho64), T.(X_ho64))
        for solver in solvers
            res = identify(wd_ho, HamiltonianSINDy(λ = T(0.05), polyorder = 2); solver)
            @test res isa HamiltonianSINDyResult
            a = parameters(res)
            @test eltype(a) === T
            @test nterms(res) == 2
            @test all(iszero, a[[1, 2, 4]])
            @test isapprox(a, T[0, 0, 0.5, 0, 0.5]; atol = atol_u)
        end

        # Clean non-uniform harmonic oscillator.
        res_hnu = identify(WeakData(T.(t_ho_nu64), T.(X_ho_nu64)),
            HamiltonianSINDy(λ = T(0.05), polyorder = 2))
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
            HamiltonianSINDy(λ = T(0.05), polyorder = 4))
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

        # STRidge γ > 0 shrinks norm strictly.
        a_hg0 = parameters(identify(wd_ho,
            HamiltonianSINDy(λ = T(0.05), polyorder = 2, nloops = 0, γ = zero(T))))
        a_hg4 = parameters(identify(wd_ho,
            HamiltonianSINDy(λ = T(0.05), polyorder = 2, nloops = 0, γ = T(4.0))))
        @test eltype(a_hg4) === T
        @test norm(a_hg4) < norm(a_hg0)

        # LinearConstraints: fixed, exclude, exchange symmetry, below-threshold protection.
        tol_c = 64 * eps(T)
        res_hfix = identify(wd_ho, HamiltonianSINDy(λ = T(0.05), polyorder = 2);
            constraints = fixed(5, 5 => T(0.5)))
        @test eltype(parameters(res_hfix)) === T
        @test isapprox(parameters(res_hfix)[5], T(0.5); atol = tol_c)

        res_hexc = identify(wd_ho, HamiltonianSINDy(λ = T(0.05), polyorder = 2);
            constraints = exclude(5, 1, 2))
        @test eltype(parameters(res_hexc)) === T
        @test parameters(res_hexc)[1] == zero(T) && parameters(res_hexc)[2] == zero(T)

        C_sym = T[0 0 1 0 -1]
        d_sym = T[0]
        res_hsym = identify(wd_ho, HamiltonianSINDy(λ = T(0.05), polyorder = 2);
            constraints = LinearConstraints(C_sym, d_sym))
        a_hsym = parameters(res_hsym)
        @test eltype(a_hsym) === T
        @test norm(C_sym * a_hsym - d_sym) ≤ tol_c * (1 + norm(d_sym))

        res_hprot = identify(wd_ho, HamiltonianSINDy(λ = T(0.05), polyorder = 2);
            constraints = fixed(5, 1 => T(0.01)))
        @test isapprox(parameters(res_hprot)[1], T(0.01); atol = tol_c)

        # Non-concrete Matrix{Real} / Vector{Real} WeakData.
        res_hr = identify(WeakData(Vector{Real}(T.(t_ho64)), Matrix{Real}(T.(X_ho64))),
            HamiltonianSINDy(λ = T(0.05), polyorder = 2))
        @test eltype(parameters(res_hr)) === T
        @test isapprox(parameters(res_hr), T[0, 0, 0.5, 0, 0.5]; atol = atol_u)

        # HODEProblem round-trip from Weak HamiltonianSINDy result.
        prob_rt = HODEProblem(res_nl, (zero(T), T(1.0)), T(0.01), T[0.8], T[0.0])
        sol_rt = integrate(prob_rt, ImplicitMidpoint())
        @test all(n -> all(isfinite, sol_rt.q[n]) && all(isfinite, sol_rt.p[n]),
            eachindex(sol_rt.q))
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

    # WeakData(::GeometricSolution) for both ODE and partitioned HODE solutions
    # (including non-uniformly perturbed times, unlike TrajectoryData).
    sol_ode = integrate(odeproblem(), Gauss(2))
    wd_ode = WeakData(sol_ode)
    @test wd_ode isa WeakData
    @test nsamples(wd_ode) == length(eachindex(sol_ode.t))
    @test statedimension(wd_ode) == 2
    res_ode = identify(wd_ode, SINDy(CompoundBasis(polyorder = 2); λ = 0.05))
    @test res_ode isa SINDyResult
    @test all(isfinite, parameters(res_ode))

    prob_hode = hodeproblem(; timespan = (0.0, 10.0), timestep = 0.02)
    sol_hode = integrate(prob_hode, ImplicitMidpoint())
    wd_hode = WeakData(sol_hode)
    @test wd_hode isa WeakData
    @test nsamples(wd_hode) == length(eachindex(sol_hode.t))
    @test statedimension(wd_hode) == 2   # z = (q, p)
    res_hode = identify(wd_hode, HamiltonianSINDy(λ = 0.05, polyorder = 2))
    a_hode = parameters(res_hode)
    k_ref = parameters(prob_hode).k
    @test nterms(res_hode) == 2
    @test isapprox(a_hode[3], k_ref / 2; atol = 1e-3)
    @test isapprox(a_hode[5], 0.5; atol = 1e-3)

    # Non-uniform GeometricSolution grid is accepted by WeakData(::GeometricSolution).
    sol_nu = deepcopy(sol_hode)
    dt_h = sol_nu.t[1] - sol_nu.t[0]
    sol_nu.t[2] += 0.25 * dt_h
    wd_nu_sol = WeakData(sol_nu)
    @test wd_nu_sol isa WeakData
    @test nsamples(wd_nu_sol) == length(eachindex(sol_nu.t))
    @test statedimension(wd_nu_sol) == 2
end
