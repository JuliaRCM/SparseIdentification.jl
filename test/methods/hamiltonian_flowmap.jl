using GeometricBase: interface_violations
using GeometricSolvers: GeometricSolvers, Anderson, Backtracking, Bisection, Broyden,
                        CholeskyFactorization, DogLeg, Fallback, GMRES, GaussNewton,
                        KroneckerFactorization, LDLTFactorization, LUFactorization,
                        LeastSquaresProblem, LeftPreconditioned, LevenbergMarquardt,
                        Newton, Options, Picard, QRFactorization, SVDFactorization,
                        Static, StrongWolfe, TF32, UMFPACKFactorization, init
using LinearAlgebra
using Random
using SparseIdentification
using Test

include(joinpath(@__DIR__, "..", "helpers", "allocations.jl"))
include(joinpath(@__DIR__, "..", "helpers", "hamiltonian.jl"))

# ── Converged symplectic flow-map steppers (ImplicitMidpointStep, Gauss2Step) ────────────────

@testset "Flow-map stepper types, concrete fields, and validation guards" begin
    for ST in (ImplicitMidpointStep, Gauss2Step)
        s_def = ST()
        @test s_def isa AbstractFlowMapStepper
        @test s_def.nsubsteps === 1
        @test s_def.abstol === 1e-12
        @test s_def.maxiter === 50
        @test s_def.solver == Newton()
        @test all(isconcretetype, fieldtypes(typeof(s_def)))

        # Valid solvers: Picard (with line-search globalizations) and Newton with dense general factorisations.
        for slv in (Picard(), Picard(; damping = 0.8),
            Picard(; globalization = Static()),
            Picard(; globalization = Backtracking()),
            Picard(; globalization = Bisection()),
            Picard(; globalization = StrongWolfe()),
            Newton(),
            Newton(; linsolve = LUFactorization()),
            Newton(; linsolve = QRFactorization()),
            Newton(; linsolve = SVDFactorization()),
            Newton(; linsolve = LUFactorization(Float32)),
            Newton(; linsolve = LUFactorization(Float64)),
            Newton(; linsolve = QRFactorization(Float32)),
            Newton(; linsolve = QRFactorization(Float64)),
            Newton(; linsolve = SVDFactorization(Float32)),
            Newton(; linsolve = SVDFactorization(Float64)),
            GaussNewton())
            s_ok = ST(; nsubsteps = 3, abstol = 1.0f-6, maxiter = 25, solver = slv)
            @test s_ok.nsubsteps === 3
            @test s_ok.abstol === 1.0f-6
            @test s_ok.maxiter === 25
            @test s_ok.solver == slv
            @test all(isconcretetype, fieldtypes(typeof(s_ok)))
        end

        # Hostile positive finite abstol values in Float32 and Float64.
        for T in (Float32, Float64)
            for good_tol in (nextfloat(zero(T)), floatmin(T), eps(T), one(T),
                floatmax(T) / T(2), floatmax(T))
                @test ST(; abstol = good_tol).abstol === good_tol
            end
            for bad_tol in (zero(T), -zero(T), -T(1e-6), T(NaN), T(Inf), -T(Inf))
                @test_throws r"^ArgumentError: abstol must be finite and > 0, got " ST(;
                    abstol = bad_tol)
            end
        end
        for bad_tol in (false, true, :bad, 1.0 + 0.0im,
            -(big(10)^400), -(big(10)^400 // 1), -big"1e400")
            err = try
                ST(; abstol = bad_tol)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            msg = sprint(showerror, err)
            @test occursin(r"^ArgumentError: abstol must be finite and > 0, got ", msg)
            @test length(msg) < 200
        end

        # Invalid nsubsteps and maxiter.
        for bad_n in (0, -1, -10)
            @test_throws r"^ArgumentError: nsubsteps must be ≥ 1, got " ST(;
                nsubsteps = bad_n)
            @test_throws r"^ArgumentError: maxiter must be ≥ 1, got " ST(;
                maxiter = bad_n)
        end

        # Invalid nonlinear solvers rejected at construction with concise messages (< 200 chars).
        bad_solvers = (
            Anderson(),
            Broyden(),
            Fallback(Picard(), Newton()),
            LeftPreconditioned(Picard(), Newton()),
            Picard(; globalization = LevenbergMarquardt()),
            Picard(; globalization = DogLeg()),
            Newton(; linsolve = GMRES()),
            Newton(; linsolve = UMFPACKFactorization()),
            Newton(; linsolve = KroneckerFactorization()),
            Newton(; linsolve = CholeskyFactorization()),
            Newton(; linsolve = LDLTFactorization()),
            Newton(; linsolve = LUFactorization(TF32())),
            Newton(; linsolve = LUFactorization(Float16)),
            Newton(; linsolve = LUFactorization(BigFloat)),
            Newton(; linsolve = QRFactorization(Float16)),
            Newton(; linsolve = QRFactorization(BigFloat)),
            Newton(; linsolve = SVDFactorization(Float16)),
            Newton(; linsolve = SVDFactorization(BigFloat)),
            :bad,
            42,
            JuliaLeastSquare()
        )
        for bad_slv in bad_solvers
            err = try
                ST(; solver = bad_slv)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            msg = sprint(showerror, err)
            @test occursin(
                r"^ArgumentError: stepper solver must be Picard or Newton with a dense general factorisation",
                msg)
            @test length(msg) < 200
        end

        # Direct `_stepper_options` tolerances (including scale-aware `k_scale`) and
        # overflowing `abstol` guard in working precision R.
        opts64 = SparseIdentification._stepper_options(
            ST(; abstol = 1e-12, maxiter = 37), Float64)
        @test opts64.f_abstol === 1e-12
        @test opts64.f_reltol === 1e-12
        @test opts64.x_abstol === 0.0
        @test opts64.x_reltol === 0.0
        @test opts64.max_iterations == 37

        opts32_floor = SparseIdentification._stepper_options(
            ST(; abstol = 1e-12, maxiter = 37), Float32)
        @test opts32_floor.f_abstol === 16.0f0 * eps(Float32)
        @test opts32_floor.f_reltol === 16.0f0 * eps(Float32)
        @test opts32_floor.x_abstol === 0.0f0
        @test opts32_floor.x_reltol === 0.0f0
        @test opts32_floor.max_iterations == 37

        opts32_large = SparseIdentification._stepper_options(
            ST(; abstol = 1e-12, maxiter = 37), Float32, 100.0f0)
        @test opts32_large.f_abstol === (16.0f0 * eps(Float32)) * 100.0f0
        @test opts32_large.f_reltol === 16.0f0 * eps(Float32)

        opts32_small = SparseIdentification._stepper_options(
            ST(; abstol = 1e-12, maxiter = 37), Float32, 1.0f-6)
        @test opts32_small.f_abstol === (16.0f0 * eps(Float32)) * 1.0f-6
        @test opts32_small.f_reltol === 16.0f0 * eps(Float32)

        opts32_inf = SparseIdentification._stepper_options(
            ST(; abstol = 1e-12, maxiter = 37), Float32, Inf32)
        @test opts32_inf.f_abstol === 16.0f0 * eps(Float32)

        opts32_hi = SparseIdentification._stepper_options(
            ST(; abstol = 1e-3, maxiter = 20), Float32)
        @test opts32_hi.f_abstol === Float32(1e-3)
        @test opts32_hi.f_reltol === Float32(1e-3)
        @test opts32_hi.x_abstol === 0.0f0
        @test opts32_hi.x_reltol === 0.0f0
        @test opts32_hi.max_iterations == 20

        @test_throws r"^ArgumentError: stepper abstol 1\.0e300 overflows working precision Float32$" SparseIdentification._stepper_options(
            ST(; abstol = 1e300), Float32)
        for big_tol in (big"1e400", big(10)^400, big(10)^400 // 1, big(10)^400 // 3)
            err = try
                SparseIdentification._stepper_options(ST(; abstol = big_tol), Float64)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            msg = sprint(showerror, err)
            @test occursin(
                r"^ArgumentError: stepper abstol .* overflows working precision Float64$",
                msg)
            @test length(msg) < 200
        end
        @test_throws r"^ArgumentError: stepper abstol 1\.0e300 overflows working precision Float32$" identify(
            TrajectoryData([Float32[1.0, -0.5]], [Float32[0.95, -0.6]], 0.1f0),
            HamiltonianSINDy(; λ = 0.05f0, integrator_timestep = 0.1f0, polyorder = 2,
                stepper = ST(; abstol = 1e300)))

        # `refactorize = true` refreshes a reused Newton factor across changed parameters.
        hf_ho_rf = hamiltonian_functions(hamiltonian_basis(polyorder = 2), 1)
        st_rf = ST(; maxiter = 1, abstol = 1e-12, solver = Newton(; reuse = 5, keep_factor = true))
        flow_rf! = SparseIdentification._flow_map_residual(
            st_rf, hf_ho_rf.ż, [Float64[1.0, -0.5]], [Float64[1.0, -0.5]], 0.2, 5, Float64)
        r_rf1 = zeros(2)
        r_rf2 = zeros(2)
        flow_rf!(r_rf1, [0.0, 0.0, 0.5, 0.0, 0.5])
        flow_rf!(r_rf2, [0.0, 0.0, 5.0, 0.0, 5.0])
        @test all(isfinite, r_rf1)
        @test all(isfinite, r_rf2)

        # Concrete fields on HamiltonianSINDy carrying the stepper.
        m_st = HamiltonianSINDy(; polyorder = 2, stepper = s_def)
        @test all(isconcretetype, fieldtypes(typeof(m_st)))
        @test isempty(interface_violations(m_st))
    end
end

@testset "Flow-map damped Picard convergence across state scales (Float32 and Float64)" begin
    hf_ho = hamiltonian_functions(hamiltonian_basis(polyorder = 2), 1)
    rng = MersenneTwister(8701)

    for T in (Float32, Float64)
        a_ho = T[0, 0, 0.5, 0, 0.5]
        for ST in (ImplicitMidpointStep, Gauss2Step), ω in (0.5, 0.25),
            (sc, Δt) in ((T(100), T(0.1)), (T(100), T(0.01)), (T(1e-6), T(0.1)))
            x0 = T[sc, -T(0.5) * sc]
            half_h = Δt / T(2)
            denom = one(T) + half_h^2
            y_mid = T[((one(T) - half_h ^ 2) * x0[1] + Δt * x0[2]) / denom,
                (-Δt * x0[1] + (one(T) - half_h ^ 2) * x0[2]) / denom]
            c_re = one(T) - Δt^2 / T(12)
            c_im = Δt / T(2)
            dg2 = c_re^2 + c_im^2
            y_g2 = T[((c_re ^ 2 - c_im ^ 2) * x0[1] + T(2) * c_re * c_im * x0[2]) / dg2,
                (-T(2) * c_re * c_im * x0[1] + (c_re ^ 2 - c_im ^ 2) * x0[2]) / dg2]
            y0 = ST === ImplicitMidpointStep ? y_mid : y_g2

            st = ST(; solver = Picard(; damping = ω), abstol = 1e-12, maxiter = 100)
            flow! = SparseIdentification._flow_map_residual(
                st, hf_ho.ż, [x0], [y0], Δt, hf_ho.nparam, T)
            r = zeros(T, 2)
            flow!(r, a_ho)
            @test all(isfinite, r)
            @test norm(r) / (Δt * norm(x0)) < (T === Float32 ? 1.0f-4 : 1e-5)
        end
    end

    # End-to-end Float32 identification at ‖x₀‖ ≈ 100 with damped Picard converges accurately.
    Δt32 = 0.1f0
    h32 = Δt32 / 2.0f0
    den32 = 1.0f0 + h32^2
    xs100 = [Float32.(100.0 .* randn(rng, 2)) for _ in 1:40]
    ys100 = [Float32[((1.0f0 - h32 ^ 2) * z[1] + Δt32 * z[2]) / den32,
                 (-Δt32 * z[1] + (1.0f0 - h32 ^ 2) * z[2]) / den32] for z in xs100]
    st_dp = ImplicitMidpointStep(; solver = Picard(; damping = 0.5), abstol = 1e-12,
        maxiter = 100)
    res100 = identify(TrajectoryData(xs100, ys100, Δt32),
        HamiltonianSINDy(; λ = 0.05f0, integrator_timestep = Δt32, polyorder = 2,
            stepper = st_dp))
    a100 = parameters(res100)
    @test eltype(a100) === Float32
    @test nterms(res100) == 2
    @test all(iszero, a100[[1, 2, 4]])
    @test isapprox(a100[3], 0.5f0; atol = 1.0f-3)
    @test isapprox(a100[5], 0.5f0; atol = 1.0f-3)

    # Too-small maxiter at ‖x₀‖ ≈ 100 with damped Picard still fails cleanly (returns NaN).
    st_dp_fail = ImplicitMidpointStep(; solver = Picard(; damping = 0.5), abstol = 1e-12,
        maxiter = 5)
    flow_fail! = SparseIdentification._flow_map_residual(
        st_dp_fail, hf_ho.ż, [Float32[100.0, -50.0]], [Float32[100.0, -50.0]], Δt32,
        hf_ho.nparam, Float32)
    r_fail = zeros(Float32, 2)
    flow_fail!(r_fail, Float32[0, 0, 0.5, 0, 0.5])
    @test all(isnan, r_fail)
end

@testset "Flow-map modified-Hamiltonian bias scaling (O(Δt²) vs O(Δt⁴)) and nsubsteps" begin
    rng = MersenneTwister(6101)
    x64 = [randn(rng, 2) for _ in 1:60]
    dts = (0.4, 0.2, 0.1)

    err_mid = Float64[]
    err_g2 = Float64[]
    for Δt in dts
        R_rot = [cos(Δt) sin(Δt); -sin(Δt) cos(Δt)]
        y64 = [R_rot * z for z in x64]
        td = TrajectoryData(x64, y64, Δt)

        res_m = identify(td,
            HamiltonianSINDy(; λ = 0.05, integrator_timestep = Δt, polyorder = 2,
                stepper = ImplicitMidpointStep()))
        res_g = identify(td,
            HamiltonianSINDy(; λ = 0.05, integrator_timestep = Δt, polyorder = 2,
                stepper = Gauss2Step()))
        am = parameters(res_m)
        ag = parameters(res_g)

        @test eltype(am) === Float64
        @test eltype(ag) === Float64
        @test nterms(res_m) == 2 && all(iszero, am[[1, 2, 4]])
        @test nterms(res_g) == 2 && all(iszero, ag[[1, 2, 4]])

        push!(err_mid, 0.5 * (abs(am[3] - 0.5) + abs(am[5] - 0.5)))
        push!(err_g2, 0.5 * (abs(ag[3] - 0.5) + abs(ag[5] - 0.5)))
    end

    # ImplicitMidpointStep: empirical order ≈ 2 and analytic bias ≈ Δt² / 24.
    p_mid_1 = log2(err_mid[1] / err_mid[2])
    p_mid_2 = log2(err_mid[2] / err_mid[3])
    @test 1.8 ≤ p_mid_1 ≤ 2.2
    @test 1.8 ≤ p_mid_2 ≤ 2.2
    @test isapprox(err_mid[3], dts[3]^2 / 24; rtol = 0.05)

    # Gauss2Step: empirical order ≈ 4 and analytic bias ≈ Δt⁴ / 1440.
    p_g2_1 = log2(err_g2[1] / err_g2[2])
    p_g2_2 = log2(err_g2[2] / err_g2[3])
    @test 3.8 ≤ p_g2_1 ≤ 4.2
    @test 3.8 ≤ p_g2_2 ≤ 4.2
    @test isapprox(err_g2[3], dts[3]^4 / 1440; rtol = 0.05)
    @test err_g2[2] < 1e-2 * err_mid[2]

    # Substepping (`nsubsteps = 2` vs `nsubsteps = 1`) reduces bias by 2^p.
    Δt_sub = 0.4
    R_sub = [cos(Δt_sub) sin(Δt_sub); -sin(Δt_sub) cos(Δt_sub)]
    td_sub = TrajectoryData(x64, [R_sub * z for z in x64], Δt_sub)
    am_sub2 = parameters(identify(td_sub,
        HamiltonianSINDy(; λ = 0.05, integrator_timestep = Δt_sub, polyorder = 2,
            stepper = ImplicitMidpointStep(; nsubsteps = 2))))
    ag_sub2 = parameters(identify(td_sub,
        HamiltonianSINDy(; λ = 0.05, integrator_timestep = Δt_sub, polyorder = 2,
            stepper = Gauss2Step(; nsubsteps = 2))))
    err_mid_sub2 = 0.5 * (abs(am_sub2[3] - 0.5) + abs(am_sub2[5] - 0.5))
    err_g2_sub2 = 0.5 * (abs(ag_sub2[3] - 0.5) + abs(ag_sub2[5] - 0.5))
    @test 1.8 ≤ log2(err_mid[1] / err_mid_sub2) ≤ 2.2
    @test 3.8 ≤ log2(err_g2[1] / err_g2_sub2) ≤ 4.2

    # Substepping (`nsubsteps = 2` vs `nsubsteps = 1`) also reduces bias in Float32.
    Δt32_sub = 1.0f0
    x32_sub = [Float32.(z) for z in x64]
    R32_sub = Float32[cos(1.0) sin(1.0); -sin(1.0) cos(1.0)]
    td32_sub = TrajectoryData(x32_sub, [R32_sub * z for z in x32_sub], Δt32_sub)
    am32_1 = parameters(identify(td32_sub,
        HamiltonianSINDy(; λ = 0.05f0, integrator_timestep = Δt32_sub, polyorder = 2,
            stepper = ImplicitMidpointStep(; nsubsteps = 1))))
    am32_2 = parameters(identify(td32_sub,
        HamiltonianSINDy(; λ = 0.05f0, integrator_timestep = Δt32_sub, polyorder = 2,
            stepper = ImplicitMidpointStep(; nsubsteps = 2))))
    ag32_1 = parameters(identify(td32_sub,
        HamiltonianSINDy(; λ = 0.05f0, integrator_timestep = Δt32_sub, polyorder = 2,
            stepper = Gauss2Step(; nsubsteps = 1))))
    ag32_2 = parameters(identify(td32_sub,
        HamiltonianSINDy(; λ = 0.05f0, integrator_timestep = Δt32_sub, polyorder = 2,
            stepper = Gauss2Step(; nsubsteps = 2))))
    @test eltype(am32_2) === Float32 && eltype(ag32_2) === Float32
    err32_m1 = 0.5f0 * (abs(am32_1[3] - 0.5f0) + abs(am32_1[5] - 0.5f0))
    err32_m2 = 0.5f0 * (abs(am32_2[3] - 0.5f0) + abs(am32_2[5] - 0.5f0))
    err32_g1 = 0.5f0 * (abs(ag32_1[3] - 0.5f0) + abs(ag32_1[5] - 0.5f0))
    err32_g2 = 0.5f0 * (abs(ag32_2[3] - 0.5f0) + abs(ag32_2[5] - 0.5f0))
    @test 1.8f0 ≤ log2(err32_m1 / err32_m2) ≤ 2.3f0
    @test 3.5f0 ≤ log2(err32_g1 / err32_g2) ≤ 4.5f0

    # High-precision inner convergence check for `f_reltol = tol_eff`:
    # At scale ‖z‖ ≈ 10 and Δt = 0.25 with `Picard()`, default `f_reltol = √eps(Float64) ≈ 1.5e-8`
    # terminates early with residual > 1e-8, whereas `f_reltol = 1e-12` reaches < 1e-10.
    hf_ho = hamiltonian_functions(hamiltonian_basis(polyorder = 2), 1)
    Δt_hp = 0.25
    x_hp = [10.0 .* z for z in x64[1:10]]
    h_hp = Δt_hp / 2
    denom_mid_hp = 1 + h_hp^2
    y_mid_hp = [[((1 - h_hp^2) * z[1] + Δt_hp * z[2]) / denom_mid_hp,
                    (-Δt_hp * z[1] + (1 - h_hp^2) * z[2]) / denom_mid_hp] for z in x_hp]
    # Exact Gauss2 rotation matrix for harmonic oscillator: R(iΔt) = (1 + iΔt/2 - Δt²/12)/(1 - iΔt/2 - Δt²/12)
    c_re = 1 - Δt_hp^2 / 12
    c_im = Δt_hp / 2
    d_g2 = c_re^2 + c_im^2
    g2_cos = (c_re^2 - c_im^2) / d_g2
    g2_sin = (2 * c_re * c_im) / d_g2
    R_g2_hp = [g2_cos g2_sin; -g2_sin g2_cos]
    y_g2_hp = [R_g2_hp * z for z in x_hp]
    a_ho = [0.0, 0.0, 0.5, 0.0, 0.5]

    for (st_hp, y_hp) in (
        (
        ImplicitMidpointStep(; solver = Picard(), abstol = 1e-12, maxiter = 100), y_mid_hp),
        (Gauss2Step(; solver = Picard(), abstol = 1e-12, maxiter = 100), y_g2_hp))
        f_hp! = SparseIdentification._flow_map_residual(
            st_hp, hf_ho.ż, x_hp, y_hp, Δt_hp, hf_ho.nparam, Float64)
        r_hp = Vector{Float64}(undef, length(x_hp) * 2)
        f_hp!(r_hp, a_ho)
        @test norm(r_hp) < 1e-10
    end
end

@testset "Flow-map solve_implicit parameter Jacobian vs central finite differences" begin
    rng = MersenneTwister(6201)

    function _check_jac_vs_fd(stepper, hfuns, xs, ys, Δt, a)
        m = length(xs) * statedimension(hfuns)
        flow! = SparseIdentification._flow_map_residual(
            stepper, hfuns.ż, xs, ys, Δt, hfuns.nparam, Float64)
        ls_prob = LeastSquaresProblem((r, p, _) -> flow!(r, p), m)
        s = init(ls_prob, a, GaussNewton())
        J_ad = GeometricSolvers.jacobian!!(
            similar(s.state.J), s.state.jacprep, ls_prob, a, nothing)
        J_fd = Matrix{Float64}(undef, m, length(a))
        rp = Vector{Float64}(undef, m)
        rm = Vector{Float64}(undef, m)
        ap = copy(a)
        am = copy(a)
        for k in eachindex(a)
            δ = cbrt(eps(Float64)) * max(1.0, abs(a[k]))
            copyto!(ap, a)
            copyto!(am, a)
            ap[k] += δ
            am[k] -= δ
            flow!(rp, ap)
            flow!(rm, am)
            J_fd[:, k] .= (rp .- rm) ./ (2 * δ)
        end
        @test all(isfinite, J_ad)
        @test maximum(abs, J_ad .- J_fd) < 1e-7
    end

    # Nonlinear quartic oscillator H = 0.5 q² + 0.5 p² + 0.25 q⁴ (state-dependent Jacobian).
    hf_nl = hamiltonian_functions(hamiltonian_basis(polyorder = 4), 1)
    xs_nl = [randn(rng, 2) for _ in 1:8]
    ys_nl = [x .+ 0.1 .* [x[2], -x[1] - x[1]^3] for x in xs_nl]
    a_nl = zeros(hf_nl.nparam)
    a_nl[1] = 0.05
    a_nl[3] = 0.65
    a_nl[5] = 0.45
    a_nl[10] = 0.25
    a_nl[12] = 0.03

    for st in (
        ImplicitMidpointStep(; solver = Newton()),
        ImplicitMidpointStep(; solver = Picard()),
        ImplicitMidpointStep(; nsubsteps = 2, solver = Newton()),
        Gauss2Step(; solver = Newton()),
        Gauss2Step(; solver = Picard()),
        Gauss2Step(; nsubsteps = 2, solver = Newton()))
        _check_jac_vs_fd(st, hf_nl, xs_nl, ys_nl, 0.1, a_nl)
    end

    # Noncanonical graded-field charged particle (PoissonStructure).
    ps_cp = PoissonStructure(z -> _charged_particle_B(z, 1.0, 0.5))
    hf_cp = hamiltonian_functions(hamiltonian_basis(polyorder = 2), 4; structure = ps_cp)
    xs_cp = [randn(rng, 4) for _ in 1:6]
    ys_cp = [z .+ 0.05 .* _charged_particle_rhs(z, 0.5, 1.0, 0.5) for z in xs_cp]
    a_cp = zeros(hf_cp.nparam)
    a_cp[1] = -0.5
    a_cp[12] = 0.5
    a_cp[14] = 0.5
    for st in (ImplicitMidpointStep(), Gauss2Step(), Gauss2Step(; nsubsteps = 2))
        _check_jac_vs_fd(st, hf_cp, xs_cp, ys_cp, 0.05, a_cp)
    end
end

@testset "Flow-map non-converged inner solve returns NaN and fails cleanly" begin
    rng = MersenneTwister(6301)
    hf_nl = hamiltonian_functions(hamiltonian_basis(polyorder = 4), 1)
    Δt = 0.3
    xs = [[1.2 + 0.2 * randn(rng), 0.8 + 0.2 * randn(rng)] for _ in 1:12]
    ys = [x .+ Δt .* [x[2], -x[1] - x[1]^3] for x in xs]
    a = zeros(hf_nl.nparam)
    a[3] = 0.5
    a[5] = 0.5
    a[10] = 0.25
    m = length(xs) * 2

    # With `maxiter = 1` and `Picard()`, the nonlinear inner solve cannot reach `1e-12`.
    for ST in (ImplicitMidpointStep, Gauss2Step)
        st_nc = ST(; maxiter = 1, abstol = 1e-12, solver = Picard())
        flow! = SparseIdentification._flow_map_residual(
            st_nc, hf_nl.ż, xs, ys, Δt, hf_nl.nparam, Float64)
        r = zeros(m)
        flow!(r, a)
        @test all(isnan, r)

        # Dual path (via LeastSquaresProblem AD) fills both primal values and partials with NaN
        # on inner non-convergence (since `solve_implicit` alone leaves primal values finite).
        ls_prob = LeastSquaresProblem((res, p, _) -> flow!(res, p), m)
        s = init(ls_prob, a, GaussNewton())
        J = GeometricSolvers.jacobian!!(
            similar(s.state.J), s.state.jacprep, ls_prob, a, nothing)
        @test all(isnan, J)
        @test all(isnan, s.state.jacprep.rdual)

        # `identify` rejects the unconverged inner solve cleanly via NonlinearLeastSquaresSolver:
        # unconstrained rejects NaN trial steps and fails to converge; starting at a constrained
        # non-converging point triggers `code = NONFINITE` immediately.
        @test_throws r"^NonlinearLeastSquaresSolver did not converge: code = (STALLED|NONFINITE)" identify(
            TrajectoryData(xs, ys, Δt),
            HamiltonianSINDy(; λ = 0.05, integrator_timestep = Δt, polyorder = 4,
                nloops = 0, stepper = st_nc))
        @test_throws r"^NonlinearLeastSquaresSolver did not converge: code = NONFINITE" identify(
            TrajectoryData(xs, ys, Δt),
            HamiltonianSINDy(; λ = 0.05, integrator_timestep = Δt, polyorder = 4,
                nloops = 0, stepper = st_nc);
            constraints = fixed(hf_nl.nparam, 3 => 0.5, 5 => 0.5, 10 => 0.25))
    end

    # Stage `DomainError` (e.g. Newton trial stepping outside a PoissonStructure domain) fills
    # primal and dual residuals with NaN and scores +Inf in `pareto_sweep`, while non-DomainError
    # exceptions still propagate on both paths.
    B_sqrt_num(z) = z[1] > -Inf ? [0.0 sqrt(z[1]); -sqrt(z[1]) 0.0] : [0.0 0.0; 0.0 0.0]
    hf_sqrt = hamiltonian_functions(
        hamiltonian_basis(polyorder = 1), 2; structure = PoissonStructure(B_sqrt_num))
    for (st_de, Δt_de, a_de) in (
        (ImplicitMidpointStep(), 10.0, [0.0, 1.0]),
        (Gauss2Step(), 100.0, [0.0, -10.0])
    )
        flow_de! = SparseIdentification._flow_map_residual(
            st_de, hf_sqrt.ż, [[1.0, 0.0]], [[36.0, 0.0]], Δt_de, hf_sqrt.nparam, Float64)
        r_de = zeros(2)
        flow_de!(r_de, a_de)
        @test all(isnan, r_de)

        ls_de = LeastSquaresProblem((res, p, _) -> flow_de!(res, p), 2)
        s_de = init(ls_de, a_de, GaussNewton())
        J_de = GeometricSolvers.jacobian!!(
            similar(s_de.state.J), s_de.state.jacprep, ls_de, a_de, nothing)
        @test all(isnan, J_de)
        @test all(isnan, s_de.state.jacprep.rdual)
    end

    td_de_train = TrajectoryData(
        [[1.0, 0.0], [2.0, 0.0], [4.0, 0.0]], [[1.1, 0.0], [2.14, 0.0], [4.2, 0.0]], 0.1)
    td_de_val = TrajectoryData([[1.0, 0.0]], [[36.0, 0.0]], 10.0)
    psr_de = pareto_sweep(td_de_train,
        HamiltonianSINDy(;
            polyorder = 1, structure = PoissonStructure(B_sqrt_num),
            λ = 0.0, integrator_timestep = 0.1),
        [0.0]; criterion = :bic, validation = td_de_val)
    @test isinf(psr_de.losses[1]) && psr_de.losses[1] > 0
    @test isinf(psr_de.scores[1]) && psr_de.scores[1] > 0

    B_argerr(z) = z[1] > -Inf ? throw(ArgumentError("non-domain stage failure")) :
                  [0.0 0.0; 0.0 0.0]
    hf_argerr = hamiltonian_functions(
        hamiltonian_basis(polyorder = 1), 2; structure = PoissonStructure(B_argerr))
    flow_argerr! = SparseIdentification._flow_map_residual(
        ImplicitMidpointStep(), hf_argerr.ż, [[1.0, 0.0]], [[1.0, 0.0]],
        0.1, hf_argerr.nparam, Float64)
    @test_throws r"^ArgumentError: non-domain stage failure$" flow_argerr!(
        zeros(2), [0.0, 1.0])
    ls_argerr = LeastSquaresProblem((res, p, _) -> flow_argerr!(res, p), 2)
    s_argerr = init(ls_argerr, [0.0, 1.0], GaussNewton())
    @test_throws r"^ArgumentError: non-domain stage failure$" GeometricSolvers.jacobian!!(
        similar(s_argerr.state.J), s_argerr.state.jacprep, ls_argerr, [0.0, 1.0], nothing)
end

@testset "Flow-map extreme-scale guards (Gauss2Step half-floatmax and column norms)" begin
    # Gauss2Step must not overflow `k₁ + k₂` before multiplying by `half_h` near `floatmax(T) / 2`.
    hf_ho = hamiltonian_functions(hamiltonian_basis(polyorder = 2), 1)
    for T in (Float32, Float64)
        sc = floatmax(T) / T(2)
        xs = [T[sc, -sc]]
        ys = [T[sc, -sc]]
        Δt = T(0.01)
        a = T[0, 0, 0.5, 0, 0.5]

        f_mid! = SparseIdentification._flow_map_residual(
            ImplicitMidpointStep(), hf_ho.ż, xs, ys, Δt, hf_ho.nparam, T)
        f_g2! = SparseIdentification._flow_map_residual(
            Gauss2Step(), hf_ho.ż, xs, ys, Δt, hf_ho.nparam, T)
        rm = zeros(T, 2)
        rg = zeros(T, 2)
        f_mid!(rm, a)
        f_g2!(rg, a)
        @test all(isfinite, rm)
        @test all(isfinite, rg)
        @test isapprox(rg, rm; rtol = T(1e-3))
    end

    # Overflow- and underflow-safe `1 / √N`-scaled column norms (`_scaled_col_norm!`).
    for (T, big_val) in ((Float32, 2.0f38), (Float64, floatmax(Float64) / 2))
        inv_sqrt_N = inv(sqrt(T(100)))
        for val in (big_val, floatmin(T), nextfloat(zero(T)))
            sk = SparseIdentification._scaled_col_norm!(fill(val, 100), inv_sqrt_N)
            @test isfinite(sk)
            @test isapprox(sk, val; rtol = 8 * eps(T))
        end
        @test SparseIdentification._scaled_col_norm!(zeros(T, 100), inv_sqrt_N) === zero(T)
        @test !isfinite(SparseIdentification._scaled_col_norm!(
            T[one(T), T(Inf)], inv_sqrt_N))
        @test !isfinite(SparseIdentification._scaled_col_norm!(
            T[one(T), T(NaN)], inv_sqrt_N))
        @test !isfinite(SparseIdentification._scaled_col_norm!(
            T[zero(T), T(NaN)], inv_sqrt_N))

        # Complex entries near `floatmax(T)` must not overflow `hypot` before `1 / √N` scaling.
        c_big = Complex{T}(T(0.8) * floatmax(T), T(0.8) * floatmax(T))
        c_col = vcat([c_big], zeros(Complex{T}, 99))
        sk_c = SparseIdentification._scaled_col_norm!(c_col, inv_sqrt_N)
        @test isfinite(sk_c)
        @test isapprox(sk_c, T(0.8) * floatmax(T) * (inv_sqrt_N * sqrt(T(2)));
            rtol = 8 * eps(T))

        # Full complex vectors at `0.7 * floatmax(T)` (scaled norm `0.7 √2 floatmax < floatmax`)
        # and at `(floatmax, floatmax)` with `inv(sqrt(200))` stay finite without secondary
        # norm overflow, while `(floatmax, floatmax)` with `inv(sqrt(100))` genuinely exceeds
        # `floatmax(T)` (`√2 * floatmax`) and returns `Inf`.
        sk_c_full = SparseIdentification._scaled_col_norm!(
            fill(Complex{T}(T(0.7) * floatmax(T), T(0.7) * floatmax(T)), 100), inv_sqrt_N)
        @test isfinite(sk_c_full)
        @test isapprox(sk_c_full, T(0.7) * sqrt(T(2)) * floatmax(T); rtol = 8 * eps(T))

        sk_c_exact = SparseIdentification._scaled_col_norm!(
            fill(Complex{T}(floatmax(T), floatmax(T)), 100), inv(sqrt(T(200))))
        @test isfinite(sk_c_exact)
        @test isapprox(sk_c_exact, floatmax(T); rtol = 8 * eps(T))

        sk_c_over = SparseIdentification._scaled_col_norm!(
            fill(Complex{T}(floatmax(T), floatmax(T)), 100), inv_sqrt_N)
        @test isinf(sk_c_over) && sk_c_over > zero(T)
        @test SparseIdentification._scaled_col_norm!(zeros(Complex{T}, 100), inv_sqrt_N) ===
              zero(T)
        @test !isfinite(SparseIdentification._scaled_col_norm!(
            Complex{T}[Complex{T}(T(NaN), one(T)), zero(Complex{T})], inv_sqrt_N))
        @test !isfinite(SparseIdentification._scaled_col_norm!(
            Complex{T}[Complex{T}(one(T), T(Inf)), zero(Complex{T})], inv_sqrt_N))
        @test !isfinite(SparseIdentification._scaled_col_norm!(
            Complex{T}[Complex{T}(T(Inf), T(NaN)), zero(Complex{T})], inv_sqrt_N))
    end

    # End-to-end `normalize_columns = true` at extreme snapshot magnitude without norm overflow.
    for (T, q_val) in ((Float32, 1.0f38), (Float64, 5.0e307))
        x_ov = [T[q_val, zero(T)] for _ in 1:100]
        y_ov = [copy(x) for x in x_ov]
        res = identify(TrajectoryData(x_ov, y_ov, one(T)),
            HamiltonianSINDy(; λ = T(0.05), integrator_timestep = one(T), polyorder = 2,
                normalize_columns = true, nloops = 0);
            constraints = fixed(5, 1 => zero(T), 2 => zero(T), 3 => zero(T), 4 => zero(T),
                5 => zero(T)))
        @test all(iszero, parameters(res))
        @test eltype(parameters(res)) === T
    end
end

@testset "Primal flow_residual! zero allocations" begin
    # Positive control: `min_allocated` detects a real allocation.
    @test min_allocated(collect, Float64[1.0, 2.0, 3.0]) > 0

    function _check_zero_alloc(::Type{T}, N::Int, stepper, hfuns, a::Vector{T},
            Δt::T) where {T}
        rng = MersenneTwister(6500 + N)
        nd = statedimension(hfuns)
        xs = [T.(0.5 .* randn(rng, nd)) for _ in 1:N]
        ys = [copy(x) for x in xs]
        flow! = SparseIdentification._flow_map_residual(
            stepper, hfuns.ż, xs, ys, Δt, hfuns.nparam, T)
        r = zeros(T, N * nd)
        return min_allocated(flow!, r, a)
    end

    hf_can = hamiltonian_functions(hamiltonian_basis(polyorder = 4), 1)
    a_can64 = zeros(hf_can.nparam)
    a_can64[3] = 0.5
    a_can64[5] = 0.5
    a_can64[10] = 0.25

    B4_const = [0.0 0.0 1.0 0.0; 0.0 0.0 0.0 1.0; -1.0 0.0 0.0 1.0; 0.0 -1.0 -1.0 0.0]
    hf_const = hamiltonian_functions(
        hamiltonian_basis(polyorder = 2), 4; structure = ConstantStructure(B4_const))
    hf_pois = hamiltonian_functions(hamiltonian_basis(polyorder = 2), 4;
        structure = PoissonStructure(z -> _charged_particle_B(z, 1.0, 0.5)))
    a_cp64 = zeros(hf_const.nparam)
    a_cp64[1] = -0.5
    a_cp64[12] = 0.5
    a_cp64[14] = 0.5

    for T in (Float32, Float64)
        Δt = T(0.05)
        a_can = T.(a_can64)
        a_cp = T.(a_cp64)
        for N in (10, 100)
            for st in (
                ImplicitMidpointStep(; solver = Newton()),
                ImplicitMidpointStep(; solver = Picard()),
                ImplicitMidpointStep(; solver = Picard(; damping = 0.5)),
                ImplicitMidpointStep(; nsubsteps = 2, solver = Newton()),
                Gauss2Step(; solver = Newton()),
                Gauss2Step(; solver = Picard()),
                Gauss2Step(; solver = Picard(; damping = 0.5)),
                Gauss2Step(; nsubsteps = 2, solver = Newton()))
                @test _check_zero_alloc(T, N, st, hf_can, a_can, Δt) == 0
            end
            for st in (ImplicitMidpointStep(), Gauss2Step())
                @test _check_zero_alloc(T, N, st, hf_const, a_cp, Δt) == 0
                @test _check_zero_alloc(T, N, st, hf_pois, a_cp, Δt) == 0
            end
        end
    end
end
