using AbstractNeuralNetworks: Linear, NestedSymbolicChain, PolynomialLayer
using GeometricEquations: HODEProblem
using GeometricIntegrators: ImplicitMidpoint, integrate
using GeometricSolvers: LeastSquaresProblem, QRFactorization, SVDFactorization
using LinearAlgebra
using Random
using SparseIdentification
using Test

include(joinpath(@__DIR__, "..", "helpers", "hamiltonian.jl"))

Random.seed!(1234)

@testset "Hamiltonian gradient builder" begin
    @test !isdefined(SparseIdentification, :hamilGrad_func_builder)

    # `hamiltonian_functions` generates J∇H symbolically and compiles it, and the compiled
    # function is actually called here — a builder that only ever gets constructed proves nothing.
    for (d, polyorder, trig) in ((1, 3, 0), (1, 2, 1), (2, 3, 0), (2, 2, 1))
        hf = hamiltonian_functions(d, polyorder, trig)
        nparam = nterms(hamiltonian_basis(; polyorder, trigonometric = trig), 2d)
        @test hf.nparam == nparam

        out = zeros(2d)
        z = randn(2d)
        hf.ż(out, z, randn(nparam))

        @test length(out) == 2d
        @test all(isfinite, out)
    end
end

@testset "Basis size matches what the vector field consumes" begin
    # `nterms(hamiltonian_basis(...), 2d)` matches `hamiltonian_functions(d, ...).nparam`.
    for d in 1:3, polyorder in 2:3, trig in 0:1
        hf = hamiltonian_functions(d, polyorder, trig)
        nparam = nterms(hamiltonian_basis(; polyorder, trigonometric = trig), 2d)
        @test hf.nparam == nparam

        # A coefficient vector of exactly `nparam` entries must drive the field, and every entry
        # must matter — if the basis read fewer, the last coefficient would be inert.
        out₀ = zeros(2d)
        out₁ = zeros(2d)
        z = ones(2d) .+ 0.3
        a = ones(nparam)

        hf.ż(out₀, z, a)
        a[end] += 1.0
        hf.ż(out₁, z, a)

        @test out₀ != out₁
    end
end

@testset "Harmonic oscillator" begin
    # H = (q² + p²)/2, so ż = J∇H = (p, -q).
    H(z) = (z[1]^2 + z[2]^2) / 2
    grad_H(z) = [z[2], -z[1]]

    Δt = 0.01
    method = HamiltonianSINDy(λ = 0.05, integrator_timestep = Δt, polyorder = 2)

    # Consecutive states along the exact flow: a rotation by Δt.
    R = [cos(Δt) sin(Δt); -sin(Δt) cos(Δt)]
    x = [randn(2) for _ in 1:60]
    y = [R * xⱼ for xⱼ in x]

    result = identify(TrajectoryData(x, y, Δt), method)
    vectorfield = HamiltonianSINDyVectorField(result)

    # The identified field must reproduce ż = (p, -q) at points it never saw.
    dz = zeros(2)
    for _ in 1:10
        z = randn(2)
        vectorfield(dz, z)
        @test dz≈grad_H(z) atol=1e-3
    end

    # The identified Hamiltonian itself: the basis is q, p, q², qp, p², and H = (q² + p²)/2 is ½ on
    # the two squares and zero elsewhere. A flipped sign of `f` or swapped `v` and `f` fit the same
    # field with `(p² - q²)/2` or `-qp`, which only these assertions see. The midpoint map of H
    # rotates by `2atan(Δt/2)`, not `Δt`, so the squares come out ½(1 + Δt²/12) from exact pairs.
    a = parameters(result)
    @test a[3]≈0.5 atol=1e-4
    @test a[5]≈0.5 atol=1e-4
    @test all(iszero, a[[1, 2, 4]])
    @test nterms(result) == 2
end

@testset "Data at another step than the method's are refused" begin
    # `sparsify` integrates at `integrator_timestep` and never reads the data's step, so a fit of
    # data at another step would describe the wrong interval.
    x = [randn(2) for _ in 1:5]
    y = [randn(2) for _ in 1:5]
    method = HamiltonianSINDy(integrator_timestep = 0.01, polyorder = 2)
    @test_throws r"^ArgumentError: the step of the data is 0.02::Float64, but HamiltonianSINDy integrates at `integrator_timestep = 0.01::Float64`" identify(
        TrajectoryData(x, y, 0.02), method)
    @test_throws r"^ArgumentError: the step of the data is" identify(
        TrajectoryData(x, y, (1 + 1e-4) * 0.01), method)

    # Precision mismatch (`0.01::Float64` vs `0.01f0::Float32`) names both types clearly.
    method_f32 = HamiltonianSINDy(λ = 0.05f0, integrator_timestep = 0.01f0, polyorder = 2)
    @test_throws r"^ArgumentError: the step of the data is 0\.01::Float64, but HamiltonianSINDy integrates at `integrator_timestep = 0\.01::Float32`" identify(
        TrajectoryData(x, y, 0.01), method_f32)
end

@testset "An odd state dimension is rejected" begin
    x = [randn(3) for _ in 1:5]
    y = [randn(3) for _ in 1:5]
    method = HamiltonianSINDy(polyorder = 2)
    @test_throws ArgumentError identify(TrajectoryData(x, y, 0.01), method)
end

@testset "Precision preservation (Float32 and Float64)" begin
    x64 = [randn(2) for _ in 1:60]

    for T in (Float32, Float64)
        Δt = T(0.01)
        R = T[cos(Δt) sin(Δt); -sin(Δt) cos(Δt)]
        hx = [T.(xⱼ) for xⱼ in x64]
        hy = [R * xⱼ for xⱼ in hx]

        method = HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2)
        result = identify(TrajectoryData(hx, hy, Δt), method)
        a = parameters(result)

        @test eltype(a) === T
        atol = T === Float32 ? 1.0f-2 : 1e-4
        @test a[3]≈T(0.5) atol=atol
        @test a[5]≈T(0.5) atol=atol
        @test all(iszero, a[[1, 2, 4]])
        @test nterms(result) == 2

        # Both 2-argument and 4-argument GeometricEquations call forms work.
        vf = HamiltonianSINDyVectorField(result)
        dz2 = zeros(T, 2)
        dz4 = zeros(T, 2)
        z = T[0.7, -0.3]
        vf(dz2, z)
        vf(dz4, zero(T), z, nothing)
        @test dz2 == dz4
    end

    # Default HamiltonianSINDy (Float64 defaults for λ, γ = 0, integrator_timestep = 0.01)
    # preserves Float32 precision on Float32 TrajectoryData and SINDyData.
    let
        Δt32 = 0.01f0
        R32 = Float32[cos(Δt32) sin(Δt32); -sin(Δt32) cos(Δt32)]
        hx32 = [Float32.(xⱼ) for xⱼ in x64]
        hy32 = [R32 * xⱼ for xⱼ in hx32]
        m_default = HamiltonianSINDy(polyorder = 2)

        res_td_def = identify(TrajectoryData(hx32, hy32, Δt32), m_default)
        a_td_def = parameters(res_td_def)
        @test eltype(a_td_def) === Float32
        @test a_td_def[3] ≈ 0.5f0 atol = 1.0f-2
        @test a_td_def[5] ≈ 0.5f0 atol = 1.0f-2
        @test nterms(res_td_def) == 2

        res_td_def_nc = identify(TrajectoryData(hx32, hy32, Δt32),
            HamiltonianSINDy(polyorder = 2, normalize_columns = true);
            constraints = exclude(5, 1))
        @test eltype(parameters(res_td_def_nc)) === Float32

        hx32_mat = reduce(hcat, hx32)
        hdx32_mat = vcat(hx32_mat[2:2, :], -hx32_mat[1:1, :])
        res_sd_def = identify(SINDyData(hx32_mat, hdx32_mat), m_default)
        a_sd_def = parameters(res_sd_def)
        @test eltype(a_sd_def) === Float32
        @test a_sd_def[3] ≈ 0.5f0 atol = 1.0f-5
        @test a_sd_def[5] ≈ 0.5f0 atol = 1.0f-5
        @test nterms(res_sd_def) == 2

        # Extreme Float64 timesteps outside Float32's normal finite range promote to Float64
        # rather than overflowing to Inf32 or underflowing to 0.0f0 on both trajectory paths.
        hx32_eq = [Float32[1, 0], Float32[0, 1], Float32[-1, 0], Float32[0, -1],
            Float32[0.5, 0.5]]
        ch_nl = NestedSymbolicChain(
            Linear(2, 1), PolynomialLayer(1, 2; include_constant = false), Linear(2, 1))
        for dt_ext in (1e40, 1e-50, 1e-45)
            res_ext = identify(TrajectoryData(hx32_eq, hx32_eq, dt_ext),
                HamiltonianSINDy(polyorder = 2; integrator_timestep = dt_ext, nloops = 0))
            @test eltype(parameters(res_ext)) === Float64
            @test all(isfinite, parameters(res_ext))
            @test isapprox(parameters(res_ext), zeros(Float64, 5); atol = 8 * eps(Float64))

            res_nl_ext = identify(TrajectoryData(hx32_eq, hx32_eq, dt_ext),
                HamiltonianSINDy(ch_nl; integrator_timestep = dt_ext, nloops = 0);
                initial_params = Float64[1.0, 0.0, 0.0, 0.0])
            @test eltype(parameters(res_nl_ext)) === Float64
            @test all(isfinite, parameters(res_nl_ext))
        end
    end
end

@testset "HamiltonianSINDy constructor validation" begin
    basis = hamiltonian_basis(polyorder = 2)

    for T in (Float32, Float64)
        for bad_λ in (-T(0.1), T(NaN), T(Inf), -T(Inf))
            @test_throws r"^ArgumentError: sparsity threshold λ must be finite and ≥ 0, got " HamiltonianSINDy(
                basis; λ = bad_λ, integrator_timestep = T(0.01))
            @test_throws r"^ArgumentError: sparsity threshold λ must be finite and ≥ 0, got " HamiltonianSINDy(
                λ = bad_λ, integrator_timestep = T(0.01), polyorder = 2)
        end

        for good_λ in (zero(T), -zero(T), nextfloat(zero(T)), one(T), floatmax(T))
            @test HamiltonianSINDy(
                basis; λ = good_λ, integrator_timestep = T(0.01)).λ === good_λ
        end

        for bad_dt in (zero(T), -zero(T), -T(0.01), T(NaN), T(Inf), -T(Inf))
            @test_throws r"^ArgumentError: integrator_timestep must be finite and > 0, got " HamiltonianSINDy(
                basis; λ = T(0.05), integrator_timestep = bad_dt)
            @test_throws r"^ArgumentError: integrator_timestep must be finite and > 0, got " HamiltonianSINDy(
                λ = T(0.05), integrator_timestep = bad_dt, polyorder = 2)
        end

        for good_dt in (nextfloat(zero(T)), floatmin(T), eps(T), one(T), floatmax(T))
            @test HamiltonianSINDy(
                basis; λ = T(0.05), integrator_timestep = good_dt).integrator_timestep ===
                  good_dt
        end
    end

    @test_throws r"^ArgumentError: nloops must be ≥ 0, got -1$" HamiltonianSINDy(
        basis; nloops = -1)
    @test HamiltonianSINDy(basis; nloops = 0).nloops == 0
    @test HamiltonianSINDy(basis).stepper == ImplicitMidpointStep()
    @test HamiltonianSINDy(basis; stepper = Gauss2Step()).stepper == Gauss2Step()
    @test_throws r"^ArgumentError: stepper must be an AbstractFlowMapStepper" HamiltonianSINDy(
        basis; stepper = :bad)
    @test_throws r"^ArgumentError: stepper must be an AbstractFlowMapStepper" HamiltonianSINDy(
        polyorder = 2; stepper = :bad)

    # Working precision `T` of `HamiltonianSINDy` excludes `typeof(stepper.abstol)`.
    m_f32_step = HamiltonianSINDy(basis; λ = 0.05f0, integrator_timestep = 0.01f0)
    @test typeof(m_f32_step.λ) === Float32
    @test typeof(m_f32_step.integrator_timestep) === Float32
    @test m_f32_step.stepper.abstol === 1e-12

    @test_throws r"^ArgumentError: polyorder must be ≥ 0, got -1$" HamiltonianSINDy(
        polyorder = -1)
    @test_throws r"^ArgumentError: trigonometric must be ≥ 0, got -1$" HamiltonianSINDy(
        trigonometric = -1)
end

@testset "Non-concrete Vector{Real} snapshots in HamiltonianSINDy" begin
    x64 = [randn(2) for _ in 1:30]
    for T in (Float32, Float64)
        Δt = T(0.01)
        R = T[cos(Δt) sin(Δt); -sin(Δt) cos(Δt)]
        xr = [Vector{Real}(T.(v)) for v in x64]
        yr = [Vector{Real}(R * T.(v)) for v in x64]
        result = identify(TrajectoryData(xr, yr, Δt),
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2))
        a = parameters(result)
        @test eltype(a) === T
        @test all(isfinite, a)
        atol = T === Float32 ? 1.0f-2 : 1e-4
        @test a[3]≈T(0.5) atol=atol
        @test a[5]≈T(0.5) atol=atol
        @test all(iszero, a[[1, 2, 4]])
        @test nterms(result) == 2
    end

    @test SparseIdentification._states_eltype(
        AbstractVector[Float32[1, 2], Vector{Real}(Float32[])]) === Float32
    @test SparseIdentification._states_eltype(Vector{Real}[]) === Union{}
    @test (@inferred SparseIdentification._states_eltype([Float32[1, 2]])) === Float32
    @test (@inferred SparseIdentification._states_eltype([Float64[1, 2]])) === Float64
end

@testset "Refit updates coefficients on the surviving support" begin
    # H(q, p) = 0.5 q² + 0.5 p² + 0.08 q has a nonzero linear term below λ = 0.15 that correlates
    # with q² on shifted states q ≈ 1.5. After thresholding drops q, refitting on {q², p²} must
    # write back updated coefficients that strictly reduce the flow-map residual.
    x64 = [[1.5 + 0.4 * randn(), randn()] for _ in 1:60]

    for T in (Float32, Float64)
        Δt = T(0.01)
        function shifted_midpoint(z)
            f(u) = T[u[2], -u[1] - T(0.08)]
            k = f(z)
            for _ in 1:50
                k_next = f(z .+ (Δt / T(2)) .* k)
                norm(k_next .- k) ≤ T(16) * eps(T) * max(one(T), norm(k_next)) &&
                    return z .+ Δt .* k_next
                k = k_next
            end
            return z .+ Δt .* k
        end

        x = [T.(xⱼ) for xⱼ in x64]
        y = [shifted_midpoint(xⱼ) for xⱼ in x]
        data = TrajectoryData(x, y, Δt)

        res0 = identify(data,
            HamiltonianSINDy(
                λ = T(0.15), integrator_timestep = Δt, polyorder = 2, nloops = 0))
        res1 = identify(data,
            HamiltonianSINDy(
                λ = T(0.15), integrator_timestep = Δt, polyorder = 2, nloops = 1))
        a0 = parameters(res0)
        a1 = parameters(res1)

        @test eltype(a0) === T
        @test eltype(a1) === T
        atol_refit = T === Float32 ? 2.0f-3 : 1e-4
        @test a0[1]≈T(0.08) atol=atol_refit
        @test a0[3]≈T(0.5) atol=atol_refit
        @test a1[1] == zero(T)
        @test a1[3] > T(0.51)
        @test abs(a1[3] - a0[3]) > T(0.01)
        @test nterms(res1) == 2

        # Compute the MSE flow-map squared residual for a given coefficient vector.
        fθ = functions(res1).ż
        function flow_residual_sq(a)
            total = zero(T)
            f = zeros(T, 2)
            f_prev = zeros(T, 2)
            for (x₀, x₁) in zip(x, y)
                fθ(f, x₀, a)
                for _ in 1:50
                    copyto!(f_prev, f)
                    fθ(f, x₀ .+ (Δt / T(2)) .* f_prev, a)
                    norm(f .- f_prev) ≤ T(16) * eps(T) * max(one(T), norm(f)) && break
                end
                total += sum(abs2, Δt .* f .- (x₁ .- x₀))
            end
            return total / T(length(x))
        end

        a_thresh_only = copy(a0)
        a_thresh_only[abs.(a_thresh_only) .< T(0.15)] .= zero(T)
        @test flow_residual_sq(a1) < T(0.5) * flow_residual_sq(a_thresh_only)
    end
end

@testset "Vector residual length and underdetermined trajectory rejection" begin
    Δt = 0.01
    R = [cos(Δt) sin(Δt); -sin(Δt) cos(Δt)]
    x = [randn(2) for _ in 1:25]
    y = [R * xⱼ for xⱼ in x]
    method = HamiltonianSINDy(λ = 0.05, integrator_timestep = Δt, polyorder = 2)

    rec = RecordingNLSSolver(NonlinearLeastSquaresSolver(), Int[], Int[])
    result = identify(TrajectoryData(x, y, Δt), method; solver = rec)
    a = parameters(result)

    @test !isempty(rec.output_lengths)
    @test all(==(length(x) * 2), rec.output_lengths)
    @test first(rec.param_lengths) == 5
    @test a[3]≈0.5 atol=1e-4
    @test a[5]≈0.5 atol=1e-4
    @test nterms(result) == 2

    # First half of samples degenerate at one point, second half diverse: dropping samples
    # leaves the system rank-deficient and fails recovery.
    x_half = vcat([[1.0, 0.0] for _ in 1:30], [randn(2) for _ in 1:30])
    y_half = [R * xⱼ for xⱼ in x_half]
    res_half = identify(TrajectoryData(x_half, y_half, Δt), method)
    a_half = parameters(res_half)
    @test a_half[3]≈0.5 atol=1e-4
    @test a_half[5]≈0.5 atol=1e-4
    @test nterms(res_half) == 2

    # Underdetermined trajectory: 1 sample pair gives m = 2 < n = 5 parameters.
    x_under = [randn(2)]
    y_under = [R * x_under[1]]
    @test_throws r"^DimensionMismatch: .*m = 2 < n = 5" identify(
        TrajectoryData(x_under, y_under, Δt),
        HamiltonianSINDy(polyorder = 2, integrator_timestep = Δt))
end

@testset "HamiltonianSINDy normalize_columns, γ validation, and accessors" begin
    basis = hamiltonian_basis(polyorder = 2)
    m_def = HamiltonianSINDy(basis)
    @test m_def.normalize_columns === false
    @test SparseIdentification.normalize_columns(m_def) === false
    @test m_def.γ === zero(m_def.λ)
    @test SparseIdentification.ridge_penalty(m_def) === zero(m_def.λ)

    for T in (Float32, Float64)
        for bad_γ in (-T(0.1), T(NaN), T(Inf), -T(Inf))
            @test_throws r"^ArgumentError: ridge penalty γ must be finite and ≥ 0, got " HamiltonianSINDy(
                basis; λ = T(0.05), integrator_timestep = T(0.01), γ = bad_γ)
            @test_throws r"^ArgumentError: ridge penalty γ must be finite and ≥ 0, got " HamiltonianSINDy(
                λ = T(0.05), integrator_timestep = T(0.01), polyorder = 2, γ = bad_γ)
        end

        for good_γ in (zero(T), -zero(T), nextfloat(zero(T)), one(T), floatmax(T))
            m1 = HamiltonianSINDy(basis; λ = T(0.05), integrator_timestep = T(0.01),
                γ = good_γ, normalize_columns = true)
            @test m1.γ === good_γ
            @test SparseIdentification.ridge_penalty(m1) === good_γ
            @test SparseIdentification.normalize_columns(m1) === true

            m2 = HamiltonianSINDy(; polyorder = 2, λ = T(0.05),
                integrator_timestep = T(0.01), γ = good_γ, normalize_columns = true)
            @test m2.γ === good_γ
            @test SparseIdentification.normalize_columns(m2) === true
        end

        # Type promotion across λ, integrator_timestep, and γ.
        m_int = HamiltonianSINDy(basis; λ = T(0.05), integrator_timestep = T(0.01), γ = 0)
        @test typeof(m_int.λ) === T
        @test typeof(m_int.integrator_timestep) === T
        @test typeof(m_int.γ) === T
    end

    m_mix = HamiltonianSINDy(basis; λ = 0.05f0, integrator_timestep = 0.01f0, γ = 0.25)
    @test typeof(m_mix.λ) === Float64
    @test typeof(m_mix.integrator_timestep) === Float64
    @test typeof(m_mix.γ) === Float64
end

@testset "Linear vector-field HamiltonianSINDy (SINDyData)" begin
    rng = MersenneTwister(4101)

    # (a) 1D harmonic oscillator H = (ω_q q² + ω_p p²)/2 with non-unit coefficients and
    #     1D nonlinear oscillator H = 0.5 p² + 0.5 q² + 0.25 q⁴ (polyorder = 4),
    #     in Float32 and Float64, matrix & vector-of-vector inputs, across linear solvers.
    z_ho64 = randn(rng, 2, 60)
    z_nl64 = randn(rng, 2, 100)
    solvers = (
        JuliaLeastSquare(),
        LinearLeastSquaresSolver(; linsolve = QRFactorization()),
        LinearLeastSquaresSolver(; linsolve = SVDFactorization())
    )

    for T in (Float32, Float64)
        # Harmonic oscillator: H = 0.5 * 1.3 q² + 0.5 * 0.8 p² = 0.65 q² + 0.4 p²
        # Basis order (polyorder = 2): q, p, q², qp, p²
        ωq = T(1.3)
        ωp = T(0.8)
        z_ho = T.(z_ho64)
        ż_ho = reduce(hcat, [T[ωp * z_ho[2, j], -ωq * z_ho[1, j]] for j in axes(z_ho, 2)])
        a_ho_true = T[0, 0, ωq / 2, 0, ωp / 2]

        hfuns_ho = hamiltonian_functions(hamiltonian_basis(polyorder = 2), 1)
        Θ_ho = SparseIdentification._hamiltonian_design_matrix(
            hfuns_ho, [z_ho[:, j] for j in axes(z_ho, 2)], T)
        tol_ho = 64 * eps(T) * (1 + cond(Θ_ho))

        # Both matrix and vector-of-vector inputs, and unrelated integrator_timestep is ignored.
        data_ho_mat = SINDyData(z_ho, ż_ho)
        data_ho_vec = SINDyData([z_ho[:, j] for j in axes(z_ho, 2)],
            [ż_ho[:, j] for j in axes(ż_ho, 2)])
        method_ho = HamiltonianSINDy(λ = T(0.05), integrator_timestep = T(99.0),
            polyorder = 2)

        for solver in solvers
            for data in (data_ho_mat, data_ho_vec)
                res = identify(data, method_ho; solver)
                @test res isa HamiltonianSINDyResult
                a = parameters(res)
                @test eltype(a) === T
                @test nterms(res) == 2
                @test all(iszero, a[[1, 2, 4]])
                @test isapprox(a, a_ho_true; atol = tol_ho)
            end
        end

        # Default Float64 λ / integrator_timestep still preserves Float32 data precision.
        res_def = identify(data_ho_mat, HamiltonianSINDy(polyorder = 2))
        @test eltype(parameters(res_def)) === T
        @test isapprox(parameters(res_def), a_ho_true; atol = tol_ho)

        # Nonlinear oscillator: H = 0.5 p² + 0.5 q² + 0.25 q⁴ (polyorder = 4)
        # Monomials without constant:
        #   deg 1: q(1), p(2)
        #   deg 2: q²(3), qp(4), p²(5)
        #   deg 3: q³(6), q²p(7), qp²(8), p³(9)
        #   deg 4: q⁴(10), q³p(11), q²p²(12), qp³(13), p⁴(14)
        z_nl = T.(z_nl64)
        ż_nl = reduce(hcat,
            [T[z_nl[2, j], -z_nl[1, j] - z_nl[1, j] ^ 3] for j in axes(z_nl, 2)])
        a_nl_true = zeros(T, 14)
        a_nl_true[3] = T(0.5)
        a_nl_true[5] = T(0.5)
        a_nl_true[10] = T(0.25)

        hfuns_nl = hamiltonian_functions(hamiltonian_basis(polyorder = 4), 1)
        Θ_nl = SparseIdentification._hamiltonian_design_matrix(
            hfuns_nl, [z_nl[:, j] for j in axes(z_nl, 2)], T)
        tol_nl = 64 * eps(T) * (1 + cond(Θ_nl))

        for solver in solvers
            res_nl = identify(SINDyData(z_nl, ż_nl),
                HamiltonianSINDy(λ = T(0.05), polyorder = 4); solver)
            @test res_nl isa HamiltonianSINDyResult
            a_nl = parameters(res_nl)
            @test eltype(a_nl) === T
            @test nterms(res_nl) == 3
            @test all(iszero, a_nl[setdiff(1:14, [3, 5, 10])])
            @test isapprox(a_nl, a_nl_true; atol = tol_nl)
        end

        # (f) HODEProblem round-trip integration from linear vector-field result.
        res_rt = identify(SINDyData(z_nl, ż_nl),
            HamiltonianSINDy(λ = T(0.05), polyorder = 4))
        prob = HODEProblem(res_rt, (zero(T), T(1.0)), T(0.01), T[0.8], T[0.0])
        @test prob isa HODEProblem
        sol = integrate(prob, ImplicitMidpoint())
        @test all(n -> all(isfinite, sol.q[n]) && all(isfinite, sol.p[n]),
            eachindex(sol.q))
        H0 = functions(res_rt).H(zero(T), sol.q[0], sol.p[0], (a = parameters(res_rt),))
        Hend = functions(res_rt).H(
            sol.t[end], sol.q[end], sol.p[end], (a = parameters(res_rt),))
        @test isapprox(Hend, H0; rtol = T === Float32 ? 1.0f-3 : 1e-4)
    end

    # (b) Multi-scale 1D gravitational two-body Hamiltonian (m = 10^7, G = 1, ratio 2e21 > 10^20):
    #     normalize_columns = false fails, normalize_columns = true recovers exact 3-term support.
    mass = 1.0e7
    G_const = 1.0
    a_kin64 = 1.0 / (2.0 * mass)
    a_grav64 = -G_const * mass^2
    tb_basis = hamiltonian_basis(polyorder = 2) ⊕
               RationalBasis(Differences(1:2; consecutive = true); powers = (1,))
    x_tb64 = Matrix{Float64}(undef, 4, 60)
    dx_tb64 = Matrix{Float64}(undef, 4, 60)
    for j in 1:60
        q1 = (1.0 + 0.3 * randn(rng)) * 1.0e7
        sep = (1.8 + 0.4 * rand(rng)) * 1.0e7
        q2 = q1 + sep
        p1 = (0.4 + 0.8 * randn(rng)) * 1.0e7
        p2 = (-0.4 + 0.8 * randn(rng)) * 1.0e7
        x_tb64[:, j] = [q1, q2, p1, p2]
        dq = q2 - q1
        force = G_const * mass^2 * sign(dq) / (dq^2)
        dx_tb64[:, j] = [p1 / mass, p2 / mass, force, -force]
    end

    for T in (Float32, Float64)
        data_tb = SINDyData(T.(x_tb64), T.(dx_tb64))

        res_raw = identify(data_tb,
            HamiltonianSINDy(tb_basis; λ = T(0.05), normalize_columns = false))
        a_raw = parameters(res_raw)
        @test a_raw[12] == zero(T)
        @test a_raw[14] == zero(T)

        res_norm = identify(data_tb,
            HamiltonianSINDy(tb_basis; λ = T(0.05), normalize_columns = true))
        a_norm = parameters(res_norm)
        @test eltype(a_norm) === T
        @test nterms(res_norm) == 3
        @test all(iszero, a_norm[setdiff(1:15, [12, 14, 15])])
        rtol = T === Float32 ? 1.0f-3 : 1e-6
        @test isapprox(a_norm[12], T(a_kin64); rtol)
        @test isapprox(a_norm[14], T(a_kin64); rtol)
        @test isapprox(a_norm[15], T(a_grav64); rtol)
    end

    # (c) STRidge γ > 0 exact ridge identity (nloops = 0) and sparse recovery (nloops > 0).
    for T in (Float32, Float64)
        z = T.(z_ho64)
        ż = reduce(hcat, [T[z[2, j], -z[1, j]] for j in axes(z, 2)])
        data = SINDyData(z, ż)
        hfuns = hamiltonian_functions(hamiltonian_basis(polyorder = 2), 1)
        Θ_H = SparseIdentification._hamiltonian_design_matrix(
            hfuns, [z[:, j] for j in axes(z, 2)], T)
        b_H = vec(ż)
        γ_val = T(4.0)
        a_ridge_exact = (Θ_H' * Θ_H + γ_val * I) \ (Θ_H' * b_H)

        res_r0 = identify(data,
            HamiltonianSINDy(λ = T(0.05), polyorder = 2, nloops = 0, γ = γ_val))
        a_r0 = parameters(res_r0)
        @test eltype(a_r0) === T
        @test isapprox(a_r0, a_ridge_exact; atol = 64 * eps(T) * (1 + cond(Θ_H)))

        res_r_sp = identify(data,
            HamiltonianSINDy(λ = T(0.05), polyorder = 2, nloops = 10, γ = T(1e-3)))
        a_r_sp = parameters(res_r_sp)
        @test eltype(a_r_sp) === T
        @test nterms(res_r_sp) == 2
        @test all(iszero, a_r_sp[[1, 2, 4]])
        @test norm(a_r_sp) < norm(T[0, 0, 0.5, 0, 0.5])
    end

    # `_linear_hamiltonian_ridge`: lossless Float64 -> Float32 recovery only; BigFloat,
    # inexact Float64, and wider/non-Float32 targets return γ_raw untouched.
    let
        γ_big = big"1.2345678901234567890123456789"
        m_big = HamiltonianSINDy(λ = 0.05, γ = γ_big, polyorder = 2)
        @test SparseIdentification._linear_hamiltonian_ridge(m_big, Float64, nothing) ===
              γ_big
        @test SparseIdentification._linear_hamiltonian_ridge(m_big, Float32, nothing) ===
              γ_big
        # Exact dyadic BigFloat also stays BigFloat (catches dropping `γ_raw isa Float64`).
        γ_big_exact = big"4.0"
        m_big_exact = HamiltonianSINDy(λ = 0.05, γ = γ_big_exact, polyorder = 2)
        @test SparseIdentification._linear_hamiltonian_ridge(
            m_big_exact, Float32, nothing) === γ_big_exact

        ż_ho64 = reduce(hcat, [[z_ho64[2, j], -z_ho64[1, j]] for j in axes(z_ho64, 2)])
        res_big = identify(SINDyData(z_ho64, ż_ho64), m_big)
        @test eltype(parameters(res_big)) === BigFloat
        @test all(isfinite, parameters(res_big))

        # real(T_work) === Float32 guard (Float64 target, Float64 constraint, ComplexF32, Float32).
        @test SparseIdentification._linear_hamiltonian_ridge(
            HamiltonianSINDy(λ = 0.05f0, γ = 4.0f0, polyorder = 2),
            Float64, nothing) === 4.0
        @test SparseIdentification._linear_hamiltonian_ridge(
            HamiltonianSINDy(λ = 0.05f0, γ = 1.0f-3, polyorder = 2),
            Float32, LinearConstraints(zeros(1, 5), zeros(1))) === Float64(1.0f-3)
        @test SparseIdentification._linear_hamiltonian_ridge(
            HamiltonianSINDy(λ = 0.05f0, γ = 1.0f-3, polyorder = 2),
            ComplexF32, nothing) === 1.0f-3
        @test SparseIdentification._linear_hamiltonian_ridge(
            HamiltonianSINDy(λ = 0.05f0, γ = 1.0f-3, polyorder = 2),
            Float32, nothing) === 1.0f-3

        # Zero γ and scale extremes in Float32 and Float64.
        for T in (Float32, Float64)
            for γ_z in (0.0f0, 0.0, -0.0)
                @test SparseIdentification._linear_hamiltonian_ridge(
                    HamiltonianSINDy(λ = T(0.05), γ = γ_z, polyorder = 2),
                    T, nothing) === zero(real(T))
            end
        end
        for γ32 in (3.7f-8, 3.7f8, nextfloat(0.0f0), floatmax(Float32))
            @test SparseIdentification._linear_hamiltonian_ridge(
                HamiltonianSINDy(λ = 0.05f0, γ = γ32, polyorder = 2),
                Float32, nothing) === γ32
        end
        for γ64 in (3.7e-8, 3.7e8, nextfloat(0.0), floatmax(Float64))
            @test SparseIdentification._linear_hamiltonian_ridge(
                HamiltonianSINDy(λ = 0.05, γ = γ64, polyorder = 2),
                Float64, nothing) === γ64
        end
        for γ_inexact in (1.0e-3, 1.0e-46, 1.0e39, nextfloat(1.0))
            @test SparseIdentification._linear_hamiltonian_ridge(
                HamiltonianSINDy(λ = 0.05f0, γ = γ_inexact, polyorder = 2),
                Float32, nothing) === γ_inexact
        end
    end

    # (d) LinearConstraints: fixed, exclude, exchange symmetry, below-threshold protection,
    #     combined normalize_columns + γ > 0 KKT identity, and validation errors.
    for T in (Float32, Float64)
        z_sc = reduce(hcat,
            [T[T(4.0) * z_ho64[1, j], T(0.25) * z_ho64[2, j]] for j in axes(z_ho64, 2)])
        ż_sc = reduce(hcat, [T[z_sc[2, j], -z_sc[1, j]] for j in axes(z_sc, 2)])
        data_sc = SINDyData(z_sc, ż_sc)
        method = HamiltonianSINDy(λ = T(0.05), polyorder = 2)
        tol = 64 * eps(T)

        # fixed
        res_fix = identify(data_sc, method; constraints = fixed(5, 5 => T(0.5)))
        a_fix = parameters(res_fix)
        @test eltype(a_fix) === T
        @test isapprox(a_fix[5], T(0.5); atol = tol)
        @test isapprox(a_fix[3], T(0.5); atol = T === Float32 ? 1.0f-4 : 1e-10)
        @test all(iszero, a_fix[[1, 2, 4]])

        # exclude (Int storage preserves Float32)
        res_exc = identify(data_sc, method; constraints = exclude(5, 1, 2))
        a_exc = parameters(res_exc)
        @test eltype(a_exc) === T
        @test a_exc[1] == zero(T) && a_exc[2] == zero(T)
        @test isapprox(a_exc[3], T(0.5); atol = T === Float32 ? 1.0f-4 : 1e-10)
        @test isapprox(a_exc[5], T(0.5); atol = T === Float32 ? 1.0f-4 : 1e-10)

        # exchange symmetry a[3] - a[5] = 0
        C_sym = T[0 0 1 0 -1]
        d_sym = T[0]
        res_sym = identify(data_sc, method; constraints = LinearConstraints(C_sym, d_sym))
        a_sym = parameters(res_sym)
        @test eltype(a_sym) === T
        @test norm(C_sym * a_sym - d_sym) ≤ tol * (1 + norm(d_sym))
        @test isapprox(a_sym[3], T(0.5); atol = T === Float32 ? 1.0f-4 : 1e-10)

        # below-threshold fixed protection
        v_small = T(0.01)
        res_prot = identify(data_sc, method; constraints = fixed(5, 1 => v_small))
        a_prot = parameters(res_prot)
        @test eltype(a_prot) === T
        @test isapprox(a_prot[1], v_small; atol = tol)
        @test a_prot[2] == zero(T) && a_prot[4] == zero(T)

        # combined normalize_columns = true + γ = 4.0 + LinearConstraints exact KKT identity
        hfuns = hamiltonian_functions(hamiltonian_basis(polyorder = 2), 1)
        Θ_sc = SparseIdentification._hamiltonian_design_matrix(
            hfuns, [z_sc[:, j] for j in axes(z_sc, 2)], T)
        b_sc = vec(ż_sc)
        s_sc = [norm(view(Θ_sc, :, k)) for k in axes(Θ_sc, 2)]
        Θ_n = Θ_sc ./ transpose(s_sc)
        C_sum = T[0 0 1 0 1]
        d_sum = T[T(1.0)]
        C_eff = C_sum ./ transpose(s_sc)
        ã_p, Z_n = SparseIdentification._nullspace_parametrization(C_eff, d_sum)
        γ_kkt = T(4.0)
        w_exact = ((Θ_n * Z_n)' * (Θ_n * Z_n) + γ_kkt * I) \
                  ((Θ_n * Z_n)' * (b_sc .- Θ_n * ã_p))
        a_kkt_exact = (ã_p .+ Z_n * w_exact) ./ s_sc

        res_kkt = identify(data_sc,
            HamiltonianSINDy(λ = T(0.05), polyorder = 2, nloops = 0,
                normalize_columns = true, γ = γ_kkt);
            constraints = LinearConstraints(C_sum, d_sum))
        a_kkt = parameters(res_kkt)
        @test eltype(a_kkt) === T
        @test norm(C_sum * a_kkt - d_sum) ≤ tol * (1 + norm(d_sum))
        @test isapprox(a_kkt, a_kkt_exact; atol = 64 * eps(T) * (1 + cond(Θ_n)))

        # Validation errors: inconsistent, wrong columns, wrong type.
        @test_throws r"^ArgumentError: .*inconsistent" identify(data_sc, method;
            constraints = LinearConstraints(T[1 0 0 0 0; 1 0 0 0 0], T[1, 2]))
        @test_throws r"^DimensionMismatch: LinearConstraints has 4 columns, expected 5$" identify(
            data_sc, method; constraints = exclude(4, 1))
        @test_throws r"^ArgumentError: constraints must be nothing or a LinearConstraints" identify(
            data_sc, method; constraints = :bad)
    end

    # (e) Non-concrete Matrix{Real} and Vector{Real} snapshots.
    for T in (Float32, Float64)
        z = T.(z_ho64)
        ż = reduce(hcat, [T[z[2, j], -z[1, j]] for j in axes(z, 2)])
        res_rm = identify(SINDyData(Matrix{Real}(z), Matrix{Real}(ż)),
            HamiltonianSINDy(λ = T(0.05), polyorder = 2))
        a_rm = parameters(res_rm)
        @test eltype(a_rm) === T
        @test isapprox(a_rm, T[0, 0, 0.5, 0, 0.5]; atol = T === Float32 ? 1.0f-4 : 1e-10)

        res_rv = identify(
            SINDyData([Vector{Real}(z[:, j]) for j in axes(z, 2)],
                [Vector{Real}(ż[:, j]) for j in axes(ż, 2)]),
            HamiltonianSINDy(λ = T(0.05), polyorder = 2))
        a_rv = parameters(res_rv)
        @test eltype(a_rv) === T
        @test isapprox(a_rv, T[0, 0, 0.5, 0, 0.5]; atol = T === Float32 ? 1.0f-4 : 1e-10)
    end

    # (f) Odd state dimension, sparsify dimension mismatch, default integrator_timestep,
    #     and non-finite inputs / basis outputs / regression outputs are rejected cleanly.
    @test_throws r"^ArgumentError: a Hamiltonian system needs an even state dimension, got 3$" identify(
        SINDyData(randn(rng, 3, 10), randn(rng, 3, 10)),
        HamiltonianSINDy(polyorder = 2))
    @test_throws r"^ArgumentError: a Hamiltonian system needs an even state dimension, got 3$" identify(
        TrajectoryData([randn(rng, 3) for _ in 1:6], [randn(rng, 3) for _ in 1:6], 0.01),
        HamiltonianSINDy(polyorder = 2; integrator_timestep = 0.01))

    # Default integrator_timestep stays Float64 even when λ is Float32 (no TrajectoryData break).
    m_f32_def = HamiltonianSINDy(λ = 0.05f0, polyorder = 2)
    @test m_f32_def.integrator_timestep === 0.01
    let
        Δt_def = 0.01
        R_def = [cos(Δt_def) sin(Δt_def); -sin(Δt_def) cos(Δt_def)]
        xs_def = [Float64[cos(0.3 * k), sin(0.3 * k)] for k in 1:20]
        ys_def = [R_def * v for v in xs_def]
        res_def_td = identify(TrajectoryData(xs_def, ys_def, Δt_def), m_f32_def)
        @test res_def_td isa HamiltonianSINDyResult
    end

    # Direct sparsify(::HamiltonianSINDy, hfuns, ::SINDyData, ...) validates state dimension.
    hf_d2 = hamiltonian_functions(hamiltonian_basis(polyorder = 2), 2)
    @test_throws r"^DimensionMismatch: SINDyData has state dimension 2, expected 4 for HamiltonianFunctions with 2 degrees of freedom$" SparseIdentification.sparsify(
        HamiltonianSINDy(polyorder = 2), hf_d2, SINDyData(ones(2, 10), ones(2, 10)),
        JuliaLeastSquare())
    hf_d1 = hamiltonian_functions(hamiltonian_basis(polyorder = 2), 1)
    @test_throws r"^DimensionMismatch: SINDyData has state dimension 4, expected 2 for HamiltonianFunctions with 1 degrees of freedom$" SparseIdentification.sparsify(
        HamiltonianSINDy(polyorder = 2), hf_d1, SINDyData(ones(4, 10), ones(4, 10)),
        JuliaLeastSquare())

    z_bad = copy(z_ho64)
    ż_bad = reduce(hcat, [[z_ho64[2, j], -z_ho64[1, j]] for j in axes(z_ho64, 2)])
    z_bad[1, 1] = NaN
    @test_throws r"^ArgumentError: state data x contains non-finite values$" identify(
        SINDyData(z_bad, ż_bad), HamiltonianSINDy(polyorder = 2))
    @test_throws r"^ArgumentError: state data x contains non-finite values$" identify(
        SINDyData(z_bad, ż_bad), HamiltonianSINDy(polyorder = 1))
    ż_bad2 = copy(ż_bad)
    ż_bad2[2, 1] = Inf
    @test_throws r"^ArgumentError: derivative data ẋ contains non-finite values$" identify(
        SINDyData(z_ho64, ż_bad2), HamiltonianSINDy(polyorder = 2))

    # Finite states producing non-finite Θ_H (singular rational basis and overflowing monomials).
    rb_sing = hamiltonian_basis(polyorder = 1) ⊕
              RationalBasis(Differences(1:2; consecutive = true); powers = (1,))
    z_eq = [1.0 1.0 1.0 1.0 1.0; 1.0 1.0 1.0 1.0 1.0; 0.5 0.6 0.7 0.8 0.9;
            -0.5 -0.6 -0.7 -0.8 -0.9]
    @test_throws r"^ArgumentError: symplectic-gradient design matrix Θ_H contains non-finite values$" identify(
        SINDyData(z_eq, ones(4, 5)), HamiltonianSINDy(rb_sing; λ = 0.05))
    @test_throws r"^ArgumentError: symplectic-gradient design matrix Θ_H contains non-finite values$" identify(
        SINDyData(fill(1.0f15, 2, 10), ones(Float32, 2, 10)),
        HamiltonianSINDy(λ = 0.05f0, polyorder = 4))

    # Finite Θ_H and b_H whose true least-squares solution overflows Float64 are rejected
    # rather than returning non-finite coefficients.
    z_ov = 1e-100 .* Float64[1 2 3 4 5; -1 0 1 2 3]
    ż_ov = 1e150 .* Float64[1 2 3 4 5; -1 0 1 2 3]
    @test_throws r"^ArgumentError: linear Hamiltonian SINDy regression produced non-finite coefficients$" identify(
        SINDyData(z_ov, ż_ov), HamiltonianSINDy(PolynomialBasis(3); λ = 0.05, nloops = 0))
end
