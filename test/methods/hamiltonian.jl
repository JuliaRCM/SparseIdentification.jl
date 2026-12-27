using GeometricEquations: HODEProblem
using GeometricIntegrators: ImplicitMidpoint, integrate
using GeometricSolvers: LeastSquaresProblem, QRFactorization, SVDFactorization
using LinearAlgebra
using Random
using SparseIdentification
using Test

using SparseIdentification: hamilGrad_func_builder

Random.seed!(1234)

@testset "Hamiltonian gradient builder" begin
    # The builder generates J∇H symbolically and compiles it, and the compiled function is
    # actually called here — a builder that only ever gets constructed proves nothing.
    for (d, polyorder, trig) in ((1, 3, 0), (1, 2, 1), (2, 3, 0), (2, 2, 1))
        fθ = hamilGrad_func_builder(d, polyorder, trig)
        nparam = calculate_nparams(d, polyorder, trig)

        out = zeros(2d)
        z = randn(2d)
        fθ(out, z, randn(nparam))

        @test length(out) == 2d
        @test all(isfinite, out)
    end
end

@testset "Basis size matches what the vector field consumes" begin
    # `calculate_nparams` takes the number of degrees of freedom `d`, and the phase space has
    # `2d` variables. Passing the full state dimension where `d` is expected inflates the count,
    # and the optimiser then searches coefficients the vector field never reads.
    for d in 1:3, polyorder in 2:3, trig in 0:1
        fθ = hamilGrad_func_builder(d, polyorder, trig)
        nparam = calculate_nparams(d, polyorder, trig)

        # A coefficient vector of exactly `nparam` entries must drive the field, and every entry
        # must matter — if the basis read fewer, the last coefficient would be inert.
        out₀ = zeros(2d)
        out₁ = zeros(2d)
        z = ones(2d) .+ 0.3
        a = ones(nparam)

        fθ(out₀, z, a)
        a[end] += 1.0
        fθ(out₁, z, a)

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
    @test_throws r"^ArgumentError: the step of the data is 0.02" identify(
        TrajectoryData(x, y, 0.02), method)
    @test_throws r"^ArgumentError: the step of the data is" identify(
        TrajectoryData(x, y, (1 + 1e-4) * 0.01), method)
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
    @test_throws r"^ArgumentError: picard_iterations must be ≥ 0, got -1$" HamiltonianSINDy(
        basis; picard_iterations = -1)
    @test HamiltonianSINDy(basis; nloops = 0, picard_iterations = 0).nloops == 0
    @test HamiltonianSINDy(basis; nloops = 0, picard_iterations = 0).picard_iterations == 0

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
    picard = 4

    for T in (Float32, Float64)
        Δt = T(0.01)
        function shifted_midpoint(z)
            f(u) = T[u[2], -u[1] - T(0.08)]
            z̃ = z .+ Δt .* f(z)
            for _ in 1:picard
                z̃ = z .+ Δt .* f((z .+ z̃) ./ T(2))
            end
            return z̃
        end

        x = [T.(xⱼ) for xⱼ in x64]
        y = [shifted_midpoint(xⱼ) for xⱼ in x]
        data = TrajectoryData(x, y, Δt)

        res0 = identify(data,
            HamiltonianSINDy(
                λ = T(0.15), integrator_timestep = Δt, polyorder = 2, nloops = 0,
                picard_iterations = picard))
        res1 = identify(data,
            HamiltonianSINDy(
                λ = T(0.15), integrator_timestep = Δt, polyorder = 2, nloops = 1,
                picard_iterations = picard))
        a0 = parameters(res0)
        a1 = parameters(res1)

        @test eltype(a0) === T
        @test eltype(a1) === T
        @test a0[1]≈T(0.08) atol=T(1e-4)
        @test a0[3]≈T(0.5) atol=T(1e-4)
        @test a1[1] == zero(T)
        @test a1[3] > T(0.51)
        @test abs(a1[3] - a0[3]) > T(0.01)
        @test nterms(res1) == 2

        # Compute the flow-map squared residual for a given coefficient vector.
        fθ = functions(res1).ż
        function flow_residual_sq(a)
            total = zero(T)
            f = zeros(T, 2)
            for (x₀, x₁) in zip(x, y)
                fθ(f, x₀, a)
                x̃ = x₀ .+ Δt .* f
                for _ in 1:picard
                    fθ(f, (x₀ .+ x̃) ./ T(2), a)
                    x̃ = x₀ .+ Δt .* f
                end
                total += sum(abs2, x̃ .- x₁)
            end
            return total
        end

        a_thresh_only = copy(a0)
        a_thresh_only[abs.(a_thresh_only) .< T(0.15)] .= zero(T)
        @test flow_residual_sq(a1) < T(0.5) * flow_residual_sq(a_thresh_only)
    end
end

struct RecordingNLSSolver{ST <: NonlinearLeastSquaresSolver} <: AbstractSolver
    inner::ST
    output_lengths::Vector{Int}
    param_lengths::Vector{Int}
end

function SparseIdentification.solve(prob::LeastSquaresProblem, x₀::AbstractVector,
        solver::RecordingNLSSolver; p = nothing)
    push!(solver.output_lengths, prob.output_length)
    push!(solver.param_lengths, length(x₀))
    return solve(prob, x₀, solver.inner; p)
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

@testset "HamiltonianSINDy column normalisation and two-body gravitational rescue" begin
    # 1D gravitational two-body Hamiltonian:
    #   H(q₁, q₂, p₁, p₂) = p₁²/(2m) + p₂²/(2m) - G m² / |q₁ - q₂|
    # with m = 10^7, G = 1 => a_kin = 5e-8, a_grav = -1e14 (raw ratio 2e21 > 10^20).
    rng = MersenneTwister(4001)
    mass = 1.0e7
    G_const = 1.0
    a_kin64 = 1.0 / (2.0 * mass)
    a_grav64 = -G_const * mass^2
    basis = hamiltonian_basis(polyorder = 2) ⊕
            RationalBasis(Differences(1:2; consecutive = true); powers = (1,))

    function twobody_rhs(z)
        q1, q2, p1, p2 = z
        dq = q2 - q1
        force = G_const * mass^2 * sign(dq) / (dq^2)
        return [p1 / mass, p2 / mass, force, -force]
    end

    function twobody_midpoint(z0, dt)
        z = z0 .+ dt .* twobody_rhs(z0)
        for _ in 1:12
            z = z0 .+ dt .* twobody_rhs((z0 .+ z) ./ 2.0)
        end
        return z
    end

    # Generate 60 diverse well-separated orbital states at scale q_i ~ 1e7, p_i ~ 1e7.
    x64 = Vector{Vector{Float64}}(undef, 60)
    for i in 1:60
        q1 = (1.0 + 0.3 * randn(rng)) * 1.0e7
        sep = (1.8 + 0.4 * rand(rng)) * 1.0e7
        q2 = q1 + sep
        p1 = (0.4 + 0.8 * randn(rng)) * 1.0e7
        p2 = (-0.4 + 0.8 * randn(rng)) * 1.0e7
        x64[i] = [q1, q2, p1, p2]
    end
    dt64 = 1.0e5
    y64 = [twobody_midpoint(z, dt64) for z in x64]

    for T in (Float32, Float64)
        Δt = T(dt64)
        x = [T.(z) for z in x64]
        y = [T.(z) for z in y64]
        data = TrajectoryData(x, y, Δt)

        # Without column normalisation, kinetic terms (5e-8 < λ = 0.05) are deleted.
        res_raw = identify(data,
            HamiltonianSINDy(basis; λ = T(0.05), integrator_timestep = Δt,
                normalize_columns = false))
        a_raw = parameters(res_raw)
        @test a_raw[12] == zero(T)
        @test a_raw[14] == zero(T)

        # With column normalisation, exact 3-term support (12, 14, 15) is recovered and un-rescaled.
        res_norm = identify(data,
            HamiltonianSINDy(basis; λ = T(0.05), integrator_timestep = Δt,
                normalize_columns = true))
        a_norm = parameters(res_norm)
        @test eltype(a_norm) === T
        @test nterms(res_norm) == 3
        @test all(iszero, a_norm[setdiff(1:15, [12, 14, 15])])
        rtol = T === Float32 ? 5.0f-2 : 1e-3
        @test isapprox(a_norm[12], T(a_kin64); rtol)
        @test isapprox(a_norm[14], T(a_kin64); rtol)
        @test isapprox(a_norm[15], T(a_grav64); rtol)
    end

    # Zero-gradient / degenerate-state snapshots with normalize_columns = true.
    for T in (Float32, Float64)
        Δt = T(0.01)
        # All q == 0 => ∂(q²)/∂q = 2q == 0 at every snapshot, so column 3 has exact zero norm
        # and must be excluded from the nonlinear solve (4 active parameters instead of 5).
        p_vals = T.(randn(rng, 20))
        x_deg = [T[zero(T), p] for p in p_vals]
        y_deg = [T[Δt * p, p] for p in p_vals]
        rec_deg = RecordingNLSSolver(NonlinearLeastSquaresSolver(), Int[], Int[])
        res_deg = identify(TrajectoryData(x_deg, y_deg, Δt),
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                normalize_columns = true); solver = rec_deg)
        a_deg = parameters(res_deg)
        @test eltype(a_deg) === T
        @test all(isfinite, a_deg)
        @test a_deg[3] === zero(T)
        @test first(rec_deg.param_lengths) == 4

        # All-zero snapshots: every quadratic column has zero norm, linear columns stay finite.
        x_zero = [zeros(T, 2) for _ in 1:10]
        y_zero = [zeros(T, 2) for _ in 1:10]
        res_zero = identify(TrajectoryData(x_zero, y_zero, Δt),
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                normalize_columns = true))
        a_zero = parameters(res_zero)
        @test eltype(a_zero) === T
        @test all(isfinite, a_zero)
        @test all(iszero, a_zero)

        # Basis containing only quadratic terms on all-zero snapshots: EVERY column has zero norm
        # so the nonlinear solver is bypassed completely.
        rec_allzero = RecordingNLSSolver(NonlinearLeastSquaresSolver(), Int[], Int[])
        res_allzero = identify(TrajectoryData(x_zero, y_zero, Δt),
            HamiltonianSINDy(PolynomialBasis(2); λ = T(0.05), integrator_timestep = Δt,
                normalize_columns = true); solver = rec_allzero)
        a_allzero = parameters(res_allzero)
        @test eltype(a_allzero) === T
        @test all(isfinite, a_allzero)
        @test all(iszero, a_allzero)
        @test isempty(rec_allzero.param_lengths)
    end
end

@testset "HamiltonianSINDy STRidge l2 regularisation" begin
    rng = MersenneTwister(4002)
    x64 = [randn(rng, 2) for _ in 1:40]

    for T in (Float32, Float64)
        Δt = T(0.01)
        R = T[cos(Δt) sin(Δt); -sin(Δt) cos(Δt)]
        x = [T.(v) for v in x64]
        y = [R * v for v in x]
        data = TrajectoryData(x, y, Δt)

        # Exact-linear-residual ridge identity (picard_iterations = 0, nloops = 0):
        # r(a) = Δt * M * a - (y - x), so γ = 4.0 distinguishes √γ = 2.0 from γ = 4.0.
        hfuns = hamiltonian_functions(hamiltonian_basis(polyorder = 2), 1)
        m = length(x) * 2
        M = zeros(T, m, hfuns.nparam)
        e_k = zeros(T, hfuns.nparam)
        f_buf = zeros(T, 2)
        for k in 1:(hfuns.nparam)
            e_k[k] = one(T)
            for (idx, x₀) in enumerate(x)
                hfuns.ż(f_buf, x₀, e_k)
                M[(2 * idx - 1):(2 * idx), k] .= Δt .* f_buf
            end
            e_k[k] = zero(T)
        end
        rhs = reduce(vcat, [y[i] .- x[i] for i in eachindex(x)])
        γ_exact = T(4.0)
        a_exact = (M' * M + γ_exact * I) \ (M' * rhs)

        res_lin_ridge = identify(data,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, picard_iterations = 0, γ = γ_exact))
        a_lin_ridge = parameters(res_lin_ridge)
        @test eltype(a_lin_ridge) === T
        @test isapprox(a_lin_ridge, a_exact; atol = 16 * √eps(T))

        # Nonlinear flow map (picard_iterations = 4): γ > 0 shrinks parameter norms monotonically.
        a_g0 = parameters(identify(data,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, γ = zero(T))))
        a_g1 = parameters(identify(data,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, γ = T(1e-3))))
        a_g2 = parameters(identify(data,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, γ = T(1e-1))))
        @test eltype(a_g0) === T
        @test eltype(a_g1) === T
        @test eltype(a_g2) === T
        @test norm(a_g2) < norm(a_g1) < norm(a_g0)

        # Sparse recovery with nloops > 0 and γ > 0.
        res_sp = identify(data,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 10, γ = T(1e-6)))
        a_sp = parameters(res_sp)
        @test eltype(a_sp) === T
        @test nterms(res_sp) == 2
        @test all(iszero, a_sp[[1, 2, 4]])
        @test isapprox(a_sp[3], T(0.5); atol = T === Float32 ? 2.0f-2 : 1e-3)
        @test isapprox(a_sp[5], T(0.5); atol = T === Float32 ? 2.0f-2 : 1e-3)

        # Combined normalize_columns = true and γ = 4.0 exact linear-residual reference
        # (picard_iterations = 0, nloops = 0), both unconstrained and constrained.
        s_cols = [norm(view(M, :, k)) / Δt for k in 1:(hfuns.nparam)]
        M_norm = M ./ transpose(s_cols)
        a_nc_exact = ((M_norm' * M_norm + γ_exact * I) \ (M_norm' * rhs)) ./ s_cols
        res_nc = identify(data,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, picard_iterations = 0, normalize_columns = true, γ = γ_exact))
        a_nc = parameters(res_nc)
        @test eltype(a_nc) === T
        @test all(isfinite, a_nc)
        @test isapprox(a_nc, a_nc_exact; rtol = 64 * √eps(T), atol = zero(T))
        @test !isapprox(zeros(T, hfuns.nparam), a_nc_exact;
            rtol = 64 * √eps(T), atol = zero(T))

        # Constrained normalised STRidge with γ = 4.0 on non-unit-norm columns: verifies the
        # ridge penalty acts on normalised coordinates `D * a` (catching missing constraint scaling).
        x_sc_r = [T[T(4.0) * v[1], T(0.25) * v[2]] for v in x64]
        y_sc_r = [v .+ Δt .* T[v[2], -v[1]] for v in x_sc_r]
        data_sc_r = TrajectoryData(x_sc_r, y_sc_r, Δt)
        M_sc = zeros(T, m, hfuns.nparam)
        for k in 1:(hfuns.nparam)
            e_k[k] = one(T)
            for (idx, x₀) in enumerate(x_sc_r)
                hfuns.ż(f_buf, x₀, e_k)
                M_sc[(2 * idx - 1):(2 * idx), k] .= Δt .* f_buf
            end
            e_k[k] = zero(T)
        end
        s_sc = [norm(view(M_sc, :, k)) / Δt for k in 1:(hfuns.nparam)]
        M_sc_n = M_sc ./ transpose(s_sc)
        rhs_sc_r = reduce(vcat, [y_sc_r[i] .- x_sc_r[i] for i in eachindex(x_sc_r)])
        C_nr = T[0 0 1 0 1]
        d_nr = T[T(1.0)]
        C_nr_eff = C_nr ./ transpose(s_sc)
        ã_p_nr, Z_nr = SparseIdentification._nullspace_parametrization(C_nr_eff, d_nr)
        w_nr_exact = ((M_sc_n * Z_nr)' * (M_sc_n * Z_nr) + γ_exact * I) \
                     ((M_sc_n * Z_nr)' * (rhs_sc_r .- M_sc_n * ã_p_nr))
        a_nr_exact = (ã_p_nr .+ Z_nr * w_nr_exact) ./ s_sc
        a_nr = parameters(identify(data_sc_r,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, picard_iterations = 0, normalize_columns = true, γ = γ_exact);
            constraints = LinearConstraints(C_nr, d_nr)))
        @test eltype(a_nr) === T
        @test isapprox(a_nr, a_nr_exact; atol = 16 * √eps(T))
        @test norm(C_nr * a_nr - d_nr) ≤ 64 * eps(T) * (1 + norm(d_nr))

        # Underdetermined snapshots (m = 2 < n_free = 5) regularised by γ > 0 match exact ridge.
        data_under = TrajectoryData(x[1:1], y[1:1], Δt)
        M_under = M[1:2, :]
        rhs_under = rhs[1:2]
        a_under_exact = (M_under' * M_under + γ_exact * I) \ (M_under' * rhs_under)
        res_under = identify(data_under,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, picard_iterations = 0, γ = γ_exact))
        a_under = parameters(res_under)
        @test eltype(a_under) === T
        @test all(isfinite, a_under)
        @test isapprox(a_under, a_under_exact; atol = 16 * √eps(T))

        # Constrained STRidge exact linear-residual KKT identity (picard_iterations = 0, nloops = 0).
        y_euler = [v .+ Δt .* T[v[2], -v[1]] for v in x]
        data_euler = TrajectoryData(x, y_euler, Δt)
        rhs_euler = reduce(vcat, [y_euler[i] .- x[i] for i in eachindex(x)])
        c_cr = fixed(5, 5 => T(0.5))
        a_p_cr, Z_cr = SparseIdentification._nullspace_parametrization(
            Matrix{T}(c_cr.C), Vector{T}(c_cr.d))
        M_red = M * Z_cr
        rhs_red = rhs_euler .- M * a_p_cr
        w_cr_exact = (M_red' * M_red + γ_exact * I) \ (M_red' * rhs_red)
        a_cr_exact = a_p_cr .+ Z_cr * w_cr_exact
        a_cr_unreg = parameters(identify(data_euler,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, picard_iterations = 0, γ = zero(T));
            constraints = c_cr))
        a_cr = parameters(identify(data_euler,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, picard_iterations = 0, γ = γ_exact);
            constraints = c_cr))
        @test eltype(a_cr) === T
        @test isapprox(a_cr, a_cr_exact; atol = 16 * √eps(T))
        @test !(a_cr ≈ a_cr_unreg)
    end
end

@testset "HamiltonianSINDy with LinearConstraints" begin
    rng = MersenneTwister(4003)
    x64 = [randn(rng, 2) for _ in 1:50]

    for T in (Float32, Float64)
        Δt = T(0.01)
        R = T[cos(Δt) sin(Δt); -sin(Δt) cos(Δt)]
        x = [T.(v) for v in x64]
        y = [R * v for v in x]
        data = TrajectoryData(x, y, Δt)
        method = HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2)
        tol = 64 * eps(T)
        atol_fit = T === Float32 ? 1.0f-2 : 1e-4

        # `fixed(5, 5 => T(0.5))` (known kinetic energy).
        res_fix = identify(data, method; constraints = fixed(5, 5 => T(0.5)))
        a_fix = parameters(res_fix)
        @test eltype(a_fix) === T
        @test isapprox(a_fix[5], T(0.5); atol = tol)
        @test isapprox(a_fix[3], T(0.5); atol = atol_fit)
        @test all(iszero, a_fix[[1, 2, 4]])
        @test nterms(res_fix) == 2

        # `exclude(5, 1, 2)` preserves Float32 precision and zeros linear terms.
        res_exc = identify(data, method; constraints = exclude(5, 1, 2))
        a_exc = parameters(res_exc)
        @test eltype(a_exc) === T
        @test a_exc[1] == zero(T)
        @test a_exc[2] == zero(T)
        @test isapprox(a_exc[3], T(0.5); atol = atol_fit)
        @test isapprox(a_exc[5], T(0.5); atol = atol_fit)

        # Exchange symmetry a[3] - a[5] = 0.
        C_sym = T[0 0 1 0 -1]
        d_sym = T[0]
        res_sym = identify(data, method; constraints = LinearConstraints(C_sym, d_sym))
        a_sym = parameters(res_sym)
        @test eltype(a_sym) === T
        @test isapprox(a_sym[3], a_sym[5]; atol = tol * (1 + abs(a_sym[3])))
        @test isapprox(a_sym[3], T(0.5); atol = atol_fit)

        # `vcat(fixed(...), exclude(...))`.
        c_vcat = vcat(fixed(5, 5 => T(0.5)), exclude(5, 1, 2))
        res_vcat = identify(data, method; constraints = c_vcat)
        a_vcat = parameters(res_vcat)
        @test eltype(a_vcat) === T
        @test isapprox(a_vcat[5], T(0.5); atol = tol)
        @test a_vcat[1] == zero(T)
        @test a_vcat[2] == zero(T)

        # Nonzero fixed value below threshold (0 < |v| < λ): protected while spurious terms drop.
        v_below = T(0.01)
        res_prot = identify(data, method; constraints = fixed(5, 1 => v_below))
        a_prot = parameters(res_prot)
        @test eltype(a_prot) === T
        @test isapprox(a_prot[1], v_below; atol = tol)
        @test a_prot[2] == zero(T)
        @test a_prot[4] == zero(T)

        # Combined normalize_columns = true + LinearConstraints + γ > 0 on non-unit-norm columns.
        # Scale q ~ 4, p ~ 0.25 so s_3 != s_5 != 1 (forgetting constraint scaling breaks C * a = d).
        x_sc = [T[T(4.0) * v[1], T(0.25) * v[2]] for v in x64]
        y_sc = [R * v for v in x_sc]
        data_sc = TrajectoryData(x_sc, y_sc, Δt)
        C_sum = T[0 0 1 0 1]
        d_sum = T[T(1.0)]
        res_sum0 = identify(data_sc,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                normalize_columns = true);
            constraints = LinearConstraints(C_sum, d_sum))
        a_sum0 = parameters(res_sum0)
        @test eltype(a_sum0) === T
        @test isapprox(C_sum * a_sum0, d_sum; atol = tol * (1 + norm(d_sum)))
        @test isapprox(a_sum0[3], T(0.5); atol = atol_fit)
        @test isapprox(a_sum0[5], T(0.5); atol = atol_fit)

        # With γ = 1e-7 and Δt = 0.01, normalised ridge bias is O(γ / Δt²) = 1e-3.
        res_sum = identify(data_sc,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                normalize_columns = true, γ = T(1e-7));
            constraints = LinearConstraints(C_sum, d_sum))
        a_sum = parameters(res_sum)
        @test eltype(a_sum) === T
        @test isapprox(C_sum * a_sum, d_sum; atol = tol * (1 + norm(d_sum)))
        @test isapprox(a_sum[3], T(0.5); atol = T === Float32 ? 1.0f-2 : 1e-3)
        @test isapprox(a_sum[5], T(0.5); atol = T === Float32 ? 1.0f-2 : 1e-3)

        # Combined normalize_columns = true + below-threshold `fixed` + γ > 0.
        res_prot_ng = identify(data_sc,
            HamiltonianSINDy(λ = T(0.5), integrator_timestep = Δt, polyorder = 2,
                normalize_columns = true, γ = T(1e-7));
            constraints = fixed(5, 1 => T(0.005)))
        a_prot_ng = parameters(res_prot_ng)
        @test eltype(a_prot_ng) === T
        @test isapprox(a_prot_ng[1], T(0.005); atol = tol)
        @test a_prot_ng[2] == zero(T)
        @test a_prot_ng[4] == zero(T)

        # Constrained system whose particular solution `a_p` sits at the exact midpoint round-off
        # floor (generated by the 4-step Picard midpoint map).
        hfuns_mid = hamiltonian_functions(hamiltonian_basis(polyorder = 2), 1)
        a_mid_true = T[0, 0, 0.5, 0, 0.5]
        y_mid = map(x_sc) do x₀
            f_m = zeros(T, 2)
            x̄_m = zeros(T, 2)
            hfuns_mid.ż(f_m, x₀, a_mid_true)
            for _ in 1:4
                x̄_m .= x₀ .+ (Δt / 2) .* f_m
                hfuns_mid.ż(f_m, x̄_m, a_mid_true)
            end
            x₀ .+ Δt .* f_m
        end
        data_mid = TrajectoryData(x_sc, y_mid, Δt)
        C_comb = T[0 0 1 0 -1; 0 0 0 0 1]
        d_comb = T[T(0.0), T(0.5)]
        res_comb = identify(data_mid,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                normalize_columns = true, γ = T(1e-7));
            constraints = LinearConstraints(C_comb, d_comb))
        a_comb = parameters(res_comb)
        @test eltype(a_comb) === T
        @test isapprox(C_comb * a_comb, d_comb; atol = tol * (1 + norm(d_comb)))
        @test isapprox(a_comb[3], T(0.5); atol = tol)
        @test isapprox(a_comb[5], T(0.5); atol = tol)

        # Non-finite target on exact-midpoint data (all other residuals at 0): `_residual_at_roundoff_floor`
        # must reject `Inf` instead of passing `Inf ≤ tol * Inf` and silently returning `a_p`.
        y_mid_inf = copy(y_mid)
        y_mid_inf[1] = T[T(Inf), y_mid[1][2]]
        @test_throws r"^NonlinearLeastSquaresSolver did not converge: code = NONFINITE" identify(
            TrajectoryData(x_sc, y_mid_inf, Δt),
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                normalize_columns = true, γ = T(1e-7));
            constraints = LinearConstraints(C_comb, d_comb))

        # Exchange symmetry under normalize_columns = true with extreme column scale ratio (q ~ 100, p ~ 0.01).
        x_ex = [T[T(100.0) * v[1], T(0.01) * v[2]] for v in x64]
        y_ex = [R * v for v in x_ex]
        res_ex = identify(TrajectoryData(x_ex, y_ex, Δt),
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                normalize_columns = true);
            constraints = LinearConstraints(C_sym, d_sym))
        a_ex = parameters(res_ex)
        @test eltype(a_ex) === T
        @test norm(C_sym * a_ex - d_sym) ≤ tol * (1 + norm(d_sym))
        @test isapprox(a_ex[3], T(0.5); atol = T === Float32 ? 2.0f-2 : 1e-3)

        # Mixed-scale snapshots with a huge equilibrium state must not falsely trigger the
        # round-off-floor early exit under redundant constraints.
        big_val = T === Float32 ? Float32(1e6) : 1e14
        x_fp = vcat([T.(v) for v in x64[1:40]], [T[big_val, zero(T)]])
        y_fp = vcat([T[v[1] + Δt * v[2], v[2]] for v in x_fp[1:40]], [T[big_val, zero(T)]])
        res_fp = identify(TrajectoryData(x_fp, y_fp, Δt), method;
            constraints = exclude(5, 1))
        a_fp = parameters(res_fp)
        @test eltype(a_fp) === T
        @test isapprox(a_fp[5], T(0.5); rtol = T === Float32 ? 1.0f-2 : 1e-4)

        # Fully constrained (rank(C) == 5) bypasses nonlinear solve cleanly.
        c_full = fixed(5, 1 => zero(T), 2 => zero(T), 3 => T(0.5), 4 => zero(T),
            5 => T(0.5))
        res_full = identify(data, method; constraints = c_full)
        a_full = parameters(res_full)
        @test eltype(a_full) === T
        @test isapprox(a_full, T[0, 0, 0.5, 0, 0.5]; atol = tol)

        # Empty 0 × 5 constraint matches unconstrained result.
        c_empty = LinearConstraints(Matrix{T}(undef, 0, 5), T[])
        res_empty = identify(data, method; constraints = c_empty)
        res_uncon = identify(data, method)
        @test parameters(res_empty) == parameters(res_uncon)

        # Error handling: inconsistent constraints, wrong column count, wrong type, non-finite inputs.
        @test_throws r"^ArgumentError: .*inconsistent" identify(data, method;
            constraints = LinearConstraints(T[1 0 0 0 0; 1 0 0 0 0], T[1, 2]))
        @test_throws r"^DimensionMismatch: LinearConstraints has 4 columns, expected 5$" identify(
            data, method; constraints = exclude(4, 1))
        @test_throws r"^ArgumentError: constraints must be nothing or a LinearConstraints" identify(
            data, method; constraints = :bad)
        y_inf = copy(y)
        y_inf[1] = T[T(Inf), T(0.5)]
        @test_throws r"^NonlinearLeastSquaresSolver did not converge: code = NONFINITE" identify(
            TrajectoryData(x, y_inf, Δt), method; constraints = fixed(5, 5 => T(0.5)))
        x_inf = copy(x)
        x_inf[1] = T[T(Inf), T(0.5)]
        @test_throws r"^ArgumentError: symplectic-gradient column \d+ has non-finite norm" identify(
            TrajectoryData(x_inf, y, Δt),
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                normalize_columns = true);
            constraints = fixed(5, 5 => T(0.5)))
    end

    # Subnormal state component under normalize_columns = true + fixed (no LAPACK crash).
    Δt32 = 0.01f0
    x_sub = [Float32[1.0f-40, Float32(i)] for i in 1:20]
    y_sub = [Float32[1.0f-40 + Δt32 * Float32(i), Float32(i)] for i in 1:20]
    a_sub = parameters(identify(TrajectoryData(x_sub, y_sub, Δt32),
        HamiltonianSINDy(λ = 0.05f0, integrator_timestep = Δt32, polyorder = 2,
            normalize_columns = true);
        constraints = fixed(5, 3 => 1.0f0)))
    @test eltype(a_sub) === Float32
    @test all(isfinite, a_sub)
    @test isapprox(a_sub[3], 1.0f0; rtol = 64 * eps(Float32))

    # Multi-scale coupled constraints in HamiltonianSINDy: C couples two large-scale quadratic
    # terms to a smaller-scale linear term without injecting O(s * eps) error into ã_p_perp.
    for (T, scale_q) in ((Float32, 1.0f9), (Float64, 1.0e14))
        Δt_ms = scale_q
        hfuns_ms = hamiltonian_functions(hamiltonian_basis(polyorder = 2), 1)
        a_ms_true = T[one(T) + inv(scale_q), zero(T), inv(scale_q), zero(T), inv(scale_q)]
        rng_ms = MersenneTwister(4011)
        x_ms = [T.(scale_q .* randn(rng_ms, 2)) for _ in 1:25]
        y_ms = map(x_ms) do x₀
            f_m = zeros(T, 2)
            hfuns_ms.ż(f_m, x₀, a_ms_true)
            x₀ .+ Δt_ms .* f_m
        end
        C_ms = T[0 0 1 0 -1; -1 0 0 0 1]
        d_ms = T[zero(T), -one(T)]
        a_ms = parameters(identify(TrajectoryData(x_ms, y_ms, Δt_ms),
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt_ms, polyorder = 2,
                nloops = 0, picard_iterations = 0, normalize_columns = true);
            constraints = LinearConstraints(C_ms, d_ms)))
        @test eltype(a_ms) === T
        @test isapprox(a_ms[1], one(T) + inv(scale_q); rtol = 64 * eps(T))
        @test isapprox(a_ms[3], inv(scale_q); rtol = 64 * eps(T))
        @test isapprox(a_ms[5], inv(scale_q); rtol = 64 * eps(T))
    end

    # Translated Float32 trajectory whose nonzero displacement sits below 8 * eps(Float32) * |x₀|
    # must still invoke the nonlinear solver and recover H = 0.5 p rather than returning zero.
    d_trans_big = TrajectoryData(
        [Float32[1_000_000.0f0, 0.0f0]], [Float32[1_000_000.5f0, 0.0f0]], 1.0f0)
    d_trans_zero = TrajectoryData(
        [Float32[0.0f0, 0.0f0]], [Float32[0.5f0, 0.0f0]], 1.0f0)
    m_trans = HamiltonianSINDy(; polyorder = 1, λ = 0.05f0, integrator_timestep = 1.0f0)
    a_trans_big = parameters(identify(d_trans_big, m_trans; constraints = exclude(2, 1)))
    a_trans_zero = parameters(identify(d_trans_zero, m_trans; constraints = exclude(2, 1)))
    @test eltype(a_trans_big) === Float32
    @test a_trans_big[1] === 0.0f0
    @test isapprox(a_trans_big[2], 0.5f0; rtol = 1.0f-4)
    @test isapprox(a_trans_big, a_trans_zero; rtol = 1.0f-4)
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
        for γ_inexact in (1.0e-3, 1.0e-46, 1.0e39)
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

    # Finite Θ_H and b_H that overflow inside least-squares are rejected rather than returning NaN.
    z_ov = [isodd(j) ? 4e307 : -4e307 for i in 1:2, j in 1:5]
    ż_ov = [isodd(j) ? 1e308 : -1e308 for i in 1:2, j in 1:5]
    @test_throws r"^ArgumentError: linear Hamiltonian SINDy regression produced non-finite coefficients$" identify(
        SINDyData(z_ov, ż_ov), HamiltonianSINDy(λ = 0.05, polyorder = 2))
end
