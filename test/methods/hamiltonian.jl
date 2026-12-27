using GeometricBase: GeometricBase, interface_violations
using GeometricEquations: GeometricEquations, HODEProblem, ODEProblem
using GeometricIntegrators: ImplicitMidpoint, integrate
using GeometricSolvers: LeastSquaresProblem, QRFactorization, SVDFactorization
using LinearAlgebra
using Random
using SparseIdentification
using Test

using SparseIdentification: hamilGrad_func_builder, isenergypreserving, issymplectic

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

    # Finite Θ_H and b_H that overflow inside least-squares are rejected rather than returning NaN.
    z_ov = [isodd(j) ? 4e307 : -4e307 for i in 1:2, j in 1:5]
    ż_ov = [isodd(j) ? 1e308 : -1e308 for i in 1:2, j in 1:5]
    @test_throws r"^ArgumentError: linear Hamiltonian SINDy regression produced non-finite coefficients$" identify(
        SINDyData(z_ov, ż_ov), HamiltonianSINDy(λ = 0.05, polyorder = 2))
end

# ── Noncanonical and Poisson structure matrices B(z) ─────────────────────────────────────────

struct ZeroBasedSkewMatrix{T, M <: AbstractMatrix{T}} <: AbstractMatrix{T}
    parent::M
end
Base.size(a::ZeroBasedSkewMatrix) = size(a.parent)
Base.axes(a::ZeroBasedSkewMatrix) = map(n -> 0:(n - 1), size(a.parent))
Base.getindex(a::ZeroBasedSkewMatrix, i::Int, j::Int) = a.parent[i + 1, j + 1]

struct ZeroBasedStateVector{T, V <: AbstractVector{T}} <: AbstractVector{T}
    parent::V
end
Base.size(a::ZeroBasedStateVector) = size(a.parent)
Base.axes(a::ZeroBasedStateVector) = (0:(length(a.parent) - 1),)
Base.getindex(a::ZeroBasedStateVector, i::Int) = a.parent[i + 1]

struct GradedFieldFunctor{T}
    B0::T
    B1::T
end
function (g::GradedFieldFunctor)(z)
    b3 = g.B0 + g.B1 * z[1]
    z0 = zero(b3)
    o1 = one(b3)
    return [z0 z0 o1 z0; z0 z0 z0 o1; -o1 z0 z0 b3; z0 -o1 -b3 z0]
end

struct NonCallableStructure end

# Implicit-midpoint step matching the exact Picard iteration used by TrajectoryData flow-map fits.
function _noncanon_midpoint_step(rhs, z0::Vector{T}, Δt::T, picard::Int) where {T}
    half_dt = Δt / T(2)
    f = rhs(z0)
    for _ in 1:picard
        f = rhs(z0 .+ half_dt .* f)
    end
    return z0 .+ Δt .* f
end

# Charged particle equations in (x₁, x₂, v₁, v₂) with H = (v₁² + v₂²)/2 - E₀ x₁ and B₃(x₁) = B₀ + B₁ x₁.
function _charged_particle_B(z, B0, B1)
    b3 = B0 + B1 * z[1]
    z0 = zero(b3)
    o1 = one(b3)
    return [z0 z0 o1 z0; z0 z0 z0 o1; -o1 z0 z0 b3; z0 -o1 -b3 z0]
end

function _charged_particle_B_numeric(z::AbstractVector{<:Real}, B0, B1)
    # Branch on scalar ordering so Symbolics.Num throws and forces the numeric-only fallback path,
    # while real floats and ForwardDiff.Dual still propagate cleanly.
    b3 = z[1] > -Inf ? (B0 + B1 * z[1]) : (B0 + B1 * z[1])
    z0 = zero(b3)
    o1 = one(b3)
    return [z0 z0 o1 z0; z0 z0 z0 o1; -o1 z0 z0 b3; z0 -o1 -b3 z0]
end

function _charged_particle_rhs(z, E0, B0, B1)
    b3 = B0 + B1 * z[1]
    return [z[3], z[4], E0 + b3 * z[4], -b3 * z[3]]
end

# 3D free rigid body on so(3)*: L̇ = L × (I⁻¹ L) = B(L) ∇H(L).
function _rigid_body_B(L)
    z0 = zero(L[1])
    return [z0 -L[3] L[2]; L[3] z0 -L[1]; -L[2] L[1] z0]
end

function _rigid_body_B_numeric(L::AbstractVector{<:Real})
    z0 = L[1] > -Inf ? zero(L[1]) : zero(L[1])
    return [z0 -L[3] L[2]; L[3] z0 -L[1]; -L[2] L[1] z0]
end

function _rigid_body_rhs(L, invI)
    Ω1, Ω2, Ω3 = L[1] * invI[1], L[2] * invI[2], L[3] * invI[3]
    return [L[2] * Ω3 - L[3] * Ω2, L[3] * Ω1 - L[1] * Ω3, L[1] * Ω2 - L[2] * Ω1]
end

@testset "Symplectic and Poisson structure types, guards, traits, and accessors" begin
    # Exported hierarchy.
    @test CanonicalSymplectic() isa AbstractSymplecticStructure
    @test ConstantStructure([0 1; -1 0]) isa AbstractSymplecticStructure
    @test PoissonStructure(_rigid_body_B) isa AbstractSymplecticStructure

    # ConstantStructure accepts valid skew matrices across numeric types and scales.
    for T in (Float16, Float32, Float64, BigFloat)
        B = T[0 1; -1 0]
        cs = ConstantStructure(B)
        @test cs.B isa Matrix{T}
        @test cs.B == B
    end
    let
        cs_int = ConstantStructure([0 1; -1 0])
        @test cs_int.B isa Matrix{Int}
        cs_rat = ConstantStructure([0//1 1//2; -1//2 0//1])
        @test cs_rat.B isa Matrix{Rational{Int}}
        cs_real = ConstantStructure(Matrix{Real}([0.0 1.0; -1.0 0.0]))
        @test cs_real.B isa Matrix{Float64}
    end

    # Complex skew-symmetric (Bᵀ = -B, NOT skew-Hermitian B' = -B) distinguishes transpose vs adjoint.
    let
        B_cskew = ComplexF64[0 im; -im 0]
        @test ConstantStructure(B_cskew).B == B_cskew
        B_csym = ComplexF64[0 im; im 0]
        @test_throws r"^ArgumentError: ConstantStructure must be skew-symmetric" ConstantStructure(B_csym)
    end

    # Scale extremes and skew-symmetry tolerance bracket (64 * eps(R) * max(1, norm(B))).
    for T in (Float32, Float64)
        for s in (T(1e-8), T(1e8), T === Float32 ? Float32(1e30) : 1e300)
            B_sc = s .* T[0 1; -1 0]
            @test ConstantStructure(B_sc).B == B_sc
        end
        # Scale extremes near floatmax: valid skew passes while non-skew whose norm overflows fails.
        fm = floatmax(T)
        @test ConstantStructure(T[0 T(0.8)*fm; -T(0.8)*fm 0]) isa ConstantStructure{T}
        @test_throws r"^ArgumentError: ConstantStructure must be skew-symmetric" ConstantStructure(
            T[0 T(0.8)*fm; -T(0.7)*fm 0])
        # Near-skew matrix strictly inside tolerance passes; strictly outside tolerance fails.
        δ_ok = T(10) * eps(T)
        δ_bad = T(200) * eps(T)
        @test ConstantStructure(T[0 1; -(1 + δ_ok) 0]) isa ConstantStructure{T}
        @test_throws r"^ArgumentError: ConstantStructure must be skew-symmetric" ConstantStructure(
            T[0 1; -(1 + δ_bad) 0])
    end

    # Defensive copy: mutating caller's matrix after construction does not mutate ConstantStructure.
    let
        B_mut = [0.0 1.0; -1.0 0.0]
        cs = ConstantStructure(B_mut)
        B_mut[1, 2] = 999.0
        @test cs.B[1, 2] == 1.0
    end

    # Invalid ConstantStructure inputs: non-square, < 2×2, offset, non-numeric, non-finite, non-skew.
    @test_throws r"^DimensionMismatch: ConstantStructure must be square, got size \(2, 3\)$" ConstantStructure(
        zeros(2, 3))
    @test_throws r"^DimensionMismatch: ConstantStructure must be square, got size \(3, 2\)$" ConstantStructure(
        zeros(3, 2))
    @test_throws r"^ArgumentError: ConstantStructure must have dimension ≥ 2, got 0$" ConstantStructure(
        zeros(0, 0))
    @test_throws r"^ArgumentError: ConstantStructure must have dimension ≥ 2, got 1$" ConstantStructure(
        zeros(1, 1))
    @test_throws r"^ArgumentError: offset arrays are not supported" ConstantStructure(
        ZeroBasedSkewMatrix([0.0 1.0; -1.0 0.0]))
    @test_throws r"^ArgumentError: ConstantStructure must have numeric entries" ConstantStructure(
        ["a" "b"; "c" "d"])
    for bad_val in (NaN, Inf, -Inf)
        @test_throws r"^ArgumentError: ConstantStructure contains non-finite entries$" ConstantStructure(
            [0.0 bad_val; -bad_val 0.0])
    end
    @test_throws r"^ArgumentError: ConstantStructure must be skew-symmetric" ConstantStructure(
        [0.0 1.0; 1.0 0.0])
    @test_throws r"^ArgumentError: ConstantStructure must be skew-symmetric" ConstantStructure(
        [1.0 0.0; 0.0 1.0])
    @test_throws r"^ArgumentError: ConstantStructure must be skew-symmetric" ConstantStructure(
        Float16[0 1; 1 0])
    @test_throws r"^ArgumentError: ConstantStructure must be skew-symmetric" ConstantStructure(
        [0 typemax(Int); typemax(Int) 0])

    # PoissonStructure accepts functions, closures, and functors; rejects non-callables.
    @test PoissonStructure(GradedFieldFunctor(1.0, 0.5)) isa PoissonStructure
    for bad_p in (42, :bad, [0 1; -1 0], CanonicalSymplectic(), NonCallableStructure())
        @test_throws r"^ArgumentError: PoissonStructure expects a callable B\(z\)" PoissonStructure(
            bad_p)
    end

    # hamiltonian_functions for canonical, ConstantStructure, bare matrix, and PoissonStructure.
    let
        basis = hamiltonian_basis(polyorder = 2)
        hf_can = hamiltonian_functions(basis, 1)
        @test hf_can.d == 1
        @test statedimension(hf_can) == 2
        @test hf_can.structure === CanonicalSymplectic()
        @test hf_can.v !== nothing && hf_can.f !== nothing
        @test hf_can.H(0.0, [2.0], [3.0], (a = [0.0, 0.0, 0.5, 0.0, 0.5],)) ≈ 6.5

        # 6-argument canonical constructor defaults to CanonicalSymplectic().
        hf_can6 = HamiltonianFunctions(
            hf_can.H, hf_can.v, hf_can.f, hf_can.ż, hf_can.d, hf_can.nparam)
        @test statedimension(hf_can6) == 2
        @test hf_can6.structure === CanonicalSymplectic()

        @test_throws r"^ArgumentError: number of degrees of freedom d must be ≥ 1, got 0$" hamiltonian_functions(
            basis, 0)

        # ConstantStructure and bare skew matrix.
        B4 = [0.0 0.0 1.0 0.0; 0.0 0.0 0.0 1.0; -1.0 0.0 0.0 1.5; 0.0 -1.0 -1.5 0.0]
        hf_const = hamiltonian_functions(basis, 4; structure = ConstantStructure(B4))
        hf_bare = hamiltonian_functions(basis, 4; structure = B4)
        @test hf_const.d == 0
        @test statedimension(hf_const) == 4
        @test hf_const.v === nothing && hf_const.f === nothing
        @test hf_bare.structure isa ConstantStructure
        a_cp = zeros(14)
        a_cp[1] = -0.5
        a_cp[12] = 0.5
        a_cp[14] = 0.5
        for T in (Float32, Float64)
            z = T[0.4, -0.7, 1.3, -0.9]
            out_c = zeros(T, 4)
            out_b = zeros(T, 4)
            hf_const.ż(out_c, z, T.(a_cp))
            hf_bare.ż(out_b, z, T.(a_cp))
            expected = _charged_particle_rhs(z, T(0.5), T(1.5), zero(T))
            @test isapprox(out_c, expected; rtol = 16 * eps(T))
            @test isapprox(out_b, expected; rtol = 16 * eps(T))
            @test isapprox(hf_const.H(zero(T), z, (a = T.(a_cp),)),
                T(0.5) * (z[3]^2 + z[4]^2) - T(0.5) * z[1]; rtol = 16 * eps(T))
        end

        # Complex ConstantStructure compiles, evaluates cleanly, and isolates post-construction B mutation.
        B_cmplx = ComplexF64[0 im; -im 0]
        cs_cmplx = ConstantStructure(B_cmplx)
        hf_cmplx = hamiltonian_functions(basis, 2; structure = cs_cmplx)
        out_cmplx = zeros(ComplexF64, 2)
        hf_cmplx.ż(out_cmplx, ComplexF64[1.2, -0.7], ComplexF64[0, 0, 0.5, 0, 0.5])
        @test isapprox(out_cmplx, B_cmplx * ComplexF64[1.2, -0.7]; rtol = 16 * eps(Float64))
        cs_cmplx.B[1, 2] = 99.0im
        out_cmplx_after = zeros(ComplexF64, 2)
        hf_cmplx.ż(out_cmplx_after, ComplexF64[1.2, -0.7], ComplexF64[0, 0, 0.5, 0, 0.5])
        @test out_cmplx_after == out_cmplx

        # Dimension mismatch on ConstantStructure.
        @test_throws r"^DimensionMismatch: state dimension 3 does not match ConstantStructure matrix size \(4, 4\)$" hamiltonian_functions(
            basis, 3; structure = ConstantStructure(B4))

        # Symbolic-traceable and numeric-only PoissonStructure.
        hf_psym = hamiltonian_functions(
            basis, 4; structure = PoissonStructure(z -> _charged_particle_B(z, 1.0, 0.5)))
        hf_pnum = hamiltonian_functions(basis, 4;
            structure = PoissonStructure(z -> _charged_particle_B_numeric(z, 1.0, 0.5)))
        @test !(hf_psym.ż isa SparseIdentification._NumericPoissonField)
        @test hf_pnum.ż isa SparseIdentification._NumericPoissonField
        @test hf_psym.d == 0 && statedimension(hf_psym) == 4
        @test hf_pnum.d == 0 && statedimension(hf_pnum) == 4
        @test hf_psym.v === nothing && hf_psym.f === nothing
        @test hf_pnum.v === nothing && hf_pnum.f === nothing
        for T in (Float32, Float64)
            z = T[0.8, -0.3, 1.1, -0.6]
            out_s = zeros(T, 4)
            out_n = zeros(T, 4)
            hf_psym.ż(out_s, z, T.(a_cp))
            hf_pnum.ż(out_n, z, T.(a_cp))
            expected = _charged_particle_rhs(z, T(0.5), T(1.0), T(0.5))
            @test isapprox(out_s, expected; rtol = 16 * eps(T))
            @test isapprox(out_n, expected; rtol = 16 * eps(T))
        end

        # 3-argument hamiltonian_functions forwards structure.
        hf_3arg = hamiltonian_functions(3, 2, 0; structure = PoissonStructure(_rigid_body_B))
        @test statedimension(hf_3arg) == 3

        # Invalid structure / dimension / Poisson return errors.
        @test_throws r"^ArgumentError: structure must be an AbstractSymplecticStructure or skew-symmetric AbstractMatrix" hamiltonian_functions(
            basis, 2; structure = :bad)
        @test_throws r"^ArgumentError: state dimension must be ≥ 2 for PoissonStructure, got 1$" hamiltonian_functions(
            basis, 1; structure = PoissonStructure(_rigid_body_B))
        @test_throws r"^DimensionMismatch: PoissonStructure B\(z\) returned size \(2, 2\), expected \(3, 3\)$" hamiltonian_functions(
            basis, 3; structure = PoissonStructure(z -> [0.0 1.0; -1.0 0.0]))
        @test_throws r"^ArgumentError: PoissonStructure callable B\(z\) must return an AbstractMatrix" hamiltonian_functions(
            basis, 2; structure = PoissonStructure(z -> 42))
        @test_throws r"^ArgumentError: offset arrays are not supported" hamiltonian_functions(
            basis, 2;
            structure = PoissonStructure(z -> ZeroBasedSkewMatrix([0.0 1.0; -1.0 0.0])))
        @test_throws r"^ArgumentError: offset arrays are not supported" hamiltonian_functions(
            basis, 2;
            structure = PoissonStructure(z -> ZeroBasedSkewMatrix(zeros(3, 3))))
        # ast-grep-ignore: test-throws-bare-type (InterruptException has no message field)
        @test_throws InterruptException hamiltonian_functions(
            basis, 2; structure = PoissonStructure(z -> throw(InterruptException())))

        # Numeric-only PoissonStructure returning wrong shape / non-matrix / offset matrix throws on call.
        hf_num_bad_sz = hamiltonian_functions(basis, 3;
            structure = PoissonStructure(z -> (z[1] > -Inf ? [0.0 1.0; -1.0 0.0] :
                                               [0.0 1.0; -1.0 0.0])))
        @test_throws r"^DimensionMismatch: PoissonStructure B\(z\) returned size \(2, 2\), expected \(3, 3\)$" hf_num_bad_sz.ż(
            zeros(3), ones(3), ones(hf_num_bad_sz.nparam))
        hf_num_nonmat = hamiltonian_functions(basis, 2;
            structure = PoissonStructure(z -> (z[1] > -Inf ? 42 : 42)))
        @test_throws r"^ArgumentError: PoissonStructure callable B\(z\) must return an AbstractMatrix" hf_num_nonmat.ż(
            zeros(2), ones(2), ones(hf_num_nonmat.nparam))
        hf_num_off = hamiltonian_functions(basis, 2;
            structure = PoissonStructure(z -> (z[1] > -Inf ?
                                               ZeroBasedSkewMatrix([0.0 1.0; -1.0 0.0]) :
                                               ZeroBasedSkewMatrix([0.0 1.0; -1.0 0.0]))))
        @test_throws r"^ArgumentError: offset arrays are not supported" hf_num_off.ż(
            zeros(2), ones(2), ones(hf_num_off.nparam))
        hf_num_off_sz = hamiltonian_functions(basis, 2;
            structure = PoissonStructure(z -> (z[1] > -Inf ?
                                               ZeroBasedSkewMatrix(zeros(3, 3)) :
                                               ZeroBasedSkewMatrix(zeros(3, 3)))))
        @test_throws r"^ArgumentError: offset arrays are not supported" hf_num_off_sz.ż(
            zeros(2), ones(2), ones(hf_num_off_sz.nparam))

        # Symbolic expressions containing non-finite literals (NaN * z[1], Inf * z[1], etc.)
        # fall back to _NumericPoissonField rather than compiling into symbolic ż.
        for B_nonfin in (
            z -> [0 NaN * z[1]; -NaN * z[1] 0],
            z -> [0 Inf * z[1]; -Inf * z[1] 0],
            z -> [0 (-Inf) * z[1]; Inf * z[1] 0],
            z -> [0 sin(Inf * z[1]); -sin(Inf * z[1]) 0]
        )
            hf_nf = hamiltonian_functions(basis, 2; structure = PoissonStructure(B_nonfin))
            @test hf_nf.ż isa SparseIdentification._NumericPoissonField
        end
    end

    # HamiltonianSINDy structure storage, traits, GeometricBase interface, accessors, and show.
    let
        B2 = [0 1; -1 0]
        m_can = HamiltonianSINDy(polyorder = 2)
        m_cs = HamiltonianSINDy(polyorder = 2; structure = ConstantStructure(B2))
        m_bare = HamiltonianSINDy(polyorder = 2; structure = B2)
        m_pois = HamiltonianSINDy(polyorder = 2; structure = PoissonStructure(_rigid_body_B))

        @test m_can.structure === CanonicalSymplectic()
        @test m_cs.structure isa ConstantStructure{Int}
        @test m_bare.structure isa ConstantStructure{Int}
        @test m_pois.structure isa PoissonStructure

        @test issymplectic(m_can) === true
        @test issymplectic(m_cs) === false
        @test issymplectic(m_bare) === false
        @test issymplectic(m_pois) === false
        for m in (m_can, m_cs, m_bare, m_pois)
            @test isenergypreserving(m) === true
            @test isempty(interface_violations(m))
        end

        @test_throws r"^ArgumentError: structure must be an AbstractSymplecticStructure or skew-symmetric AbstractMatrix" HamiltonianSINDy(
            polyorder = 2; structure = :bad)

        # Result accessors and show for canonical and noncanonical results.
        hf_can = hamiltonian_functions(hamiltonian_basis(polyorder = 2), 1)
        res_can = HamiltonianSINDyResult(m_can, [0.0, 0.0, 0.5, 0.0, 0.5], hf_can)
        @test statedimension(res_can) == 2
        @test degreesoffreedom(res_can) == 1
        @test occursin("1 degrees of freedom", sprint(show, res_can))

        hf_rb = hamiltonian_functions(
            PolynomialBasis(2), 3; structure = PoissonStructure(_rigid_body_B))
        res_rb = HamiltonianSINDyResult(m_pois, [0.5, 0.0, 0.0, 0.25, 0.0, 0.125], hf_rb)
        @test statedimension(res_rb) == 3
        @test_throws r"^ArgumentError: degreesoffreedom is only defined for canonical Hamiltonian systems" degreesoffreedom(
            res_rb)
        s_rb = sprint(show, res_rb)
        @test occursin("state dimension 3", s_rb)
        @test occursin("PoissonStructure", s_rb)

        hf_cs2 = hamiltonian_functions(
            hamiltonian_basis(polyorder = 2), 2; structure = ConstantStructure(B2))
        res_cs2 = HamiltonianSINDyResult(m_cs, [0.0, 0.0, 0.5, 0.0, 0.5], hf_cs2)
        @test statedimension(res_cs2) == 2
        @test_throws r"^ArgumentError: degreesoffreedom is only defined for canonical Hamiltonian systems" degreesoffreedom(
            res_cs2)
        s_cs2 = sprint(show, res_cs2)
        @test occursin("state dimension 2", s_cs2)
        @test occursin("ConstantStructure", s_cs2)
        @test_throws r"^ArgumentError: HODEProblem requires a canonical HamiltonianSINDyResult" HODEProblem(
            res_cs2, (0.0, 1.0), 0.01, [1.0], [0.0])

        # Direct sparsify(::TrajectoryData) validates hfuns state dimension.
        td2 = TrajectoryData([[1.0, 0.0], [0.0, 1.0]], [[0.0, -1.0], [1.0, 0.0]], 0.01)
        @test_throws r"^DimensionMismatch: TrajectoryData has state dimension 2, expected 3 for HamiltonianFunctions with state dimension 3$" sparsify(
            m_pois, hf_rb, td2, NonlinearLeastSquaresSolver())
        hf_can2 = hamiltonian_functions(hamiltonian_basis(polyorder = 2), 2)
        @test_throws r"^DimensionMismatch: TrajectoryData has state dimension 2, expected 4 for HamiltonianFunctions with 2 degrees of freedom$" sparsify(
            m_can, hf_can2, td2, NonlinearLeastSquaresSolver())
    end
end

@testset "Noncanonical charged particle (uniform & graded B) and canonical control" begin
    rng = MersenneTwister(5101)
    E0_64 = 0.5
    B0_64 = 1.0
    B1_64 = 0.5
    B_const_64 = [0.0 0.0 1.0 0.0; 0.0 0.0 0.0 1.0; -1.0 0.0 0.0 B0_64;
                  0.0 -1.0 -B0_64 0.0]
    B_const_int = [0 0 1 0; 0 0 0 1; -1 0 0 1; 0 -1 -1 0]

    # Basis order for 4D hamiltonian_basis(polyorder = 2):
    #   1..4: x₁, x₂, v₁, v₂
    #   5..14: x₁², x₁x₂, x₁v₁, x₁v₂, x₂², x₂v₁, x₂v₂, v₁², v₁v₂, v₂²
    # True H = 0.5(v₁² + v₂²) - E₀ x₁ => a[1] = -0.5, a[12] = 0.5, a[14] = 0.5.
    z_samples64 = [randn(rng, 4) for _ in 1:80]

    for T in (Float32, Float64)
        E0, B0, B1 = T(E0_64), T(B0_64), T(B1_64)
        a_true = zeros(T, 14)
        a_true[1] = -E0
        a_true[12] = T(0.5)
        a_true[14] = T(0.5)
        atol_lin = T === Float32 ? 1.0f-3 : 1e-5
        atol_flow = T === Float32 ? 1.0f-3 : 1e-4

        z_vec = [T.(v) for v in z_samples64]
        Z_mat = reduce(hcat, z_vec)

        # ── (1) Uniform magnetic field B₃ = B₀ = 1.0 (ConstantStructure & bare matrix) ──
        dZ_unif = reduce(hcat, [_charged_particle_rhs(z, E0, B0, zero(T)) for z in z_vec])
        sd_unif = SINDyData(Z_mat, dZ_unif)

        for st in (ConstantStructure(T.(B_const_64)), T.(B_const_64),
            ConstantStructure(B_const_int))
            res_u = identify(sd_unif,
                HamiltonianSINDy(λ = T(0.05), polyorder = 2; structure = st))
            a_u = parameters(res_u)
            @test eltype(a_u) === T
            @test statedimension(res_u) == 4
            @test nterms(res_u) == 3
            @test all(iszero, a_u[setdiff(1:14, [1, 12, 14])])
            @test isapprox(a_u, a_true; atol = atol_lin)
        end

        # Flow-map TrajectoryData with uniform B₃ across multiple seeds (implicit midpoint pairs).
        Δt = T(0.02)
        picard = 4
        rhs_u(z) = _charged_particle_rhs(z, E0, B0, zero(T))
        for seed in (5111, 5112, 5113)
            rng_s = MersenneTwister(seed)
            xs_u = [T.(randn(rng_s, 4)) for _ in 1:60]
            ys_u = [_noncanon_midpoint_step(rhs_u, x, Δt, picard) for x in xs_u]
            res_tu = identify(TrajectoryData(xs_u, ys_u, Δt),
                HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                    picard_iterations = picard; structure = ConstantStructure(T.(B_const_64))))
            a_tu = parameters(res_tu)
            @test eltype(a_tu) === T
            @test nterms(res_tu) == 3
            @test all(iszero, a_tu[setdiff(1:14, [1, 12, 14])])
            @test isapprox(a_tu, a_true; atol = atol_flow)
        end

        # Must-fail canonical control on the exact same noncanonical (x, v) data.
        res_can_sd = identify(sd_unif, HamiltonianSINDy(λ = T(0.05), polyorder = 2))
        vf_can = HamiltonianSINDyVectorField(res_can_sd)
        pred_can = reduce(hcat, [vf_can(zeros(T, 4), z) for z in z_vec])
        rel_err_can = norm(pred_can .- dZ_unif) / norm(dZ_unif)
        @test rel_err_can > T(0.1)
        @test !isapprox(parameters(res_can_sd), a_true; atol = T(0.1))

        # ── (2) Graded magnetic field B₃(x₁) = B₀ + B₁ x₁ (PoissonStructure, symbolic & numeric) ──
        dZ_grad = reduce(hcat, [_charged_particle_rhs(z, E0, B0, B1) for z in z_vec])
        sd_grad = SINDyData(Z_mat, dZ_grad)
        ps_sym = PoissonStructure(z -> _charged_particle_B(z, B0, B1))
        ps_num = PoissonStructure(z -> _charged_particle_B_numeric(z, B0, B1))
        ps_fun = PoissonStructure(GradedFieldFunctor(B0, B1))

        for ps in (ps_sym, ps_num, ps_fun)
            res_g = identify(sd_grad,
                HamiltonianSINDy(λ = T(0.05), polyorder = 2; structure = ps))
            a_g = parameters(res_g)
            @test eltype(a_g) === T
            @test statedimension(res_g) == 4
            @test nterms(res_g) == 3
            @test all(iszero, a_g[setdiff(1:14, [1, 12, 14])])
            @test isapprox(a_g, a_true; atol = atol_lin)
        end

        # Must-fail canonical control on graded-field (x, v) data.
        res_can_g = identify(sd_grad, HamiltonianSINDy(λ = T(0.05), polyorder = 2))
        vf_can_g = HamiltonianSINDyVectorField(res_can_g)
        pred_can_g = reduce(hcat, [vf_can_g(zeros(T, 4), z) for z in z_vec])
        @test norm(pred_can_g .- dZ_grad) / norm(dZ_grad) > T(0.1)

        # Flow-map TrajectoryData with graded B₃ (symbolic + numeric-only + multi-seed).
        rhs_g(z) = _charged_particle_rhs(z, E0, B0, B1)
        for seed in (5121, 5122, 5123)
            rng_s = MersenneTwister(seed)
            xs_g = [T.(randn(rng_s, 4)) for _ in 1:60]
            ys_g = [_noncanon_midpoint_step(rhs_g, x, Δt, picard) for x in xs_g]
            td_g = TrajectoryData(xs_g, ys_g, Δt)

            res_tgs = identify(td_g,
                HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                    picard_iterations = picard; structure = ps_sym))
            a_tgs = parameters(res_tgs)
            @test eltype(a_tgs) === T
            @test nterms(res_tgs) == 3
            @test all(iszero, a_tgs[setdiff(1:14, [1, 12, 14])])
            @test isapprox(a_tgs, a_true; atol = atol_flow)

            if seed == 5121
                res_tgn = identify(td_g,
                    HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                        picard_iterations = picard; structure = ps_num))
                a_tgn = parameters(res_tgn)
                @test eltype(a_tgn) === T
                @test nterms(res_tgn) == 3
                @test all(iszero, a_tgn[setdiff(1:14, [1, 12, 14])])
                @test isapprox(a_tgn, a_true; atol = atol_flow)

                # Must-fail canonical control on TrajectoryData.
                res_can_td = identify(td_g,
                    HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                        picard_iterations = picard))
                vf_ctd = HamiltonianSINDyVectorField(res_can_td)
                pred_ctd = reduce(hcat, [vf_ctd(zeros(T, 4), z) for z in xs_g])
                true_ctd = reduce(hcat, [rhs_g(z) for z in xs_g])
                @test norm(pred_ctd .- true_ctd) / norm(true_ctd) > T(0.1)
            end
        end

        # Non-concrete Matrix{Real} / Vector{Real} snapshots, normalize_columns, γ, LinearConstraints.
        res_real = identify(SINDyData(Matrix{Real}(Z_mat), Matrix{Real}(dZ_grad)),
            HamiltonianSINDy(λ = T(0.05), polyorder = 2, normalize_columns = true,
                γ = T(1e-8); structure = ps_sym);
            constraints = fixed(14, 1 => -E0))
        a_real = parameters(res_real)
        @test eltype(a_real) === T
        @test nterms(res_real) == 3
        @test isapprox(a_real, a_true; atol = atol_lin)

        # ODEProblem round-trip integration and energy conservation, plus HODEProblem refusal.
        res_cp = identify(sd_grad,
            HamiltonianSINDy(λ = T(0.05), polyorder = 2; structure = ps_sym))
        z0_cp = T[0.2, -0.3, 1.1, 0.4]
        prob_cp = ODEProblem(res_cp, (zero(T), T(2.0)), T(0.01), z0_cp)
        @test prob_cp isa ODEProblem
        inv_cp = GeometricEquations.invariants(prob_cp)
        @test haskey(inv_cp, :H)
        sol_cp = integrate(prob_cp, ImplicitMidpoint())
        @test all(n -> all(isfinite, sol_cp.q[n]), eachindex(sol_cp.q))
        H0_cp = inv_cp.H(zero(T), sol_cp.q[0], prob_cp.parameters)
        H_err_cp = maximum(
            abs(inv_cp.H(sol_cp.t[n], sol_cp.q[n], prob_cp.parameters) - H0_cp) /
            max(one(T), abs(H0_cp)) for n in eachindex(sol_cp.q))
        @test H_err_cp < T(1e-4)
        _, inv_rel_err = SparseIdentification.GeometricSolutions.compute_invariant_error(
            sol_cp.t, sol_cp.q, prob_cp.parameters, inv_cp.H)
        @test maximum(abs, inv_rel_err) < T(1e-4)

        # ODEProblem honours custom `parameters = (a = ...)` consistently in v and H.
        prob_cp_scaled = ODEProblem(res_cp, (zero(T), T(1.0)), T(0.01), z0_cp;
            parameters = (a = T(2) .* parameters(res_cp),))
        dz_orig = zeros(T, 4)
        dz_scaled = zeros(T, 4)
        prob_cp.functions.v(dz_orig, zero(T), z0_cp, prob_cp.parameters)
        prob_cp_scaled.functions.v(dz_scaled, zero(T), z0_cp, prob_cp_scaled.parameters)
        @test isapprox(dz_scaled, T(2) .* dz_orig; rtol = 16 * eps(T))
        H_scaled = GeometricEquations.invariants(prob_cp_scaled).H(
            zero(T), z0_cp, prob_cp_scaled.parameters)
        @test isapprox(H_scaled, T(2) * H0_cp; rtol = 16 * eps(T))

        @test_throws r"^ArgumentError: HODEProblem requires a canonical HamiltonianSINDyResult" HODEProblem(
            res_cp, (zero(T), T(1.0)), T(0.01), z0_cp[1:2], z0_cp[3:4])

        # ODEProblem rejects missing, non-vector, offset, or wrong-length parameters.a, and
        # noncanonical invariant rejects wrong-length or offset state vectors and bad params.
        @test_throws r"^DimensionMismatch: parameters\.a has length 0, expected 14$" ODEProblem(
            res_cp, (zero(T), T(1.0)), T(0.01), z0_cp; parameters = (a = T[],))
        @test_throws r"^DimensionMismatch: parameters\.a has length 2, expected 14$" ODEProblem(
            res_cp, (zero(T), T(1.0)), T(0.01), z0_cp; parameters = (a = T[1, 2],))
        @test_throws r"^DimensionMismatch: parameters\.a has length 15, expected 14$" ODEProblem(
            res_cp, (zero(T), T(1.0)), T(0.01), z0_cp; parameters = (a = ones(T, 15),))
        @test_throws r"^ArgumentError: parameters must provide an AbstractVector field :a" ODEProblem(
            res_cp, (zero(T), T(1.0)), T(0.01), z0_cp; parameters = (b = one(T),))
        @test_throws r"^ArgumentError: parameters must provide an AbstractVector field :a" ODEProblem(
            res_cp, (zero(T), T(1.0)), T(0.01), z0_cp; parameters = (a = one(T),))
        @test_throws r"^ArgumentError: offset arrays are not supported" ODEProblem(
            res_cp, (zero(T), T(1.0)), T(0.01), z0_cp;
            parameters = (a = ZeroBasedStateVector(ones(T, 14)),))
        @test_throws r"^DimensionMismatch: Hamiltonian invariant expects state length 4, got 2$" inv_cp.H(
            zero(T), z0_cp[1:2], prob_cp.parameters)
        @test_throws r"^ArgumentError: offset arrays are not supported" inv_cp.H(
            zero(T), ZeroBasedStateVector(z0_cp), prob_cp.parameters)
        @test_throws r"^DimensionMismatch: parameters\.a has length 0, expected 14$" inv_cp.H(
            zero(T), z0_cp, (a = T[],))

        # ODEProblem also works on canonical HamiltonianSINDyResult and attaches 3-arg H invariant.
        z_ho = reduce(hcat, [T.(v[1:2]) for v in z_samples64])
        dz_ho = reduce(hcat, [T[z_ho[2, j], -z_ho[1, j]] for j in axes(z_ho, 2)])
        res_can_ho = identify(SINDyData(z_ho, dz_ho),
            HamiltonianSINDy(λ = T(0.05), polyorder = 2))
        prob_can_ode = ODEProblem(res_can_ho, (zero(T), T(1.0)), T(0.01), T[1.0, 0.2])
        inv_can = GeometricEquations.invariants(prob_can_ode)
        @test haskey(inv_can, :H)
        sol_can_ode = integrate(prob_can_ode, ImplicitMidpoint())
        _, inv_can_err = SparseIdentification.GeometricSolutions.compute_invariant_error(
            sol_can_ode.t, sol_can_ode.q, prob_can_ode.parameters, inv_can.H)
        @test maximum(abs, inv_can_err) < T(1e-4)

        # Canonical invariant and HODEProblem validate state length and parameters.a.
        @test_throws r"^DimensionMismatch: canonical Hamiltonian invariant expects state length 2, got 4$" inv_can.H(
            zero(T), T[1.0, 0.2, 999.0, 888.0], prob_can_ode.parameters)
        @test_throws r"^DimensionMismatch: canonical Hamiltonian invariant expects state length 2, got 1$" inv_can.H(
            zero(T), T[1.0], prob_can_ode.parameters)
        @test_throws r"^ArgumentError: offset arrays are not supported" inv_can.H(
            zero(T), ZeroBasedStateVector(T[1.0, 0.2]), prob_can_ode.parameters)
        @test_throws r"^DimensionMismatch: parameters\.a has length 0, expected 5$" inv_can.H(
            zero(T), T[1.0, 0.2], (a = T[],))
        @test_throws r"^DimensionMismatch: parameters\.a has length 0, expected 5$" HODEProblem(
            res_can_ho, (zero(T), T(1.0)), T(0.01), T[1.0], T[0.2];
            parameters = (a = T[],))
        @test_throws r"^DimensionMismatch: parameters\.a has length 2, expected 5$" HODEProblem(
            res_can_ho, (zero(T), T(1.0)), T(0.01), T[1.0], T[0.2];
            parameters = (a = T[1, 2],))
        @test_throws r"^ArgumentError: parameters must provide an AbstractVector field :a" HODEProblem(
            res_can_ho, (zero(T), T(1.0)), T(0.01), T[1.0], T[0.2];
            parameters = (b = one(T),))
        @test_throws r"^ArgumentError: offset arrays are not supported" HODEProblem(
            res_can_ho, (zero(T), T(1.0)), T(0.01), T[1.0], T[0.2];
            parameters = (a = ZeroBasedStateVector(ones(T, 5)),))
    end

    # Runtime validation errors on SINDyData and TrajectoryData for mismatched ConstantStructure
    # and invalid PoissonStructure (non-skew, wrong size, non-finite, offset).
    let
        Z2 = randn(rng, 2, 10)
        dZ2 = randn(rng, 2, 10)
        sd2 = SINDyData(Z2, dZ2)
        td2 = TrajectoryData(
            [Z2[:, j] for j in 1:10], [Z2[:, j] .+ 0.01 .* dZ2[:, j]
                                       for j in 1:10], 0.01)

        # ConstantStructure size mismatch.
        B3_skew = [0.0 1.0 0.0; -1.0 0.0 0.0; 0.0 0.0 0.0]
        @test_throws r"^DimensionMismatch: state dimension 2 does not match ConstantStructure matrix size \(3, 3\)$" identify(
            sd2, HamiltonianSINDy(polyorder = 2; structure = ConstantStructure(B3_skew)))
        @test_throws r"^DimensionMismatch: state dimension 2 does not match ConstantStructure matrix size \(3, 3\)$" identify(
            td2, HamiltonianSINDy(polyorder = 2; structure = ConstantStructure(B3_skew)))

        # Non-skew PoissonStructure (both symbolic-traceable and numeric-only).
        ps_nonskew_sym = PoissonStructure(z -> [0.0 1.0; 1.0 0.0])
        ps_nonskew_num = PoissonStructure(z -> (z[1] > -Inf ? [0.0 1.0; 1.0 0.0] :
                                                [0.0 1.0; 1.0 0.0]))
        for ps_bad in (ps_nonskew_sym, ps_nonskew_num)
            @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 1 must be skew-symmetric" identify(
                sd2, HamiltonianSINDy(polyorder = 2; structure = ps_bad))
            @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 1 must be skew-symmetric" identify(
                td2, HamiltonianSINDy(polyorder = 2; structure = ps_bad))
        end

        # PoissonStructure that becomes non-skew only at a later snapshot (catches checking only snapshot 1).
        ps_late_bad = PoissonStructure(z -> (z[1] > 10.0 ? [0.0 1.0; 1.0 0.0] :
                                             [0.0 1.0; -1.0 0.0]))
        Z2_late = copy(Z2)
        Z2_late[1, 5] = 20.0
        @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 5 must be skew-symmetric" identify(
            SINDyData(Z2_late, dZ2),
            HamiltonianSINDy(polyorder = 2; structure = ps_late_bad))

        # PoissonStructure returning NaN at runtime (both numeric-only and symbolic NaN/Inf * z[1]).
        ps_nan = PoissonStructure(z -> (z[1] > -Inf ? [0.0 NaN; -NaN 0.0] :
                                        [0.0 1.0; -1.0 0.0]))
        ps_sym_nan = PoissonStructure(z -> [0 NaN * z[1]; -NaN * z[1] 0])
        ps_sym_inf = PoissonStructure(z -> [0 Inf * z[1]; -Inf * z[1] 0])
        for ps_nf in (ps_nan, ps_sym_nan, ps_sym_inf)
            @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 1 contains non-finite entries$" identify(
                sd2, HamiltonianSINDy(polyorder = 2; structure = ps_nf))
            @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 1 contains non-finite entries$" identify(
                td2, HamiltonianSINDy(polyorder = 2; structure = ps_nf))
        end

        # TrajectoryData with valid skew-symmetric B(x) on every x in xs, but non-skew or
        # non-finite B(y) at snapshot 3 in ys.
        xs_ok = [clamp.(Z2[:, j], -5.0, 5.0) for j in 1:10]
        ys_bad = [copy(x) for x in xs_ok]
        ys_bad[3][1] = 20.0
        @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 3 must be skew-symmetric" identify(
            TrajectoryData(xs_ok, ys_bad, 0.01),
            HamiltonianSINDy(
                polyorder = 2; integrator_timestep = 0.01, structure = ps_late_bad))
        ps_late_nan = PoissonStructure(z -> (z[1] > 10.0 ? [0.0 NaN; -NaN 0.0] :
                                             [0.0 1.0; -1.0 0.0]))
        @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 3 contains non-finite entries$" identify(
            TrajectoryData(xs_ok, ys_bad, 0.01),
            HamiltonianSINDy(
                polyorder = 2; integrator_timestep = 0.01, structure = ps_late_nan))
    end
end

@testset "3D free rigid body on so(3)* (odd-dimensional Poisson)" begin
    rng = MersenneTwister(5201)
    I_moments64 = (1.0, 2.0, 4.0)
    invI64 = 1.0 ./ I_moments64
    L_samples64 = [randn(rng, 3) for _ in 1:80]

    # Basis PolynomialBasis(2) in 3 variables (L₁, L₂, L₃):
    #   1: L₁², 2: L₁L₂, 3: L₁L₃, 4: L₂², 5: L₂L₃, 6: L₃²
    # True H = 0.5 L₁² + 0.25 L₂² + 0.125 L₃²; Casimir C = L₁² + L₂² + L₃².
    basis_rb = PolynomialBasis(2)

    for T in (Float32, Float64)
        invI = T.(invI64)
        a_true = T[0.5, 0.0, 0.0, 0.25, 0.0, 0.125]
        L_vec = [T.(v) for v in L_samples64]
        L_mat = reduce(hcat, L_vec)
        dL_mat = reduce(hcat, [_rigid_body_rhs(L, invI) for L in L_vec])
        sd_rb = SINDyData(L_mat, dL_mat)

        ps_rb = PoissonStructure(_rigid_body_B)
        ps_rb_num = PoissonStructure(_rigid_body_B_numeric)
        atol_lin = T === Float32 ? 1.0f-3 : 1e-5
        atol_flow = T === Float32 ? 1.0f-3 : 1e-4

        # SINDyData unconstrained (modulo Casimir ‖L‖²): exact relative differences and vector field.
        res_unc = identify(sd_rb, HamiltonianSINDy(basis_rb; λ = T(0.05), structure = ps_rb))
        a_unc = parameters(res_unc)
        @test eltype(a_unc) === T
        @test statedimension(res_unc) == 3
        @test all(iszero, a_unc[[2, 3, 5]])
        @test isapprox(a_unc[1] - a_unc[6], T(0.375); atol = atol_lin)
        @test isapprox(a_unc[4] - a_unc[6], T(0.125); atol = atol_lin)
        vf_unc = HamiltonianSINDyVectorField(res_unc)
        for L in L_vec[1:10]
            @test isapprox(vf_unc(zeros(T, 3), L), _rigid_body_rhs(L, invI); atol = atol_lin)
        end

        # SINDyData Casimir-gauge-fixed via `fixed`: recovers exact 1/(2 I_k) coefficients.
        res_fix = identify(
            sd_rb, HamiltonianSINDy(basis_rb; λ = T(0.05), structure = ps_rb);
            constraints = fixed(6, 6 => T(0.125)))
        a_fix = parameters(res_fix)
        @test eltype(a_fix) === T
        @test nterms(res_fix) == 3
        @test all(iszero, a_fix[[2, 3, 5]])
        @test isapprox(a_fix, a_true; atol = atol_lin)

        # Non-concrete Matrix{Real} snapshots on 3D rigid body.
        res_real = identify(SINDyData(Matrix{Real}(L_mat), Matrix{Real}(dL_mat)),
            HamiltonianSINDy(basis_rb; λ = T(0.05), structure = ps_rb);
            constraints = fixed(6, 6 => T(0.125)))
        @test eltype(parameters(res_real)) === T
        @test isapprox(parameters(res_real), a_true; atol = atol_lin)

        # TrajectoryData flow-map (implicit midpoint pairs, multi-seed, symbolic & numeric-only).
        Δt = T(0.02)
        picard = 4
        rhs_rb(L) = _rigid_body_rhs(L, invI)
        for seed in (5211, 5212, 5213)
            rng_s = MersenneTwister(seed)
            xs_rb = [T.(randn(rng_s, 3)) for _ in 1:60]
            ys_rb = [_noncanon_midpoint_step(rhs_rb, x, Δt, picard) for x in xs_rb]
            td_rb = TrajectoryData(xs_rb, ys_rb, Δt)

            res_trb = identify(td_rb,
                HamiltonianSINDy(basis_rb; λ = T(0.05), integrator_timestep = Δt,
                    picard_iterations = picard, structure = ps_rb);
                constraints = fixed(6, 6 => T(0.125)))
            a_trb = parameters(res_trb)
            @test eltype(a_trb) === T
            @test nterms(res_trb) == 3
            @test all(iszero, a_trb[[2, 3, 5]])
            @test isapprox(a_trb, a_true; atol = atol_flow)

            if seed == 5211
                # Unconstrained TrajectoryData modulo Casimir (using γ = 1e-8 for rank-deficient nullspace).
                res_trb_unc = identify(td_rb,
                    HamiltonianSINDy(basis_rb; λ = T(0.05), integrator_timestep = Δt,
                        picard_iterations = picard, γ = T(1e-8), structure = ps_rb))
                a_tu = parameters(res_trb_unc)
                @test eltype(a_tu) === T
                @test all(iszero, a_tu[[2, 3, 5]])
                @test isapprox(a_tu[1] - a_tu[6], T(0.375); atol = atol_flow)
                @test isapprox(a_tu[4] - a_tu[6], T(0.125); atol = atol_flow)

                # Numeric-only PoissonStructure on 3D rigid body TrajectoryData.
                res_trb_num = identify(td_rb,
                    HamiltonianSINDy(basis_rb; λ = T(0.05), integrator_timestep = Δt,
                        picard_iterations = picard, structure = ps_rb_num);
                    constraints = fixed(6, 6 => T(0.125)))
                @test eltype(parameters(res_trb_num)) === T
                @test isapprox(parameters(res_trb_num), a_true; atol = atol_flow)
            end
        end

        # ODEProblem round-trip integration: preserves both H(L) and Casimir ‖L‖² to < 1e-4.
        L0 = T[1.2, 0.7, -0.5]
        prob_rb = ODEProblem(res_fix, (zero(T), T(2.0)), T(0.01), L0)
        @test prob_rb isa ODEProblem
        inv_rb = GeometricEquations.invariants(prob_rb)
        @test haskey(inv_rb, :H)
        sol_rb = integrate(prob_rb, ImplicitMidpoint())
        @test all(n -> all(isfinite, sol_rb.q[n]), eachindex(sol_rb.q))

        H0 = inv_rb.H(zero(T), sol_rb.q[0], prob_rb.parameters)
        C0 = sum(abs2, sol_rb.q[0])
        H_drift = maximum(
            abs(inv_rb.H(sol_rb.t[n], sol_rb.q[n], prob_rb.parameters) - H0) / abs(H0)
        for n in eachindex(sol_rb.q))
        C_drift = maximum(abs(sum(abs2, sol_rb.q[n]) - C0) / C0
        for n in eachindex(sol_rb.q))
        @test H_drift < T(1e-4)
        @test C_drift < T(1e-4)

        _, H_rel_err = SparseIdentification.GeometricSolutions.compute_invariant_error(
            sol_rb.t, sol_rb.q, prob_rb.parameters, inv_rb.H)
        @test maximum(abs, H_rel_err) < T(1e-4)

        # HODEProblem and degreesoffreedom refuse odd-dimensional Poisson result.
        @test_throws r"^ArgumentError: degreesoffreedom is only defined for canonical Hamiltonian systems" degreesoffreedom(
            res_fix)
        @test_throws r"^ArgumentError: HODEProblem requires a canonical HamiltonianSINDyResult" HODEProblem(
            res_fix, (zero(T), T(1.0)), T(0.01), L0, L0)
    end
end

@testset "HamiltonianSINDyVectorField bounds and parameter updates" begin
    basis2 = hamiltonian_basis(polyorder = 2)
    B2_const = [0.0 1.0; -1.0 0.0]

    for T in (Float32, Float64)
        # Canonical 2D harmonic oscillator: H = 0.5 (q² + p²), rescaled via `similar`.
        hf_can = hamiltonian_functions(basis2, 1)
        m_can = HamiltonianSINDy(basis2; λ = T(0.05))
        a_can = T[0.0, 0.0, 0.5, 0.0, 0.5]
        res_can = HamiltonianSINDyResult(m_can, a_can, hf_can)

        prob_can = ODEProblem(res_can, (zero(T), T(1.0)), T(0.01), T[1.0, 0.0])
        a_new_can = T[0.0, 0.0, 2.0, 0.0, 2.0]
        prob_can_sim = similar(prob_can; parameters = (a = a_new_can,))
        dz_orig = zeros(T, 2)
        dz_sim = zeros(T, 2)
        z_probe = T[0.7, -0.4]
        prob_can.functions.v(dz_orig, zero(T), z_probe, prob_can.parameters)
        prob_can_sim.functions.v(dz_sim, zero(T), z_probe, prob_can_sim.parameters)
        @test isapprox(dz_sim, T(4) .* dz_orig; rtol = 16 * eps(T))
        sol_can_sim = integrate(prob_can_sim, ImplicitMidpoint())
        # With H = 2(q² + p²), ω = 4 so (q(1), p(1)) = (cos(4), -sin(4)).
        @test isapprox(sol_can_sim.q[end], T[cos(4.0), -sin(4.0)]; atol = T(1e-2))
        inv_can = GeometricEquations.invariants(prob_can_sim)
        H0_can = inv_can.H(zero(T), sol_can_sim.q[0], prob_can_sim.parameters)
        @test isapprox(H0_can, T(2.0); rtol = 16 * eps(T))
        H_drift_can = maximum(
            abs(inv_can.H(sol_can_sim.t[n], sol_can_sim.q[n], prob_can_sim.parameters) -
                H0_can) / abs(H0_can) for n in eachindex(sol_can_sim.q))
        @test H_drift_can < T(1e-4)

        # Noncanonical 3D rigid body: `similar` updates both dynamics and invariant H.
        basis_rb = PolynomialBasis(2)
        hf_rb = hamiltonian_functions(
            basis_rb, 3; structure = PoissonStructure(_rigid_body_B))
        m_rb = HamiltonianSINDy(
            basis_rb; λ = T(0.05), structure = PoissonStructure(_rigid_body_B))
        a_rb = T[0.5, 0.0, 0.0, 0.25, 0.0, 0.125]
        res_rb = HamiltonianSINDyResult(m_rb, a_rb, hf_rb)
        L0 = T[1.2, 0.7, -0.5]
        prob_rb = ODEProblem(res_rb, (zero(T), T(1.0)), T(0.01), L0)
        a_new_rb = T[1.0, 0.0, 0.0, 0.5, 0.0, 0.25]
        prob_rb_sim = similar(prob_rb; parameters = (a = a_new_rb,))
        dL_orig = zeros(T, 3)
        dL_sim = zeros(T, 3)
        prob_rb.functions.v(dL_orig, zero(T), L0, prob_rb.parameters)
        prob_rb_sim.functions.v(dL_sim, zero(T), L0, prob_rb_sim.parameters)
        @test isapprox(dL_sim, T(2) .* dL_orig; rtol = 16 * eps(T))
        sol_rb_sim = integrate(prob_rb_sim, ImplicitMidpoint())
        inv_rb = GeometricEquations.invariants(prob_rb_sim)
        H0_rb = inv_rb.H(zero(T), sol_rb_sim.q[0], prob_rb_sim.parameters)
        H0_rb_orig = GeometricEquations.invariants(prob_rb).H(
            zero(T), L0, prob_rb.parameters)
        @test isapprox(H0_rb, T(2) * H0_rb_orig; rtol = 16 * eps(T))
        H_drift_rb = maximum(
            abs(inv_rb.H(sol_rb_sim.t[n], sol_rb_sim.q[n], prob_rb_sim.parameters) -
                H0_rb) /
            abs(H0_rb) for n in eachindex(sol_rb_sim.q))
        @test H_drift_rb < T(1e-4)

        # 4-arg callback uses stored coefficients for `nothing` and `NullParameters()`,
        # and validates non-null `params`.
        vf_can = HamiltonianSINDyVectorField(res_can)
        dz_2 = vf_can(zeros(T, 2), z_probe)
        dz_nothing = vf_can(zeros(T, 2), zero(T), z_probe, nothing)
        dz_null = vf_can(zeros(T, 2), zero(T), z_probe, GeometricBase.NullParameters())
        @test dz_nothing == dz_2
        @test dz_null == dz_2
        @test_throws r"^ArgumentError: parameters must provide an AbstractVector field :a" vf_can(
            zeros(T, 2), zero(T), z_probe, (b = one(T),))
        @test_throws r"^DimensionMismatch: parameters\.a has length 2, expected 5$" vf_can(
            zeros(T, 2), zero(T), z_probe, (a = T[1.0, 2.0],))
        @test_throws r"^ArgumentError: offset arrays are not supported" vf_can(
            zeros(T, 2), zero(T), z_probe, (a = ZeroBasedStateVector(a_can),))
    end

    # Bounds and 1-based indexing checks across canonical, constant, symbolic Poisson,
    # and numeric Poisson vector fields (2-arg, 4-arg, and via ODEProblem).
    let
        hf_can = hamiltonian_functions(basis2, 1)
        res_can = HamiltonianSINDyResult(
            HamiltonianSINDy(basis2; λ = 0.05), [0.0, 0.0, 0.5, 0.0, 0.5], hf_can)

        hf_cs = hamiltonian_functions(basis2, 2; structure = ConstantStructure(B2_const))
        res_cs = HamiltonianSINDyResult(
            HamiltonianSINDy(basis2; λ = 0.05, structure = ConstantStructure(B2_const)),
            [0.0, 0.0, 0.5, 0.0, 0.5], hf_cs)

        basis_rb = PolynomialBasis(2)
        hf_psym = hamiltonian_functions(
            basis_rb, 3; structure = PoissonStructure(_rigid_body_B))
        res_psym = HamiltonianSINDyResult(
            HamiltonianSINDy(basis_rb; λ = 0.05, structure = PoissonStructure(_rigid_body_B)),
            [0.5, 0.0, 0.0, 0.25, 0.0, 0.125], hf_psym)

        hf_pnum = hamiltonian_functions(
            basis_rb, 3; structure = PoissonStructure(_rigid_body_B_numeric))
        res_pnum = HamiltonianSINDyResult(
            HamiltonianSINDy(
                basis_rb; λ = 0.05, structure = PoissonStructure(_rigid_body_B_numeric)),
            [0.5, 0.0, 0.0, 0.25, 0.0, 0.125], hf_pnum)

        for (res, nd) in ((res_can, 2), (res_cs, 2), (res_psym, 3), (res_pnum, 3))
            vf = HamiltonianSINDyVectorField(res)
            z_ok = ones(Float64, nd)
            dz_ok = zeros(Float64, nd)
            z_short = ones(Float64, nd - 1)
            z_long = ones(Float64, nd + 1)
            dz_short = zeros(Float64, nd - 1)
            dz_long = zeros(Float64, nd + 1)
            params = (a = parameters(res),)

            z_short_rx = Regex(
                "^DimensionMismatch: HamiltonianSINDyVectorField expects state vector z of length $nd, got $(nd - 1)\$")
            z_long_rx = Regex(
                "^DimensionMismatch: HamiltonianSINDyVectorField expects state vector z of length $nd, got $(nd + 1)\$")
            dz_short_rx = Regex(
                "^DimensionMismatch: HamiltonianSINDyVectorField expects output vector dz of length $nd, got $(nd - 1)\$")
            dz_long_rx = Regex(
                "^DimensionMismatch: HamiltonianSINDyVectorField expects output vector dz of length $nd, got $(nd + 1)\$")

            # 2-argument and 4-argument length checks.
            @test_throws z_short_rx vf(dz_ok, z_short)
            @test_throws z_long_rx vf(dz_ok, z_long)
            @test_throws dz_short_rx vf(dz_short, z_ok)
            @test_throws dz_long_rx vf(dz_long, z_ok)
            @test_throws z_short_rx vf(dz_ok, 0.0, z_short, params)
            @test_throws z_long_rx vf(dz_ok, 0.0, z_long, params)
            @test_throws dz_short_rx vf(dz_short, 0.0, z_ok, params)
            @test_throws dz_long_rx vf(dz_long, 0.0, z_ok, params)

            # 1-based indexing checks on z and dz.
            @test_throws r"^ArgumentError: offset arrays are not supported" vf(
                dz_ok, ZeroBasedStateVector(z_ok))
            @test_throws r"^ArgumentError: offset arrays are not supported" vf(
                ZeroBasedStateVector(dz_ok), z_ok)
            @test_throws r"^ArgumentError: offset arrays are not supported" vf(
                dz_ok, 0.0, ZeroBasedStateVector(z_ok), params)
            @test_throws r"^ArgumentError: offset arrays are not supported" vf(
                ZeroBasedStateVector(dz_ok), 0.0, z_ok, params)

            # Short initial condition via ODEProblem throws DimensionMismatch instead of OOB.
            prob_short = ODEProblem(res, (0.0, 0.05), 0.01, z_short)
            @test_throws z_short_rx prob_short.functions.v(
                zeros(Float64, nd - 1), 0.0, z_short, prob_short.parameters)
            @test_throws z_short_rx integrate(prob_short, ImplicitMidpoint())
        end

        # Constructor guards for invalid statedim, offset coefficients, or mismatched result coefficients.
        @test_throws r"^ArgumentError: HamiltonianSINDyVectorField state dimension must be ≥ 2, got 1$" HamiltonianSINDyVectorField(
            parameters(res_can), hf_can.ż, 1)
        @test_throws r"^ArgumentError: offset arrays are not supported" HamiltonianSINDyVectorField(
            ZeroBasedStateVector(parameters(res_can)), hf_can.ż, 2)
        res_bad_coeffs = HamiltonianSINDyResult(
            HamiltonianSINDy(basis2; λ = 0.05), [0.5, 0.5], hf_can)
        @test_throws r"^DimensionMismatch: result\.coefficients has length 2, expected 5$" HamiltonianSINDyVectorField(
            res_bad_coeffs)
    end
end

@testset "Complex ConstantStructure with real data and Float32 precision" begin
    rng = MersenneTwister(5301)
    X64 = randn(rng, 2, 50)
    dX64 = reduce(hcat, [[X64[2, j], -X64[1, j]] for j in 1:50])
    Δt64 = 0.01
    xs64 = [randn(rng, 2) for _ in 1:50]
    ys64 = [_noncanon_midpoint_step(z -> [z[2], -z[1]], x, Δt64, 4) for x in xs64]

    # For B = [0 im; -im 0] and H = -0.5im (q² + p²), B ∇H = [p, -q] (real dynamics).
    # Complex ConstantStructure promotes T to complex(T) while preserving real precision T.
    for (T_real, T_struct, T_exp) in (
        (Float64, ComplexF64, ComplexF64),
        (Float32, ComplexF32, ComplexF32),
        (Float32, ComplexF64, ComplexF32)
    )
        B_c = T_struct[0 im; -im 0]
        a_expected = T_exp[0, 0, -T_exp(0.5im), 0, -T_exp(0.5im)]
        atol_lin = T_real === Float32 ? 1.0f-3 : 1e-6
        atol_flow = T_real === Float32 ? 1.0f-2 : 1e-4

        sd = SINDyData(T_real.(X64), T_real.(dX64))
        res_sd = identify(sd,
            HamiltonianSINDy(λ = T_real(0.05), polyorder = 2;
                structure = ConstantStructure(B_c)))
        @test eltype(parameters(res_sd)) === T_exp
        @test isapprox(parameters(res_sd), a_expected; atol = atol_lin)

        Δt = T_real(Δt64)
        td = TrajectoryData([T_real.(x) for x in xs64], [T_real.(y) for y in ys64], Δt)
        res_td = identify(td,
            HamiltonianSINDy(λ = T_real(0.05), integrator_timestep = Δt, polyorder = 2;
                structure = ConstantStructure(B_c)))
        @test eltype(parameters(res_td)) === T_exp
        @test isapprox(parameters(res_td), a_expected; atol = atol_flow)
    end

    # Real Float64 or Int ConstantStructure on Float32 data MUST preserve Float32 precision.
    sd32 = SINDyData(Float32.(X64), Float32.(dX64))
    td32 = TrajectoryData(
        [Float32.(x) for x in xs64], [Float32.(y) for y in ys64], 0.01f0)
    a32_expected = Float32[0.0, 0.0, 0.5, 0.0, 0.5]
    for B_real in (Float64[0 1; -1 0], Int[0 1; -1 0])
        res_sd32 = identify(sd32,
            HamiltonianSINDy(λ = 0.05f0, polyorder = 2;
                structure = ConstantStructure(B_real)))
        @test eltype(parameters(res_sd32)) === Float32
        @test isapprox(parameters(res_sd32), a32_expected; atol = 1.0f-3)

        res_td32 = identify(td32,
            HamiltonianSINDy(λ = 0.05f0, integrator_timestep = 0.01f0, polyorder = 2;
                structure = ConstantStructure(B_real)))
        @test eltype(parameters(res_td32)) === Float32
        @test isapprox(parameters(res_td32), a32_expected; atol = 1.0f-2)
    end
end
