using GeometricSolvers: LeastSquaresProblem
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
