using GeometricBase
using GeometricEquations
using GeometricIntegrators
using GeometricProblems.HarmonicOscillator
using Random
using SparseIdentification
using Test

Random.seed!(1234)

# The six `is*` traits are extended but not exported, because GeometricIntegratorsBase defines
# its own generics of the same names. Reach them qualified.
using SparseIdentification: isexplicit, isimplicit, issymplectic, isenergypreserving

@testset "Methods are GeometricBase methods" begin
    sindy = SINDy(CompoundBasis(polyorder = 2); λ = 0.05)
    ham = HamiltonianSINDy(λ = 0.05, polyorder = 2)

    @test sindy isa GeometricBase.AbstractMethod
    @test ham isa GeometricBase.AbstractMethod

    for m in (sindy, ham)
        @test name(m) isa String
        @test description(m) isa String
        @test reference(m) isa String
        @test isexplicit(m) isa Bool
        @test isimplicit(m) isa Bool
        @test issymplectic(m) isa Bool
        @test isenergypreserving(m) isa Bool
    end

    # The substantive trait: only the Hamiltonian method preserves structure by construction.
    @test issymplectic(ham)
    @test isenergypreserving(ham)
    @test !issymplectic(sindy)
    @test !isenergypreserving(sindy)

    # The regression is a direct solve for SINDy and goes through an integrator for the
    # Hamiltonian flow-map formulation.
    @test isexplicit(sindy) && !isimplicit(sindy)
    @test isimplicit(ham) && !isexplicit(ham)
end

@testset "Problems are GeometricBase problems" begin
    data = SINDyData(randn(2, 20), randn(2, 20))
    traj = TrajectoryData([randn(2) for _ in 1:8], [randn(2) for _ in 1:8], 0.01)
    weak = WeakData(collect(range(0.0, 1.0; length = 20)), randn(2, 20))

    @test data isa GeometricBase.AbstractProblem
    @test traj isa GeometricBase.AbstractProblem
    @test weak isa GeometricBase.AbstractProblem
    @test data isa IdentificationProblem
    @test weak isa IdentificationProblem

    @test nsamples(data) == 20
    @test nsamples(traj) == 8
    @test nsamples(weak) == 20
    @test statedimension(data) == 2
    @test statedimension(weak) == 2
    @test timestep(traj) == 0.01
    @test datatype(data) == Float64
    @test datatype(weak) == Float64
    @test arrtype(data) <: AbstractMatrix
    @test arrtype(weak) <: AbstractMatrix

    # `HamiltonianSINDy` accepts `SINDyData` (linear vector-field matching), while `SINDy`
    # refuses `TrajectoryData` with an `ArgumentError`.
    @test identify(data, HamiltonianSINDy(λ = 0.05, polyorder = 2)) isa
          HamiltonianSINDyResult
    @test_throws ArgumentError identify(traj, SINDy(CompoundBasis(polyorder = 2); λ = 0.05))
end

@testset "Round trip: problem → integrate → identify → problem → integrate" begin
    # The loop that makes the package compose with the ecosystem. Integrate a known harmonic
    # oscillator, identify it from the solution, turn the result back into a problem, and
    # integrate that.
    ref = hodeproblem()
    sol = integrate(ref, ImplicitMidpoint())

    @test sol isa GeometricSolutions.GeometricSolution

    # `TrajectoryData` from a solution pairs each stored state with its successor.
    traj = TrajectoryData(sol)
    @test nsamples(traj) == length(eachindex(sol.t)) - 1
    @test statedimension(traj) == 2   # z = (q, p)

    # The harmonic oscillator needs only quadratic terms.
    method = HamiltonianSINDy(λ = 0.01, integrator_timestep = timestep(traj), polyorder = 2)
    result = identify(traj, method)

    @test parameters(result) isa AbstractVector
    @test degreesoffreedom(result) == 1

    # The round trip has to *identify*, not merely run: the pairing in `TrajectoryData(solution)`
    # is what decides the recovered field, and asserting only that the output is finite would
    # leave an off-by-one in that pairing — which its own comment warns about — passing.
    # H = p²/2m + k q²/2 with m = 1, so ż = J∇H = (p, -k q).
    k = parameters(ref).k
    vf = HamiltonianSINDyVectorField(result)
    @test occursin(repr(parameters(result)), repr("text/plain", vf))
    dz = zeros(2)
    for _ in 1:5
        z = randn(2)
        vf(dz, z)
        @test dz≈[z[2], -k * z[1]] atol=1e-3
    end

    # Back to a GeometricEquations problem, and integrable.
    prob = HODEProblem(result, (0.0, 1.0), 0.01, [0.5], [0.0])
    @test prob isa GeometricEquations.HODEProblem

    idsol = integrate(prob, ImplicitMidpoint())
    @test idsol isa GeometricSolutions.GeometricSolution
    @test all(n -> all(isfinite, idsol.q[n]) && all(isfinite, idsol.p[n]),
        eachindex(idsol.q))
end

@testset "Round trip of a SINDy result" begin
    # A damped rotation, whose flow is known: x(t) = e^{-t/10} (2cos 2t, -2sin 2t) from (2, 0).
    A = [-0.1 2.0; -2.0 -0.1]
    x = randn(2, 100)
    result = identify(SINDyData(x, A * x), SINDy(CompoundBasis(polyorder = 2)))

    sol = integrate(ODEProblem(result, (0.0, 1.0), 0.01, [2.0, 0.0]), Gauss(2))
    @test sol.q[end]≈2exp(-0.1) .* [cos(2.0), -sin(2.0)] atol=1e-8

    # The field is a `Function`, and still displays its coefficients.
    vf = SINDyVectorField(result)
    @test occursin(repr(parameters(result)), repr("text/plain", vf))

    # `evaluate` accepts non-`Vector` state types such as `GeometricBase.StateVariable` on every
    # overload (single state, vector of states, and state matrix).
    basis = CompoundBasis(polyorder = 2)
    x₁, x₂ = [1.0, 2.0], [3.0, 4.0]
    sv₁, sv₂ = StateVariable(x₁), StateVariable(x₂)
    @test evaluate(sv₁, basis) == evaluate(x₁, basis)
    @test evaluate([sv₁, sv₂], basis) == evaluate([x₁, x₂], basis)
    @test evaluate(StateVariable(hcat(x₁, x₂)), basis) == evaluate(hcat(x₁, x₂), basis)
end

@testset "SINDyData from a GeometricSolution" begin
    ref = odeproblem()
    sol = integrate(ref, ExplicitEuler())

    data = SINDyData(sol)
    @test data isa SINDyData
    @test nsamples(data) == length(eachindex(sol.t))
    @test statedimension(data) == 2
end

@testset "TrajectoryData(solution) rejects non-uniform time steps" begin
    ref = hodeproblem()
    sol = integrate(ref, ImplicitMidpoint())
    Δt = sol.t[1] - sol.t[0]

    # Uniformly spaced solution succeeds.
    @test TrajectoryData(sol) isa TrajectoryData

    # An interior irregular interval is refused.
    sol_nonunif = deepcopy(sol)
    sol_nonunif.t[2] += 0.5 * Δt
    @test_throws r"^ArgumentError: solution times must be uniformly spaced, " TrajectoryData(
        sol_nonunif)

    # Tolerance is `√eps(T)`, not a loose bound: 1e-4 relative perturbation is refused.
    sol_close = deepcopy(sol)
    sol_close.t[2] += 1e-4 * Δt
    @test_throws r"^ArgumentError: solution times must be uniformly spaced, " TrajectoryData(
        sol_close)

    # Round-off inside `√eps(T)` is accepted.
    sol_roundoff = deepcopy(sol)
    sol_roundoff.t[2] += 1e-10 * Δt
    @test TrajectoryData(sol_roundoff) isa TrajectoryData

    # Regularly stepped grids whose timestamp rounding exceeds `rtol * Δt` are accepted.
    funs = GeometricEquations.functions(ref)
    params = GeometricEquations.parameters(ref)
    params_f32 = NamedTuple{keys(params)}(map(Float32, values(params)))

    prob_f32 = HODEProblem(funs.v, funs.f, funs.h, (100.0f0, 100.02f0), 0.01f0,
        Float32[0.5], Float32[0.0]; parameters = params_f32)
    sol_f32 = integrate(prob_f32, SymplecticEulerA())
    traj_f32 = TrajectoryData(sol_f32)
    @test traj_f32 isa TrajectoryData
    @test nsamples(traj_f32) == 2
    @test datatype(traj_f32) == Float32

    # Genuine irregularity on the nonzero-origin Float32 grid is still refused.
    sol_f32_nonunif = deepcopy(sol_f32)
    sol_f32_nonunif.t[1] += 0.05f0 * 0.01f0
    @test_throws r"^ArgumentError: solution times must be uniformly spaced, " TrajectoryData(
        sol_f32_nonunif)

    # Zero-origin Float32 grid spanning large times and shifted Float64 grid are accepted.
    prob_f32_long = HODEProblem(funs.v, funs.f, funs.h, (0.0f0, 70.0f0), 0.01f0,
        Float32[0.5], Float32[0.0]; parameters = params_f32)
    @test TrajectoryData(GeometricSolutions.GeometricSolution(prob_f32_long)) isa
          TrajectoryData

    prob_f64_shifted = HODEProblem(funs.v, funs.f, funs.h, (1.0e6, 1.0e6 + 0.005), 0.001,
        [0.5], [0.0]; parameters = params)
    sol_f64_shifted = integrate(prob_f64_shifted, ImplicitMidpoint())
    @test TrajectoryData(sol_f64_shifted) isa TrajectoryData
end
