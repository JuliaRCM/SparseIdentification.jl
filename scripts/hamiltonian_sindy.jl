# Hamiltonian SINDy: identify a known Hamiltonian from pairs of states one time step apart, and
# integrate the identified system.
#
#   pendulum        H = p²/2 + cos(q)
#   pendulums       H = (p₁² + p₂²)/2 + cos(q₁) + cos(q₂), thesis Eq. (4.2) as corrected in
#                   `verify_thesis_examples.jl`
#   oscillators     H = (q₁² + q₂² + p₁² + p₂²)/2
#   saddle_centre   H = q₁p₁ + (q₂² + p₂²)/2, the linear normal form at a collinear equilibrium of
#                   the planar circular restricted three-body problem, with unit rates
#
# The initial states are uniform in a box. `steps = 1` samples the box itself; more steps sample
# trajectories, whose states are far from uniform.
#
# Run with:  julia --project=scripts scripts/hamiltonian_sindy.jl [--system <name>] [--results-dir <path>]

using GeometricIntegrators
using Random
using SparseIdentification
using Symbolics

include("common.jl")

const Δt = 0.01
const λ = 0.05

function pendulum_v(v, t, q, p, params)
    v .= p
end

function pendulum_f(f, t, q, p, params)
    f .= sin.(q)
end

function oscillator_f(f, t, q, p, params)
    f .= .-q
end

function saddle_centre_v(v, t, q, p, params)
    v[1] = q[1]
    v[2] = p[2]
end

function saddle_centre_f(f, t, q, p, params)
    f[1] = -p[1]
    f[2] = -q[2]
end

# `terms` holds the exact Hamiltonian as `term => coefficient`, over z = (q, p).
const SYSTEMS = (
    pendulum = (d = 1, v = pendulum_v, f = pendulum_f,
        box = 20.0, samples = 1000, steps = 1,
        polyorder = 3, trigonometric = 3, plot_time = 25.0,
        terms = z -> [z[2]^2 => 0.5, cos(z[1]) => 1.0]),
    pendulums = (d = 2, v = pendulum_v, f = pendulum_f,
        box = 20.0, samples = 1000, steps = 1,
        polyorder = 3, trigonometric = 2, plot_time = 25.0,
        terms = z -> [z[3]^2 => 0.5, z[4]^2 => 0.5, cos(z[1]) => 1.0, cos(z[2]) => 1.0]),
    oscillators = (d = 2, v = pendulum_v, f = oscillator_f,
        box = 10.0, samples = 10, steps = 100,
        polyorder = 3, trigonometric = 0, plot_time = 25.0,
        terms = z -> [zᵢ^2 => 0.5 for zᵢ in z]),
    saddle_centre = (d = 2, v = saddle_centre_v, f = saddle_centre_f,
        box = 20.0, samples = 1000, steps = 1,
        polyorder = 3, trigonometric = 0, plot_time = 3.0,
        terms = z -> [z[1] * z[3] => 1.0, z[2]^2 => 0.5, z[4]^2 => 0.5])
)

function states(solution)
    data = TrajectoryData(solution)
    reduce(hcat, [data.x; [data.y[end]]])
end

function run_system(name, results_dir)
    Random.seed!(1234)
    s = SYSTEMS[name]
    println("\n", name)

    hamiltonian(t, q, p, params) = sum(c * h for (h, c) in s.terms(vcat(q, p)))
    function reference_problem(z₀, final_time)
        HODEProblem(s.v, s.f, hamiltonian, (0.0, final_time), Δt,
            z₀[1:(s.d)], z₀[(s.d + 1):end])
    end

    z₀ = [s.box .* (2 .* rand(2 * s.d) .- 1) for _ in 1:(s.samples)]
    pairs = [TrajectoryData(integrate(reference_problem(z, s.steps * Δt), Gauss(2)))
             for z in z₀]
    x = reduce(vcat, [pair.x for pair in pairs])
    y = reduce(vcat, [pair.y for pair in pairs])

    basis = hamiltonian_basis(; s.polyorder, s.trigonometric)
    result = identify(TrajectoryData(x, y, Δt),
        HamiltonianSINDy(basis; λ, integrator_timestep = Δt))

    z = [Symbolics.variables(:q, 1:(s.d)); Symbolics.variables(:p, 1:(s.d))]
    φ = strip_constants(basis, z)
    report(φ, parameters(result), exact_coefficients(φ, s.terms(z)))

    reference = integrate(reference_problem(z₀[1], s.plot_time), Gauss(2))
    identified = integrate(
        HODEProblem(result, (0.0, s.plot_time), Δt, z₀[1][1:(s.d)], z₀[1][(s.d + 1):end]),
        Gauss(2))
    plot_comparison(joinpath(results_dir, "hamiltonian_sindy_$name.png"),
        collect(reference.t), states(reference), states(identified),
        [["q$i" for i in 1:(s.d)]; ["p$i" for i in 1:(s.d)]])
end

function main(args)
    names, results_dir = parse_arguments(args, SYSTEMS)
    foreach(name -> run_system(name, results_dir), names)
end

main(ARGS)
