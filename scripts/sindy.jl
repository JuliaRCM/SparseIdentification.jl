# Classical SINDy on the states of one trajectory: integrate a known system, identify it from the
# solution, and integrate the identified system.
#
#   linear   the damped linear oscillator ẋ = Ax
#   lorenz   the Lorenz system, with noise on the derivatives
#
# The manual samples the state space of the same two systems instead of a trajectory. The two
# Lorenz trajectories separate after a few Lyapunov times however good the fit is, so the
# coefficients are the measure of the fit and the figure is not.
#
# Run with:  julia --project=scripts scripts/sindy.jl [--system <name>] [--results-dir <path>]

using GeometricIntegrators
using Random
using SparseIdentification
using Symbolics

include("common.jl")

function linear(v, t, x, params)
    v[1] = -0.1 * x[1] + 2.0 * x[2]
    v[2] = -2.0 * x[1] - 0.1 * x[2]
end

function lorenz(v, t, x, params)
    σ, ρ, β = 10.0, 28.0, 8 / 3
    v[1] = σ * (x[2] - x[1])
    v[2] = x[1] * (ρ - x[3]) - x[2]
    v[3] = x[1] * x[2] - β * x[3]
end

# `terms` holds the exact right-hand side, one list of `term => coefficient` per component.
# `noise` is the standard deviation of the noise on the derivatives.
const SYSTEMS = (
    linear = (v = linear, x₀ = [2.0, 0.0], final_time = 25.0, Δt = 0.01,
        polyorder = 5, λ = 0.05, noise = 0.0, plot_time = 25.0,
        terms = x -> [[x[1] => -0.1, x[2] => 2.0], [x[1] => -2.0, x[2] => -0.1]]),
    lorenz = (v = lorenz, x₀ = [-8.0, 8.0, 27.0], final_time = 100.0, Δt = 0.001,
        polyorder = 5, λ = 0.025, noise = 1.0, plot_time = 20.0,
        terms = x -> [[x[1] => -10.0, x[2] => 10.0],
            [x[1] => 28.0, x[2] => -1.0, x[1] * x[3] => -1.0],
            [x[3] => -8 / 3, x[1] * x[2] => 1.0]])
)

states(solution) = reduce(hcat, SINDyData(solution).x)

function run_system(name, results_dir)
    Random.seed!(1234)
    s = SYSTEMS[name]
    d = length(s.x₀)
    println("\n", name)

    data = SINDyData(integrate(ODEProblem(s.v, (0.0, s.final_time), s.Δt, s.x₀), Gauss(2)))
    ẋ = iszero(s.noise) ? data.ẋ : [v .+ s.noise .* randn(d) for v in data.ẋ]

    basis = CompoundBasis(polyorder = s.polyorder)
    result = identify(SINDyData(data.x, ẋ), SINDy(basis; λ = s.λ))

    x = Symbolics.variables(:x, 1:d)
    φ = basis_functions(basis, x)
    for (i, terms) in enumerate(s.terms(x))
        println("  component ", i)
        report(φ, parameters(result)[:, i], exact_coefficients(φ, terms))
    end

    timespan = (0.0, s.plot_time)
    reference = integrate(ODEProblem(s.v, timespan, s.Δt, s.x₀), Gauss(2))
    identified = integrate(ODEProblem(result, timespan, s.Δt, s.x₀), Gauss(2))
    plot_comparison(joinpath(results_dir, "sindy_$name.png"), collect(reference.t),
        states(reference), states(identified), ["x$i" for i in 1:d])
end

function main(args)
    names, results_dir = parse_arguments(args, SYSTEMS)
    foreach(name -> run_system(name, results_dir), names)
end

main(ARGS)
