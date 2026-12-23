# The command line, the coefficient table and the figure that `sindy.jl` and `hamiltonian_sindy.jl`
# share.

using CairoMakie
using Printf

"""
    parse_arguments(args, systems) -> (names, results_dir)

The names of the systems to run and the directory for the figures, from `--system <name>` (default:
every key of `systems`) and `--results-dir <path>` (default: `results/` at the repository root).
Any other argument, a missing value and an unknown system each throw an `ArgumentError`.
"""
function parse_arguments(args, systems)
    names = collect(keys(systems))
    results_dir = joinpath(@__DIR__, "..", "results")

    for pair in Iterators.partition(args, 2)
        length(pair) == 2 || throw(ArgumentError("`$(pair[1])` needs a value"))
        argument, value = pair
        if argument == "--system"
            Symbol(value) in keys(systems) || throw(ArgumentError(
                "unknown system `$value`; this script takes $(join(keys(systems), ", "))"))
            names = [Symbol(value)]
        elseif argument == "--results-dir"
            results_dir = value
        else
            throw(ArgumentError(
                "unknown argument `$argument`; this script takes --system, --results-dir"))
        end
    end

    return names, mkpath(results_dir)
end

"""
    exact_coefficients(φ, terms)

The coefficient vector over the library `φ` of the pairs `term => coefficient` in `terms`. A term
that is not in the library is an error: the fit could not find it either.
"""
function exact_coefficients(φ, terms)
    a = zeros(length(φ))
    for (term, coefficient) in terms
        k = findfirst(isequal(term), φ)
        k === nothing && error("the library does not contain the term $term")
        a[k] = coefficient
    end
    return a
end

"""
    report(φ, identified, exact)

Print each term of `φ` that either coefficient vector retains, and whether the supports agree.
"""
function report(φ, identified, exact)
    for k in eachindex(φ)
        iszero(identified[k]) && iszero(exact[k]) && continue
        @printf("  %-14s identified % .6f   exact % .6f\n", string(φ[k]), identified[k],
            exact[k])
    end
    @printf("  support %s, maximum coefficient error %.2e\n",
        iszero.(identified) == iszero.(exact) ? "recovered" : "NOT recovered",
        maximum(abs, identified - exact))
end

"""
    plot_comparison(path, t, reference, identified, labels)

Save the components of two trajectories, matrices with one column per time, over the times `t`.
"""
function plot_comparison(path, t, reference, identified, labels)
    figure = Figure(size = (800, 220 * length(labels)))
    for (i, label) in enumerate(labels)
        axis = Axis(figure[i, 1]; xlabel = "t", ylabel = label)
        lines!(axis, t, reference[i, :]; label = "reference")
        lines!(axis, t, identified[i, :]; label = "identified", linestyle = :dash)
        i == 1 && Legend(figure[0, 1], axis; orientation = :horizontal)
    end
    save(path, figure)
    println("  figure: ", path)
end
