
# ─────────────────────────────────────────────────────────────────────────────────────────────
# Bridges into and out of the JuliaGNI ecosystem.
#
# Out: an identified system becomes a `GeometricEquations` problem, so it integrates with
#      `GeometricIntegrators` and feeds everything downstream of that.
# In:  a `GeometricSolution` becomes training data, so the loop
#      `problem → integrate → identify → problem` closes.
#
# These add methods to `GeometricEquations.ODEProblem` and `HODEProblem` rather than inventing
# new constructor names, which is what `EulerLagrange` does for the same reason: a caller who
# knows the ecosystem already knows these names.
# ─────────────────────────────────────────────────────────────────────────────────────────────

"""
    ODEProblem(result::SINDyResult, timespan, timestep, ics...; kwargs...)

The identified system as a `GeometricEquations.ODEProblem`, ready for `integrate`.

# Examples

```julia
result = identify(SINDyData(x, ẋ), SINDy(CompoundBasis(polyorder = 3)))
prob   = ODEProblem(result, (0.0, 10.0), 0.01, x₀)

using GeometricIntegrators
sol = integrate(prob, ExplicitMidpoint())
```
"""
function GeometricEquations.ODEProblem(result::SINDyResult, timespan, timestep, ics...;
        kwargs...)
    GeometricEquations.ODEProblem(
        SINDyVectorField(result), timespan, timestep, ics...; kwargs...)
end

function _extract_hamiltonian_coefficients(parameters, nparam::Int)
    (hasproperty(parameters, :a) && parameters.a isa AbstractVector) || throw(ArgumentError(
        "parameters must provide an AbstractVector field :a matching the Hamiltonian " *
        "coefficients, got $(typeof(parameters))"))
    a = parameters.a
    Base.require_one_based_indexing(a)
    length(a) == nparam || throw(DimensionMismatch(
        "parameters.a has length $(length(a)), expected $nparam"))
    return a
end

function _hamiltonian_invariant(funs::HamiltonianFunctions)
    nd = statedimension(funs)
    nparam = funs.nparam
    if funs.structure isa CanonicalSymplectic
        d = funs.d
        H_canon = funs.H
        return function (t, z, params)
            Base.require_one_based_indexing(z)
            length(z) == nd || throw(DimensionMismatch(
                "canonical Hamiltonian invariant expects state length $nd, got $(length(z))"))
            _extract_hamiltonian_coefficients(params, nparam)
            return H_canon(t, view(z, 1:d), view(z, (d + 1):nd), params)
        end
    end
    H_noncanon = funs.H
    return function (t, z, params)
        Base.require_one_based_indexing(z)
        length(z) == nd || throw(DimensionMismatch(
            "Hamiltonian invariant expects state length $nd, got $(length(z))"))
        _extract_hamiltonian_coefficients(params, nparam)
        return H_noncanon(t, z, params)
    end
end

"""
    ODEProblem(result::HamiltonianSINDyResult, timespan, timestep, ics...;
               parameters = (a = result.coefficients,), invariants = ..., kwargs...)

The identified Hamiltonian or Poisson system as a `GeometricEquations.ODEProblem`, using
[`HamiltonianSINDyVectorField`](@ref) and attaching the identified Hamiltonian `H(t, z, params)`
as an invariant.

Supports canonical, constant noncanonical, and state-dependent Poisson results, including
odd-dimensional phase spaces. `parameters` must provide a 1-based `AbstractVector` field `a`
of length `result.hamiltonian.nparam`.
"""
function GeometricEquations.ODEProblem(result::HamiltonianSINDyResult, timespan, timestep,
        ics...; parameters = (a = result.coefficients,),
        invariants = (H = _hamiltonian_invariant(result.hamiltonian),),
        kwargs...)
    coeffs = _extract_hamiltonian_coefficients(parameters, result.hamiltonian.nparam)
    GeometricEquations.ODEProblem(
        HamiltonianSINDyVectorField(coeffs, result.hamiltonian.ż),
        timespan, timestep, ics...;
        parameters = parameters, invariants = invariants, kwargs...)
end

"""
    HODEProblem(result::HamiltonianSINDyResult, timespan, timestep, q₀, p₀; kwargs...)

The identified canonical Hamiltonian system as a `GeometricEquations.HODEProblem`, ready for
`integrate` with a symplectic integrator.

The problem carries the identified Hamiltonian, so the energy behaviour of the integrated solution
can be checked directly with `GeometricSolutions.compute_invariant_error`. Noncanonical and
Poisson results raise an `ArgumentError`; use `ODEProblem(result, ...)` instead.

# Examples

```julia
result = identify(TrajectoryData(x, y, Δt),
    HamiltonianSINDy(λ = 0.05, integrator_timestep = Δt, polyorder = 2))
prob   = HODEProblem(result, (0.0, 10.0), 0.01, q₀, p₀)

using GeometricIntegrators
sol = integrate(prob, ImplicitMidpoint())
```
"""
function GeometricEquations.HODEProblem(result::HamiltonianSINDyResult, timespan, timestep,
        ics...; parameters = (a = result.coefficients,), kwargs...)
    funs = result.hamiltonian
    funs.structure isa CanonicalSymplectic || throw(ArgumentError(
        "HODEProblem requires a canonical HamiltonianSINDyResult " *
        "(got $(typeof(funs.structure))); use ODEProblem(result, ...) instead"))
    _extract_hamiltonian_coefficients(parameters, funs.nparam)
    GeometricEquations.HODEProblem(funs.v, funs.f, funs.H, timespan, timestep, ics...;
        parameters = parameters, kwargs...)
end

"""
    SINDyData(solution::GeometricSolution)

Training data from an integrated solution, pairing each stored state with the vector field
evaluated there.

This closes the loop: integrate a known problem, identify it from the solution, and compare.
"""
function SINDyData(solution::GeometricSolutions.GeometricSolution)
    prob = solution.problem
    funs = GeometricEquations.functions(prob)
    params = GeometricEquations.parameters(prob)

    # A solution's data series are `OffsetArray`s indexed from 0. `collect` on the index range
    # gives a plain 1-based vector of those indices, which is what the comprehensions below index
    # with; a comprehension over the range itself would produce another OffsetVector.
    idx = collect(eachindex(solution.q))
    ts = [solution.t[n] for n in idx]

    if _ispartitioned(solution)
        # A partitioned (Hamiltonian) solution stores q and p separately; the state is z = (q, p)
        # and the vector field is assembled from v = q̇ and f = ṗ.
        qs = [collect(solution.q[n]) for n in idx]
        ps = [collect(solution.p[n]) for n in idx]
        zs = [vcat(q, p) for (q, p) in zip(qs, ps)]

        żs = map(zip(ts, qs, ps)) do (t, q, p)
            v = zero(q)
            f = zero(p)
            funs.v(v, t, q, p, params)
            funs.f(f, t, q, p, params)
            vcat(v, f)
        end

        return SINDyData(zs, żs)
    end

    qs = [collect(solution.q[n]) for n in idx]
    ẋ = map(zip(ts, qs)) do (t, q)
        out = zero(q)
        funs.v(out, t, q, params)
        out
    end

    SINDyData(qs, ẋ)
end

"""
    _ispartitioned(solution)

Whether `solution` stores a conjugate momentum alongside the position.

`GeometricSolutions` defines `hasproperty` on the type of the data series, so this is answered at
compile time rather than by probing the object.
"""
_ispartitioned(solution) = hasproperty(solution, :p)

# For a partitioned (Hamiltonian) solution the state is `z = (q, p)`, not `q` alone — taking only
# the positions would hand a Hamiltonian method half a phase space.
function _extract_solution_states(solution, idx)
    if _ispartitioned(solution)
        return [vcat(collect(solution.q[n]), collect(solution.p[n])) for n in idx]
    end
    return [collect(solution.q[n]) for n in idx]
end

"""
    TrajectoryData(solution::GeometricSolution)

Consecutive states from an integrated solution, for flow-map matching.

Pairs each stored state with its successor, taking `Δt` from the solution's own time step.
"""
function TrajectoryData(solution::GeometricSolutions.GeometricSolution)
    # `collect` the 0-based index range into a plain 1-based vector before comprehending over it
    # — otherwise the result is an OffsetVector and the slicing below loses a state.
    idx = collect(eachindex(solution.q))
    length(idx) ≥ 2 ||
        throw(ArgumentError("need at least two stored states to form a trajectory pair"))

    ts = [solution.t[n] for n in idx]
    steps = diff(ts)
    Δt = first(steps)
    atol = 4 * eps(float(maximum(abs, ts)))
    all(s -> isapprox(s, Δt; atol = atol, rtol = √eps(float(typeof(s)))), steps) ||
        throw(ArgumentError(
            "solution times must be uniformly spaced, but `diff(t)` runs from " *
            "$(minimum(steps)) to $(maximum(steps))"))

    zs = _extract_solution_states(solution, idx)
    TrajectoryData(zs[1:(end - 1)], zs[2:end], Δt)
end

"""
    WeakData(solution::GeometricSolution)

Time grid and states from an integrated solution, for weak-form identification.

Supports both uniform and non-uniform solution time grids and stacks `(q, p)` for partitioned
(Hamiltonian) solutions.
"""
function WeakData(solution::GeometricSolutions.GeometricSolution)
    idx = collect(eachindex(solution.q))
    length(idx) ≥ 2 ||
        throw(ArgumentError("need at least two stored states to form a WeakData problem"))

    ts = [solution.t[n] for n in idx]
    zs = _extract_solution_states(solution, idx)
    WeakData(ts, zs)
end
