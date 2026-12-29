
# ─────────────────────────────────────────────────────────────────────────────────────────────
# Bridges into and out of the JuliaGNI ecosystem.
#
# Out: an identified system becomes a `GeometricEquations` problem, so it integrates with
#      `GeometricIntegrators` and feeds everything downstream of that.
# In:  a `GeometricSolution` becomes training data, so the loop
#      `problem → integrate → identify → problem` closes.
#
# These add methods to `GeometricEquations.ODEProblem`, `HODEProblem`, `PoissonODEProblem`, and
# `MetriplecticODEProblem` rather than inventing new constructor names, which is what
# `EulerLagrange` does for the same reason: a caller who knows the ecosystem already knows these
# names.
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
    hf = result.hamiltonian
    coeffs = _extract_hamiltonian_coefficients(parameters, hf.nparam)
    vf = if hf.ż_expr !== nothing && hf.a_vars !== nothing
        HamiltonianSINDyVectorField(
            coeffs, hf.ż, statedimension(result), hf.ż_expr, hf.a_vars)
    else
        HamiltonianSINDyVectorField(
            coeffs, hf.ż, statedimension(result), nothing, nothing)
    end
    GeometricEquations.ODEProblem(
        vf, timespan, timestep, ics...;
        parameters = parameters, invariants = invariants, kwargs...)
end

function _canonical_symplectic_matrix(d::Int)
    J = zeros(Int, 2 * d, 2 * d)
    @inbounds for i in 1:d
        J[i, d + i] = 1
        J[d + i, i] = -1
    end
    return J
end

function _poisson_bracket_arg(s::CanonicalSymplectic, nd::Int)
    return _canonical_symplectic_matrix(nd ÷ 2)
end

function _poisson_bracket_arg(s::ConstantStructure, ::Int)
    return s.B
end

function _poisson_bracket_arg(s::PoissonStructure, nd::Int)
    B_fn = s.B
    return function (out, t, q, g, params)
        Base.require_one_based_indexing(out, q, g)
        length(q) == nd || throw(DimensionMismatch(
            "Poisson bracket expects state length $nd, got $(length(q))"))
        length(g) == nd || throw(DimensionMismatch(
            "Poisson bracket expects gradient length $nd, got $(length(g))"))
        length(out) == nd || throw(DimensionMismatch(
            "Poisson bracket expects output length $nd, got $(length(out))"))
        Bz = _check_poisson_matrix_shape(B_fn(q), nd)
        if _arrays_might_alias(out, g)
            LinearAlgebra.mul!(out, Bz, collect(g))
        else
            LinearAlgebra.mul!(out, Bz, g)
        end
        return out
    end
end

function _metric_bracket_arg(m::ConstantMetric, ::Int)
    return m.G
end

function _metric_bracket_arg(m::MetricStructure, nd::Int)
    G_fn = m.G
    return function (out, t, q, g, params)
        Base.require_one_based_indexing(out, q, g)
        length(q) == nd || throw(DimensionMismatch(
            "metric bracket expects state length $nd, got $(length(q))"))
        length(g) == nd || throw(DimensionMismatch(
            "metric bracket expects gradient length $nd, got $(length(g))"))
        length(out) == nd || throw(DimensionMismatch(
            "metric bracket expects output length $nd, got $(length(out))"))
        Gz = _check_metric_matrix_shape(G_fn(q), nd)
        if _arrays_might_alias(out, g)
            LinearAlgebra.mul!(out, Gz, collect(g))
        else
            LinearAlgebra.mul!(out, Gz, g)
        end
        return out
    end
end

function _hamiltonian_gradient(funs::HamiltonianFunctions)
    nd = statedimension(funs)
    nparam = funs.nparam
    if funs.structure isa CanonicalSymplectic
        d = funs.d
        v_fn = funs.v
        f_fn = funs.f
        return function (g, t, z, params)
            Base.require_one_based_indexing(g, z)
            length(z) == nd || throw(DimensionMismatch(
                "canonical Hamiltonian gradient expects state length $nd, got $(length(z))"))
            length(g) == nd || throw(DimensionMismatch(
                "canonical Hamiltonian gradient expects output length $nd, got $(length(g))"))
            _extract_hamiltonian_coefficients(params, nparam)
            z_in = _arrays_might_alias(g, z) ? collect(z) : z
            q = view(z_in, 1:d)
            p = view(z_in, (d + 1):nd)
            gq = view(g, 1:d)
            gp = view(g, (d + 1):nd)
            f_fn(gq, t, q, p, params)
            @inbounds for i in 1:d
                gq[i] = -gq[i]
            end
            v_fn(gp, t, q, p, params)
            return g
        end
    end
    (funs.H_expr === nothing || funs.a_vars === nothing) && return nothing
    z_sym = _symbolic_state(nd)
    Dz = Differential.(z_sym)
    ∇H_expr = Num[expand_derivatives(dz(funs.H_expr)) for dz in Dz]
    ∇H_raw = @RuntimeGeneratedFunction(build_function(∇H_expr, z_sym, funs.a_vars)[2])
    return function (g, t, z, params)
        Base.require_one_based_indexing(g, z)
        length(z) == nd || throw(DimensionMismatch(
            "Hamiltonian gradient expects state length $nd, got $(length(z))"))
        length(g) == nd || throw(DimensionMismatch(
            "Hamiltonian gradient expects output length $nd, got $(length(g))"))
        a = _extract_hamiltonian_coefficients(params, nparam)
        if _arrays_might_alias(g, z)
            ∇H_raw(g, collect(z), a)
        else
            ∇H_raw(g, z, a)
        end
        return g
    end
end

"""
    PoissonODEProblem(result::HamiltonianSINDyResult, timespan, timestep, ics...;
                      parameters = (a = result.coefficients,), invariants = ..., kwargs...)

The identified Hamiltonian or Poisson system as a `GeometricEquations.PoissonODEProblem`.

Supports [`CanonicalSymplectic`](@ref), [`ConstantStructure`](@ref), and
[`PoissonStructure`](@ref) results. Constant brackets pass their constant matrix directly
so `GeometricEquations.isconstantbracket(prob)` is `true`; state-dependent brackets pass a
matrix-free action with `isconstantbracket(prob) == false`. Attaches the identified
Hamiltonian `H`, its gradient `∇H` (when available), and the compiled
[`HamiltonianSINDyVectorField`](@ref) as `v`.
"""
function GeometricEquations.PoissonODEProblem(result::HamiltonianSINDyResult, timespan,
        timestep, ics...; parameters = (a = result.coefficients,),
        invariants = (H = _hamiltonian_invariant(result.hamiltonian),),
        kwargs...)
    hf = result.hamiltonian
    nd = statedimension(hf)
    coeffs = _extract_hamiltonian_coefficients(parameters, hf.nparam)
    vf = if hf.ż_expr !== nothing && hf.a_vars !== nothing
        HamiltonianSINDyVectorField(coeffs, hf.ż, nd, hf.ż_expr, hf.a_vars)
    else
        HamiltonianSINDyVectorField(coeffs, hf.ż, nd, nothing, nothing)
    end
    poisson_arg = _poisson_bracket_arg(hf.structure, nd)
    H_cb = _hamiltonian_invariant(hf)
    ∇H_cb = _hamiltonian_gradient(hf)
    GeometricEquations.PoissonODEProblem(
        poisson_arg, H_cb, timespan, timestep, ics...;
        ∇H = ∇H_cb, v = vf, parameters = parameters, invariants = invariants, kwargs...)
end

function _metriplectic_H_callback(mf::MetriplecticFunctions)
    nd = statedimension(mf)
    nparam = mf.nparam
    H_fn = mf.H
    return function (t, z, params)
        Base.require_one_based_indexing(z)
        length(z) == nd || throw(DimensionMismatch(
            "Metriplectic Hamiltonian expects state length $nd, got $(length(z))"))
        _extract_metriplectic_coefficients(params, nparam)
        return H_fn(t, z, params)
    end
end

function _metriplectic_S_callback(mf::MetriplecticFunctions)
    nd = statedimension(mf)
    nparam = mf.nparam
    S_fn = mf.S
    return function (t, z, params)
        Base.require_one_based_indexing(z)
        length(z) == nd || throw(DimensionMismatch(
            "Metriplectic entropy expects state length $nd, got $(length(z))"))
        _extract_metriplectic_coefficients(params, nparam)
        return S_fn(t, z, params)
    end
end

function _metriplectic_grad_callback(grad_fn::GF, nd::Int, nparam::Int,
        label::AbstractString) where {GF}
    return function (g, t, z, params)
        Base.require_one_based_indexing(g, z)
        length(z) == nd || throw(DimensionMismatch(
            "$label expects state length $nd, got $(length(z))"))
        length(g) == nd || throw(DimensionMismatch(
            "$label expects output length $nd, got $(length(g))"))
        _extract_metriplectic_coefficients(params, nparam)
        grad_fn(g, t, z, params)
        return g
    end
end

"""
    MetriplecticODEProblem(result::MetriplecticSINDyResult, timespan, timestep, ics...;
                           parameters = (a = result.coefficients,),
                           invariants = GeometricEquations.NullInvariants(), kwargs...)

The identified metriplectic or purely dissipative gradient-flow system as a
`GeometricEquations.MetriplecticODEProblem`.

Passes constant `P` / `G` matrices directly so `GeometricEquations.isconstantbracket` and
`GeometricEquations.isconstantmetric` report `true`, and passes matrix-free actions for
state-dependent structures. Attaches `H` and `∇H` (or `nothing` in purely dissipative mode),
`S`, `∇S`, and the compiled [`MetriplecticSINDyVectorField`](@ref) as `v`. Defaults
`invariants` to `GeometricEquations.NullInvariants()` because global energy conservation is
not guaranteed by construction; callers may supply `invariants` explicitly.
"""
function GeometricEquations.MetriplecticODEProblem(result::MetriplecticSINDyResult,
        timespan, timestep, ics...;
        parameters = (a = result.coefficients,),
        invariants = GeometricEquations.NullInvariants(),
        kwargs...)
    mf = result.metriplectic
    nd = statedimension(mf)
    coeffs = _extract_metriplectic_coefficients(parameters, mf.nparam)
    vf = if mf.ż_expr !== nothing && mf.a_vars !== nothing
        MetriplecticSINDyVectorField(coeffs, mf.ż, nd, mf.ż_expr, mf.a_vars)
    else
        MetriplecticSINDyVectorField(coeffs, mf.ż, nd, nothing, nothing)
    end
    poisson_arg = mf.poisson === nothing ? nothing : _poisson_bracket_arg(mf.poisson, nd)
    metric_arg = _metric_bracket_arg(mf.metric, nd)
    H_cb = mf.H === nothing ? nothing : _metriplectic_H_callback(mf)
    S_cb = _metriplectic_S_callback(mf)
    ∇H_cb = mf.∇H === nothing ? nothing :
            _metriplectic_grad_callback(mf.∇H, nd, mf.nparam, "Metriplectic ∇H")
    ∇S_cb = _metriplectic_grad_callback(mf.∇S, nd, mf.nparam, "Metriplectic ∇S")
    GeometricEquations.MetriplecticODEProblem(
        poisson_arg, metric_arg, H_cb, S_cb, timespan, timestep, ics...;
        ∇H = ∇H_cb, ∇S = ∇S_cb, v = vf,
        parameters = parameters, invariants = invariants, kwargs...)
end

"""
    ODEProblem(result::MetriplecticSINDyResult, timespan, timestep, ics...;
               parameters = (a = result.coefficients,),
               invariants = GeometricEquations.NullInvariants(), kwargs...)

The identified metriplectic or purely dissipative gradient-flow system as a
`GeometricEquations.ODEProblem`, using [`MetriplecticSINDyVectorField`](@ref). Defaults
`invariants` to `GeometricEquations.NullInvariants()` because global energy conservation is
not guaranteed by construction; callers may supply `invariants` explicitly.
"""
function GeometricEquations.ODEProblem(result::MetriplecticSINDyResult, timespan, timestep,
        ics...; parameters = (a = result.coefficients,),
        invariants = GeometricEquations.NullInvariants(),
        kwargs...)
    mf = result.metriplectic
    nd = statedimension(mf)
    coeffs = _extract_metriplectic_coefficients(parameters, mf.nparam)
    vf = if mf.ż_expr !== nothing && mf.a_vars !== nothing
        MetriplecticSINDyVectorField(coeffs, mf.ż, nd, mf.ż_expr, mf.a_vars)
    else
        MetriplecticSINDyVectorField(coeffs, mf.ż, nd, nothing, nothing)
    end
    GeometricEquations.ODEProblem(
        vf, timespan, timestep, ics...;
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
