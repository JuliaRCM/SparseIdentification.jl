
# A subtype of `Function` because a `GeometricEquations` problem accepts only a `Function` or a
# `Type` as its vector field, not an arbitrary callable object.
"""
    VectorField <: Function

Abstract supertype of compiled vector fields produced from sparse identification results.

Subtypes are callable in-place both as `vf(dz, z)` and in the `GeometricEquations`
signature `vf(dz, t, z, params)`, so they can be passed directly to
`GeometricEquations.ODEProblem`.

Concrete subtypes are [`SINDyVectorField`](@ref), [`HamiltonianSINDyVectorField`](@ref),
and [`MetriplecticSINDyVectorField`](@ref).
"""
abstract type VectorField <: Function end

# The REPL display of a `Function` names only its type and method count, not its fields.
Base.show(io::IO, ::MIME"text/plain", vf::VectorField) = show(io, vf)
