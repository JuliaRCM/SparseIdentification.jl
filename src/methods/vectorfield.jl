
# A subtype of `Function` because a `GeometricEquations` problem accepts only a `Function` or a
# `Type` as its vector field, not an arbitrary callable object.
abstract type VectorField <: Function end

# The REPL display of a `Function` names only its type and method count, not its fields.
Base.show(io::IO, ::MIME"text/plain", vf::VectorField) = show(io, vf)
