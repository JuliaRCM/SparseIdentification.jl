
# A subtype of `Function` because a `GeometricEquations` problem accepts only a `Function` or a
# `Type` as its vector field, not an arbitrary callable object.
abstract type VectorField <: Function end
