using ExplicitImports
using SparseIdentification
using Test

# Each name in an ignore tuple carries its owner in a comment.
const NON_PUBLIC_IMPORTS = (
    :isenergypreserving,  # GeometricBase
    :isexplicit,          # GeometricBase
    :isimplicit,          # GeometricBase
    :issymplectic         # GeometricBase
)
const NON_PUBLIC_QUALIFIED = (
    :Callable,   # Base
    :variables   # Symbolics
)

test_explicit_imports(SparseIdentification;
    # `src/` uses bare `using` for dependencies such as LinearAlgebra, Symbolics and GeometricBase
    no_implicit_imports = false,
    all_explicit_imports_are_public = (; ignore = NON_PUBLIC_IMPORTS),
    all_qualified_accesses_are_public = (; ignore = NON_PUBLIC_QUALIFIED))
