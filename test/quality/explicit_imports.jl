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
    :mightalias,  # Base
    :variables   # Symbolics
)

test_explicit_imports(SparseIdentification;
    no_implicit_imports = true,
    all_explicit_imports_are_public = (; ignore = NON_PUBLIC_IMPORTS),
    all_qualified_accesses_are_public = (; ignore = NON_PUBLIC_QUALIFIED))
