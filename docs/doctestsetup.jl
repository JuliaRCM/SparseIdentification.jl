# What the doctests of this package need in scope.
#
# Included by `docs/make.jl`, by the `doctest` job of `.github/workflows/CI.yml`, and by
# `test/quality/doctests.jl`, so that a documentation build and a doctest run share one setup.

using Documenter: DocMeta

using SparseIdentification

DocMeta.setdocmeta!(
    SparseIdentification,
    :DocTestSetup,
    quote
        using SparseIdentification
    end;
    recursive = true
)
