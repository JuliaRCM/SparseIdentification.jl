- **Overhaul documentation monograph, user manual, API reference, and plotting helpers.**
  Rewrites `docs/src/index.md` and the four Mathematical Foundations pages
  (`theory/hamiltonian_systems.md`, `theory/sindy.md`, `theory/hamiltonian_sindy.md`,
  `theory/limitations.md`) in scientific-monograph style with formal Definitions, Propositions,
  Proofs, and Remarks covering column normalisation, STRidge, Weak SINDy, modified-Hamiltonian
  bias, noncanonical and Poisson brackets, `GeometricSolvers` variable projection, and
  Ensemble-SINDy; replaces `docs/src/usage/` and bare `@autodocs` with `docs/src/manual/`
  featuring seeded `@example` blocks, a live `CairoMakie` Pareto/threshold-sweep figure via
  `docs/src/plot_helpers.jl`, and explicit grouped `@docs` under strict `checkdocs = :exports`;
  centralises doctest setup in `docs/doctestsetup.jl` shared by `docs/make.jl`, CI `Doctests`,
  and `test/quality/doctests.jl`; and updates `docs/src/references.md` with verified identifiers.
