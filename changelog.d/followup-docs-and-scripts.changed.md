- **Documentation, docstring, and verification-script clean-up.** Moves the shared `CairoMakie`
  plotting helper from `docs/src/plot_helpers.jl` to `docs/plot_helpers.jl` so Documenter does
  not ship it in the built HTML site, updating all documentation `@example` include paths;
  adds a docstring to exported `VectorField` and lists it in the API reference `@docs` block;
  updates `GeometricBase.description(::HamiltonianSINDy)` and the
  `WeakData(::ReducedComplexityModeling.TrainingData)` docstring to cover canonical symplectic
  and noncanonical/Poisson structures; reports the numerical value (`-0.1642`) of the spurious
  constant bias term in the noisy linear oscillator example; and corrects the point-vortex
  prefactor comment in `scripts/verify_thesis_examples.jl` (`-1/(2π)` over `i < j`,
  equivalently `-1/(4π)` over `i ≠ j`).
