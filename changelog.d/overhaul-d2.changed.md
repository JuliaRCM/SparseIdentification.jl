- **Rework documentation example benchmarks with live `CairoMakie` figures and add charged-particle benchmark.**
  Rewrites `docs/src/examples/linear_oscillator.md`, `lorenz.md`, `nonlinear_oscillator.md`, and
  `toda_lattice.md` and adds `charged_particle.md` in scientific-report style with explicitly
  seeded live `identify` runs and `CairoMakie` figures via `docs/src/plot_helpers.jl`: covers
  `pareto_sweep` and `ensemble_identify` on the linear 2D oscillator; finite-difference `SINDy`
  versus Weak SINDy (`WeakData`) noise sweep and Lyapunov-horizon rollout on Lorenz; linear
  vector-field, weak, and symplectic flow-map (`ImplicitMidpointStep`, `Gauss2Step`)
  `HamiltonianSINDy` versus classical `SINDy` on the nonlinear oscillator; `Differences`-based
  and `LinearConstraints`-constrained Toda lattice recovery; and canonical (`CanonicalSymplectic`)
  plus noncanonical (`PoissonStructure`) identification of a planar charged particle in graded
  magnetic and crossed electric fields. Removes all remaining interrogative headlines, stale
  legacy solver references, and unseeded random calls under `docs/src/examples/`.
