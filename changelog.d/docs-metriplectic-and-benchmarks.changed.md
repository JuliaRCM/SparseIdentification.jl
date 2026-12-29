- **Add Metriplectic SINDy theory chapter, ecosystem documentation, and executed conservative benchmarks.**
  Adds `docs/src/theory/metriplectic_sindy.md` covering metriplectic/GENERIC dynamics in Morrison's
  sign convention, thermodynamic consistency, purely dissipative gradient flows, linear/weak/flow-map
  identification, and active-support QR–SVD degeneracy enforcement; documents
  `GeometricEquations.PoissonODEProblem`, `MetriplecticODEProblem`, and `ODEProblem` conversion for
  `MetriplecticSINDyResult`; reorganises the documentation `Examples` sidebar into Classical SINDy
  and Hamiltonian and Poisson SINDy subsections; adds `Morrison1986` to references; and adds
  executed `CairoMakie` benchmarks for the four-particle periodic Toda lattice, the ideal
  mass–spring oscillator, and the ideal nonlinear pendulum using `GeometricProblems`.
