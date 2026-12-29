- **Add Metriplectic SINDy theory chapter, ecosystem documentation, and executed benchmark suite.**
  Adds `docs/src/theory/metriplectic_sindy.md` covering metriplectic/GENERIC dynamics in Morrison's
  sign convention, thermodynamic consistency, purely dissipative gradient flows, linear/weak/flow-map
  identification, and active-support QR–SVD degeneracy enforcement; documents
  `GeometricEquations.PoissonODEProblem` conversion for `HamiltonianSINDyResult`, and
  `MetriplecticODEProblem` and `ODEProblem` conversion for `MetriplecticSINDyResult`; reorganises
  the documentation `Examples` sidebar into Classical SINDy,
  Hamiltonian and Poisson SINDy, and Metriplectic SINDy subsections; adds `Morrison1986` to
  references; and adds executed `CairoMakie` benchmarks using `GeometricProblems` for the
  four-particle periodic Toda lattice, ideal mass–spring oscillator, ideal nonlinear pendulum,
  cylinder wake, hyperbolic slow-manifold system, damped cubic oscillator, Van der Pol oscillator,
  parametric Hopf bifurcation, conservative and damped double-well Duffing oscillator, three-vortex
  planar point-vortex Poisson system, gravitational Kepler problem, and metriplectic damped
  nonlinear oscillator.
