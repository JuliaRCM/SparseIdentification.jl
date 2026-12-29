- **Scale inner flow-map stepper residual tolerances by stage magnitude and disable premature step-test stalls.**
  `ImplicitMidpointStep` and `Gauss2Step` now set `f_abstol = max(R(abstol), 16 * eps(R) * k_scale)`
  per substep from the initial stage magnitude `k_scale` and set `x_abstol = zero(R)`,
  `x_reltol = zero(R)` on the inner `GeometricSolvers.Options`. Damped `Picard` inner solves in
  `Float32` and `Float64` now converge cleanly at large state norms (`‖x₀‖ ≥ 100`) without
  stalling near the floating-point cancellation floor, preserve accuracy on small-norm states
  (`‖x₀‖ ≈ 1e-6`), and still reject under-iterated inner solves.

- **Validate symplectic and Poisson structures during `pareto_sweep` residual evaluation and deduplicate weak Hamiltonian assembly.**
  `pareto_sweep` now reuses the shared weak Hamiltonian assembly helper from weak-form
  identification and validates `HamiltonianSINDy` structure matrices on held-out `SINDyData`,
  `WeakData`, and `TrajectoryData` evaluation sets under `:aicc` and `:bic` residual evaluation.
