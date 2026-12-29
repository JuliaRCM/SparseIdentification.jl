# References

## Structure-Preserving Sparse Identification

- [Khan2023](@id Khan2023)
  **Nigel Bruce Khan**, *Sparse Identification of Symplectic Hamiltonian Dynamics for Predictive
  Modeling and Analysis*. Master's Thesis, Technische Universität München, 30 November 2023.
  [mediaTUM 1747893](https://mediatum.ub.tum.de/1747893)

  Origin of the Hamiltonian SINDy formulation and this package.

- [LeeTraskStinis2021](@id LeeTraskStinis2021)
  **Kookjin Lee, Nathaniel Trask, Panos Stinis**, *Structure-preserving Sparse Identification of
  Nonlinear Dynamics for Data-driven Modeling*. Proceedings of Mathematical and Scientific Machine
  Learning, PMLR **190**, 65–80, 2022.
  [arXiv:2109.05364](https://arxiv.org/abs/2109.05364)

  Bracket-based sparse identification covering conservative (Poisson) and dissipative (metric)
  structure.

- [Greydanus2019](@id Greydanus2019)
  **Samuel Greydanus, Misko Dzamba, Jason Yosinski**, *Hamiltonian Neural Networks*. Advances in
  Neural Information Processing Systems (NeurIPS), 2019.
  [arXiv:1906.01563](https://arxiv.org/abs/1906.01563)

  Neural parametrisation of the scalar Hamiltonian ``H``; contrasts dense neural models against
  sparse symbolic identification.

## Foundational SINDy, Convergence, Weak Forms, and Ensembles

- [BruntonProctorKutz2016](@id BruntonProctorKutz2016)
  **Steven L. Brunton, Joshua L. Proctor, J. Nathan Kutz**, *Discovering governing equations from
  data by sparse identification of nonlinear dynamical systems*. Proceedings of the National
  Academy of Sciences **113**(15), 3932–3937, 2016.
  [doi:10.1073/pnas.1517384113](https://doi.org/10.1073/pnas.1517384113) ·
  [arXiv:1509.03580](https://arxiv.org/abs/1509.03580)

  Foundational SINDy formulation, sequentially thresholded least squares (STLSQ), and the damped
  linear oscillator and Lorenz benchmarks.

- [ZhangSchaeffer2019](@id ZhangSchaeffer2019)
  **Linan Zhang, Hayden Schaeffer**, *On the Convergence of the SINDy Algorithm*. Multiscale
  Modeling & Simulation **17**(3), 948–972, 2019.
  [doi:10.1137/18M1189828](https://doi.org/10.1137/18M1189828) ·
  [arXiv:1805.06445](https://arxiv.org/abs/1805.06445)

  Convergence theory for STLSQ and STRidge on the ``\ell^0``-penalised least-squares objective:
  finite termination in at most ``p`` steps, monotone objective decrease, and local-minimiser
  characterisation.

- [MessengerBortz2021](@id MessengerBortz2021)
  **Daniel A. Messenger, David M. Bortz**, *Weak SINDy: Galerkin-Based Data-Driven Model
  Selection*. Multiscale Modeling & Simulation **19**(3), 1474–1497, 2021.
  [doi:10.1137/20M1343166](https://doi.org/10.1137/20M1343166) ·
  [arXiv:2005.04339](https://arxiv.org/abs/2005.04339)

  Galerkin weak formulation using compactly supported test functions to bypass numerical
  differentiation on noisy trajectory data; implemented via [`WeakData`](@ref) and
  [`WeakTestBasis`](@ref).

- [Fasel2022](@id Fasel2022)
  **Urban Fasel, J. Nathan Kutz, Bingni W. Brunton, Steven L. Brunton**, *Ensemble-SINDy: Robust
  sparse model discovery in the low-data, high-noise limit, with active learning and control*.
  Proceedings of the Royal Society A **478**(2260), 20210904, 2022.
  [doi:10.1098/rspa.2021.0904](https://doi.org/10.1098/rspa.2021.0904) ·
  [arXiv:2111.10992](https://arxiv.org/abs/2111.10992)

  Bagging and subsampling ensemble aggregation for empirical term inclusion probabilities and
  uncertainty quantification; implemented via [`ensemble_identify`](@ref).

- [Champion2019](@id Champion2019)
  **Kathleen Champion, Bethany Lusch, J. Nathan Kutz, Steven L. Brunton**, *Data-driven discovery
  of coordinates and governing equations*. Proceedings of the National Academy of Sciences
  **116**(45), 22445–22451, 2019.
  [doi:10.1073/pnas.1906995116](https://doi.org/10.1073/pnas.1906995116) ·
  [arXiv:1904.02107](https://arxiv.org/abs/1904.02107)

  Autoencoder–SINDy architecture for joint coordinate discovery and sparse regression.

- [Kaptanoglu2022](@id Kaptanoglu2022)
  **Alan A. Kaptanoglu et al.**, *PySINDy: A comprehensive Python package for robust sparse system
  identification*. Journal of Open Source Software **7**(69), 3994, 2022.
  [doi:10.21105/joss.03994](https://doi.org/10.21105/joss.03994)

  Reference Python software ecosystem for sparse system identification.

## Variable Projection and Model Selection

- [GolubPereyra1973](@id GolubPereyra1973)
  **Gene H. Golub, Victor Pereyra**, *The Differentiation of Pseudo-Inverses and Nonlinear Least
  Squares Problems Whose Variables Separate*. SIAM Journal on Numerical Analysis **10**(2),
  413–432, 1973.
  [doi:10.1137/0710036](https://doi.org/10.1137/0710036)

  Variable projection elimination of linear parameters in separable nonlinear least squares.

- [Kaufman1975](@id Kaufman1975)
  **Linda Kaufman**, *A variable projection method for solving separable nonlinear least squares
  problems*. BIT Numerical Mathematics **15**(1), 49–57, 1975.
  [doi:10.1007/BF01932995](https://doi.org/10.1007/BF01932995)

  Kaufman projected Jacobian approximation used by `GeometricSolvers.VariableProjection` for
  parametric `Chain` identification.

- [HurvichTsai1989](@id HurvichTsai1989)
  **Clifford M. Hurvich, Chih-Ling Tsai**, *Regression and time series model selection in small
  samples*. Biometrika **76**(2), 297–307, 1989.
  [doi:10.1093/biomet/76.2.297](https://doi.org/10.1093/biomet/76.2.297)

  Small-sample corrected Akaike information criterion (`:aicc` in [`pareto_sweep`](@ref)).

- [Schwarz1978](@id Schwarz1978)
  **Gideon Schwarz**, *Estimating the Dimension of a Model*. The Annals of Statistics **6**(2),
  461–464, 1978.
  [doi:10.1214/aos/1176344136](https://doi.org/10.1214/aos/1176344136)

  Bayesian information criterion (`:bic` in [`pareto_sweep`](@ref)).

## Geometric Mechanics and Symplectic Integration

- [HairerLubichWanner2006](@id HairerLubichWanner2006)
  **Ernst Hairer, Christian Lubich, Gerhard Wanner**, *Geometric Numerical Integration:
  Structure-Preserving Algorithms for Ordinary Differential Equations*, 2nd ed., Springer Series in
  Computational Mathematics **31**, Springer, 2006.
  [doi:10.1007/3-540-30666-8](https://doi.org/10.1007/3-540-30666-8) ·
  ISBN `978-3-540-30663-4`

  Symplectic Runge–Kutta integrators, backward error analysis, and modified Hamiltonians.

- [MarsdenRatiu1999](@id MarsdenRatiu1999)
  **Jerrold E. Marsden, Tudor S. Ratiu**, *Introduction to Mechanics and Symmetry: A Basic
  Exposition of Classical Mechanical Systems*, 2nd ed., Texts in Applied Mathematics **17**,
  Springer, 1999.
  [doi:10.1007/978-0-387-21792-5](https://doi.org/10.1007/978-0-387-21792-5) ·
  ISBN `978-0-387-98643-2`

  Canonical Hamiltonian mechanics, Poisson brackets, Lie–Poisson systems, and Casimir invariants.

- [Morrison1986](@id Morrison1986)
  **Philip J. Morrison**, *A Paradigm for Joined Hamiltonian and Dissipative Systems*. Physica D:
  Nonlinear Phenomena **18**(1–3), 410–419, 1986.
  [doi:10.1016/0167-2789(86)90209-5](https://doi.org/10.1016/0167-2789(86)90209-5)

  Metriplectic bracket formulation coupling a skew-symmetric Poisson bracket with a symmetric
  positive semidefinite metric bracket under mutual degeneracy conditions.

- [Morrison1998](@id Morrison1998)
  **Philip J. Morrison**, *Hamiltonian description of the ideal fluid*. Reviews of Modern Physics
  **70**(2), 467–521, 1998.
  [doi:10.1103/RevModPhys.70.467](https://doi.org/10.1103/RevModPhys.70.467)

  Noncanonical Hamiltonian and Poisson formulations of fluid and plasma dynamics.

- [Littlejohn1983](@id Littlejohn1983)
  **Robert G. Littlejohn**, *Variational principles of guiding centre motion*. Journal of Plasma
  Physics **29**(1), 111–125, 1983.
  [doi:10.1017/S002237780000060X](https://doi.org/10.1017/S002237780000060X)

  Noncanonical Hamiltonian structure of guiding-centre dynamics in plasma physics.

## Software

- **GeometricIntegrators.jl** — symplectic and variational integrators.
  <https://github.com/JuliaGNI/GeometricIntegrators.jl>
- **GeometricSolvers.jl** — linear, nonlinear, and variable-projection solvers.
  <https://github.com/JuliaGNI/GeometricSolvers.jl>
- **GeometricProblems.jl** — reference dynamical systems.
  <https://github.com/JuliaGNI/GeometricProblems.jl>
- **AbstractNeuralNetworks.jl** — symbolic and differentiable layer architectures.
  <https://github.com/JuliaGML/AbstractNeuralNetworks.jl>
- **Symbolics.jl** — symbolic basis construction and Hamiltonian differentiation.
  <https://github.com/JuliaSymbolics/Symbolics.jl>
