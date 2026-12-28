```@meta
CurrentModule = SparseIdentification
```

# Sparse Identification

Sparse Identification of Nonlinear Dynamics (SINDy) recovers governing differential equations from
state measurements by casting model discovery as sparse regression over a library of candidate
functions [BruntonProctorKutz2016](@ref). This chapter develops the mathematical formulation of
classical SINDy, its convergence properties, regularised and constrained extensions, Galerkin weak
integration, variable projection for parametric libraries, and ensemble model selection.

## Regression Formulation

Consider an autonomous dynamical system ``\dot{x} = f(x)`` with state ``x(t) \in \mathbb{R}^d``.
Collect ``N`` state snapshots and their time derivatives into matrices (following the package's
column-major snapshot layout)

```math
X = \begin{pmatrix} x(t_1) & \cdots & x(t_N) \end{pmatrix} \in \mathbb{R}^{d \times N} ,
\qquad
\dot{X} = \begin{pmatrix} \dot{x}(t_1) & \cdots & \dot{x}(t_N) \end{pmatrix} \in \mathbb{R}^{d \times N} .
```

!!! note "Definition 2.1 (SINDy dictionary regression)"
    Given a library of ``p`` candidate functions ``\theta_1, \dots, \theta_p : \mathbb{R}^d \to \mathbb{R}``,
    define the **design matrix** ``\Theta(X) \in \mathbb{R}^{N \times p}`` with entries
    ``\Theta_{i,k}(X) = \theta_k(x(t_i))``. The SINDy ansatz seeks a sparse coefficient matrix
    ``\Xi \in \mathbb{R}^{p \times d}`` such that
    ```math
    \dot{X}^\top \approx \Theta(X)\,\Xi ,
    ```
    where column ``j`` of ``\Xi`` determines the active terms of the ``j``-th component equation
    ``\dot{x}_j = \sum_{k=1}^p \Xi_{k,j}\,\theta_k(x)``.

Typically ``N \gg p``, yielding an overdetermined linear regression in each state component.

## Sequentially Thresholded Least Squares and STRidge

Sparsity is enforced by sequentially thresholded least squares (STLSQ) [BruntonProctorKutz2016](@ref)
or its ``\ell^2``-regularised extension, sequentially thresholded ridge regression (STRidge)
[ZhangSchaeffer2019](@ref).

!!! note "Definition 2.2 (STLSQ and STRidge iteration)"
    Fix a hard threshold ``\lambda \ge 0`` and a ridge parameter ``\gamma \ge 0``. For a single
    component column ``b \in \mathbb{R}^N`` of ``\dot{X}^\top`` and design matrix
    ``A = \Theta(X) \in \mathbb{R}^{N \times p}``, define the ridge-augmented least-squares map
    on an active support ``S \subseteq \{1, \dots, p\}`` by
    ```math
    \xi^{(m)}_S = \arg\min_{w \in \mathbb{R}^{|S|}}
    \left( \|A_S w - b\|_2^2 + \gamma \|w\|_2^2 \right) , \qquad
    \xi^{(m)}_{S^c} = 0 ,
    ```
    computed via stacked augmentation
    ``\begin{bmatrix} A_S \\ \sqrt{\gamma}\, I_{|S|} \end{bmatrix} w \approx \begin{bmatrix} b \\ 0 \end{bmatrix}``.
    Starting from ``S^{(0)} = \{1, \dots, p\}``, each pass sets
    ```math
    S^{(m+1)} = \bigl\{ k \in S^{(m)} : |\xi^{(m)}_k| \ge \lambda \bigr\}
    ```
    and refits on ``S^{(m+1)}`` until ``S^{(m+1)} = S^{(m)}`` or the iteration cap `nloops` is reached.

The parameters ``\lambda`` and ``\gamma`` play distinct roles: ``\gamma`` conditions every refit
against collinear library columns, whereas ``\lambda`` is a hard threshold on coefficient magnitude
applied after each refit rather than an ``\ell^1`` shrinkage penalty.

!!! note "Proposition 2.1 (Finite termination and monotone descent)"
    Suppose ``A \in \mathbb{R}^{N \times p}`` has full column rank (or ``\gamma > 0``). Define the
    ``\ell^0``-penalised objective
    ```math
    F_\gamma(\xi) = \|A\xi - b\|_2^2 + \gamma \|\xi\|_2^2 + \lambda^2 \|\xi\|_0 .
    ```
    Then the STRidge iteration of Definition 2.2 satisfies:

    1. **Finite termination:** the support sequence ``S^{(0)} \supseteq S^{(1)} \supseteq \cdots``
       stabilises in at most ``p`` iterations.
    2. **Monotone descent:** at every step where a nonzero coefficient is pruned,
       ``F_\gamma(\xi^{(m+1)}) \le F_\gamma(\xi^{(m)})``; moreover, under the Zhang–Schaeffer
       optimality conditions [ZhangSchaeffer2019](@ref), ``F_\gamma`` strictly decreases and the
       limit ``\xi^*`` is a local minimiser of ``F_\gamma`` (and every global minimiser is a fixed
       point).

**Proof sketch.** Because ``S^{(m+1)} \subseteq S^{(m)}`` and the iteration halts as soon as
``S^{(m+1)} = S^{(m)}``, at least one index leaves ``S^{(m)}`` at each non-terminating step,
giving at most ``p`` steps. Writing ``\tilde{A} = [A;\, \sqrt{\gamma}\, I]`` and
``\tilde{b} = [b;\, 0]``, let ``\hat{\xi}`` denote ``\xi^{(m)}`` with dropped entries
``D = S^{(m)} \setminus S^{(m+1)}`` zeroed. By optimality of ``\xi^{(m+1)}`` on ``S^{(m+1)}``,
```math
\|\tilde{A}\xi^{(m+1)} - \tilde{b}\|_2^2 \le \|\tilde{A}\hat{\xi} - \tilde{b}\|_2^2 ,
```
while the quadratic expansion around the unconstrained minimiser ``\xi^{(m)}`` on ``S^{(m)}``
relates the residual increase ``\|\tilde{A}(\hat{\xi} - \xi^{(m)})\|_2^2`` to the pruned
magnitudes ``|\xi^{(m)}_k| < \lambda``; see [ZhangSchaeffer2019](@ref) for the sharp spectral
descent theorem and local-minimiser characterisation. ``\square``

!!! note "Remark 2.1 (Local versus global recovery)"
    Proposition 2.1 guarantees convergence to a *local* minimiser of ``F_\gamma``. Exact recovery
    of the true governing support additionally requires that the true terms belong to the library,
    that the design matrix ``\Theta(X)`` is adequately conditioned on the active columns, and that
    ``\lambda`` separates signal coefficients from noise perturbations.

## Column Normalisation

Library columns spanning different polynomial degrees or functional families often differ by orders
of magnitude in Euclidean norm, distorting both conditioning and hard-threshold comparison.

!!! note "Definition 2.3 (Column-normalised regression)"
    Let ``s_k = \|\Theta_{:, k}\|_2`` for ``k = 1, \dots, p``. Define the equilibrated design matrix
    ``\tilde{\Theta}_{:, k} = \Theta_{:, k} / s_k`` for ``s_k > 0`` (setting ``\tilde{\Theta}_{:, k} = 0``
    and dropping identically zero columns unless retained by constraints). Column-normalised
    STRidge solves and thresholds in the scaled coordinates ``\tilde{\xi}_k = s_k \xi_k``,
    applying the support rule ``|\tilde{\xi}_k| = s_k |\xi_k| < \lambda`` and returning physical
    coefficients ``\xi_k = \tilde{\xi}_k / s_k``.

!!! note "Proposition 2.2 (Scale invariance under column rescaling)"
    If candidate ``\theta_k`` is replaced by ``c_k \theta_k`` with any nonzero ``c_k \in \mathbb{R}``,
    the equilibrated column ``\tilde{\Theta}_{:, k}`` changes at most by ``\operatorname{sign}(c_k)``,
    so the recovered support and predicted vector field ``\Theta(X)\Xi`` under column-normalised
    STRidge (`normalize_columns = true`) are invariant to individual basis-function scaling.

**Proof.** Rescaling ``\theta_k \mapsto c_k \theta_k`` maps ``s_k \mapsto |c_k| s_k`` and
``\tilde{\Theta}_{:, k} \mapsto \operatorname{sign}(c_k)\tilde{\Theta}_{:, k}``. The objective
``\|\tilde{\Theta}\tilde{\xi} - b\|_2^2 + \gamma \|\tilde{\xi}\|_2^2`` and the magnitudes
``|\tilde{\xi}_k|`` are unchanged under column sign flips, so the selected support and
``\tilde{\Theta}\tilde{\xi} = \Theta\xi`` remain identical. ``\square``

## Structural Linear Equality Constraints

Known physical laws — such as fixed coefficients, excluded terms, antisymmetry, or conservation
identities — take the form of linear equality constraints ``C a = d`` on the coefficient vector
``a \in \mathbb{R}^p`` ([`LinearConstraints`](@ref)).

!!! note "Definition 2.4 (Nullspace parameterisation and feasibility-preserving pruning)"
    Given consistent constraints ``C a = d`` with ``C \in \mathbb{R}^{r \times p}``, let
    ``a_p = C^+ d`` be a particular solution and ``Z \in \mathbb{R}^{p \times (p - \operatorname{rank} C)}``
    an orthonormal basis for ``\ker(C)``, computed via equilibrated SVD on the connected blocks of
    ``C``. Every feasible parameter vector has the affine representation
    ```math
    a(w) = a_p + Z w , \qquad w \in \mathbb{R}^{p - \operatorname{rank} C} .
    ```
    The constrained ridge subproblem reduces to unconstrained regression in ``w``:
    ```math
    \min_w \left( \|(\Theta Z) w - (b - \Theta a_p)\|_2^2 + \gamma \|w\|_2^2 \right) .
    ```
    During thresholding, below-threshold active indices are tested in ascending magnitude order and
    dropped only if the restricted system ``C_{:, S'} a_{S'} = d`` remains feasible.

Convenience constructors [`fixed`](@ref) (`a[i] = val`) and [`exclude`](@ref) (`a[i] = 0`) build
standard structural constraints and compose vertically via `vcat`.

## Galerkin Weak Formulation

When only noisy trajectories ``x(t_1), \dots, x(t_N)`` are observed, estimating ``\dot{x}`` by
finite differences amplifies measurement noise by ``\mathcal{O}(\Delta t^{-1})``. Weak SINDy
[MessengerBortz2021](@ref) eliminates data differentiation altogether by transferring the time
derivative onto smooth, compactly supported test functions.

!!! note "Definition 2.5 (Weak SINDy Galerkin projection)"
    Choose ``M`` grid-aligned subdomains ``I_m = [t_{i_1(m)}, t_{i_2(m)}]`` with midpoint ``c_m``
    and half-width ``h_m = (t_{i_2(m)} - t_{i_1(m)}) / 2``. On each subdomain define the compactly
    supported polynomial test function
    ```math
    \psi_m(t) = (1 - \tau^2)^p , \qquad \tau = \frac{t - c_m}{h_m} \in [-1, 1] , \qquad p \ge 2 ,
    ```
    whose value and first derivative vanish identically at ``\partial I_m``
    (``\psi_m(\pm 1) = \psi_m'(\pm 1) = 0``), and normalise by ``L_m = \int_{I_m} \psi_m(t)\,dt``.
    Multiplying ``\dot{x} = \Theta(x)\Xi`` by ``\psi_m / L_m`` and integrating by parts over
    ``I_m`` yields the linear system ``G \Xi = B^\top``, where
    ```math
    G_{m, k} = \frac{1}{L_m} \int_{I_m} \psi_m(t)\,\theta_k(x(t))\,dt , \qquad
    B_{j, m} = -\frac{1}{L_m} \int_{I_m} \psi_m'(t)\,x_j(t)\,dt .
    ```

!!! note "Proposition 2.3 (High-order trapezoidal accuracy and noise attenuation)"
    Because ``\psi_m`` and its derivatives up to order ``p - 1`` vanish at the endpoints of
    ``I_m``, the Euler–Maclaurin boundary corrections vanish up to order ``p`` on uniform grids.
    Consequently, composite trapezoidal quadrature approximates the weak integrals to high order
    without boundary artifacts while averaging zero-mean additive state noise across all ``K``
    nodes in each subdomain.

In `SparseIdentification.jl`, [`WeakData`](@ref) accepts both uniform and non-uniform time grids
``t_1 < \dots < t_N``, and [`WeakTestBasis`](@ref) configures ``p`` (`order`), ``M``
(`nsubdomains`), and ``K`` (`points_per_subdomain`).

## Separable Nonlinear Libraries and Variable Projection

When a model combines nonlinear feature parameters ``\theta_{\mathrm{nl}}`` (for example,
learnable frequencies, decay rates, or hidden-layer weights inside an
`AbstractNeuralNetworks.Chain`) with linear readout weights ``\theta_{\mathrm{lin}}``, the
residual ``r(\theta_{\mathrm{nl}}, \theta_{\mathrm{lin}})`` separates into a linear inner
problem and a reduced nonlinear outer problem [GolubPereyra1973](@ref).

!!! note "Definition 2.6 (Variable projection for parametric chains)"
    Let `AbstractNeuralNetworks.parameter_partition` split the flattened parameter vector into
    ``(\theta_{\mathrm{nl}}, \theta_{\mathrm{lin}})``. For fixed ``\theta_{\mathrm{nl}}`` and
    active linear support ``S``, the optimal linear weights
    ```math
    \theta_{\mathrm{lin}}^*(\theta_{\mathrm{nl}})
    = \arg\min_{w \in \mathbb{R}^{|S|}} \|r(\theta_{\mathrm{nl}}, w)\|_2^2
    ```
    are solved by `SVDFactorization()`, reducing the nonlinear problem to
    ``\min_{\theta_{\mathrm{nl}}} \|r(\theta_{\mathrm{nl}}, \theta_{\mathrm{lin}}^*(\theta_{\mathrm{nl}}))\|_2^2``.
    `SparseIdentification.jl` solves this reduced problem through
    `GeometricSolvers.VariableProjection` using Kaufman's projected Jacobian approximation
    [Kaufman1975](@ref) and `GaussNewton` with `LevenbergMarquardt` globalisation, alternating
    outer solves with sequential hard thresholding on ``\theta_{\mathrm{lin}}``.

When ``\theta_{\mathrm{nl}}`` is empty, the solver bypasses variable projection and dispatches
directly to linear sparse regression.

## Ensemble-SINDy and Pareto Model Selection

Single-shot thresholding on noisy data can be sensitive to outliers and to the choice of
``\lambda``. Two statistical layers address support uncertainty and threshold selection.

!!! note "Definition 2.7 (Bagging Ensemble-SINDy)"
    Following [Fasel2022](@ref), [`ensemble_identify`](@ref) draws ``M`` subsamples of size
    ``k = \operatorname{round}(\text{fraction} \cdot N)`` from a seeded RNG (without replacement in
    sorted order for ``\text{fraction} < 1`` or [`WeakData`](@ref); bootstrap with replacement for
    ``\text{fraction} = 1`` on [`SINDyData`](@ref) and [`TrajectoryData`](@ref)), fits each draw
    to obtain ``\Xi^{(1)}, \dots, \Xi^{(M)}``, and computes the element-wise empirical inclusion
    probabilities
    ```math
    \pi_{k,j} = \frac{1}{M} \sum_{m=1}^M \mathbf{1}\bigl\{\Xi^{(m)}_{k,j} \ne 0\bigr\} .
    ```
    The consensus model retains the element-wise median wherever ``\pi_{k,j} \ge \pi_{\mathrm{thr}}``
    and sets entries with ``\pi_{k,j} < \pi_{\mathrm{thr}}`` to zero, alongside element-wise mean
    and standard deviation diagnostics in [`EnsembleResult`](@ref).

For automated threshold selection across a grid ``\{\lambda_1, \dots, \lambda_L\}``,
[`pareto_sweep`](@ref) evaluates each candidate model of complexity ``k = \text{nterms}`` on a
scale-safe log-RMS residual ``\log \mathrm{MSE}_{\mathrm{eff}} = 2 \max\bigl(\log r_{\mathrm{rms}},\, \log(\varepsilon \cdot y_{\mathrm{rms}})\bigr)``
using one of three criteria:

- **Corrected Akaike information criterion (`:aicc`)** [HurvichTsai1989](@ref):
  ```math
  \mathrm{AIC}_c = n_{\mathrm{obs}} \log \mathrm{MSE}_{\mathrm{eff}} + 2k + \frac{2k(k + 1)}{n_{\mathrm{obs}} - k - 1}
  ```
  (taking ``n_{\mathrm{obs}} \log \mathrm{MSE}_{\mathrm{eff}}`` at ``k = 0`` and ``+\infty`` when
  ``k > 0`` and ``n_{\mathrm{obs}} \le k + 1``).
- **Bayesian information criterion (`:bic`)** [Schwarz1978](@ref):
  ```math
  \mathrm{BIC} = n_{\mathrm{obs}} \log \mathrm{MSE}_{\mathrm{eff}} + k \log n_{\mathrm{obs}} .
  ```
- **Held-out trajectory rollout (`:rollout`)**: mean-squared RK4 trajectory error against a
  validation [`WeakData`](@ref) or [`TrajectoryData`](@ref) set, assigning ``+\infty`` to
  diverging models.

Ties in score are broken in favour of the sparser model.
