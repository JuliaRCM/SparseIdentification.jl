```@meta
CurrentModule = SparseIdentification
```

# Hamiltonian SINDy

Hamiltonian SINDy identifies a conservative dynamical system by discovering its scalar Hamiltonian
``H(z)`` rather than fitting the components of ``\dot{z}`` independently [Khan2023](@ref).
`SparseIdentification.jl` implements three complementary formulations — linear vector-field
regression, Galerkin weak integration, and converged symplectic Runge–Kutta flow-map matching —
across canonical, constant noncanonical, and state-dependent Poisson structures. Symplectic
Runge–Kutta steppers preserve the constant Poisson structure identically for canonical and constant
noncanonical skew structures (and hence the symplectic two-form on the full state space whenever
``B`` is nondegenerate), whereas for general state-dependent Poisson brackets ``B(z)`` they
act as high-order symmetric implicit steppers rather than exact Poisson integrators
[HairerLubichWanner2006](@ref).

## Scalar Hamiltonian Ansatz

Let ``\varphi_1, \dots, \varphi_p : \mathbb{R}^n \to \mathbb{R}`` be scalar candidate functions
with non-vanishing gradient (constant terms are removed by [`strip_constants`](@ref) because they
lie in the kernel of ``\nabla`` and are unidentifiable up to an additive gauge constant).

!!! note "Definition 3.1 (Hamiltonian–Poisson SINDy ansatz)"
    Given a skew-symmetric structure matrix ``B : \mathbb{R}^n \to \mathbb{R}^{n \times n}``
    (``B(z)^\top = -B(z)``) and parameter vector ``a \in \mathbb{R}^p``, define the candidate
    Hamiltonian and induced vector field
    ```math
    H(z; a) = \sum_{k=1}^{p} a_k\,\varphi_k(z) , \qquad
    f(z; a) = B(z)\nabla H(z; a) = \sum_{k=1}^{p} a_k\,B(z)\nabla \varphi_k(z) .
    ```

!!! note "Proposition 3.1 (Exact structure preservation across all parameter values)"
    For every coefficient vector ``a \in \mathbb{R}^p`` (fitted, thresholded, or arbitrary):

    1. ``\frac{d}{dt} H(z; a) = \nabla H(z; a)^\top B(z) \nabla H(z; a) \equiv 0``.
    2. Every Casimir invariant ``C`` of ``B(z)`` is conserved identically along ``\dot{z} = f(z; a)``.
    3. Under [`CanonicalSymplectic`](@ref) (``n = 2d``, ``B(z) = J``), the rotated Jacobian
       ``J^{-1}\partial_z f(z; a) = \nabla^2 H(z; a)`` is symmetric identically and the exact flow
       of ``f(\cdot\,; a)`` is symplectic.

**Proof.** Since ``H(\cdot\,; a)`` is a smooth scalar function for every ``a \in \mathbb{R}^p``,
all three statements follow immediately from Propositions 1.1 and 1.2. ``\square``

The script `scripts/verify_thesis_examples.jl` verifies Property 3 numerically on an unfitted
arbitrary coefficient vector, confirming ``\|J^{-1}\partial_z f - (J^{-1}\partial_z f)^\top\| = 0``
to floating-point precision.

## Linear Vector-Field and Weak Formulations

Because differentiation and multiplication by ``B(z)`` are linear operators on ``H``, the
parameter vector ``a`` enters ``f(z; a)`` strictly linearly.

!!! note "Proposition 3.2 (Exact linearity of vector-field and weak Hamiltonian SINDy)"
    Define the single-snapshot symplectic-gradient design block
    ```math
    \Theta_H(z) = \bigl[\, B(z)\nabla\varphi_1(z) \;\big|\; \cdots \;\big|\; B(z)\nabla\varphi_p(z) \,\bigr]
    \in \mathbb{R}^{n \times p} .
    ```
    Then:

    1. **Vector-field matching ([`SINDyData`](@ref)):** Stacking ``\Theta_H(z_j)`` and ``\dot{z}_j``
       over ``j = 1, \dots, N`` produces one coupled linear system
       ```math
       \begin{pmatrix} \Theta_H(z_1) \\ \vdots \\ \Theta_H(z_N) \end{pmatrix} a
       \approx
       \begin{pmatrix} \dot{z}_1 \\ \vdots \\ \dot{z}_N \end{pmatrix}
       \in \mathbb{R}^{nN} .
       ```
    2. **Weak Hamiltonian SINDy ([`WeakData`](@ref)):** Projecting ``\dot{z} = \Theta_H(z) a``
       onto the compactly supported test basis ``\{\psi_m\}_{m=1}^M`` of Definition 2.5 yields the
       coupled linear system ``G_H a \approx b_H \in \mathbb{R}^{nM}`` with blocks
       ```math
       (G_H)_{m, :, k} = \frac{1}{L_m}\int_{I_m} \psi_m(t)\,B(z(t))\nabla\varphi_k(z(t))\,dt , \qquad
       (b_H)_{m, :} = -\frac{1}{L_m}\int_{I_m} \psi_m'(t)\,z(t)\,dt .
       ```

**Proof.** By linearity of ``\nabla``, ``B(z)\nabla\bigl(\sum_k a_k \varphi_k(z)\bigr) = \sum_k a_k B(z)\nabla\varphi_k(z) = \Theta_H(z) a``.
Integrating both sides against ``\psi_m(t)/L_m`` and integrating the left-hand side by parts
with ``\psi_m(\partial I_m) = 0`` gives ``(b_H)_{m, :} = \sum_k a_k (G_H)_{m, :, k}``. ``\square``

!!! note "Remark 3.1 (Coupled single support and contrast with nonlinear derivative fits)"
    Unlike classical SINDy, where each state component has an independent coefficient column in
    ``\Xi \in \mathbb{R}^{p \times d}``, Hamiltonian SINDy fits a **single shared vector**
    ``a \in \mathbb{R}^p`` across all ``n`` state components simultaneously. Every basis function
    ``\varphi_k`` is therefore kept or pruned jointly across all equations of motion.

    Whereas [Khan2023](@ref) solves Hamiltonian identification via nonlinear optimisation even when
    derivatives are known, Proposition 3.2 shows that both `identify(::SINDyData, ::HamiltonianSINDy)`
    and `identify(::WeakData, ::HamiltonianSINDy)` are exact linear least-squares problems solved
    deterministically by [`JuliaLeastSquare`](@ref) or [`LinearLeastSquaresSolver`](@ref) with
    optional column normalisation, STRidge ``\ell^2`` regularisation, and [`LinearConstraints`](@ref).

## Noncanonical and State-Dependent Poisson Structures

The `structure` keyword of [`HamiltonianSINDy`](@ref) selects ``B(z)``:

- [`CanonicalSymplectic`](@ref) (default): ``B(z) = J`` on ``2d``-dimensional ``(q, p)`` space.
- [`ConstantStructure`](@ref) (or a bare skew-symmetric `AbstractMatrix`): constant ``B \in \mathbb{R}^{n \times n}``
  validated at construction against ``\|B + B^\top\|_F \le 64\,\varepsilon \max(1, \|B\|_F)``.
- [`PoissonStructure`](@ref): state-dependent callable ``B(z)`` validated for square shape,
  finiteness, and skew-symmetry on every snapshot before regression. When ``B(z)`` admits symbolic
  evaluation in `Symbolics.Num`, the compiled field ``B(z)\nabla H(z; a)`` is generated in closed
  symbolic form; otherwise it evaluates ``B(z)`` numerically against the compiled gradient
  ``\nabla H(z; a)``.

Every skew-symmetric structure satisfies `isenergypreserving(method) == true`, while
`issymplectic(method)` is `true` specifically for [`CanonicalSymplectic`](@ref).

## Symplectic Flow-Map Matching

When time derivatives are unavailable and trajectories are given as discrete pairs
``(z_j, z_{j+1})`` separated by a uniform time step ``\Delta t`` ([`TrajectoryData`](@ref)),
[`HamiltonianSINDy`](@ref) matches the discrete flow map directly [Khan2023](@ref).

!!! note "Definition 3.2 (Symplectic flow-map regression)"
    Let ``\Phi_{\Delta t}^a`` denote one step of width ``\Delta t`` (split into `nsubsteps`
    substeps of width ``h = \Delta t / n_{\mathrm{sub}}``) of a converged symplectic
    Runge–Kutta stepper applied to ``\dot{z} = B(z)\nabla H(z; a)``. Flow-map identification
    minimises the normalised nonlinear least-squares loss
    ```math
    \mathcal{L}(a) = \frac{1}{N} \sum_{j=1}^{N} \bigl\|\Phi_{\Delta t}^a(z_j) - z_{j+1}\bigr\|_2^2
    ```
    with optional STRidge augmentation and [`LinearConstraints`](@ref) nullspace restriction,
    alternated with sequential thresholding on ``a``.

Two converged symplectic Runge–Kutta steppers ([`AbstractFlowMapStepper`](@ref)) are provided:

- [`ImplicitMidpointStep`](@ref) (default): 1-stage, 2nd-order Gauss–Legendre method solving
  ``k_1 - f(z + \tfrac{h}{2} k_1; a) = 0`` with increment ``\Delta z = h k_1``.
- [`Gauss2Step`](@ref): 2-stage, 4th-order Gauss–Legendre method solving
  ``k_i - f\bigl(z + h \sum_{j=1}^2 a_{ij} k_j;\, a\bigr) = 0`` (``i = 1, 2``) with Butcher
  coefficients ``a_{11} = a_{22} = \tfrac{1}{4}``, ``a_{12} = \tfrac{1}{4} - \tfrac{\sqrt{3}}{6}``,
  ``a_{21} = \tfrac{1}{4} + \tfrac{\sqrt{3}}{6}`` and increment ``\Delta z = \tfrac{h}{2}(k_1 + k_2)``.

Each substep solves the implicit stage system to tolerance `abstol` (default ``10^{-12}``, floored
at ``16\varepsilon`` in the working precision) via `GeometricSolvers.NonlinearProblem` (`Newton()`
by default, or `Picard()`), using preallocated dual-safe buffers and implicit-function-theorem
differentiation (`solve_implicit`) inside `GeometricSolvers.LeastSquaresProblem` solved by
`GaussNewton(; globalization = LevenbergMarquardt())`.

### Modified-Hamiltonian Bias

!!! note "Proposition 3.3 (Modified-Hamiltonian truncation bias of flow-map matching)"
    Let ``\Phi_h^{\mathrm{exact}}`` be the exact time-``h`` flow of ``\dot{z} = J\nabla H(z)`` and
    let ``\Psi_h^a`` be a symmetric symplectic Runge–Kutta method of even order ``r \in \{2, 4\}``
    applied to ``\dot{z} = J\nabla H(z; a)``. By backward error analysis
    [HairerLubichWanner2006](@ref), ``\Psi_h^a`` formally coincides with the exact time-``h`` flow
    of the **modified Hamiltonian**
    ```math
    \tilde{H}(z; a, h) = H(z; a) + h^r H_r(z; a) + h^{r+2} H_{r+2}(z; a) + \cdots .
    ```
    Consequently, assume ``H_{\mathrm{true}} = H(\cdot\,; a_{\mathrm{true}})`` lies in the
    library span, the stacked flow-map Jacobian ``\partial_a \Phi_{\Delta t}^{a_{\mathrm{true}}}``
    has full column rank on the snapshots uniformly as ``h \to 0`` for fixed ``\Delta t``
    (flow-map identifiability), and ``\hat{a}`` is the local minimiser of the flow-map objective
    in a neighbourhood of ``a_{\mathrm{true}}``. Matching exact continuous-flow pairs
    ``(z_j, \Phi_{\Delta t}^{\mathrm{exact}}(z_j))`` with ``n_{\mathrm{sub}}`` substeps of width
    ``h = \Delta t / n_{\mathrm{sub}}`` then recovers parameters ``\hat{a}`` whose modified
    Hamiltonian approximates ``H_{\mathrm{true}}``, introducing a systematic coefficient bias
    ```math
    \|\hat{a} - a_{\mathrm{true}}\| = \mathcal{O}\bigl(h^r\bigr)
    = \mathcal{O}\!\left(\left(\frac{\Delta t}{n_{\mathrm{sub}}}\right)^r\right) .
    ```

**Proof sketch.** Full column rank of the stacked instantaneous symplectic-gradient matrix
``\Theta_H`` ensures flow-map identifiability for sufficiently small ``\Delta t``; for fixed
finite ``\Delta t`` with ``n_{\mathrm{sub}}`` substeps (``h = \Delta t / n_{\mathrm{sub}}``),
the local bias bound requires full column rank of the stacked flow-map Jacobian
``\partial_a \Phi_{\Delta t}^{a_{\mathrm{true}}}`` together with convergence to the local
minimiser ``\hat{a}`` near ``a_{\mathrm{true}}``. Expanding the ``n_{\mathrm{sub}}``-substep
map ``\Phi_{\Delta t}^a(z) = (\Psi_h^a)^{n_{\mathrm{sub}}}(z) = \Phi_{\Delta t}^{\tilde{H}(\cdot; a, h)}(z)``
around ``a_{\mathrm{true}}`` for parameter perturbations ``a - a_{\mathrm{true}} = \mathcal{O}(h^r)``
(with only even powers of ``h`` in ``\tilde{H}`` by time-reversal symmetry of Gauss–Legendre
methods) gives
``\Phi_{\Delta t}^a(z) - \Phi_{\Delta t}^{H_{\mathrm{true}}}(z) = \partial_a \Phi_{\Delta t}^{a_{\mathrm{true}}}(z)\,(a - a_{\mathrm{true}}) + h^r \delta\Phi_{\Delta t, r}(z) + \mathcal{O}(h^{r+2})``,
where ``\delta\Phi_{\Delta t, r}`` is the first-order flow perturbation induced by
``H_r(\cdot\,; a_{\mathrm{true}})`` (since ``h^r\bigl(H_r(\cdot\,; a) - H_r(\cdot\,; a_{\mathrm{true}})\bigr) = \mathcal{O}(h^{2r}) \subseteq \mathcal{O}(h^{r+2})``
for ``r \ge 2``). Applying the implicit function theorem to the first-order optimality condition
``(\partial_a \Phi_{\Delta t}^{\hat{a}})^\top (\Phi_{\Delta t}^{\hat{a}} - \Phi_{\Delta t}^{\mathrm{exact}}) = 0``
at the local minimiser ``\hat{a}`` near ``a_{\mathrm{true}}`` yields
``\hat{a} - a_{\mathrm{true}} = \mathcal{O}(h^r)``, which is nonzero whenever
``\delta\Phi_{\Delta t, r}`` has a nonzero projection onto
``\operatorname{range}\bigl(\partial_a \Phi_{\Delta t}^{a_{\mathrm{true}}}\bigr)`` on the
snapshots. ``\square``

Increasing `nsubsteps` or selecting [`Gauss2Step`](@ref) (``r = 4``) reduces this bias rapidly
when ``\Delta t`` is moderate. Conversely, if the data pairs were generated by the *same*
symplectic integrator with the *same* step size ``\Delta t`` and the *same* number of substeps
`nsubsteps` (so that the data-generating discrete map coincides with ``\Phi_{\Delta t}^a``),
the modified-Hamiltonian bias cancels identically.

## Comparison of Formulations

| Formulation | Data type | Regression type | Default solver | Dominant error source |
|:--|:--|:--|:--|:--|
| **Vector-field** | [`SINDyData`](@ref) | Linear least squares (coupled ``a``) | [`JuliaLeastSquare`](@ref) | Derivative measurement noise |
| **Weak Galerkin** | [`WeakData`](@ref) | Linear least squares (coupled ``a``) | [`JuliaLeastSquare`](@ref) | Quadrature error and high-amplitude state noise |
| **Symplectic flow-map** | [`TrajectoryData`](@ref) | Nonlinear least squares (`LeastSquaresProblem`) | [`NonlinearLeastSquaresSolver`](@ref) (`GaussNewton` + `LevenbergMarquardt`) | Stepper truncation ``\mathcal{O}(h^r)``, state noise, and small-``\Delta t`` cancellation |

When exact or clean derivatives are available, [`SINDyData`](@ref) is fastest and deterministic.
When only noisy trajectories are observed on uniform or non-uniform grids, [`WeakData`](@ref)
remains linear while avoiding differentiation. When trajectories are given as short state pairs
with known uniform step ``\Delta t``, [`TrajectoryData`](@ref) matches the symplectic flow map
directly.

## Parametric Hamiltonian Chains

[`HamiltonianSINDy`](@ref) also accepts a scalar-output parametric `AbstractNeuralNetworks.Chain`
representing ``H(z; \theta)``. On [`SINDyData`](@ref) and [`WeakData`](@ref), when
`parameter_partition` identifies both nonlinear and linear parameters, the package solves the
reduced problem with `GeometricSolvers.VariableProjection` (Definition 2.6) and applies sequential
thresholding to the linear readout weights; on [`TrajectoryData`](@ref), it optimises all
parameters through the converged symplectic stepper using `LeastSquaresProblem`.
