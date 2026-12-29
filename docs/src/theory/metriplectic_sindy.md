```@meta
CurrentModule = SparseIdentification
```

# Metriplectic SINDy

Metriplectic SINDy extends structure-preserving sparse identification from purely conservative
systems to coupled conservative–dissipative dynamics governed by a metriplectic (GENERIC) bracket
[Morrison1986](@ref) and to purely dissipative gradient flows. Rather than regressing the
components of ``\dot{z}`` independently, [`MetriplecticSINDy`](@ref) identifies a scalar
Hamiltonian ``H(z)`` and a scalar entropy ``S(z)`` and derives the combined vector field
``\dot{z} = P(z)\nabla H(z) + G(z)\nabla S(z)`` from prescribed Poisson and metric structure
matrices, with optional active-support enforcement of the metriplectic degeneracy conditions.
Related bracket-based sparse identification formulations appear in [LeeTraskStinis2021](@ref).

## Metriplectic and GENERIC Dynamics

A metriplectic system couples reversible Hamiltonian evolution with irreversible dissipative
relaxation on a shared state space ``\mathbb{R}^n`` [Morrison1986](@ref). `SparseIdentification.jl`
adopts Morrison's sign convention throughout.

!!! note "Definition 4.1 (Metriplectic / GENERIC system)"
    Let ``n \ge 1``. A **metriplectic system** in Morrison's sign convention consists of two smooth
    scalar potentials — an energy (Hamiltonian) ``H : \mathbb{R}^n \to \mathbb{R}`` and an entropy
    ``S : \mathbb{R}^n \to \mathbb{R}`` — together with two smooth matrix-valued fields
    ``P, G : \mathbb{R}^n \to \mathbb{R}^{n \times n}`` defining the reversible Poisson bracket
    ``\{F, K\}(z) = \nabla F(z)^\top P(z) \nabla K(z)`` and the irreversible metric bracket
    ``(F, K)(z) = \nabla F(z)^\top G(z) \nabla K(z)``, subject to:

    1. **Skew-symmetry of ``P``:** ``P(z)^\top = -P(z)`` for all ``z \in \mathbb{R}^n`` (together
       with the Jacobi identity of Definition 1.2 for a Poisson bracket).
    2. **Symmetry and positive semidefiniteness of ``G``:** ``G(z)^\top = G(z)`` and
       ``G(z) \succeq 0`` (``x^\top G(z) x \ge 0`` for all ``x \in \mathbb{R}^n``) for all
       ``z \in \mathbb{R}^n``.
    3. **Mutual degeneracy conditions:**
       ```math
       P(z)\nabla S(z) = 0 \qquad \text{and} \qquad G(z)\nabla H(z) = 0
       \qquad \forall\, z \in \mathbb{R}^n .
       ```

    The governing equations of motion are
    ```math
    \dot{z} = P(z)\nabla H(z) + G(z)\nabla S(z) .
    ```

The two degeneracy conditions express that ``S`` is a Casimir invariant of the Poisson bracket
``P`` and ``H`` lies in the kernel of the metric operator ``G``. Together with skew-symmetry of
``P`` and positive semidefiniteness of ``G``, they guarantee exact compliance with the first and
second laws of thermodynamics.

!!! note "Proposition 4.1 (Exact thermodynamic consistency)"
    Let ``z(t)`` solve the metriplectic system of Definition 4.1 with ``H, S \in C^1(\mathbb{R}^n, \mathbb{R})``.
    Then along every trajectory:

    1. **First Law (energy conservation):**
       ```math
       \frac{dH}{dt} = \{H, H\} + (H, S) = 0 .
       ```
    2. **Second Law (monotone entropy production):**
       ```math
       \frac{dS}{dt} = \{S, H\} + (S, S) = \nabla S(z)^\top G(z)\nabla S(z) \ge 0 .
       ```

**Proof.**
1. By the chain rule,
   ```math
   \frac{dH}{dt} = \nabla H(z)^\top \dot{z}
   = \nabla H(z)^\top P(z)\nabla H(z) + \nabla H(z)^\top G(z)\nabla S(z)
   = \{H, H\} + (H, S) .
   ```
   Skew-symmetry ``P(z)^\top = -P(z)`` gives ``\nabla H(z)^\top P(z)\nabla H(z) = 0``. Symmetry
   ``G(z)^\top = G(z)`` and the degeneracy condition ``G(z)\nabla H(z) = 0`` give
   ``\nabla H(z)^\top G(z)\nabla S(z) = (G(z)\nabla H(z))^\top \nabla S(z) = 0``. Hence
   ``\frac{dH}{dt} = 0``.
2. Applying the chain rule to ``S`` yields
   ```math
   \frac{dS}{dt} = \nabla S(z)^\top \dot{z}
   = \nabla S(z)^\top P(z)\nabla H(z) + \nabla S(z)^\top G(z)\nabla S(z)
   = \{S, H\} + (S, S) .
   ```
   By skew-symmetry of ``P(z)`` and the degeneracy condition ``P(z)\nabla S(z) = 0``,
   ``\nabla S(z)^\top P(z)\nabla H(z) = -(P(z)\nabla S(z))^\top \nabla H(z) = 0``. Positive
   semidefiniteness ``G(z) \succeq 0`` therefore gives
   ``\frac{dS}{dt} = \nabla S(z)^\top G(z)\nabla S(z) \ge 0``. ``\square``

### Purely Dissipative Gradient Flows

Setting ``P(z) \equiv 0`` and omitting ``H`` reduces Definition 4.1 to a **purely dissipative
gradient flow**

```math
\dot{z} = G(z)\nabla S(z) , \qquad G(z)^\top = G(z) \succeq 0 .
```

In this regime no degeneracy conditions are required, and Proposition 4.1 reduces to exact
monotonicity of the potential ``S``:

```math
\frac{dS}{dt} = \nabla S(z)^\top G(z)\nabla S(z) \ge 0 .
```

(Equivalently, setting ``\mathcal{F}(z) = -S(z)`` yields a dissipative gradient descent flow
``\dot{z} = -G(z)\nabla \mathcal{F}(z)`` with ``\frac{d\mathcal{F}}{dt} \le 0``.)

In `SparseIdentification.jl`, purely dissipative identification is constructed via the single-basis
constructor `MetriplecticSINDy(S_basis; metric, ...)` (setting `poisson = nothing` and
`H_basis = nothing`).

## Metric and Poisson Structure Representations

[`MetriplecticSINDy`](@ref) pairs an optional Poisson structure
([`AbstractSymplecticStructure`](@ref)) with a required metric structure
([`AbstractMetricStructure`](@ref)):

- **Poisson structure ``P(z)``** (`poisson` keyword, or `nothing` for purely dissipative systems):
  [`CanonicalSymplectic`](@ref), [`ConstantStructure`](@ref) (or a bare skew-symmetric matrix),
  or [`PoissonStructure`](@ref).
- **Metric structure ``G(z)``** (`metric` keyword):
  - [`ConstantMetric`](@ref) (or a bare symmetric positive semidefinite `AbstractMatrix`): constant
    ``G \in \mathbb{R}^{n \times n}`` validated at construction for finite real entries, symmetry
    ``\|G - G^\top\|_F \le 64\,\varepsilon \max(1, \|G\|_F)``, and scale-invariant positive
    semidefiniteness ``\lambda_{\min}(G / s) \ge -64\,\varepsilon \max(1, \|G / s\|_2)``
    (where ``s = 2^e`` scales ``\max_{i,j}|G_{ij}|`` into ``[1, 2)``).
  - [`MetricStructure`](@ref): state-dependent callable ``G(z)`` validated for square shape,
    finiteness, symmetry, and positive semidefiniteness on every data snapshot before regression.

When both ``P(z)`` and ``G(z)`` admit symbolic evaluation in `Symbolics.Num`,
[`metriplectic_functions`](@ref) compiles the combined vector field
``\dot{z} = P(z)\nabla H(z; a_H) + G(z)\nabla S(z; a_S)`` into a closed symbolic
[`MetriplecticFunctions`](@ref) kernel whose disjoint in-place [`MetriplecticSINDyVectorField`](@ref)
evaluations allocate zero bytes; otherwise it evaluates the non-symbolic tensor(s) numerically
against the compiled gradients ``\nabla H`` and ``\nabla S``.

## Sparse Identification Formulations

Let ``\varphi_1, \dots, \varphi_{p_H} : \mathbb{R}^n \to \mathbb{R}`` and
``\psi_1, \dots, \psi_{p_S} : \mathbb{R}^n \to \mathbb{R}`` denote the constant-free scalar
candidate bases for ``H`` and ``S`` returned by [`strip_constants`](@ref) (constant terms lie in
``\ker(\nabla)`` and are unidentifiable up to additive gauge constants).

!!! note "Definition 4.2 (Metriplectic SINDy ansatz)"
    Pack the Hamiltonian and entropy coefficients into one parameter vector
    ``a = (a_H, a_S) \in \mathbb{R}^{p_H + p_S}`` (with ``p_H = 0`` in purely dissipative mode).
    The candidate potentials and combined vector field are
    ```math
    H(z; a_H) = \sum_{k=1}^{p_H} a_{H,k}\,\varphi_k(z) , \qquad
    S(z; a_S) = \sum_{l=1}^{p_S} a_{S,l}\,\psi_l(z) ,
    ```
    ```math
    f(z; a) = P(z)\nabla H(z; a_H) + G(z)\nabla S(z; a_S)
            = \sum_{k=1}^{p_H} a_{H,k}\,P(z)\nabla\varphi_k(z)
            + \sum_{l=1}^{p_S} a_{S,l}\,G(z)\nabla\psi_l(z) .
    ```

Because ``P(z)\nabla`` and ``G(z)\nabla`` act linearly on ``H`` and ``S``, derivative regression
and weak Galerkin regression remain exact linear least-squares problems in the joint vector ``a``.

!!! note "Proposition 4.2 (Linearity of vector-field and weak metriplectic SINDy)"
    Define the single-snapshot reversible and dissipative design blocks
    ```math
    \Theta_H(z) = \bigl[\, P(z)\nabla\varphi_1(z) \;\big|\; \cdots \;\big|\; P(z)\nabla\varphi_{p_H}(z) \,\bigr]
    \in \mathbb{R}^{n \times p_H} ,
    ```
    ```math
    \Theta_S(z) = \bigl[\, G(z)\nabla\psi_1(z) \;\big|\; \cdots \;\big|\; G(z)\nabla\psi_{p_S}(z) \,\bigr]
    \in \mathbb{R}^{n \times p_S} ,
    ```
    and the joint snapshot block ``\Theta(z) = \bigl[\,\Theta_H(z) \;\; \Theta_S(z)\,\bigr] \in \mathbb{R}^{n \times (p_H + p_S)}``.
    Then:

    1. **Derivative regression ([`SINDyData`](@ref)):** Stacking ``\Theta(z_j)`` and ``\dot{z}_j``
       over ``j = 1, \dots, N`` produces the coupled linear system
       ```math
       \begin{pmatrix} \Theta_H(z_1) & \Theta_S(z_1) \\ \vdots & \vdots \\ \Theta_H(z_N) & \Theta_S(z_N) \end{pmatrix}
       \begin{pmatrix} a_H \\ a_S \end{pmatrix}
       \approx
       \begin{pmatrix} \dot{z}_1 \\ \vdots \\ \dot{z}_N \end{pmatrix}
       \in \mathbb{R}^{nN} .
       ```
    2. **Galerkin weak formulation ([`WeakData`](@ref)):** Integrating
       ``\dot{z} = \Theta_H(z) a_H + \Theta_S(z) a_S`` against the compactly supported test basis
       ``\{\chi_m\}_{m=1}^M`` of Definition 2.5 yields the coupled linear system
       ``G_M a \approx b_M \in \mathbb{R}^{nM}`` with blocks
       ```math
       (G_M)_{m, :, :} = \frac{1}{L_m} \int_{I_m} \chi_m(t)\,\bigl[\,\Theta_H(z(t)) \;\; \Theta_S(z(t))\,\bigr]\,dt , \qquad
       (b_M)_{m, :} = -\frac{1}{L_m} \int_{I_m} \chi_m'(t)\,z(t)\,dt .
       ```

**Proof.** Linearity of ``\nabla`` gives ``f(z; a) = \Theta_H(z) a_H + \Theta_S(z) a_S = \Theta(z) a``,
yielding the stacked system immediately. Multiplying by ``\chi_m(t) / L_m`` and integrating by
parts on ``I_m`` using ``\chi_m(\partial I_m) = 0`` yields ``(b_M)_{m, :} = (G_M)_{m, :, :} a``.
``\square``

3. **Flow-map matching ([`TrajectoryData`](@ref)):** Given discrete state pairs
   ``(z_j, z_{j+1})`` separated by uniform step ``\Delta t``, [`MetriplecticSINDy`](@ref)
   minimises the normalised nonlinear flow-map objective
   ```math
   \mathcal{L}(a) = \frac{1}{N} \sum_{j=1}^{N} \bigl\|\Phi_{\Delta t}^a(z_j) - z_{j+1}\bigr\|_2^2
   ```
   through a converged implicit Runge–Kutta stepper ([`ImplicitMidpointStep`](@ref) or
   [`Gauss2Step`](@ref)) with implicit-function-theorem sensitivities via
   [`NonlinearLeastSquaresSolver`](@ref) (`GaussNewton` with `LevenbergMarquardt` globalisation),
   alternated with sequential thresholding on ``a = (a_H, a_S)``.

| Formulation | Data type | Regression type | Default solver | Primary use |
|:--|:--|:--|:--|:--|
| **Derivative regression** | [`SINDyData`](@ref) | Coupled linear STLSQ / STRidge | [`JuliaLeastSquare`](@ref) | Measured or clean derivatives ``(z, \dot{z})`` |
| **Galerkin weak form** | [`WeakData`](@ref) | Coupled linear STLSQ / STRidge | [`JuliaLeastSquare`](@ref) | Noisy trajectories on uniform or non-uniform grids |
| **Flow-map matching** | [`TrajectoryData`](@ref) | Nonlinear `LeastSquaresProblem` | [`NonlinearLeastSquaresSolver`](@ref) | Short discrete state pairs ``(z_j, z_{j+1})`` at fixed ``\Delta t`` |

!!! note "Remark 4.1 (Result properties and problem conversion)"
    [`identify`](@ref) returns a [`MetriplecticSINDyResult`](@ref) storing the flat parameter
    vector `coefficients = vcat(H_coefficients, S_coefficients)` together with the compiled
    [`MetriplecticFunctions`](@ref). The properties `H_coefficients` and `S_coefficients` return
    views into `coefficients` without copying, whereas `H_expr` and `S_expr` substitute the
    current coefficients on each access and return newly constructed symbolic expressions (or
    `nothing`), so a previously retrieved expression does not update if `coefficients` is mutated.
    `equations(result)` returns the named tuple `(H = ..., S = ...)` (with `H = nothing` in purely
    dissipative mode). Identified models convert directly into
    [`GeometricEquations.MetriplecticODEProblem`](@ref) or [`GeometricEquations.ODEProblem`](@ref),
    mirroring [`GeometricEquations.PoissonODEProblem`](@ref) for [`HamiltonianSINDyResult`](@ref);
    see [JuliaGNI Integration](@ref).

## Active-Support QR–SVD Degeneracy Enforcement

When `enforce_degeneracy = true` in a coupled [`MetriplecticSINDy`](@ref) problem, the mutual
degeneracy identities ``G(z)\nabla H(z; a_H) = 0`` and ``P(z)\nabla S(z; a_S) = 0`` are imposed
as linear equality constraints evaluated across the training snapshots ``\{z_j\}_{j=1}^N``.

!!! note "Definition 4.3 (Active-support QR–SVD degeneracy projection)"
    Assemble the stacked snapshot degeneracy matrices
    ``M_H \in \mathbb{R}^{nN \times p_H}`` with column blocks ``G(z_j)\nabla\varphi_k(z_j)`` and
    ``M_S \in \mathbb{R}^{nN \times p_S}`` with column blocks ``P(z_j)\nabla\psi_l(z_j)``.

    1. **Power-of-two column equilibration and QR compression:** Scale each nonzero column ``k``
       of ``M_H`` and ``M_S`` by ``2^{-e_k}`` (where ``e_k = \operatorname{exponent}(\max_i |M_{ik}|)``)
       so multi-scale basis functions do not lose precision in Householder QR, and compress each
       matrix to its upper-triangular factor ``R_H`` (with exponents ``e_H``) and ``R_S`` (with
       exponents ``e_S``).
    2. **Per-pass active-column SVD and nullspace projection:** Inside each STLSQ pass on active
       support ``\mathcal{A} = (\mathcal{A}_H, \mathcal{A}_S)``, restrict ``R_H`` and ``R_S`` to
       their active nonzero columns and compute their singular value decompositions with rank
       tolerance ``\tau = \max(nN, k_{\mathrm{nz}})\,\varepsilon\,\sigma_{\max}``:
       - If an active block has full column rank (``r = k_{\mathrm{nz}}``), every constrained
         active coefficient must vanish, so exact unit rows are emitted with no cross-scale mixing.
       - If ``0 < r < k_{\mathrm{nz}}``, the scaled right nullspace ``V_0`` is triangularised in
         ascending column-exponent order, mapped back to physical coordinates via ``D^{-1} V_0``
         (with per-column power-of-two normalisation), and orthogonalised by QR; the orthogonal
         complement of that mapped nullspace (the remaining ``r`` columns of the full QR factor,
         transposed) forms the orthonormal row basis ``C_{\mathrm{deg},\mathcal{A}}`` for the
         active degeneracy constraints.
    3. **Joint feasible solve and feasibility-preserving pruning:** The active block-diagonal
       degeneracy matrix ``C_{\mathrm{deg},\mathcal{A}} = \operatorname{diag}(C_{H,\mathcal{A}_H}, C_{S,\mathcal{A}_S})``
       is stacked with any user-supplied [`LinearConstraints`](@ref) ``(C_{\mathrm{user}}, d_{\mathrm{user}})``
       and solved through the nullspace parameterisation of Definition 2.4 (supporting both
       `normalize_columns = true` and STRidge ``\gamma \ge 0`` across [`SINDyData`](@ref),
       [`WeakData`](@ref), and [`TrajectoryData`](@ref)). Below-threshold active coefficients are
       pruned in ascending magnitude order; homogeneous degeneracy constraints alone remain
       feasible at ``a = 0``, while user constraints are checked for restricted feasibility before
       each drop.

Restricting ``(R_H, R_S)`` to the active columns inside every STLSQ pass avoids cross-talk from
already-pruned basis terms and preserves exact degeneracy on the snapshots throughout thresholding.

!!! note "Remark 4.2 (Snapshot degeneracy versus global energy conservation)"
    Enforcing ``G(z_j)\nabla H(z_j; a_H) = 0`` and ``P(z_j)\nabla S(z_j; a_S) = 0`` on the
    training snapshots ``\{z_j\}_{j=1}^N`` drives the degeneracy residual to floating-point
    precision on the sampled subspace and recovers the exact algebraic degeneracy whenever the
    snapshots span the polynomial/functional modes of ``G\nabla\varphi_k`` and ``P\nabla\psi_l``.
    Because finite snapshot sampling cannot certify global degeneracy on all of ``\mathbb{R}^n``
    for arbitrary nonlinear callables ``P(z)`` and ``G(z)``, `SparseIdentification.isenergypreserving(method)`
    returns `false` for [`MetriplecticSINDy`](@ref) (and `GeometricEquations.MetriplecticODEProblem`
    defaults `invariants` to `GeometricEquations.NullInvariants()`). Callers who verify global
    degeneracy analytically or symbolically may attach `invariants` explicitly when constructing
    the `GeometricEquations` problem.
