```@meta
CurrentModule = SparseIdentification
```

# Hamiltonian and Poisson Systems

This chapter establishes the geometric notation and invariance properties that underpin
structure-preserving system identification. Standard treatments appear in
[HairerLubichWanner2006](@ref), [MarsdenRatiu1999](@ref), and [Morrison1998](@ref).

## Canonical Hamiltonian Formulation

Consider a mechanical system with configuration coordinates ``q \in \mathbb{R}^d`` and smooth
Lagrangian ``L(q, \dot{q})``. Stationary points of the action functional satisfy the
Euler–Lagrange equations

```math
\frac{d}{dt}\frac{\partial L}{\partial \dot{q}} - \frac{\partial L}{\partial q} = 0 .
```

When the fibre derivative ``p = \partial L / \partial \dot{q}`` is invertible, the Legendre
transform ``H(q, p) = p \cdot \dot{q} - L(q, \dot{q})`` converts the second-order dynamics into a
first-order system on the ``2d``-dimensional phase space ``z = (q_1, \dots, q_d, p_1, \dots, p_d) \in \mathbb{R}^{2d}``.

!!! note "Definition 1.1 (Canonical Hamiltonian system)"
    Let ``d \ge 1`` and define the **canonical symplectic matrix**
    ```math
    J = \begin{pmatrix} 0 & I_d \\ -I_d & 0 \end{pmatrix} \in \mathbb{R}^{2d \times 2d} ,
    ```
    which satisfies ``J^\top = -J``, ``J^2 = -I_{2d}``, and ``J^{-1} = J^\top = -J``. Given a
    smooth scalar **Hamiltonian** ``H : \mathbb{R}^{2d} \to \mathbb{R}``, the associated
    **canonical Hamiltonian vector field** is
    ```math
    \dot{z} = f_H(z) = J \nabla H(z) , \qquad \text{equivalently} \qquad
    \dot{q} = \frac{\partial H}{\partial p} , \quad
    \dot{p} = -\frac{\partial H}{\partial q} .
    ```

In `SparseIdentification.jl`, canonical phase-space vectors always follow the block ordering
``z = (q_1, \dots, q_d, p_1, \dots, p_d)`` represented by [`CanonicalSymplectic`](@ref).

## Invariants and Symplectic Structure

Canonical Hamiltonian vector fields possess three geometric properties that distinguish them from
generic ordinary differential equations.

!!! note "Proposition 1.1 (Conservation, symplecticity, and Hessian symmetry)"
    Let ``f_H(z) = J \nabla H(z)`` for ``H \in C^2(\mathbb{R}^{2d}, \mathbb{R})``, and let
    ``\Phi_t`` denote its local flow map. Then:

    1. **Energy conservation:** ``\frac{d}{dt} H(\Phi_t(z)) = 0`` along every trajectory.
    2. **Symplecticity and volume preservation:** ``\Phi_t'(z)^\top J \Phi_t'(z) = J`` and
       ``\det \Phi_t'(z) = 1`` for every ``t`` where the flow exists.
    3. **Symmetry of the rotated Jacobian:** ``J^{-1} \partial_z f_H(z) = \nabla^2 H(z)`` is
       symmetric everywhere. Conversely, on a simply connected domain ``U \subseteq \mathbb{R}^{2d}``,
       a ``C^1`` vector field ``f`` is canonical Hamiltonian if and only if ``J^{-1}\partial_z f``
       is symmetric on ``U``.

**Proof.**
1. By the chain rule and skew-symmetry of ``J``,
   ```math
   \frac{d}{dt} H(z(t)) = \nabla H(z)^\top \dot{z} = \nabla H(z)^\top J \nabla H(z) = 0 ,
   ```
   since ``x^\top J x = (x^\top J x)^\top = x^\top J^\top x = -x^\top J x`` for every
   ``x \in \mathbb{R}^{2d}``.
2. Differentiating ``\frac{d}{dt}\Phi_t(z) = J \nabla H(\Phi_t(z))`` with respect to ``z`` gives
   the variational equation ``\frac{d}{dt}\Phi_t'(z) = J \nabla^2 H(\Phi_t(z))\,\Phi_t'(z)``.
   Using ``J^\top J = I_{2d}`` and symmetry of ``\nabla^2 H``,
   ```math
   \frac{d}{dt}\bigl(\Phi_t'^\top J \Phi_t'\bigr)
   = \Phi_t'^\top (\nabla^2 H) J^\top J \Phi_t' + \Phi_t'^\top J J (\nabla^2 H) \Phi_t'
   = \Phi_t'^\top (\nabla^2 H - \nabla^2 H) \Phi_t' = 0 .
   ```
   Because ``\Phi_0'(z) = I_{2d}``, it follows that ``\Phi_t'(z)^\top J \Phi_t'(z) = J``.
   Taking determinants and invoking continuity from ``t = 0`` yields ``\det \Phi_t'(z) = 1``
   (Liouville's theorem).
3. Direct differentiation yields ``\partial_z f_H(z) = J \nabla^2 H(z)``, so
   ``J^{-1} \partial_z f_H(z) = \nabla^2 H(z)`` is symmetric by Schwarz's theorem. Conversely,
   symmetry of ``J^{-1}\partial_z f = -J \partial_z f`` implies that the 1-form
   ``\alpha = (-J f(z)) \cdot dz`` is closed (``d\alpha = 0``); on a simply connected domain the
   Poincaré lemma provides a scalar potential ``H`` with ``\nabla H = -J f``, hence
   ``f = J \nabla H``. ``\square``

Property 2 immediately rules out attractors and asymptotic dissipation: a damped spiral contracts
phase-space volume and therefore cannot be represented as a canonical Hamiltonian system.

## Generalised Hamiltonian and Poisson Systems

Many conservative systems in mechanics and plasma physics — including the three-dimensional free
rigid body, guiding-centre motion [Littlejohn1983](@ref), and ideal fluid reductions
[Morrison1998](@ref) — evolve on phase spaces that are odd-dimensional or carry a
state-dependent bracket rather than the canonical matrix ``J``.

!!! note "Definition 1.2 (Poisson system)"
    Let ``n \ge 2`` and let ``B : \mathbb{R}^n \to \mathbb{R}^{n \times n}`` be a smooth
    matrix-valued map. The bilinear bracket
    ```math
    \{F, G\}(z) = \nabla F(z)^\top B(z) \nabla G(z)
    ```
    is a **Poisson bracket** if ``B(z)`` is skew-symmetric (``B(z)^\top = -B(z)``) and satisfies
    the **Jacobi identity**
    ```math
    \sum_{l=1}^{n} \left(
      B_{il}\frac{\partial B_{jk}}{\partial z_l}
    + B_{jl}\frac{\partial B_{ki}}{\partial z_l}
    + B_{kl}\frac{\partial B_{ij}}{\partial z_l}
    \right) = 0 \qquad \forall\, i, j, k \in \{1, \dots, n\} .
    ```
    Given a scalar Hamiltonian ``H : \mathbb{R}^n \to \mathbb{R}``, the associated
    **Hamiltonian–Poisson system** is
    ```math
    \dot{z} = B(z)\nabla H(z) .
    ```
    A non-constant smooth function ``C : \mathbb{R}^n \to \mathbb{R}`` satisfying
    ``B(z)\nabla C(z) \equiv 0`` is a **Casimir invariant** of the bracket.

For the free rigid body with angular momentum ``z = (L_1, L_2, L_3) \in \mathbb{R}^3``, the
Lie–Poisson structure matrix is

```math
B(z) = \begin{pmatrix}
  0    & -z_3 &  z_2 \\
  z_3  &  0   & -z_1 \\
 -z_2  &  z_1 &  0
\end{pmatrix} ,
```

whose kernel is spanned by ``z`` for every ``z \ne 0`` (and equals ``\mathbb{R}^3`` at
``z = 0``), so ``B(z)\nabla C(z) = B(z)z = 0`` everywhere and the squared angular momentum
``C(z) = \frac{1}{2}\|z\|_2^2`` is a Casimir invariant for every Hamiltonian ``H(z)``.

!!! note "Proposition 1.2 (Exact invariants of skew-symmetric brackets)"
    Let ``\dot{z} = B(z)\nabla H(z)`` with ``B(z)^\top = -B(z)`` for all ``z \in \mathbb{R}^n``.
    Then:

    1. ``\frac{d}{dt} H(z(t)) = \nabla H(z)^\top B(z) \nabla H(z) = 0`` identically for every
       smooth ``H``.
    2. Every Casimir function ``C`` with ``B(z)\nabla C(z) = 0`` satisfies
       ``\frac{d}{dt} C(z(t)) = \nabla C(z)^\top B(z) \nabla H(z) = -(B(z)\nabla C(z))^\top \nabla H(z) = 0``
       identically, independent of ``H``.

**Proof.** Both identities follow directly from ``B(z)^\top = -B(z)``: for any ``x \in \mathbb{R}^n``,
``x^\top B(z) x = 0``, and for any Casimir ``C``,
``\nabla C(z)^\top B(z) \nabla H(z) = (B(z)^\top \nabla C(z))^\top \nabla H(z) = -(B(z)\nabla C(z))^\top \nabla H(z) = 0``.
``\square``

`SparseIdentification.jl` represents these structures via [`AbstractSymplecticStructure`](@ref):
[`CanonicalSymplectic`](@ref) for canonical ``J``, [`ConstantStructure`](@ref) for a constant
skew-symmetric matrix ``B``, and [`PoissonStructure`](@ref) for a state-dependent callable
``B(z)``.

## Structural Constraints Versus Penalised Regression

!!! note "Remark 1.1 (Exact structure in data-driven identification)"
    Fitting a general vector field ``\dot{z} = f(z)`` directly from conservative data imposes none
    of Propositions 1.1 or 1.2. Even if an unconstrained regression achieves small training
    residuals, its Jacobian satisfies ``J^{-1}\partial_z f \approx (J^{-1}\partial_z f)^\top``
    only to within regression error, producing secular energy drift and spurious phase-space
    contraction or expansion during forward integration.

    By contrast, parametrising the scalar Hamiltonian ``H(z; a)`` and deriving
    ``f(z; a) = B(z)\nabla H(z; a)`` enforces energy conservation and Casimir invariance (and
    symplecticity when ``B = J``) as an exact algebraic identity over the entire parameter space.
    Non-Hamiltonian vector fields are absent from the hypothesis class rather than softly
    penalised. Related bracket-based and neural formulations appear in
    [LeeTraskStinis2021](@ref) and [Greydanus2019](@ref).
