
##########################################################
# Symplectic and Poisson structure matrices B(z)
##########################################################

"""
    AbstractSymplecticStructure

Supertype of structure matrices `B(z)` defining Hamiltonian or Poisson dynamics
`ż = B(z) ∇H(z)` with skew-symmetric `B(z)ᵀ = -B(z)`.

Concrete subtypes are [`CanonicalSymplectic`](@ref) (the standard canonical symplectic
matrix `J` on `2d`-dimensional `(q, p)` phase space), [`ConstantStructure`](@ref) (a
constant skew-symmetric matrix `B`), and [`PoissonStructure`](@ref) (a state-dependent
callable `B(z)`).
"""
abstract type AbstractSymplecticStructure end

"""
    CanonicalSymplectic()

Standard canonical symplectic structure `J = [0 I; -I 0]` on `2d`-dimensional `(q, p)`
phase space.
"""
struct CanonicalSymplectic <: AbstractSymplecticStructure end

function _validate_skew_matrix(
        B, label::AbstractString; expected_dim::Union{Nothing, Int} = nothing,
        copy_matrix::Bool = false)
    B isa AbstractMatrix ||
        throw(ArgumentError("$label must be an AbstractMatrix, got $(typeof(B))"))
    Base.require_one_based_indexing(B)
    m, n = size(B)
    m == n || throw(DimensionMismatch("$label must be square, got size ($m, $n)"))
    n ≥ 2 || throw(ArgumentError("$label must have dimension ≥ 2, got $n"))
    if expected_dim !== nothing && n != expected_dim
        throw(DimensionMismatch(
            "$label has size ($m, $n), expected ($expected_dim, $expected_dim)"))
    end
    T_el = _element_type(B)
    (isconcretetype(T_el) && T_el <: Number) ||
        throw(ArgumentError("$label must have numeric entries, got $(eltype(B))"))
    B_mat = if B isa Matrix{T_el}
        copy_matrix ? copy(B) : B
    else
        Matrix{T_el}(B)
    end
    all(isfinite, B_mat) ||
        throw(ArgumentError("$label contains non-finite entries"))

    B_f = (T_el <: AbstractFloat || T_el <: Complex{<:AbstractFloat}) ? B_mat :
          float.(B_mat)
    R = real(float(T_el))
    R_acc = R === Float16 ? Float32 : R
    C_acc = eltype(B_f) <: Complex ? Complex{R_acc} : R_acc
    m_abs = zero(R)
    @inbounds for x in B_f
        ax = max(abs(real(x)), abs(imag(x)))
        ax > m_abs && (m_abs = ax)
    end
    if !iszero(m_abs)
        s = m_abs > one(R) ? ldexp(one(R), exponent(m_abs)) : one(R)
        s_acc = R_acc(s)
        skew_sq = zero(R_acc)
        norm_sq = zero(R_acc)
        @inbounds for j in 1:n
            bjj = C_acc(B_f[j, j]) / s_acc
            norm_sq += abs2(bjj)
            skew_sq += abs2(bjj + bjj)
            for i in (j + 1):n
                bij = C_acc(B_f[i, j]) / s_acc
                bji = C_acc(B_f[j, i]) / s_acc
                norm_sq += abs2(bij) + abs2(bji)
                skew_sq += R_acc(2) * abs2(bij + bji)
            end
        end
        skew_err = sqrt(skew_sq)
        norm_B = sqrt(norm_sq)
        scale = m_abs > one(R) ? norm_B : max(one(R_acc), norm_B)
        tol = R_acc(64) * R_acc(eps(R)) * scale
        if !(isfinite(skew_err) && skew_err ≤ tol)
            err_disp = skew_err * s_acc
            tol_disp = tol * s_acc
            if isfinite(err_disp) && isfinite(tol_disp)
                throw(ArgumentError(
                    "$label must be skew-symmetric (B + transpose(B) ≈ 0), " *
                    "got ‖B + Bᵀ‖ = $err_disp (tolerance $tol_disp)"))
            end
            throw(ArgumentError(
                "$label must be skew-symmetric (B + transpose(B) ≈ 0), " *
                "got relative ‖B + Bᵀ‖ / ‖B‖ = $(skew_err / scale) " *
                "(tolerance $(R_acc(64) * R_acc(eps(R))))"))
        end
    end
    return B_mat
end

"""
    ConstantStructure(B::AbstractMatrix)

Constant noncanonical skew-symmetric structure matrix `B` (`Bᵀ = -B`) of size `n × n`
with `n ≥ 2`.

Validates 1-based indexing, square shape, dimension `n ≥ 2`, finite numeric entries, and
skew-symmetry `‖B + Bᵀ‖ ≤ 64 eps(R) max(1, ‖B‖)` with `R = real(float(eltype(B)))`, and
stores a defensive copy of `B`.
"""
struct ConstantStructure{T <: Number} <: AbstractSymplecticStructure
    B::Matrix{T}

    function ConstantStructure(B::AbstractMatrix)
        B_mat = _validate_skew_matrix(B, "ConstantStructure"; copy_matrix = true)
        return new{eltype(B_mat)}(B_mat)
    end
end

"""
    PoissonStructure(B)

State-dependent Poisson structure matrix defined by a callable `B(z::AbstractVector)`
returning a skew-symmetric `n × n` matrix (`n ≥ 2`) for each state vector `z`.

Skew-symmetry, 1-based indexing, square shape `(n, n)`, and finiteness of `B(z)` are
validated at runtime on data snapshots during [`identify`](@ref) and [`sparsify`](@ref).
"""
struct PoissonStructure{FT} <: AbstractSymplecticStructure
    B::FT

    function PoissonStructure(B::FT) where {FT}
        isempty(methods(B)) && throw(ArgumentError(
            "PoissonStructure expects a callable B(z), got $(typeof(B))"))
        return new{FT}(B)
    end
end

_normalize_structure(s::AbstractSymplecticStructure) = s
_normalize_structure(B::AbstractMatrix) = ConstantStructure(B)
function _normalize_structure(s)
    throw(ArgumentError(
        "structure must be an AbstractSymplecticStructure or skew-symmetric AbstractMatrix, " *
        "got $(typeof(s))"))
end

_structure_work_type(::Type{T}, ::AbstractSymplecticStructure) where {T} = T
function _structure_work_type(::Type{T}, s::ConstantStructure) where {T}
    return eltype(s.B) <: Complex ? complex(T) : T
end

function _validate_structure_on_states(::CanonicalSymplectic, xs, nd::Int)
    return nothing
end

function _validate_structure_on_states(s::ConstantStructure, xs, nd::Int)
    size(s.B, 1) == nd || throw(DimensionMismatch(
        "state dimension $nd does not match ConstantStructure matrix size $(size(s.B))"))
    return nothing
end

function _validate_structure_on_states(s::PoissonStructure, xs, nd::Int)
    nd ≥ 2 || throw(ArgumentError(
        "state dimension must be ≥ 2 for PoissonStructure, got $nd"))
    for (j, x) in enumerate(xs)
        Bz = s.B(x)
        _validate_skew_matrix(
            Bz, "PoissonStructure B(z) at snapshot $j"; expected_dim = nd)
    end
    return nothing
end

struct _ConstantPoissonField{BT <: AbstractMatrix, GT}
    B::BT
    ∇H::GT
end

function (f::_ConstantPoissonField)(out, z, a)
    g = similar(out)
    f.∇H(g, z, a)
    LinearAlgebra.mul!(out, f.B, g)
    return out
end

struct _NumericPoissonField{FT, GT}
    B::FT
    ∇H::GT
    nd::Int
end

function _check_poisson_matrix_shape(Bz, nd::Int)
    Bz isa AbstractMatrix || throw(ArgumentError(
        "PoissonStructure callable B(z) must return an AbstractMatrix, got $(typeof(Bz))"))
    Base.require_one_based_indexing(Bz)
    size(Bz) == (nd, nd) || throw(DimensionMismatch(
        "PoissonStructure B(z) returned size $(size(Bz)), expected ($nd, $nd)"))
    return Bz
end

function (f::_NumericPoissonField)(out, z, a)
    g = similar(out)
    f.∇H(g, z, a)
    Bz = _check_poisson_matrix_shape(f.B(z), f.nd)
    LinearAlgebra.mul!(out, Bz, g)
    return out
end

function _symbolic_has_nonfinite(x)
    if x isa Complex
        return _symbolic_has_nonfinite(real(x)) || _symbolic_has_nonfinite(imag(x))
    end
    u = Symbolics.unwrap(x)
    u isa Number && return !isfinite(u)
    v = Symbolics.unwrap_const(u)
    v isa Number && return !isfinite(v)
    Symbolics.iscall(u) && return any(_symbolic_has_nonfinite, Symbolics.arguments(u))
    return false
end

function _try_symbolic_poisson_matrix(B, z::Vector{Num}, nd::Int)
    B_sym = try
        B(z)
    catch e
        e isa InterruptException && rethrow()
        return nothing
    end
    _check_poisson_matrix_shape(B_sym, nd)
    all(x -> x isa Real && isfinite(x) && !_symbolic_has_nonfinite(x), B_sym) ||
        return nothing
    return B_sym
end

##########################################################
# Symbolic construction of a parametrised Hamiltonian
##########################################################

"""
    HamiltonianFunctions

The compiled functions of a parametrised Hamiltonian `H(z; a)` and its structure matrix
`B(z)`, in the form `GeometricEquations` expects.

# Fields

  - `H`: the Hamiltonian, callable as `H(t, q, p, params)` for [`CanonicalSymplectic`](@ref)
    or `H(t, z, params)` for noncanonical structures, with `params.a` the coefficients
  - `v`: `q̇ = ∂H/∂p`, callable as `v(v, t, q, p, params)` (`nothing` for noncanonical structures)
  - `f`: `ṗ = -∂H/∂q`, callable as `f(f, t, q, p, params)` (`nothing` for noncanonical structures)
  - `ż`: the combined field `B(z) ∇H(z; a)`, callable as `ż(out, z, a)` (`out` must not
    alias `z` or `a`)
  - `d`: the number of degrees of freedom for canonical structures (`0` for noncanonical)
  - `statedim`: the full state dimension (`2d` for canonical, `nd` for noncanonical)
  - `nparam`: the number of coefficients
  - `structure`: the [`AbstractSymplecticStructure`](@ref) used to construct `ż`
"""
struct HamiltonianFunctions{HT, VT, FT, ZT, ST <: AbstractSymplecticStructure}
    H::HT
    v::VT
    f::FT
    ż::ZT
    d::Int
    statedim::Int
    nparam::Int
    structure::ST
end

function HamiltonianFunctions(H::HT, v::VT, f::FT, ż::ZT, d::Int,
        nparam::Int) where {HT, VT, FT, ZT}
    HamiltonianFunctions(H, v, f, ż, d, 2 * d, nparam, CanonicalSymplectic())
end

statedimension(hfuns::HamiltonianFunctions) = hfuns.statedim

"""
    hamiltonian_basis(; polyorder = 3, trigonometric = 0)

The polynomial (and optionally trigonometric) library used for a Hamiltonian ansatz.

The **constant is omitted**: it contributes nothing to `∇H`, so its coefficient is unidentifiable
and its column of the regression matrix is identically zero.
"""
function hamiltonian_basis(; polyorder::Int = 3, trigonometric::Int = 0)
    bs = Tuple(PolynomialBasis(i) for i in 1:polyorder)
    trigonometric > 0 && (bs = (bs..., TrigonometricBasis(trigonometric)))
    CompoundBasis(bs)
end

"""
    strip_constants(basis, z)

The basis functions of `basis` whose gradient is not identically zero.

A term with vanishing gradient — a constant — cannot be identified from `ż = B(z) ∇H`: it
contributes an all-zero column, which makes the linear formulation singular and wastes a parameter
in the nonlinear one. Filtering on the gradient rather than on the type of the term catches every
such case, whatever basis it came from.
"""
function strip_constants(basis::AbstractBasis, z)
    φ = basis_functions(basis, z)
    Dz = Differential.(z)
    keep = [any(!iszero, [expand_derivatives(dz(φₖ)) for dz in Dz]) for φₖ in φ]
    φ[keep]
end

"""
    hamiltonian_functions(basis, d; structure = CanonicalSymplectic())
    hamiltonian_functions(d, polyorder, trig_wave_num; structure = CanonicalSymplectic())

Build the symbolic Hamiltonian `H(z; a) = Σₖ aₖ φₖ(z)` and compile it, together with its
Hamiltonian or Poisson vector field `ż = B(z) ∇H(z; a)`, into [`HamiltonianFunctions`](@ref).

Under [`CanonicalSymplectic`](@ref) (the default), `d` is the number of degrees of freedom
(so `statedim = 2d` and `H(t, q, p, params)` takes four arguments). Under a noncanonical
structure ([`ConstantStructure`](@ref), a bare skew-symmetric `AbstractMatrix`, or
[`PoissonStructure`](@ref)), `d` is the full state dimension `nd` (`statedim = nd`, `d = 0`,
`v = nothing`, `f = nothing`, and `H(t, z, params)` takes three arguments).

Constant terms are dropped, since they are unidentifiable; see [`strip_constants`](@ref).
"""
function hamiltonian_functions(basis::AbstractBasis, d::Int;
        structure = CanonicalSymplectic())
    s = _normalize_structure(structure)
    return _build_hamiltonian_functions(basis, d, s)
end

function _build_hamiltonian_functions(
        basis::AbstractBasis, d::Int, s::CanonicalSymplectic)
    d ≥ 1 ||
        throw(ArgumentError("number of degrees of freedom d must be ≥ 1, got $d"))
    @variables q[1:d]
    @variables p[1:d]
    z = vcat(q, p)

    φ = strip_constants(basis, z)
    nparam = length(φ)
    nparam > 0 ||
        throw(ArgumentError("the basis has no identifiable terms: every candidate " *
                            "function has vanishing gradient"))

    @variables a[1:nparam]
    H = sum(collect(a)[k] * φ[k] for k in eachindex(φ))

    Dz = Differential.(z)
    ∇H = [expand_derivatives(dz(H)) for dz in Dz]

    # q̇ = ∂H/∂p and ṗ = -∂H/∂q
    v_expr = ∇H[(d + 1):(2d)]
    f_expr = -∇H[1:d]

    # The combined field the regression evaluates, as a function of (out, z, a).
    ż = @RuntimeGeneratedFunction(build_function(vcat(v_expr, f_expr), z, a)[2])

    # The GeometricEquations calling conventions. `a` is passed inside `params`, so the generated
    # code takes it as an ordinary argument and a wrapper unpacks it — the same one-definition,
    # two-callers split EulerLagrange uses.
    v_raw = @RuntimeGeneratedFunction(build_function(v_expr, q, p, a)[2])
    f_raw = @RuntimeGeneratedFunction(build_function(f_expr, q, p, a)[2])
    H_raw = @RuntimeGeneratedFunction(build_function(H, q, p, a))

    Hfun = (t, q, p, params) -> H_raw(q, p, params.a)
    vfun = (v, t, q, p, params) -> v_raw(v, q, p, params.a)
    ffun = (f, t, q, p, params) -> f_raw(f, q, p, params.a)

    return HamiltonianFunctions(Hfun, vfun, ffun, ż, d, 2 * d, nparam, s)
end

function _build_noncanonical_basis_grad(basis::AbstractBasis, nd::Int)
    @variables z_arr[1:nd]
    z = collect(z_arr)

    φ = strip_constants(basis, z)
    nparam = length(φ)
    nparam > 0 ||
        throw(ArgumentError("the basis has no identifiable terms: every candidate " *
                            "function has vanishing gradient"))

    @variables a_arr[1:nparam]
    a = collect(a_arr)
    H = sum(a[k] * φ[k] for k in eachindex(φ))

    Dz = Differential.(z)
    ∇H = [expand_derivatives(dz(H)) for dz in Dz]
    H_raw = @RuntimeGeneratedFunction(build_function(H, z, a))
    Hfun = (t, z_in, params) -> H_raw(z_in, params.a)
    return (z, a, ∇H, Hfun, nparam)
end

function _build_hamiltonian_functions(
        basis::AbstractBasis, nd::Int, s::ConstantStructure)
    nd == size(s.B, 1) || throw(DimensionMismatch(
        "state dimension $nd does not match ConstantStructure matrix size $(size(s.B))"))
    z, a, ∇H, Hfun, nparam = _build_noncanonical_basis_grad(basis, nd)
    ż = if eltype(s.B) <: Real
        ż_expr = s.B * ∇H
        @RuntimeGeneratedFunction(build_function(ż_expr, z, a)[2])
    else
        ∇H_fn = @RuntimeGeneratedFunction(build_function(∇H, z, a)[2])
        _ConstantPoissonField(copy(s.B), ∇H_fn)
    end
    return HamiltonianFunctions(Hfun, nothing, nothing, ż, 0, nd, nparam, s)
end

function _build_hamiltonian_functions(
        basis::AbstractBasis, nd::Int, s::PoissonStructure)
    nd ≥ 2 || throw(ArgumentError(
        "state dimension must be ≥ 2 for PoissonStructure, got $nd"))
    z, a, ∇H, Hfun, nparam = _build_noncanonical_basis_grad(basis, nd)
    B_sym = _try_symbolic_poisson_matrix(s.B, z, nd)
    ż = if B_sym !== nothing
        ż_expr = B_sym * ∇H
        @RuntimeGeneratedFunction(build_function(ż_expr, z, a)[2])
    else
        ∇H_fn = @RuntimeGeneratedFunction(build_function(∇H, z, a)[2])
        _NumericPoissonField(s.B, ∇H_fn, nd)
    end
    return HamiltonianFunctions(Hfun, nothing, nothing, ż, 0, nd, nparam, s)
end

function hamiltonian_functions(d::Int, polyorder::Int, trig_wave_num::Int;
        structure = CanonicalSymplectic())
    hamiltonian_functions(
        hamiltonian_basis(; polyorder, trigonometric = trig_wave_num), d; structure)
end

"""
    hamilGrad_func_builder(d, polyorder, trig_wave_num)

The symplectic gradient `J∇H` of the parametrised Hamiltonian, callable as `out = f(out, z, a)`.

A thin wrapper over [`hamiltonian_functions`](@ref) for the regression, which needs only the
combined field.
"""
function hamilGrad_func_builder(d, polyorder, trig_wave_num)
    hamiltonian_functions(d, polyorder, trig_wave_num).ż
end
