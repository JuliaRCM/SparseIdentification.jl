
##########################################################
# Metric (dissipative) structure matrices G(z)
##########################################################

"""
    AbstractMetricStructure

Supertype of symmetric positive semidefinite metric structure matrices `G(z)` defining
the dissipative part of a metriplectic system `ż = P(z) ∇H(z) + G(z) ∇S(z)` (or purely
dissipative gradient flow `ż = G(z) ∇S(z)`), with `G(z)ᵀ = G(z)` and `G(z) ≽ 0`.

Concrete subtypes are [`ConstantMetric`](@ref) (a constant symmetric positive semidefinite
matrix `G`) and [`MetricStructure`](@ref) (a state-dependent callable `G(z)`).
"""
abstract type AbstractMetricStructure end

function _validate_symmetric_psd_matrix(
        G, label::AbstractString; expected_dim::Union{Nothing, Int} = nothing,
        copy_matrix::Bool = false, min_eps::Real = 0.0)
    G isa AbstractMatrix ||
        throw(ArgumentError("$label must be an AbstractMatrix, got $(typeof(G))"))
    Base.require_one_based_indexing(G)
    m, n = size(G)
    m == n || throw(DimensionMismatch("$label must be square, got size ($m, $n)"))
    n ≥ 1 || throw(ArgumentError("$label must have dimension ≥ 1, got $n"))
    if expected_dim !== nothing && n != expected_dim
        throw(DimensionMismatch(
            "$label has size ($m, $n), expected ($expected_dim, $expected_dim)"))
    end
    T_el = _element_type(G)
    (isconcretetype(T_el) && T_el <: Real) ||
        throw(ArgumentError("$label must have real numeric entries, got $(eltype(G))"))
    G_mat = if G isa Matrix{T_el}
        copy_matrix ? copy(G) : G
    else
        Matrix{T_el}(G)
    end
    all(isfinite, G_mat) ||
        throw(ArgumentError("$label contains non-finite entries"))

    G_f = T_el <: AbstractFloat ? G_mat : float.(G_mat)
    R = float(T_el)
    R_acc = R === Float16 ? Float32 : R
    eps_eff = max(R_acc(eps(R)), R_acc(min_eps))
    m_abs = zero(R)
    @inbounds for x in G_f
        ax = abs(x)
        ax > m_abs && (m_abs = ax)
    end
    if !iszero(m_abs)
        # Symmetry check with overflow-safe power-of-two scaling.
        s = m_abs > one(R) ? ldexp(one(R), exponent(m_abs)) : one(R)
        s_acc = R_acc(s)
        sym_sq = zero(R_acc)
        norm_sq = zero(R_acc)
        @inbounds for j in 1:n
            gjj = R_acc(G_f[j, j]) / s_acc
            norm_sq += abs2(gjj)
            for i in (j + 1):n
                gij = R_acc(G_f[i, j]) / s_acc
                gji = R_acc(G_f[j, i]) / s_acc
                norm_sq += abs2(gij) + abs2(gji)
                sym_sq += R_acc(2) * abs2(gij - gji)
            end
        end
        sym_err = sqrt(sym_sq)
        norm_G = sqrt(norm_sq)
        scale = m_abs > one(R) ? norm_G : max(one(R_acc), norm_G)
        tol = R_acc(64) * eps_eff * scale
        if !(isfinite(sym_err) && sym_err ≤ tol)
            err_disp = sym_err * s_acc
            tol_disp = tol * s_acc
            if isfinite(err_disp) && isfinite(tol_disp)
                throw(ArgumentError(
                    "$label must be symmetric (G - transpose(G) ≈ 0), " *
                    "got ‖G - Gᵀ‖ = $err_disp (tolerance $tol_disp)"))
            end
            throw(ArgumentError(
                "$label must be symmetric (G - transpose(G) ≈ 0), " *
                "got relative ‖G - Gᵀ‖ / ‖G‖ = $(sym_err / scale) " *
                "(tolerance $(R_acc(64) * eps_eff))"))
        end

        # Positive semidefiniteness check on the symmetrically averaged, exponent-scaled
        # matrix so both large-magnitude and subnormal matrices stay well-conditioned.
        e_psd = exponent(m_abs)
        G_sym = Matrix{R_acc}(undef, n, n)
        @inbounds for j in 1:n
            G_sym[j, j] = _scale_pow2(R_acc(G_f[j, j]), R_acc, -e_psd)
            for i in (j + 1):n
                gij = _scale_pow2(R_acc(G_f[i, j]), R_acc, -e_psd)
                gji = _scale_pow2(R_acc(G_f[j, i]), R_acc, -e_psd)
                avg = (gij + gji) / R_acc(2)
                G_sym[i, j] = avg
                G_sym[j, i] = avg
            end
        end
        evals = LinearAlgebra.eigvals(LinearAlgebra.Symmetric(G_sym))
        λ_min = minimum(evals)
        λ_max_abs = maximum(abs, evals)
        psd_tol = R_acc(64) * eps_eff * max(one(R_acc), λ_max_abs)
        if !(isfinite(λ_min) && λ_min ≥ -psd_tol)
            λ_disp = _scale_pow2(λ_min, R_acc, e_psd)
            tol_disp = _scale_pow2(psd_tol, R_acc, e_psd)
            if isfinite(λ_disp) && isfinite(tol_disp) &&
               (iszero(psd_tol) || !iszero(tol_disp))
                throw(ArgumentError(
                    "$label must be positive semidefinite (minimum eigenvalue ≥ 0), " *
                    "got λ_min = $λ_disp (tolerance -$tol_disp)"))
            end
            throw(ArgumentError(
                "$label must be positive semidefinite (minimum eigenvalue ≥ 0), " *
                "got scaled λ_min = $λ_min (tolerance -$psd_tol)"))
        end
    end
    return G_mat
end

"""
    ConstantMetric(G::AbstractMatrix)

Constant symmetric positive semidefinite metric matrix `G` (`Gᵀ = G`, `G ≽ 0`) of size
`n × n` with `n ≥ 1`.

Validates 1-based indexing, square shape, dimension `n ≥ 1`, finite real numeric entries,
symmetry `‖G - Gᵀ‖ ≤ 64 eps(R) max(1, ‖G‖)`, and scale-invariant positive semidefiniteness
`λ_min(G / s) ≥ -64 eps(R) max(1, ‖G / s‖₂)` (where `s = 2^e` scales `max |G_ij|` to
`[1, 2)`) with `R = float(eltype(G))`, and stores a defensive copy of `G`.
"""
struct ConstantMetric{T <: Real} <: AbstractMetricStructure
    G::Matrix{T}

    function ConstantMetric(G::AbstractMatrix)
        G_mat = _validate_symmetric_psd_matrix(G, "ConstantMetric"; copy_matrix = true)
        return new{eltype(G_mat)}(G_mat)
    end
end

"""
    MetricStructure(G)

State-dependent metric structure matrix defined by a callable `G(z::AbstractVector)`
returning a symmetric positive semidefinite `n × n` matrix (`n ≥ 1`) for each state `z`.

Symmetry, positive semidefiniteness, 1-based indexing, square shape `(n, n)`, and
finiteness of `G(z)` are validated at runtime on data snapshots during [`identify`](@ref)
and [`sparsify`](@ref).
"""
struct MetricStructure{FT} <: AbstractMetricStructure
    G::FT

    function MetricStructure(G::FT) where {FT}
        isempty(methods(G)) && throw(ArgumentError(
            "MetricStructure expects a callable G(z), got $(typeof(G))"))
        return new{FT}(G)
    end
end

_normalize_metric(m::AbstractMetricStructure) = m
_normalize_metric(G::AbstractMatrix) = ConstantMetric(G)
function _normalize_metric(m)
    throw(ArgumentError(
        "metric must be an AbstractMetricStructure or symmetric positive semidefinite " *
        "AbstractMatrix, got $(typeof(m))"))
end

_normalize_optional_poisson(::Nothing) = nothing
_normalize_optional_poisson(p) = _normalize_structure(p)

function _metriplectic_work_type(
        ::Type{T}, poisson::Union{Nothing, AbstractSymplecticStructure}) where {T}
    poisson === nothing && return T
    return _structure_work_type(T, poisson)
end

function _validate_metric_on_states(m::ConstantMetric, xs, nd::Int)
    size(m.G, 1) == nd || throw(DimensionMismatch(
        "state dimension $nd does not match ConstantMetric matrix size $(size(m.G))"))
    return nothing
end

function _validate_metric_on_states(m::MetricStructure, xs, nd::Int)
    nd ≥ 1 || throw(ArgumentError(
        "state dimension must be ≥ 1 for MetricStructure, got $nd"))
    for (j, x) in enumerate(xs)
        Tx = _element_type(x)
        state_eps = (isconcretetype(Tx) && Tx <: Number) ? eps(real(float(Tx))) : 0.0
        Gz = m.G(x)
        _validate_symmetric_psd_matrix(
            Gz, "MetricStructure G(z) at snapshot $j";
            expected_dim = nd, min_eps = state_eps)
    end
    return nothing
end

function _validate_optional_poisson_on_states(::Nothing, xs, nd::Int)
    return nothing
end

function _validate_optional_poisson_on_states(::CanonicalSymplectic, xs, nd::Int)
    (iseven(nd) && nd ≥ 2) || throw(ArgumentError(
        "CanonicalSymplectic poisson structure requires an even state dimension ≥ 2, got $nd"))
    return nothing
end

function _validate_optional_poisson_on_states(
        s::Union{ConstantStructure, PoissonStructure}, xs, nd::Int)
    return _validate_structure_on_states(s, xs, nd)
end

function _check_metric_matrix_shape(Gz, nd::Int)
    Gz isa AbstractMatrix || throw(ArgumentError(
        "MetricStructure callable G(z) must return an AbstractMatrix, got $(typeof(Gz))"))
    Base.require_one_based_indexing(Gz)
    size(Gz) == (nd, nd) || throw(DimensionMismatch(
        "MetricStructure G(z) returned size $(size(Gz)), expected ($nd, $nd)"))
    return Gz
end

function _try_symbolic_metric_matrix(G, z::Vector{Num}, nd::Int)
    G_sym = try
        G(z)
    catch e
        e isa InterruptException && rethrow()
        return nothing
    end
    _check_metric_matrix_shape(G_sym, nd)
    all(x -> x isa Real && isfinite(x) && !_symbolic_has_nonfinite(x), G_sym) ||
        return nothing
    return G_sym
end

function _mul_poisson!(out, ::CanonicalSymplectic, g, z, nd::Int)
    d = nd ÷ 2
    @inbounds for i in 1:d
        out[i] = g[d + i]
        out[d + i] = -g[i]
    end
    return out
end

function _mul_poisson!(out, s::ConstantStructure, g, z, nd::Int)
    LinearAlgebra.mul!(out, s.B, g)
    return out
end

function _mul_poisson!(out, s::PoissonStructure, g, z, nd::Int)
    Bz = _check_poisson_matrix_shape(s.B(z), nd)
    LinearAlgebra.mul!(out, Bz, g)
    return out
end

function _mul_metric!(out, m::ConstantMetric, g, z, nd::Int)
    LinearAlgebra.mul!(out, m.G, g)
    return out
end

function _mul_metric!(out, m::MetricStructure, g, z, nd::Int)
    Gz = _check_metric_matrix_shape(m.G(z), nd)
    LinearAlgebra.mul!(out, Gz, g)
    return out
end

struct _NumericMetriplecticField{
    PT <: Union{Nothing, AbstractSymplecticStructure},
    MT <: AbstractMetricStructure,
    GHT,
    GST}
    poisson::PT
    metric::MT
    ∇H::GHT
    ∇S::GST
    nd::Int
end

function (f::_NumericMetriplecticField{Nothing})(out, z, a)
    g = similar(out)
    f.∇S(g, z, a)
    _mul_metric!(out, f.metric, g, z, f.nd)
    return out
end

function (f::_NumericMetriplecticField{<:AbstractSymplecticStructure})(out, z, a)
    g = similar(out)
    tmp = similar(out)
    f.∇H(g, z, a)
    _mul_poisson!(out, f.poisson, g, z, f.nd)
    f.∇S(g, z, a)
    _mul_metric!(tmp, f.metric, g, z, f.nd)
    out .+= tmp
    return out
end

##########################################################
# Symbolic construction of a parametrised metriplectic system
##########################################################

"""
    MetriplecticFunctions

The compiled functions of a parametrised metriplectic (GENERIC) system in Morrison's sign
convention `ż = P(z) ∇H(z; a_H) + G(z) ∇S(z; a_S)`, or a purely dissipative gradient flow
`ż = G(z) ∇S(z; a_S)` when `poisson === nothing`.

Coefficients are packed into a single flat vector `a = vcat(a_H, a_S)` of length
`nparam = nparam_H + nparam_S`, passed as `params.a` to `H`, `S`, `∇H`, and `∇S`.

# Fields

  - `H`: Hamiltonian `H(t, z, params)` (`nothing` for purely dissipative systems)
  - `S`: entropy `S(t, z, params)`
  - `∇H`: in-place gradient `∇H(g, t, z, params)` (`nothing` for purely dissipative systems)
  - `∇S`: in-place gradient `∇S(g, t, z, params)`
  - `ż`: combined vector field `ż(out, z, a)` (`out` must not alias `z` or `a`)
  - `poisson`: optional [`AbstractSymplecticStructure`](@ref) (`nothing` when purely dissipative)
  - `metric`: [`AbstractMetricStructure`](@ref) used to construct the dissipative part
  - `statedim`: full state dimension `nd`
  - `nparam_H`: number of Hamiltonian basis coefficients (`0` when purely dissipative)
  - `nparam_S`: number of entropy basis coefficients
  - `nparam`: total number of coefficients (`nparam_H + nparam_S`)
  - `a_vars`: symbolic parameter variables `a[1:nparam]`, or `nothing`
  - `H_expr`: symbolic Hamiltonian expression `H(z; a)`, or `nothing`
  - `S_expr`: symbolic entropy expression `S(z; a)`, or `nothing`
  - `ż_expr`: symbolic vector-field expressions `P(z) ∇H + G(z) ∇S`, or `nothing` when
    either `P(z)` or `G(z)` cannot be traced symbolically
"""
struct MetriplecticFunctions{
    HT, ST, GHT, GST, ZT,
    PT <: Union{Nothing, AbstractSymplecticStructure},
    MT <: AbstractMetricStructure,
    AT <: Union{Nothing, Vector{Num}},
    HXT <: Union{Nothing, Num},
    SXT <: Union{Nothing, Num},
    ZXT <: Union{Nothing, Vector{Num}}}
    H::HT
    S::ST
    ∇H::GHT
    ∇S::GST
    ż::ZT
    poisson::PT
    metric::MT
    statedim::Int
    nparam_H::Int
    nparam_S::Int
    nparam::Int
    a_vars::AT
    H_expr::HXT
    S_expr::SXT
    ż_expr::ZXT
end

statedimension(mfuns::MetriplecticFunctions) = mfuns.statedim

function _apply_poisson_sym(::CanonicalSymplectic, ∇H::Vector{Num}, ::Vector{Num}, nd::Int)
    d = nd ÷ 2
    return Num.(vcat(∇H[(d + 1):nd], -∇H[1:d]))
end

function _apply_poisson_sym(
        s::ConstantStructure, ∇H::Vector{Num}, ::Vector{Num}, ::Int)
    eltype(s.B) <: Real || return nothing
    return Num.(s.B * ∇H)
end

function _apply_poisson_sym(
        s::PoissonStructure, ∇H::Vector{Num}, z::Vector{Num}, nd::Int)
    B_sym = _try_symbolic_poisson_matrix(s.B, z, nd)
    B_sym === nothing && return nothing
    return Num.(B_sym * ∇H)
end

function _apply_metric_sym(m::ConstantMetric, ∇S::Vector{Num}, ::Vector{Num}, ::Int)
    return Num.(m.G * ∇S)
end

function _apply_metric_sym(
        m::MetricStructure, ∇S::Vector{Num}, z::Vector{Num}, nd::Int)
    G_sym = _try_symbolic_metric_matrix(m.G, z, nd)
    G_sym === nothing && return nothing
    return Num.(G_sym * ∇S)
end

function _validate_metriplectic_dim(
        nd::Int, poisson::Union{Nothing, AbstractSymplecticStructure},
        metric::AbstractMetricStructure)
    nd ≥ 1 || throw(ArgumentError("state dimension must be ≥ 1, got $nd"))
    if poisson isa CanonicalSymplectic
        (iseven(nd) && nd ≥ 2) || throw(ArgumentError(
            "CanonicalSymplectic poisson structure requires an even state dimension ≥ 2, got $nd"))
    elseif poisson isa ConstantStructure
        nd == size(poisson.B, 1) || throw(DimensionMismatch(
            "state dimension $nd does not match ConstantStructure matrix size $(size(poisson.B))"))
    elseif poisson isa PoissonStructure
        nd ≥ 2 || throw(ArgumentError(
            "state dimension must be ≥ 2 for PoissonStructure, got $nd"))
    end
    if metric isa ConstantMetric
        nd == size(metric.G, 1) || throw(DimensionMismatch(
            "state dimension $nd does not match ConstantMetric matrix size $(size(metric.G))"))
    end
    return nothing
end

function _wrap_grad_fun(grad_raw::GF) where {GF}
    return function (g, t, z_in, params)
        if _arrays_might_alias(g, z_in)
            grad_raw(g, collect(z_in), params.a)
        else
            grad_raw(g, z_in, params.a)
        end
        return g
    end
end

"""
    metriplectic_functions(H_basis, S_basis, nd; poisson, metric)
    metriplectic_functions(S_basis, nd; metric)

Build the symbolic potentials `H(z; a_H)` (when coupled) and `S(z; a_S)` over `nd`-dimensional
state `z`, and compile them together with their gradients and the metriplectic vector field
`ż = P(z) ∇H(z; a_H) + G(z) ∇S(z; a_S)` into [`MetriplecticFunctions`](@ref).

Accepts any [`AbstractBasis`](@ref) or parameterless `AbstractNeuralNetworks.Chain` for
`H_basis` and `S_basis`. Constant basis terms are stripped via [`strip_constants`](@ref).
The two-argument form `metriplectic_functions(S_basis, nd; metric)` builds a purely
dissipative gradient-flow system (`poisson = nothing`, `H = nothing`, `∇H = nothing`).
"""
function metriplectic_functions(
        H_basis::Union{Nothing, AbstractBasis, Chain},
        S_basis::Union{AbstractBasis, Chain},
        nd::Int;
        poisson = nothing,
        metric)
    (poisson === nothing) == (H_basis === nothing) || throw(ArgumentError(
        "poisson and H_basis must either both be provided or both be nothing"))
    H_basis isa Chain && _validate_parameterless_chain(H_basis, "metriplectic_functions")
    S_basis isa Chain && _validate_parameterless_chain(S_basis, "metriplectic_functions")
    p_norm = _normalize_optional_poisson(poisson)
    m_norm = _normalize_metric(metric)
    _validate_metriplectic_dim(nd, p_norm, m_norm)

    z = _symbolic_state(nd)
    Dz = Differential.(z)

    φ_H = H_basis === nothing ? Num[] : strip_constants(H_basis, z)
    φ_S = strip_constants(S_basis, z)
    nparam_H = length(φ_H)
    nparam_S = length(φ_S)

    if H_basis !== nothing && nparam_H == 0
        throw(ArgumentError(
            "H_basis has no identifiable terms: every candidate function has vanishing gradient"))
    end
    nparam_S > 0 || throw(ArgumentError(
        "S_basis has no identifiable terms: every candidate function has vanishing gradient"))

    nparam = nparam_H + nparam_S
    a_vec = Symbolics.variables(:a, 1:nparam)

    S_expr = Num(sum(a_vec[nparam_H + k] * φ_S[k] for k in eachindex(φ_S)))
    ∇S_expr = Num[expand_derivatives(dz(S_expr)) for dz in Dz]
    S_raw = @RuntimeGeneratedFunction(build_function(S_expr, z, a_vec))
    ∇S_raw = @RuntimeGeneratedFunction(build_function(∇S_expr, z, a_vec)[2])
    Sfun = (t, z_in, params) -> S_raw(z_in, params.a)
    ∇Sfun = _wrap_grad_fun(∇S_raw)

    G_∇S_sym = _apply_metric_sym(m_norm, ∇S_expr, z, nd)

    if p_norm === nothing
        if G_∇S_sym !== nothing
            ż = @RuntimeGeneratedFunction(build_function(G_∇S_sym, z, a_vec)[2])
            return MetriplecticFunctions(
                nothing, Sfun, nothing, ∇Sfun, ż,
                nothing, m_norm, nd, 0, nparam_S, nparam,
                a_vec, nothing, S_expr, G_∇S_sym)
        else
            ż = _NumericMetriplecticField(nothing, m_norm, nothing, ∇S_raw, nd)
            return MetriplecticFunctions(
                nothing, Sfun, nothing, ∇Sfun, ż,
                nothing, m_norm, nd, 0, nparam_S, nparam,
                a_vec, nothing, S_expr, nothing)
        end
    end

    H_expr = Num(sum(a_vec[k] * φ_H[k] for k in eachindex(φ_H)))
    ∇H_expr = Num[expand_derivatives(dz(H_expr)) for dz in Dz]
    H_raw = @RuntimeGeneratedFunction(build_function(H_expr, z, a_vec))
    ∇H_raw = @RuntimeGeneratedFunction(build_function(∇H_expr, z, a_vec)[2])
    Hfun = (t, z_in, params) -> H_raw(z_in, params.a)
    ∇Hfun = _wrap_grad_fun(∇H_raw)

    P_∇H_sym = _apply_poisson_sym(p_norm, ∇H_expr, z, nd)
    if P_∇H_sym !== nothing && G_∇S_sym !== nothing
        ż_expr = Num.(P_∇H_sym .+ G_∇S_sym)
        ż = @RuntimeGeneratedFunction(build_function(ż_expr, z, a_vec)[2])
        return MetriplecticFunctions(
            Hfun, Sfun, ∇Hfun, ∇Sfun, ż,
            p_norm, m_norm, nd, nparam_H, nparam_S, nparam,
            a_vec, H_expr, S_expr, ż_expr)
    else
        ż = _NumericMetriplecticField(p_norm, m_norm, ∇H_raw, ∇S_raw, nd)
        return MetriplecticFunctions(
            Hfun, Sfun, ∇Hfun, ∇Sfun, ż,
            p_norm, m_norm, nd, nparam_H, nparam_S, nparam,
            a_vec, H_expr, S_expr, nothing)
    end
end

function metriplectic_functions(
        S_basis::Union{AbstractBasis, Chain}, nd::Int; metric)
    return metriplectic_functions(nothing, S_basis, nd; poisson = nothing, metric)
end

function _metriplectic_symbolic_potential(
        expr::Union{Nothing, Num}, a_vars::Union{Nothing, Vector{Num}},
        coeffs::AbstractVector)
    (expr === nothing || a_vars === nothing) && return nothing
    subs = _hamiltonian_symbolic_subs(a_vars, coeffs)
    return Num(substitute(expr, subs))
end
