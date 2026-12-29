
# ─────────────────────────────────────────────────────────────────────────────────────────────
# MetriplecticSINDy: sparse identification of coupled conservative-dissipative (GENERIC)
# systems and purely dissipative gradient flows
# ─────────────────────────────────────────────────────────────────────────────────────────────

"""
    MetriplecticSINDy(H_basis, S_basis;
                      poisson, metric,
                      λ = 0.05, integrator_timestep = nothing, nloops = 10,
                      normalize_columns = false, γ = zero(λ),
                      stepper = ImplicitMidpointStep(),
                      enforce_degeneracy = false, solver = nothing)
    MetriplecticSINDy(S_basis;
                      metric,
                      λ = 0.05, integrator_timestep = nothing, nloops = 10,
                      normalize_columns = false, γ = zero(λ),
                      stepper = ImplicitMidpointStep(),
                      solver = nothing)

Sparse identification of a metriplectic (GENERIC) system in Morrison's sign convention

```math
\\dot{z} = P(z) \\nabla H(z; a_H) + G(z) \\nabla S(z; a_S) ,
```

where `P(z)` is a skew-symmetric Poisson structure ([`AbstractSymplecticStructure`](@ref) or
bare skew-symmetric matrix) and `G(z)` is a symmetric positive semidefinite metric structure
([`AbstractMetricStructure`](@ref) or bare symmetric positive semidefinite matrix).

In the single-basis constructor `MetriplecticSINDy(S_basis; metric, ...)`, `poisson` and
`H_basis` are both `nothing`, identifying a purely dissipative gradient flow
`ż = G(z) ∇S(z; a_S)`.

When `enforce_degeneracy = true` (coupled systems only), the linear degeneracy conditions
`G(z_j) ∇H(z_j; a_H) = 0` and `P(z_j) ∇S(z_j; a_S) = 0` are assembled over the data
snapshots, compressed via SVD to an orthonormal row basis, and enforced on every pass
through the [`LinearConstraints`](@ref) nullspace engine.

Apply `MetriplecticSINDy` to [`SINDyData`](@ref) (linear coupled STLSQ), [`WeakData`](@ref)
(Galerkin weak-form linear STLSQ), or [`TrajectoryData`](@ref) (nonlinear flow-map matching
via `stepper`) using [`identify`](@ref).
"""
struct MetriplecticSINDy{
    T,
    HBT <: Union{Nothing, AbstractBasis, Chain},
    SBT <: Union{AbstractBasis, Chain},
    PT <: Union{Nothing, AbstractSymplecticStructure},
    MT <: AbstractMetricStructure,
    ITT <: Union{Nothing, T},
    FMS <: AbstractFlowMapStepper,
    SVT <: Union{Nothing, AbstractSolver}} <: SparsificationMethod
    H_basis::HBT
    S_basis::SBT
    poisson::PT
    metric::MT
    λ::T
    integrator_timestep::ITT
    nloops::Int
    normalize_columns::Bool
    γ::T
    stepper::FMS
    enforce_degeneracy::Bool
    solver::SVT

    function MetriplecticSINDy(
            H_basis::HBT,
            S_basis::SBT;
            poisson = nothing,
            metric,
            λ = DEFAULT_LAMBDA,
            integrator_timestep = nothing,
            nloops::Int = DEFAULT_NLOOPS,
            normalize_columns::Bool = false,
            γ = zero(λ),
            stepper = ImplicitMidpointStep(),
            enforce_degeneracy::Bool = false,
            solver = nothing) where {
            HBT <: Union{Nothing, AbstractBasis, Chain},
            SBT <: Union{AbstractBasis, Chain}}
        (poisson === nothing) == (H_basis === nothing) || throw(ArgumentError(
            "poisson and H_basis must either both be provided or both be nothing"))
        if enforce_degeneracy && poisson === nothing
            throw(ArgumentError(
                "enforce_degeneracy = true requires both poisson and H_basis to be provided"))
        end
        H_basis isa Chain && _validate_parameterless_chain(H_basis, "MetriplecticSINDy")
        S_basis isa Chain && _validate_parameterless_chain(S_basis, "MetriplecticSINDy")
        (λ isa Real && !(λ isa Bool) && isfinite(λ) && λ ≥ 0) ||
            throw(ArgumentError("sparsity threshold λ must be finite and ≥ 0, got $λ"))
        (γ isa Real && !(γ isa Bool) && isfinite(γ) && γ ≥ 0) ||
            throw(ArgumentError("ridge penalty γ must be finite and ≥ 0, got $γ"))
        if integrator_timestep !== nothing
            (integrator_timestep isa Real && !(integrator_timestep isa Bool) &&
             isfinite(integrator_timestep) && integrator_timestep > 0) ||
                throw(ArgumentError(
                    "integrator_timestep must be finite and > 0, got $integrator_timestep"))
        end
        nloops ≥ 0 ||
            throw(ArgumentError("nloops must be ≥ 0, got $nloops"))
        stepper isa AbstractFlowMapStepper ||
            throw(ArgumentError(
                "stepper must be an AbstractFlowMapStepper, got $(typeof(stepper))"))
        _validate_solver_arg(solver)

        p_norm = _normalize_optional_poisson(poisson)
        m_norm = _normalize_metric(metric)

        T = integrator_timestep === nothing ?
            promote_type(typeof(λ), typeof(γ)) :
            promote_type(typeof(λ), typeof(γ), typeof(integrator_timestep))
        dt_val = integrator_timestep === nothing ? nothing : convert(T, integrator_timestep)

        return new{T, HBT, SBT, typeof(p_norm), typeof(m_norm),
            typeof(dt_val), typeof(stepper), typeof(solver)}(
            H_basis, S_basis, p_norm, m_norm,
            convert(T, λ), dt_val, nloops, normalize_columns,
            convert(T, γ), stepper, enforce_degeneracy, solver)
    end
end

function MetriplecticSINDy(
        S_basis::Union{AbstractBasis, Chain};
        metric,
        λ = DEFAULT_LAMBDA,
        integrator_timestep = nothing,
        nloops::Int = DEFAULT_NLOOPS,
        normalize_columns::Bool = false,
        γ = zero(λ),
        stepper = ImplicitMidpointStep(),
        enforce_degeneracy::Bool = false,
        solver = nothing)
    return MetriplecticSINDy(
        nothing, S_basis;
        poisson = nothing, metric, λ, integrator_timestep, nloops,
        normalize_columns, γ, stepper, enforce_degeneracy, solver)
end

GeometricBase.name(::MetriplecticSINDy) = "MetriplecticSINDy"
function GeometricBase.description(::MetriplecticSINDy)
    "Sparse identification of a metriplectic (GENERIC) or purely dissipative gradient-flow system"
end
function GeometricBase.reference(::MetriplecticSINDy)
    "P. J. Morrison, A paradigm for joined Hamiltonian and dissipative systems, " *
    "Physica D: Nonlinear Phenomena 18(1-3), 410-419, 1986. " *
    "doi:10.1016/0167-2789(86)90209-5"
end

GeometricBase.basis(method::MetriplecticSINDy) = (H = method.H_basis, S = method.S_basis)

issymplectic(::MetriplecticSINDy) = false
# Sampled degeneracy enforcement (`enforce_degeneracy = true`) constrains `G(z) ∇H(z) = 0`
# only on the training snapshots, so MetriplecticSINDy does not guarantee global energy
# preservation by construction.
isenergypreserving(::MetriplecticSINDy) = false
isexplicit(::MetriplecticSINDy) = false
isimplicit(::MetriplecticSINDy) = true

"""
    MetriplecticSINDyResult

The outcome of [`identify`](@ref) with [`MetriplecticSINDy`](@ref).

Stores the flat coefficient vector `coefficients = vcat(H_coefficients, S_coefficients)` and
the compiled [`MetriplecticFunctions`](@ref) in `metriplectic`; the views `H_coefficients`
and `S_coefficients` and the substituted symbolic potentials `H_expr` and `S_expr` are
derived from `coefficients`.

Convert to a `GeometricEquations.MetriplecticODEProblem` or `GeometricEquations.ODEProblem`
to integrate the identified system.
"""
struct MetriplecticSINDyResult{
    DT, CT <: AbstractVector{DT}, FT <: MetriplecticFunctions,
    MT <: MetriplecticSINDy}
    method::MT
    coefficients::CT
    metriplectic::FT

    function MetriplecticSINDyResult(method::MT, coefficients::CT,
            metriplectic::FT) where {
            DT, MT <: MetriplecticSINDy, CT <: AbstractVector{DT},
            FT <: MetriplecticFunctions}
        Base.require_one_based_indexing(coefficients)
        length(coefficients) == metriplectic.nparam || throw(DimensionMismatch(
            "coefficients has length $(length(coefficients)), " *
            "expected $(metriplectic.nparam)"))
        return new{DT, CT, FT, MT}(method, coefficients, metriplectic)
    end
end

function Base.propertynames(::MetriplecticSINDyResult, private::Bool = false)
    return (:method, :coefficients, :H_coefficients, :S_coefficients,
        :metriplectic, :H_expr, :S_expr)
end

function Base.getproperty(result::MetriplecticSINDyResult, name::Symbol)
    if name === :H_coefficients
        mf = getfield(result, :metriplectic)
        coeffs = getfield(result, :coefficients)
        return view(coeffs, 1:(mf.nparam_H))
    elseif name === :S_coefficients
        mf = getfield(result, :metriplectic)
        coeffs = getfield(result, :coefficients)
        return view(coeffs, (mf.nparam_H + 1):(mf.nparam))
    elseif name === :H_expr
        mf = getfield(result, :metriplectic)
        return _metriplectic_symbolic_potential(
            mf.H_expr, mf.a_vars, getfield(result, :coefficients))
    elseif name === :S_expr
        mf = getfield(result, :metriplectic)
        return _metriplectic_symbolic_potential(
            mf.S_expr, mf.a_vars, getfield(result, :coefficients))
    end
    return getfield(result, name)
end

GeometricBase.parameters(result::MetriplecticSINDyResult) = result.coefficients
GeometricBase.functions(result::MetriplecticSINDyResult) = result.metriplectic
GeometricBase.basis(result::MetriplecticSINDyResult) = basis(result.method)
GeometricBase.datatype(::MetriplecticSINDyResult{DT}) where {DT} = DT
method(result::MetriplecticSINDyResult) = result.method

statedimension(result::MetriplecticSINDyResult) = statedimension(result.metriplectic)

"""
    nterms(result::MetriplecticSINDyResult)

The total number of nonzero Hamiltonian and entropy basis terms retained after sparsification.
"""
nterms(result::MetriplecticSINDyResult) = count(!iszero, result.coefficients)

function GeometricBase.equations(result::MetriplecticSINDyResult)
    mf = result.metriplectic
    S_sym = _metriplectic_symbolic_potential(mf.S_expr, mf.a_vars, result.coefficients)
    S_sym === nothing && throw(ArgumentError(
        "symbolic entropy expression is unavailable for this MetriplecticSINDyResult"))
    H_sym = _metriplectic_symbolic_potential(mf.H_expr, mf.a_vars, result.coefficients)
    if mf.poisson !== nothing && H_sym === nothing
        throw(ArgumentError(
            "symbolic Hamiltonian expression is unavailable for this MetriplecticSINDyResult"))
    end
    return (H = H_sym, S = S_sym)
end

function Base.show(io::IO, result::MetriplecticSINDyResult)
    if result.metriplectic.poisson === nothing
        print(io, "Metriplectic SINDy result (purely dissipative): ",
            count(!iszero, result.S_coefficients), " of ", length(result.S_coefficients),
            " S terms retained, state dimension ", statedimension(result),
            " (", nameof(typeof(result.metriplectic.metric)), ")")
    else
        print(io, "Metriplectic SINDy result: ",
            count(!iszero, result.H_coefficients), " of ", length(result.H_coefficients),
            " H terms and ",
            count(!iszero, result.S_coefficients), " of ", length(result.S_coefficients),
            " S terms retained, state dimension ", statedimension(result),
            " (", nameof(typeof(result.metriplectic.poisson)), ", ",
            nameof(typeof(result.metriplectic.metric)), ")")
    end
end

# ─────────────────────────────────────────────────────────────────────────────────────────────
# MetriplecticSINDyVectorField
# ─────────────────────────────────────────────────────────────────────────────────────────────

function _extract_metriplectic_coefficients(parameters, nparam::Int)
    (hasproperty(parameters, :a) && parameters.a isa AbstractVector) || throw(ArgumentError(
        "parameters must provide an AbstractVector field :a matching the metriplectic " *
        "coefficients, got $(typeof(parameters))"))
    a = parameters.a
    Base.require_one_based_indexing(a)
    length(a) == nparam || throw(DimensionMismatch(
        "parameters.a has length $(length(a)), expected $nparam"))
    return a
end

function _validate_metriplectic_vf_state(dz, z, statedim::Int)
    Base.require_one_based_indexing(dz, z)
    length(z) == statedim || throw(DimensionMismatch(
        "MetriplecticSINDyVectorField expects state vector z of length $statedim, " *
        "got $(length(z))"))
    length(dz) == statedim || throw(DimensionMismatch(
        "MetriplecticSINDyVectorField expects output vector dz of length $statedim, " *
        "got $(length(dz))"))
    return nothing
end

"""
    MetriplecticSINDyVectorField(result)

The identified metriplectic vector field `P(z) ∇H(z) + G(z) ∇S(z)` (or `G(z) ∇S(z)`),
callable in-place as `vf(dz, z)` and in the `GeometricEquations` convention
`vf(dz, t, z, params)`, or out-of-place as `vf(z)`.

Stores a defensive copy of `coefficients`. Disjoint in-place evaluations allocate `0 B`
when both `P(z)` and `G(z)` compile symbolically; aliasing inputs are guarded by copying
before evaluation.
"""
struct MetriplecticSINDyVectorField{
    DT, CT <: AbstractVector{DT}, FZT,
    AT <: Union{Nothing, Vector{Num}}, SZT <: Union{Nothing, Vector{Num}}} <: VectorField
    coefficients::CT
    fθ::FZT
    statedim::Int
    a_vars::AT
    symbolic_ż::SZT

    function MetriplecticSINDyVectorField(coefficients::CT, fθ::FZT,
            statedim::Int,
            symbolic_ż::SZT = nothing,
            a_vars::AT = nothing) where {
            DT, CT <: AbstractVector{DT}, FZT,
            AT <: Union{Nothing, Vector{Num}}, SZT <: Union{Nothing, Vector{Num}}}
        Base.require_one_based_indexing(coefficients)
        statedim ≥ 1 || throw(ArgumentError(
            "MetriplecticSINDyVectorField state dimension must be ≥ 1, got $statedim"))
        if a_vars !== nothing && length(a_vars) != length(coefficients)
            throw(DimensionMismatch(
                "a_vars has length $(length(a_vars)), expected $(length(coefficients)) " *
                "to match coefficients"))
        end
        coeffs_copy = copy(coefficients)
        return new{DT, typeof(coeffs_copy), FZT, AT, SZT}(
            coeffs_copy, fθ, statedim, a_vars, symbolic_ż)
    end
end

function MetriplecticSINDyVectorField(result::MetriplecticSINDyResult)
    length(result.coefficients) == result.metriplectic.nparam || throw(DimensionMismatch(
        "result.coefficients has length $(length(result.coefficients)), " *
        "expected $(result.metriplectic.nparam)"))
    mf = result.metriplectic
    if mf.ż_expr !== nothing && mf.a_vars !== nothing
        return MetriplecticSINDyVectorField(
            result.coefficients, mf.ż, statedimension(result), mf.ż_expr, mf.a_vars)
    end
    return MetriplecticSINDyVectorField(
        result.coefficients, mf.ż, statedimension(result), nothing, nothing)
end

function GeometricBase.equations(vf::MetriplecticSINDyVectorField)
    vf.symbolic_ż === nothing && throw(ArgumentError(
        "symbolic equations are unavailable for this MetriplecticSINDyVectorField"))
    if vf.a_vars !== nothing
        subs = _hamiltonian_symbolic_subs(vf.a_vars, vf.coefficients)
        return Num[Num(substitute(e, subs)) for e in vf.symbolic_ż]
    end
    return copy(vf.symbolic_ż)
end

function (vf::MetriplecticSINDyVectorField)(dz, z)
    _validate_metriplectic_vf_state(dz, z, vf.statedim)
    alias_z = _arrays_might_alias(dz, z)
    alias_c = _arrays_might_alias(dz, vf.coefficients)
    if alias_z && alias_c
        vf.fθ(dz, collect(z), collect(vf.coefficients))
    elseif alias_z
        vf.fθ(dz, collect(z), vf.coefficients)
    elseif alias_c
        vf.fθ(dz, z, collect(vf.coefficients))
    else
        vf.fθ(dz, z, vf.coefficients)
    end
    return dz
end

function (vf::MetriplecticSINDyVectorField)(z::AbstractVector)
    Base.require_one_based_indexing(z)
    length(z) == vf.statedim || throw(DimensionMismatch(
        "MetriplecticSINDyVectorField expects state vector z of length $(vf.statedim), " *
        "got $(length(z))"))
    T_out = promote_type(eltype(z), eltype(vf.coefficients))
    dz = Vector{T_out}(undef, vf.statedim)
    vf.fθ(dz, z, vf.coefficients)
    return dz
end

function (vf::MetriplecticSINDyVectorField)(dz, t::Number, z::AbstractVector, params)
    _validate_metriplectic_vf_state(dz, z, vf.statedim)
    coeffs = (params === nothing || params isa GeometricBase.NullParameters) ?
             vf.coefficients :
             _extract_metriplectic_coefficients(params, length(vf.coefficients))
    z_in = _arrays_might_alias(dz, z) ? collect(z) : z
    c_in = _arrays_might_alias(dz, coeffs) ? collect(coeffs) : coeffs
    vf.fθ(dz, z_in, c_in)
    return dz
end

# ─────────────────────────────────────────────────────────────────────────────────────────────
# Design matrix, degeneracy constraints, and sparse regression
# ─────────────────────────────────────────────────────────────────────────────────────────────

function _metriplectic_functions_for_dim(method::MetriplecticSINDy, nd::Int)
    if method.poisson === nothing
        return metriplectic_functions(method.S_basis, nd; metric = method.metric)
    end
    return metriplectic_functions(
        method.H_basis, method.S_basis, nd;
        poisson = method.poisson, metric = method.metric)
end

function _check_mfuns_dimension(
        mfuns::MetriplecticFunctions, nd::Int, problem_name::AbstractString)
    expected = statedimension(mfuns)
    nd == expected && return nothing
    throw(DimensionMismatch(
        "$problem_name has state dimension $nd, expected $expected for " *
        "MetriplecticFunctions with state dimension $expected"))
end

function _validate_metriplectic_constraints(constraints, nparam::Int)
    constraints === nothing && return nothing
    constraints isa LinearConstraints || throw(ArgumentError(
        "constraints must be nothing or a LinearConstraints, got $(typeof(constraints))"))
    size(constraints.C, 2) == nparam || throw(DimensionMismatch(
        "LinearConstraints has $(size(constraints.C, 2)) columns, expected $nparam"))
    return constraints
end

function _linear_metriplectic_ridge(
        method::MetriplecticSINDy, ::Type{T}, constraints) where {T}
    γ_raw = ridge_penalty(method)
    iszero(γ_raw) && return zero(real(T))
    T_work = constraints isa LinearConstraints ?
             float(promote_type(T, eltype(constraints.C))) : T
    if γ_raw isa Float64 && real(T_work) === Float32
        γ_cast = Float32(γ_raw)
        Float64(γ_cast) == γ_raw && return γ_cast
    end
    return γ_raw
end

function _metriplectic_design_matrix(
        mfuns::MetriplecticFunctions, xs, ::Type{T}) where {T}
    nd = statedimension(mfuns)
    N = length(xs)
    nparam = mfuns.nparam
    Θ = Matrix{T}(undef, nd * N, nparam)
    e_k = zeros(T, nparam)
    f_buf = Vector{T}(undef, nd)
    fθ = mfuns.ż
    for k in 1:nparam
        e_k[k] = one(T)
        offset = 0
        for x in xs
            fθ(f_buf, x, e_k)
            @inbounds for i in 1:nd
                Θ[offset + i, k] = f_buf[i]
            end
            offset += nd
        end
        e_k[k] = zero(T)
    end
    return Θ
end

struct _DegeneracyFactors{T}
    R_H::Matrix{T}
    exps_H::Vector{Int}
    R_S::Matrix{T}
    exps_S::Vector{Int}
    m_rows::Int
    nH::Int
    nS::Int
end

function _qr_degeneracy_factor(M::Matrix{T}, ::Type{T}) where {T}
    m, p = size(M)
    R = real(T)
    (m == 0 || p == 0) && return (zeros(T, 0, p), zeros(Int, p))
    all(isfinite, M) || throw(ArgumentError(
        "degeneracy constraint matrix contains non-finite values"))

    # Equilibrate each nonzero column by an exact power of two so multi-scale bases
    # cannot lose digits in Householder QR or mask smaller-scale constraints.
    col_exps = zeros(Int, p)
    M_scaled = Matrix{T}(undef, m, p)
    any_nz = false
    @inbounds for k in 1:p
        c_max = zero(R)
        for i in 1:m
            ax = _abs_max(M[i, k])
            ax > c_max && (c_max = ax)
        end
        if iszero(c_max)
            for i in 1:m
                M_scaled[i, k] = zero(T)
            end
        else
            any_nz = true
            ek = exponent(c_max)
            col_exps[k] = ek
            for i in 1:m
                M_scaled[i, k] = _scale_pow2(M[i, k], R, -ek)
            end
        end
    end
    any_nz || return (zeros(T, 0, p), col_exps)
    R_mat = Matrix{T}(LinearAlgebra.qr(M_scaled).R)
    return (R_mat, col_exps)
end

# Assemble column-equilibrated orthogonal QR factors of the GENERIC degeneracy matrices
# `G(z_j) ∇H(z_j; a_H) = 0` and `P(z_j) ∇S(z_j; a_S) = 0` over snapshots `xs`.
function _build_degeneracy_factors(
        mfuns::MetriplecticFunctions, xs, ::Type{T}) where {T}
    poisson = mfuns.poisson
    ∇H = mfuns.∇H
    (poisson === nothing || ∇H === nothing) && throw(ArgumentError(
        "degeneracy constraints require a coupled metriplectic system with a Poisson structure"))
    nd = statedimension(mfuns)
    N = length(xs)
    nH = mfuns.nparam_H
    nS = mfuns.nparam_S
    nparam = mfuns.nparam
    R = real(T)
    t0 = zero(R)
    m_rows = nd * N

    e_vec = zeros(T, nparam)
    params = (a = e_vec,)
    g_buf = Vector{T}(undef, nd)
    v_buf = Vector{T}(undef, nd)

    M_H = Matrix{T}(undef, m_rows, nH)
    for k in 1:nH
        e_vec[k] = one(T)
        offset = 0
        for x in xs
            ∇H(g_buf, t0, x, params)
            _mul_metric!(v_buf, mfuns.metric, g_buf, x, nd)
            @inbounds for i in 1:nd
                M_H[offset + i, k] = v_buf[i]
            end
            offset += nd
        end
        e_vec[k] = zero(T)
    end
    R_H, exps_H = _qr_degeneracy_factor(M_H, T)

    M_S = Matrix{T}(undef, m_rows, nS)
    for l in 1:nS
        e_vec[nH + l] = one(T)
        offset = 0
        for x in xs
            mfuns.∇S(g_buf, t0, x, params)
            _mul_poisson!(v_buf, poisson, g_buf, x, nd)
            @inbounds for i in 1:nd
                M_S[offset + i, l] = v_buf[i]
            end
            offset += nd
        end
        e_vec[nH + l] = zero(T)
    end
    R_S, exps_S = _qr_degeneracy_factor(M_S, T)

    return _DegeneracyFactors{T}(R_H, exps_H, R_S, exps_S, m_rows, nH, nS)
end

function _degeneracy_block_on_active(
        R_mat::Matrix{T}, col_exps::Vector{Int}, m_rows::Int,
        act_cols::Vector{Int}) where {T}
    n_act = length(act_cols)
    (n_act == 0 || size(R_mat, 1) == 0) && return zeros(T, 0, n_act)
    R = real(T)

    nz_local = Int[]
    nz_orig = Int[]
    @inbounds for (j, orig_k) in enumerate(act_cols)
        if any(!iszero, view(R_mat, :, orig_k))
            push!(nz_local, j)
            push!(nz_orig, orig_k)
        end
    end
    k_nz = length(nz_local)
    k_nz == 0 && return zeros(T, 0, n_act)

    R_sub = R_mat[:, nz_orig]
    F = LinearAlgebra.svd(R_sub; full = true)
    σmax = F.S[1]
    iszero(σmax) && return zeros(T, 0, n_act)
    tol = R(max(m_rows, k_nz)) * eps(R) * σmax
    r = count(>(tol), F.S)
    r == 0 && return zeros(T, 0, n_act)

    C_out = zeros(T, r, n_act)
    if r == k_nz
        # Full column rank on the active nonzero columns: every constrained coordinate is
        # identically zero, so emit exact unit rows with no cross-scale mixing.
        @inbounds for i in 1:r
            C_out[i, nz_local[i]] = one(T)
        end
        return C_out
    end

    # Rank-deficient case: map the scaled nullspace `V_0` back to physical coordinates
    # `D⁻¹ V_0` after lower-triangularising in ascending-exponent row order so decoupled
    # nullspace scales stay well-conditioned, then take its orthonormal complement.
    n_null = k_nz - r
    V0 = F.V[:, (r + 1):k_nz]
    exps_nz = Int[col_exps[orig_k] for orig_k in nz_orig]
    perm = sortperm(exps_nz)
    V_perm = V0[perm, :]
    F_tri = LinearAlgebra.qr(Matrix{T}(V_perm'))
    W_perm = Matrix{T}(F_tri.R')

    N_phys = zeros(T, k_nz, n_null)
    @inbounds for j in 1:n_null
        max_eff = typemin(Int)
        for i in 1:k_nz
            v = W_perm[i, j]
            iszero(v) && continue
            eff = exponent(_abs_max(v)) - exps_nz[perm[i]]
            eff > max_eff && (max_eff = eff)
        end
        max_eff == typemin(Int) && continue
        for i in 1:k_nz
            v = W_perm[i, j]
            iszero(v) && continue
            N_phys[perm[i], j] = _scale_pow2(v, R, -exps_nz[perm[i]] - max_eff)
        end
    end

    F_null = LinearAlgebra.qr(N_phys)
    Q_full = LinearAlgebra.lmul!(F_null.Q, Matrix{T}(LinearAlgebra.I, k_nz, k_nz))
    C_nz = Matrix{T}(Q_full[:, (n_null + 1):k_nz]')
    @inbounds for j in 1:k_nz
        col_idx = nz_local[j]
        for i in 1:r
            C_out[i, col_idx] = C_nz[i, j]
        end
    end
    return C_out
end

# Build the exact active-support constraint system `(C_sub, d_sub)` combining the restricted
# degeneracy conditions on `active` with any user-supplied `LinearConstraints`.
function _active_constraints_pair(
        deg::_DegeneracyFactors{T},
        user_C::Union{Nothing, Matrix{T}},
        user_d::Union{Nothing, Vector{T}},
        active::BitVector) where {T}
    n_act = count(active)
    act_H = Int[]
    act_S = Int[]
    for k in 1:deg.nH
        active[k] && push!(act_H, k)
    end
    for l in 1:deg.nS
        active[deg.nH + l] && push!(act_S, l)
    end
    n_act_H = length(act_H)
    C_H = _degeneracy_block_on_active(deg.R_H, deg.exps_H, deg.m_rows, act_H)
    C_S = _degeneracy_block_on_active(deg.R_S, deg.exps_S, deg.m_rows, act_S)
    rH = size(C_H, 1)
    rS = size(C_S, 1)
    r_deg = rH + rS
    C_deg_sub = zeros(T, r_deg, n_act)
    if rH > 0
        C_deg_sub[1:rH, 1:n_act_H] .= C_H
    end
    if rS > 0
        C_deg_sub[(rH + 1):r_deg, (n_act_H + 1):n_act] .= C_S
    end

    if user_C === nothing || size(user_C, 1) == 0
        return (C_deg_sub, zeros(T, r_deg))
    end
    r_user = size(user_C, 1)
    C_tot = Matrix{T}(undef, r_deg + r_user, n_act)
    if r_deg > 0
        C_tot[1:r_deg, :] .= C_deg_sub
    end
    C_tot[(r_deg + 1):(r_deg + r_user), :] .= view(user_C, :, active)
    d_tot = Vector{T}(undef, r_deg + r_user)
    fill!(view(d_tot, 1:r_deg), zero(T))
    d_tot[(r_deg + 1):(r_deg + r_user)] .= user_d
    return (C_tot, d_tot)
end

function _initial_degeneracy_active(
        col_norms::Union{Nothing, AbstractVector},
        deg::_DegeneracyFactors{T},
        user_C::Union{Nothing, Matrix{T}},
        nparam::Int) where {T}
    col_norms === nothing && return trues(nparam)
    active = falses(nparam)
    @inbounds for k in 1:nparam
        in_user = user_C !== nothing && any(!iszero, view(user_C, :, k))
        in_deg = if k ≤ deg.nH
            size(deg.R_H, 1) > 0 && any(!iszero, view(deg.R_H, :, k))
        else
            size(deg.R_S, 1) > 0 && any(!iszero, view(deg.R_S, :, k - deg.nH))
        end
        active[k] = !iszero(col_norms[k]) || in_user || in_deg
    end
    return active
end

function _prune_degeneracy_support(
        active::BitVector, ã::AbstractVector,
        deg::_DegeneracyFactors{T},
        user_C::Union{Nothing, Matrix{T}},
        user_d::Union{Nothing, Vector{T}},
        λ::Real) where {T}
    n = length(active)
    candidates = Int[]
    @inbounds for k in 1:n
        if active[k] && abs(ã[k]) < λ
            push!(candidates, k)
        end
    end
    isempty(candidates) && return (active, false)
    sort!(candidates; by = k -> abs(ã[k]))
    new_active = copy(active)
    any_dropped = false
    all_dropped_zero = true
    has_user = user_C !== nothing && size(user_C, 1) > 0
    for k in candidates
        new_active[k] = false
        if !has_user
            # Homogeneous degeneracy constraints `C_deg a = 0` are always feasible at `a = 0`.
            any_dropped = true
            iszero(ã[k]) || (all_dropped_zero = false)
        else
            C_cand, d_cand = _active_constraints_pair(deg, user_C, user_d, new_active)
            if _is_constraints_feasible(C_cand, d_cand, trues(count(new_active)))
                any_dropped = true
                iszero(ã[k]) || (all_dropped_zero = false)
            else
                new_active[k] = true
            end
        end
    end
    (!any_dropped || all_dropped_zero) && return (new_active, false)
    return (new_active, true)
end

function _solve_linear_degeneracy_pass(
        act::BitVector, Θ_work::Matrix{T_eff}, b_work::Vector{T_eff},
        deg_eff::_DegeneracyFactors{T_eff},
        user_C::Union{Nothing, Matrix{T_eff}}, user_d::Union{Nothing, Vector{T_eff}},
        s_eff::Union{Nothing, AbstractVector}, γ::Real, solver,
        ::Type{T_eff}) where {T_eff}
    R = real(T_eff)
    n_cols = size(Θ_work, 2)
    C_sub, d_sub = _active_constraints_pair(deg_eff, user_C, user_d, act)
    s_sub = s_eff === nothing ? nothing : view(s_eff, act)
    cp = _constrained_parametrization(C_sub, d_sub, s_sub)
    n_act = count(act)
    n_act == 0 && return zeros(T_eff, n_cols)
    a_sol = zeros(T_eff, n_cols)
    if size(cp.Z_rot, 2) == 0
        a_sol[act] .= cp.a_p
    else
        Θ_sub = Θ_work[:, act]
        A_red = Θ_sub * cp.Q_B
        b_red = b_work .- Θ_sub * cp.ã_p_perp
        y_sol = _ridge_solve(A_red, b_red, γ, solver)
        a_sol[act] .= _map_constrained_to_phys(y_sol, cp, R)
    end
    return a_sol
end

function _linear_metriplectic_sparsify_degeneracy(
        Θ::Matrix{T}, b::Vector{T}, method::MetriplecticSINDy,
        mfuns::MetriplecticFunctions, X_mat::Matrix{T},
        user_constraints, γ::Real, solver) where {T}
    n_cols = size(Θ, 2)
    T_eff = _sindy_work_type(Θ, reshape(b, 1, :), γ, user_constraints)
    R = real(T_eff)
    Θ_work = T_eff === T ? copy(Θ) : Matrix{T_eff}(Θ)
    b_work = T_eff === T ? b : Vector{T_eff}(b)
    X_eff = T_eff === T ? X_mat : Matrix{T_eff}(X_mat)
    deg_eff = _build_degeneracy_factors(mfuns, eachcol(X_eff), T_eff)

    use_norm = normalize_columns(method)
    col_norms, s_eff = if use_norm
        cn = Vector{R}(undef, n_cols)
        se = Vector{R}(undef, n_cols)
        for k in 1:n_cols
            sk = LinearAlgebra.norm(view(Θ_work, :, k))
            isfinite(sk) || throw(ArgumentError(
                "column $k of Θ has non-finite norm $sk; cannot normalise columns"))
            cn[k] = sk
            if iszero(sk)
                se[k] = one(R)
            else
                se[k] = sk
                Θ_work[:, k] ./= sk
            end
        end
        (cn, se)
    else
        (nothing, nothing)
    end

    has_user = user_constraints isa LinearConstraints && size(user_constraints.C, 1) > 0
    user_C = has_user ? Matrix{T_eff}(user_constraints.C) : nothing
    user_d = has_user ? Vector{T_eff}(user_constraints.d) : nothing

    active = _initial_degeneracy_active(col_norms, deg_eff, user_C, n_cols)

    a = _solve_linear_degeneracy_pass(
        active, Θ_work, b_work, deg_eff, user_C, user_d, s_eff, γ, solver, T_eff)
    λ = sparsity_threshold(method)
    for _ in 1:nloops(method)
        ã = s_eff !== nothing ? (s_eff .* a) : a
        active, needs_refit = _prune_degeneracy_support(
            active, ã, deg_eff, user_C, user_d, λ)
        needs_refit || break
        a = _solve_linear_degeneracy_pass(
            active, Θ_work, b_work, deg_eff, user_C, user_d, s_eff, γ, solver, T_eff)
    end
    return a
end

"""
    sparsify(method::MetriplecticSINDy, mfuns, problem::SINDyData, solver;
             constraints = nothing)

Sequentially thresholded linear regression of metriplectic coefficients `(a_H, a_S)`
against measured derivatives `ż = P(z) ∇H(z; a_H) + G(z) ∇S(z; a_S)`.
"""
function sparsify(method::MetriplecticSINDy, mfuns::MetriplecticFunctions,
        problem::SINDyData, solver; constraints = nothing)
    nd = statedimension(problem)
    _check_mfuns_dimension(mfuns, nd, "SINDyData")
    _validate_metriplectic_constraints(constraints, mfuns.nparam)

    T = _metriplectic_work_type(
        _concrete_numeric_float_type(
            promote_type(_data_eltype(problem.x), _data_eltype(problem.ẋ))),
        mfuns.poisson)
    X_mat = _as_typed_matrix(problem.x, T)
    dX_mat = _as_typed_matrix(problem.ẋ, T)
    all(isfinite, X_mat) ||
        throw(ArgumentError("state data x contains non-finite values"))
    all(isfinite, dX_mat) ||
        throw(ArgumentError("derivative data ẋ contains non-finite values"))
    xs = eachcol(X_mat)
    _validate_optional_poisson_on_states(mfuns.poisson, xs, nd)
    _validate_metric_on_states(mfuns.metric, xs, nd)

    Θ = _metriplectic_design_matrix(mfuns, xs, T)
    all(isfinite, Θ) || throw(ArgumentError(
        "metriplectic design matrix Θ contains non-finite values"))

    b = vec(dX_mat)
    γ_eff = _linear_metriplectic_ridge(method, T, constraints)
    coeffs = if method.enforce_degeneracy && mfuns.poisson !== nothing
        _linear_metriplectic_sparsify_degeneracy(
            Θ, b, method, mfuns, X_mat, constraints, γ_eff, solver)
    else
        vec(_linear_sparsify(
            Θ, reshape(b, 1, :), sparsity_threshold(method), nloops(method),
            normalize_columns(method), γ_eff, solver, constraints))
    end
    all(isfinite, coeffs) || throw(ArgumentError(
        "linear MetriplecticSINDy regression produced non-finite coefficients"))
    return coeffs
end

function identify(problem::SINDyData, method::MetriplecticSINDy;
        solver = nothing, constraints = nothing)
    _validate_solver_arg(solver)
    eff_solver = something(solver, method.solver, JuliaLeastSquare())

    nd = statedimension(problem)
    mfuns = _metriplectic_functions_for_dim(method, nd)
    coeffs = sparsify(method, mfuns, problem, eff_solver; constraints)
    return MetriplecticSINDyResult(method, coeffs, mfuns)
end

function identify(problem::WeakData, method::MetriplecticSINDy;
        solver = nothing,
        test_basis = WeakTestBasis(),
        constraints = nothing)
    test_basis isa WeakTestBasis || throw(ArgumentError(
        "test_basis must be a WeakTestBasis, got $(typeof(test_basis))"))
    _validate_solver_arg(solver)
    eff_solver = something(solver, method.solver, JuliaLeastSquare())

    nd = statedimension(problem)
    mfuns = _metriplectic_functions_for_dim(method, nd)
    _validate_metriplectic_constraints(constraints, mfuns.nparam)

    T = _metriplectic_work_type(_weak_work_type(problem), mfuns.poisson)
    R = real(T)
    X_mat = _as_typed_matrix(problem.x, T)
    all(isfinite, X_mat) ||
        throw(ArgumentError("WeakData state data x contains non-finite values"))
    xs = eachcol(X_mat)
    _validate_optional_poisson_on_states(mfuns.poisson, xs, nd)
    _validate_metric_on_states(mfuns.metric, xs, nd)

    starts, K, w_ψ, w_dψ = _weak_quadrature(test_basis, problem.t, R)
    Θ = _metriplectic_design_matrix(mfuns, xs, T)
    all(isfinite, Θ) || throw(ArgumentError(
        "metriplectic design matrix Θ contains non-finite values"))

    M = length(starts)
    nparam = mfuns.nparam
    G_M = Matrix{T}(undef, M * nd, nparam)
    @inbounds for k in 1:nparam
        for m_idx in 1:M
            i1 = starts[m_idx]
            row_offset = (m_idx - 1) * nd
            for i in 1:nd
                acc = zero(T)
                for l in 1:K
                    acc += w_ψ[l, m_idx] * Θ[(i1 + l - 2) * nd + i, k]
                end
                G_M[row_offset + i, k] = acc
            end
        end
    end

    b_M = vec(_weak_integrate_rhs(X_mat, starts, K, w_dψ))
    (all(isfinite, G_M) && all(isfinite, b_M)) ||
        throw(ArgumentError("weak metriplectic quadrature produced non-finite values"))

    γ_eff = _linear_metriplectic_ridge(method, T, constraints)
    coeffs = if method.enforce_degeneracy && mfuns.poisson !== nothing
        _linear_metriplectic_sparsify_degeneracy(
            G_M, b_M, method, mfuns, X_mat, constraints, γ_eff, eff_solver)
    else
        vec(_linear_sparsify(
            G_M, reshape(b_M, 1, :), sparsity_threshold(method), nloops(method),
            normalize_columns(method), γ_eff, eff_solver, constraints))
    end
    all(isfinite, coeffs) || throw(ArgumentError(
        "weak MetriplecticSINDy regression produced non-finite coefficients"))
    return MetriplecticSINDyResult(method, coeffs, mfuns)
end

function _solve_metriplectic_flow_pass(
        active::BitVector, C_sub::Matrix{T}, d_sub::Vector{T},
        s_eff::Union{Nothing, Vector{R}}, γ_T::R, m::Int, nparam::Int,
        xs_T::Vector{Vector{T}}, ys_T::Vector{Vector{T}},
        flow_residual!, solver, ::Type{T}) where {T, R}
    n_act = count(active)
    if n_act == 0
        _nullspace_parametrization(C_sub, d_sub)
        return zeros(T, nparam)
    end
    # Place `C_sub` on the active columns so `_solve_hamiltonian_pass` consumes the exact
    # restricted constraint matrix without row-equilibration cross-talk from dropped columns.
    C_full = zeros(T, size(C_sub, 1), nparam)
    if size(C_sub, 1) > 0
        C_full[:, active] .= C_sub
    end
    return _solve_hamiltonian_pass(
        active, C_full, d_sub, s_eff, γ_T, m, nparam,
        xs_T, ys_T, flow_residual!, solver, T)
end

"""
    sparsify(method::MetriplecticSINDy, mfuns, problem::TrajectoryData, solver;
             verbose = false, constraints = nothing)

Sequentially thresholded nonlinear flow-map regression of metriplectic coefficients
`(a_H, a_S)` against consecutive trajectory state pairs via `method.stepper`.
"""
function sparsify(method::MetriplecticSINDy, mfuns::MetriplecticFunctions,
        problem::TrajectoryData, solver; verbose = false, constraints = nothing)
    nd = statedimension(problem)
    _check_mfuns_dimension(mfuns, nd, "TrajectoryData")
    nparam = mfuns.nparam
    _validate_metriplectic_constraints(constraints, nparam)

    Δt_prob = timestep(problem)
    if method.integrator_timestep !== nothing
        isapprox(Δt_prob, method.integrator_timestep;
            rtol = √eps(float(typeof(Δt_prob)))) ||
            throw(ArgumentError(
                "the step of the data is $Δt_prob, but MetriplecticSINDy integrates at " *
                "`integrator_timestep = $(method.integrator_timestep)`"))
    end

    fθ = mfuns.ż
    xs, ys = _as_vector_of_states(problem.x), _as_vector_of_states(problem.y)
    T_base = _metriplectic_work_type(
        _concrete_numeric_float_type(
            promote_type(_states_eltype(xs), _states_eltype(ys), typeof(Δt_prob))),
        mfuns.poisson)
    γ_raw = ridge_penalty(method)
    T_γ = iszero(γ_raw) ? T_base : float(promote_type(T_base, typeof(γ_raw)))
    T = constraints isa LinearConstraints ?
        float(promote_type(T_γ, eltype(constraints.C))) : T_γ
    R = real(T)
    xs_T = [Vector{T}(x) for x in xs]
    ys_T = [Vector{T}(y) for y in ys]
    (all(x -> all(isfinite, x), xs_T) && all(y -> all(isfinite, y), ys_T)) ||
        throw(ArgumentError("TrajectoryData contains non-finite values"))

    _validate_optional_poisson_on_states(mfuns.poisson, xs_T, nd)
    _validate_optional_poisson_on_states(mfuns.poisson, ys_T, nd)
    _validate_metric_on_states(mfuns.metric, xs_T, nd)
    _validate_metric_on_states(mfuns.metric, ys_T, nd)

    Δt = method.integrator_timestep === nothing ? T(Δt_prob) : T(method.integrator_timestep)
    m = length(xs_T) * nd
    inv_sqrt_N = inv(sqrt(R(length(xs_T))))
    use_norm = normalize_columns(method)
    γ_T = R(ridge_penalty(method))

    col_norms, s_eff = if use_norm
        cn = Vector{R}(undef, nparam)
        se = Vector{R}(undef, nparam)
        e_k = zeros(T, nparam)
        col_buf = Vector{T}(undef, m)
        f_buf = Vector{T}(undef, nd)
        for k in 1:nparam
            e_k[k] = one(T)
            offset = 0
            for x₀ in xs_T
                fθ(f_buf, x₀, e_k)
                for i in 1:nd
                    col_buf[offset + i] = f_buf[i]
                end
                offset += nd
            end
            sk = _scaled_col_norm!(col_buf, inv_sqrt_N)
            isfinite(sk) || throw(ArgumentError(
                "metriplectic design column $k has non-finite norm $sk; cannot normalise columns"))
            cn[k] = sk
            se[k] = iszero(sk) ? one(R) : sk
            e_k[k] = zero(T)
        end
        (cn, se)
    else
        (nothing, nothing)
    end

    flow_residual! = _flow_map_residual(method.stepper, fθ, xs_T, ys_T, Δt, nparam, T)

    use_deg = method.enforce_degeneracy && mfuns.poisson !== nothing
    if use_deg
        deg = _build_degeneracy_factors(mfuns, xs_T, T)
        has_user = constraints isa LinearConstraints && size(constraints.C, 1) > 0
        user_C = has_user ? Matrix{T}(constraints.C) : nothing
        user_d = has_user ? Vector{T}(constraints.d) : nothing
        active = _initial_degeneracy_active(col_norms, deg, user_C, nparam)

        verbose && println("Initial guess...")
        C_sub, d_sub = _active_constraints_pair(deg, user_C, user_d, active)
        coeffs = _solve_metriplectic_flow_pass(
            active, C_sub, d_sub, s_eff, γ_T, m, nparam,
            xs_T, ys_T, flow_residual!, solver, T)

        for n in 1:nloops(method)
            verbose && println("Iteration #$n...")
            ã = s_eff !== nothing ? (s_eff .* coeffs) : coeffs
            active, needs_refit = _prune_degeneracy_support(
                active, ã, deg, user_C, user_d, sparsity_threshold(method))
            needs_refit || break
            C_sub, d_sub = _active_constraints_pair(deg, user_C, user_d, active)
            coeffs = _solve_metriplectic_flow_pass(
                active, C_sub, d_sub, s_eff, γ_T, m, nparam,
                xs_T, ys_T, flow_residual!, solver, T)
        end
        return coeffs
    end

    has_constraints = constraints isa LinearConstraints && size(constraints.C, 1) > 0
    C_mat, d_vec, active = if has_constraints
        Cm = Matrix{T}(constraints.C)
        dv = Vector{T}(constraints.d)
        (Cm, dv, _initial_constrained_active(col_norms, Cm, nparam))
    else
        (nothing, nothing,
            col_norms !== nothing ? BitVector(.!iszero.(col_norms)) : trues(nparam))
    end

    verbose && println("Initial guess...")
    coeffs = _solve_hamiltonian_pass(
        active, C_mat, d_vec, s_eff, γ_T, m, nparam, xs_T, ys_T, flow_residual!, solver, T)

    for n in 1:nloops(method)
        verbose && println("Iteration #$n...")

        if C_mat === nothing
            small = active .& (abs.(coeffs) .< sparsity_threshold(method))
            (!any(small) || all(iszero, view(coeffs, small))) && break
            active[small] .= false
            coeffs[small] .= zero(T)
            any(active) || break
        else
            ã = s_eff !== nothing ? (s_eff .* coeffs) : coeffs
            active, needs_refit = _prune_constrained_support(
                active, ã, C_mat, d_vec, sparsity_threshold(method))
            needs_refit || break
        end

        coeffs = _solve_hamiltonian_pass(
            active, C_mat, d_vec, s_eff, γ_T, m, nparam, xs_T, ys_T,
            flow_residual!, solver, T)
    end

    C_mat !== nothing && return coeffs
    return s_eff !== nothing ? (coeffs ./ s_eff) : coeffs
end

function identify(problem::TrajectoryData, method::MetriplecticSINDy;
        solver = nothing, verbose = false, constraints = nothing)
    _validate_solver_arg(solver)
    eff_solver = something(solver, method.solver, NonlinearLeastSquaresSolver())

    nd = statedimension(problem)
    if method.integrator_timestep !== nothing
        Δt = timestep(problem)
        isapprox(Δt, method.integrator_timestep; rtol = √eps(float(typeof(Δt)))) ||
            throw(ArgumentError(
                "the step of the data is $Δt, but MetriplecticSINDy integrates at " *
                "`integrator_timestep = $(method.integrator_timestep)`"))
    end

    mfuns = _metriplectic_functions_for_dim(method, nd)
    coeffs = sparsify(method, mfuns, problem, eff_solver; verbose, constraints)
    return MetriplecticSINDyResult(method, coeffs, mfuns)
end
