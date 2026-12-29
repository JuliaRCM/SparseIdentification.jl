
"""
    AbstractBasis

Supertype of the candidate-function libraries a sparse regression selects from.

Every `AbstractBasis` is backed by parameterless `AbstractNeuralNetworks` layers
(`PolynomialLayer`, `DictionaryLayer`, `FixedLinear`, `ConcatLayer`, `NestedSymbolicChain`),
serving as the single definition for both symbolic [`basis_functions`](@ref) and numeric
[`evaluate`](@ref).

Concrete bases are [`PolynomialBasis`](@ref), [`TrigonometricBasis`](@ref),
[`ExponentialBasis`](@ref), [`LogarithmicBasis`](@ref), [`RationalBasis`](@ref) and
[`CompoundBasis`](@ref). Parameterless `AbstractNeuralNetworks.Chain` objects are also
supported directly by [`basis_functions`](@ref), [`nterms`](@ref), and [`evaluate`](@ref).
"""
abstract type AbstractBasis end

"""
    basis_functions(basis, z)

The candidate functions of `basis` (an [`AbstractBasis`](@ref) or parameterless
`AbstractNeuralNetworks.Chain`) as symbolic expressions in the state vector `z`.
"""
function basis_functions end

"""
    nterms(basis, d)

The number of candidate functions the basis contributes for a state of dimension `d`.
"""
function nterms(basis::AbstractBasis, d::Int)::Int
    d ≥ 1 || throw(ArgumentError("state dimension d must be ≥ 1, got $d"))
    layer = _basis_to_layer(basis, d)
    return layer === nothing ? 0 : Int(output_dimension(layer))
end

_symbolic_state(d::Int) = Symbolics.variables(:z, 1:d)

# ─────────────────────────────────────────────────────────────────────────────────────────────
# Concrete typed callables for `DictionaryLayer` ops
# ─────────────────────────────────────────────────────────────────────────────────────────────

struct _SinScaled
    k::Int
end
(f::_SinScaled)(u) = sin(f.k * u)

struct _CosScaled
    k::Int
end
(f::_CosScaled)(u) = cos(f.k * u)

struct _ExpScaled{R}
    α::R
end
(f::_ExpScaled)(u) = exp(f.α * u)
Base.:(==)(a::_ExpScaled, b::_ExpScaled) = a.α == b.α
Base.hash(a::_ExpScaled, h::UInt) = hash(a.α, hash(:_ExpScaled, h))

struct _LogAbs end
(::_LogAbs)(u) = log(abs(u))

const _BitSigned = Union{Int8, Int16, Int32, Int64, Int128}

struct _AbsPow{P}
    k::P
end
function _abs_pow_numeric(u, k::Integer)
    a = float(abs(u))
    if k > 0
        return inv(a)^k
    elseif k isa _BitSigned && k == typemin(typeof(k))
        return (a^typemax(typeof(k))) * a
    else
        return a^(-k)
    end
end
_abs_pow_numeric(u, k) = float(abs(u))^(-k)
function _negate_symbolic_power(k)
    if k isa Bool
        return -Int(k)
    elseif k isa Unsigned
        return -signed(widen(k))
    elseif k isa _BitSigned && k == typemin(typeof(k))
        return -widen(k)
    else
        return -k
    end
end
function (f::_AbsPow)(u::Num)
    return abs(u)^_negate_symbolic_power(f.k)
end
(f::_AbsPow)(u) = _abs_pow_numeric(u, f.k)
Base.:(==)(a::_AbsPow, b::_AbsPow) = a.k == b.k
Base.hash(a::_AbsPow, h::UInt) = hash(a.k, hash(:_AbsPow, h))

# ─────────────────────────────────────────────────────────────────────────────────────────────
# Arguments: what a univariate candidate function is applied to.
#
# Applying `exp` to individual state components gives `e^{q₁}, e^{q₂}, …`, whereas a Toda
# lattice needs `e^{-(qₙ₊₁ - qₙ)}`, a point-vortex Hamiltonian needs `log|qᵢ - qⱼ|`, and an
# N-body system needs `1/|qᵢ - qⱼ|`.
# ─────────────────────────────────────────────────────────────────────────────────────────────

"""
    BasisArguments

Supertype of the argument selections a univariate basis can be applied to:
[`StateComponents`](@ref) and [`Differences`](@ref).
"""
abstract type BasisArguments end

"""
    StateComponents()

Apply the basis functions to each state component separately: `f(z₁), f(z₂), …`.
"""
struct StateComponents <: BasisArguments end

"""
    Differences(indices; consecutive = false)

Apply the basis functions to differences of the state components named by `indices`.

With `consecutive = true` only neighbouring differences `z[i₊₁] - z[i]` are formed, which is what a
lattice with nearest-neighbour interaction needs. Otherwise all pairs `z[i] - z[j]` with `i > j`
are formed, which is what an all-to-all interaction needs.

# Examples

A Toda lattice of four particles interacts through consecutive differences of the *positions*, the
first four of eight phase-space components:

```jldoctest
julia> args = Differences(1:4; consecutive = true);

julia> basis = ExponentialBasis(args; rates = (-1.0,));

julia> nterms(basis, 8)
3
```
"""
struct Differences <: BasisArguments
    indices::Vector{Int}
    consecutive::Bool

    function Differences(indices; consecutive::Bool = false)
        idx = collect(Int, indices)
        length(idx) ≥ 2 ||
            throw(ArgumentError("need at least two indices to form a difference, got $idx"))
        allunique(idx) || throw(ArgumentError("indices must be unique, got $idx"))
        minimum(idx) ≥ 1 ||
            throw(ArgumentError("indices must be positive, got $idx"))
        new(idx, consecutive)
    end
end

_validate_basis_args(::StateComponents, ::Int) = nothing
function _validate_basis_args(a::Differences, d::Int)
    maximum(a.indices) ≤ d ||
        throw(ArgumentError("Differences references component $(maximum(a.indices)) but the state has " *
                            "only $d components"))
    return nothing
end

struct _DifferenceMatrix <: AbstractMatrix{Int}
    pos::Vector{Int}
    neg::Vector{Int}
    ncols::Int
end

Base.size(D::_DifferenceMatrix) = (length(D.pos), D.ncols)

function Base.getindex(D::_DifferenceMatrix, i::Int, j::Int)
    @boundscheck checkbounds(D, i, j)
    return j == D.pos[i] ? 1 : (j == D.neg[i] ? -1 : 0)
end

Base.copy(D::_DifferenceMatrix) = _DifferenceMatrix(copy(D.pos), copy(D.neg), D.ncols)

function _diff_mul(D::_DifferenceMatrix, x::AbstractVector)
    Base.require_one_based_indexing(x)
    length(x) == D.ncols || throw(DimensionMismatch(
        "matrix has $(D.ncols) columns, vector has length $(length(x))"))
    return [one(Int) * x[D.pos[i]] - one(Int) * x[D.neg[i]] for i in eachindex(D.pos)]
end

Base.:*(D::_DifferenceMatrix, x::StridedVector) = _diff_mul(D, x)
Base.:*(D::_DifferenceMatrix, x::SubArray{<:Any, 1}) = _diff_mul(D, x)
Base.:*(D::_DifferenceMatrix, x::GeometricBase.StateVariable) = D * parent(x)

function _difference_matrix(a::Differences, d::Int)
    _validate_basis_args(a, d)
    idx = a.indices
    if a.consecutive
        m = length(idx) - 1
        pos = Vector{Int}(undef, m)
        neg = Vector{Int}(undef, m)
        @inbounds for i in 1:m
            pos[i] = idx[i + 1]
            neg[i] = idx[i]
        end
        return _DifferenceMatrix(pos, neg, d)
    else
        n_idx = length(idx)
        m = (n_idx * (n_idx - 1)) ÷ 2
        pos = Vector{Int}(undef, m)
        neg = Vector{Int}(undef, m)
        row = 0
        @inbounds for i in 1:n_idx
            for j in 1:(i - 1)
                row += 1
                pos[row] = idx[i]
                neg[row] = idx[j]
            end
        end
        return _DifferenceMatrix(pos, neg, d)
    end
end

basis_arguments(::StateComponents, z) = collect(z)

function basis_arguments(a::Differences, z)
    D = _difference_matrix(a, length(z))
    return FixedLinear(D)(collect(z), NamedTuple())
end

# ─────────────────────────────────────────────────────────────────────────────────────────────
# Bases
# ─────────────────────────────────────────────────────────────────────────────────────────────

"""
    PolynomialBasis(p)

All monomials of degree exactly `p`, each one once.

Variables may repeat within a monomial, so degree 2 in two variables is `z₁², z₁z₂, z₂²`. Degree 0
is the constant. For a state of dimension `d` there are `binomial(d + p - 1, p)` terms of degree
`p`.
"""
struct PolynomialBasis <: AbstractBasis
    p::Int

    function PolynomialBasis(p::Int)
        p ≥ 0 || throw(ArgumentError("polynomial degree p must be ≥ 0, got $p"))
        new(p)
    end
end

function PolynomialBasis(p::Bool)
    throw(ArgumentError("polynomial degree p must not be Bool, got $p"))
end
PolynomialBasis(p) = PolynomialBasis(convert(Int, p))

"""
    TrigonometricBasis(n, args = StateComponents())

The basis functions `sin(k u)` and `cos(k u)` for `1 ≤ k ≤ n`, over the arguments `args`.
"""
struct TrigonometricBasis{A <: BasisArguments} <: AbstractBasis
    n::Int
    args::A

    function TrigonometricBasis(n::Int, args::A = StateComponents()) where {A <:
                                                                            BasisArguments}
        n ≥ 0 || throw(ArgumentError("trigonometric order n must be ≥ 0, got $n"))
        new{A}(n, args)
    end
end

"""
    ExponentialBasis(args = StateComponents(); rates = (1.0,))

The basis functions `exp(α u)` for each rate `α` and each argument `u`.

The Toda lattice needs `exp(-(qₙ₊₁ - qₙ))`, so both a negative rate and a
[`Differences`](@ref) argument selection:

```jldoctest
julia> basis = ExponentialBasis(Differences(1:3; consecutive = true); rates = (-1.0,));

julia> nterms(basis, 6)
2
```
"""
struct ExponentialBasis{A <: BasisArguments, R} <: AbstractBasis
    args::A
    rates::R

    function ExponentialBasis(args::A = StateComponents();
            rates::R = (1.0,)) where {A <: BasisArguments, R}
        new{A, R}(args, rates)
    end
end

"""
    LogarithmicBasis(args = StateComponents())

The basis functions `log(abs(u))` over the arguments `args`.

A point-vortex Hamiltonian is built from `log|qᵢ - qⱼ|`, so this is normally paired with
[`Differences`](@ref). `abs` is applied inside the logarithm so the basis is defined on both signs
of the argument; it is singular where the argument vanishes, which for a difference means two
coordinates coinciding.
"""
struct LogarithmicBasis{A <: BasisArguments} <: AbstractBasis
    args::A

    LogarithmicBasis(args::A = StateComponents()) where {A <: BasisArguments} = new{A}(args)
end

"""
    RationalBasis(args = StateComponents(); powers = (1,))

The basis functions `abs(u)^-k` for each `k` in `powers`, over the arguments `args`.

An N-body gravitational Hamiltonian is built from `1/|qᵢ - qⱼ|`, so this is normally paired with
[`Differences`](@ref). `abs` is applied inside the power, as it is in
[`LogarithmicBasis`](@ref), so that the basis functions depend on the distance between two
coordinates and not on their order. Singular where the argument vanishes, which for a difference
means two coordinates coinciding.
"""
struct RationalBasis{A <: BasisArguments, P} <: AbstractBasis
    args::A
    powers::P

    function RationalBasis(args::A = StateComponents();
            powers::P = (1,)) where {A <: BasisArguments, P}
        new{A, P}(args, powers)
    end
end

"""
    CompoundBasis(bases...)
    CompoundBasis(; polyorder = 5, trigonometric = 0)

A basis assembled from several others, evaluated in the order given.

The keyword form builds the common case: the constant and all monomials up to `polyorder`,
optionally followed by trigonometric terms up to wavenumber `trigonometric`.

Bases are combined with `⊕` as well:

```jldoctest
julia> basis = CompoundBasis(polyorder = 2) ⊕ ExponentialBasis(; rates = (-1.0,));

julia> nterms(basis, 2)
8
```
"""
struct CompoundBasis{BT <: Tuple} <: AbstractBasis
    bases::BT

    CompoundBasis(bases::Tuple) = new{typeof(bases)}(bases)
    CompoundBasis(bases...) = new{typeof(bases)}(bases)
end

function CompoundBasis(; polyorder::Int = 5, trigonometric::Int = 0)
    polyorder ≥ 0 || throw(ArgumentError("polyorder must be ≥ 0, got $polyorder"))
    trigonometric ≥ 0 ||
        throw(ArgumentError("trigonometric must be ≥ 0, got $trigonometric"))
    bases = Tuple([PolynomialBasis(i) for i in 0:polyorder])

    if trigonometric > 0
        bases = (bases..., TrigonometricBasis(trigonometric))
    end

    CompoundBasis(bases)
end

bases(b::CompoundBasis) = b.bases
bases(b::AbstractBasis) = (b,)

"""
    b₁ ⊕ b₂

Concatenate two bases into a [`CompoundBasis`](@ref).
"""
⊕(b₁::AbstractBasis, b₂::AbstractBasis) = CompoundBasis((bases(b₁)..., bases(b₂)...))

# ─────────────────────────────────────────────────────────────────────────────────────────────
# Equality
# ─────────────────────────────────────────────────────────────────────────────────────────────

function Base.:(==)(a::Differences, b::Differences)
    a.indices == b.indices && a.consecutive == b.consecutive
end

function Base.hash(a::Differences, h::UInt)
    hash(a.consecutive, hash(a.indices, hash(Differences, h)))
end

function Base.:(==)(a::T, b::T) where {T <: AbstractBasis}
    all(f -> getfield(a, f) == getfield(b, f), fieldnames(T))
end

function Base.hash(a::AbstractBasis, h::UInt)
    foldr((f, h) -> hash(getfield(a, f), h), fieldnames(typeof(a));
        init = hash(typeof(a), h))
end

# ─────────────────────────────────────────────────────────────────────────────────────────────
# Layer backend (`AbstractNeuralNetworks`)
# ─────────────────────────────────────────────────────────────────────────────────────────────

function _push_degree_exponents!(
        exponents::Vector{NTuple{M, Int}}, e::Vector{Int}, j::Int, d::Int) where {M}
    if j == M
        e[M] = d
        push!(exponents, ntuple(i -> e[i], Val(M)))
        return exponents
    end
    for k in d:-1:0
        e[j] = k
        _push_degree_exponents!(exponents, e, j + 1, d - k)
    end
    return exponents
end

function _homogeneous_polynomial_layer(d::Int, p::Int)
    if p == 0
        return DictionaryLayer(d, (one,); channels = (1,))
    elseif p == 1
        return PolynomialLayer(d, 1; include_constant = false)
    end
    exps = NTuple{d, Int}[]
    _push_degree_exponents!(exps, zeros(Int, d), 1, p)
    return PolynomialLayer{d, length(exps)}(exps)
end

function _wrap_with_args(args::StateComponents, d::Int, ops_tuple::Tuple,
        chans_tuple::Tuple)
    return DictionaryLayer(d, ops_tuple; channels = chans_tuple)
end

function _wrap_with_args(args::Differences, d::Int, ops_tuple::Tuple,
        chans_tuple::Tuple)
    D = _difference_matrix(args, d)
    m = size(D, 1)
    return NestedSymbolicChain(FixedLinear(D),
        DictionaryLayer(m, ops_tuple; channels = chans_tuple))
end

_n_args(::StateComponents, d::Int) = d
function _n_args(a::Differences, ::Int)
    n = length(a.indices)
    return a.consecutive ? (n - 1) : ((n * (n - 1)) ÷ 2)
end

function _basis_to_layer(basis::PolynomialBasis, d::Int)
    return _homogeneous_polynomial_layer(d, basis.p)
end

function _basis_to_layer(basis::TrigonometricBasis, d::Int)
    _validate_basis_args(basis.args, d)
    basis.n == 0 && return nothing
    m = _n_args(basis.args, d)
    ops = Any[]
    chans = Int[]
    for k in 1:(basis.n)
        s_op = _SinScaled(k)
        c_op = _CosScaled(k)
        for j in 1:m
            push!(ops, s_op)
            push!(chans, j)
        end
        for j in 1:m
            push!(ops, c_op)
            push!(chans, j)
        end
    end
    return _wrap_with_args(basis.args, d, Tuple(ops), Tuple(chans))
end

function _basis_to_layer(basis::ExponentialBasis, d::Int)
    _validate_basis_args(basis.args, d)
    isempty(basis.rates) && return nothing
    m = _n_args(basis.args, d)
    ops = Any[]
    chans = Int[]
    for α in basis.rates
        e_op = _ExpScaled(α)
        for j in 1:m
            push!(ops, e_op)
            push!(chans, j)
        end
    end
    return _wrap_with_args(basis.args, d, Tuple(ops), Tuple(chans))
end

function _basis_to_layer(basis::LogarithmicBasis, d::Int)
    _validate_basis_args(basis.args, d)
    m = _n_args(basis.args, d)
    ops = ntuple(_ -> _LogAbs(), m)
    chans = ntuple(identity, m)
    return _wrap_with_args(basis.args, d, ops, chans)
end

function _basis_to_layer(basis::RationalBasis, d::Int)
    _validate_basis_args(basis.args, d)
    isempty(basis.powers) && return nothing
    m = _n_args(basis.args, d)
    ops = Any[]
    chans = Int[]
    for k in basis.powers
        p_op = _AbsPow(k)
        for j in 1:m
            push!(ops, p_op)
            push!(chans, j)
        end
    end
    return _wrap_with_args(basis.args, d, Tuple(ops), Tuple(chans))
end

function _flatten_bases(b::CompoundBasis, out::Vector{AbstractBasis} = AbstractBasis[])
    for child in b.bases
        _flatten_bases(child, out)
    end
    return out
end
function _flatten_bases(b::AbstractBasis, out::Vector{AbstractBasis} = AbstractBasis[])
    push!(out, b)
    return out
end

function _basis_to_layer(basis::CompoundBasis, d::Int)
    flat = _flatten_bases(basis)
    isempty(flat) && return nothing
    ls = Any[]
    i = 1
    n_flat = length(flat)
    while i ≤ n_flat
        b = flat[i]
        if b isa PolynomialBasis && (b.p == 0 || b.p == 1)
            p_start = b.p
            p_end = p_start
            j = i + 1
            while j ≤ n_flat && flat[j] isa PolynomialBasis && flat[j].p == p_end + 1
                p_end += 1
                j += 1
            end
            if p_end ≥ 1
                push!(ls, PolynomialLayer(d, p_end; include_constant = (p_start == 0)))
            else
                push!(ls, DictionaryLayer(d, (one,); channels = (1,)))
            end
            i = j
        else
            l = _basis_to_layer(b, d)
            l !== nothing && push!(ls, l)
            i += 1
        end
    end
    isempty(ls) && return nothing
    length(ls) == 1 && return ls[1]
    return ConcatLayer(ls...)
end

function _zero_layer_params(c::Chain)
    NamedTuple{ntuple(i -> Symbol("L", i), length(c))}(
        map(_zero_layer_params, Tuple(c)))
end
_zero_layer_params(_) = NamedTuple()

function _as_feature_layers(layer)
    layer isa Chain || return (layer,)
    out = Any[]
    for sub in Tuple(layer)
        if sub isa Chain
            append!(out, _as_feature_layers(sub))
        else
            push!(out, sub)
        end
    end
    return Tuple(out)
end

function _validate_nonempty_chain(chain::Chain)::Nothing
    ls = Tuple(chain)
    isempty(ls) && throw(ArgumentError("Chain must contain at least one layer"))
    for l in ls
        l isa Chain && _validate_nonempty_chain(l)
    end
    return nothing
end

function _validate_parameterless_chain(chain::Chain, fn::AbstractString)
    _validate_nonempty_chain(chain)
    n_p = parameterlength(chain)
    n_p == 0 || throw(ArgumentError(
        "$fn requires a parameterless Chain (parameterlength == 0), " *
        "got parameterlength = $n_p"))
    return nothing
end

function basis_functions(basis::AbstractBasis, z)
    Base.require_one_based_indexing(z)
    d = length(z)
    d ≥ 1 || throw(ArgumentError("cannot evaluate a basis on 0-dimensional states"))
    layer = _basis_to_layer(basis, d)
    layer === nothing && return Num[]
    return Num.(layer(collect(z), _zero_layer_params(layer)))
end

function basis_functions(chain::Chain, z)
    _validate_parameterless_chain(chain, "basis_functions")
    Base.require_one_based_indexing(z)
    d = length(z)
    d_in = input_dimension(chain)
    d == d_in || throw(DimensionMismatch(
        "Chain expects input dimension $d_in, got $d"))
    ps = initialparameters(Random.Xoshiro(0), GlorotUniform(), chain, CPU(), Float64)
    return Num.(chain(collect(z), ps))
end

function nterms(chain::Chain, d::Int)
    _validate_parameterless_chain(chain, "nterms")
    d_in = input_dimension(chain)
    d == d_in || throw(DimensionMismatch(
        "Chain expects input dimension $d_in, got $d"))
    return output_dimension(chain)
end

# ─────────────────────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────────────────────

_snapshot(x::Vector) = x
_snapshot(x::SubArray{<:Any, 1, <:Array, <:Any, true}) = x
_snapshot(x::AbstractVector) = convert(Vector, x)

_tuple_promote(::Type{Tuple{}}) = Union{}
@generated function _tuple_promote(::Type{TT}) where {TT <: Tuple}
    T_p = reduce(promote_type, TT.parameters; init = Union{})
    return :($T_p)
end

_collection_eltype(::Type{R}) where {R <: Tuple} = _tuple_promote(R)
_collection_eltype(::Type{R}) where {R} = eltype(R)

_basis_eltype(::PolynomialBasis, ::Type{T}) where {T} = T
_basis_eltype(::TrigonometricBasis, ::Type{T}) where {T} = typeof(sin(one(T)))
function _basis_eltype(b::ExponentialBasis{A, R}, ::Type{T}) where {A, R, T}
    ET = _collection_eltype(R)
    if ET === Union{}
        return float(T)
    elseif !isconcretetype(ET)
        ET_rt = _element_type(b.rates)
        ET_rt === Union{} && return float(T)
        isconcretetype(ET_rt) || return Any
        return typeof(exp(zero(ET_rt) * one(T)))
    end
    return typeof(exp(zero(ET) * one(T)))
end
_basis_eltype(::LogarithmicBasis, ::Type{T}) where {T} = typeof(log(abs(one(T))))
function _basis_eltype(b::RationalBasis{A, P}, ::Type{T}) where {A, P, T}
    PT = _collection_eltype(P)
    if PT === Union{}
        return float(real(T))
    elseif !isconcretetype(PT)
        PT_rt = _element_type(b.powers)
        PT_rt === Union{} && return float(real(T))
        isconcretetype(PT_rt) || return Any
        return typeof(_abs_pow_numeric(one(T), zero(PT_rt)))
    end
    return typeof(_abs_pow_numeric(one(T), zero(PT)))
end

_compound_eltype(::Tuple{}, ::Type{T}) where {T} = float(T)
_compound_eltype(bs::Tuple{Any}, ::Type{T}) where {T} = _basis_eltype(bs[1], T)
function _compound_eltype(bs::Tuple, ::Type{T}) where {T}
    promote_type(_basis_eltype(bs[1], T), _compound_eltype(Base.tail(bs), T))
end
_basis_eltype(b::CompoundBasis, ::Type{T}) where {T} = _compound_eltype(b.bases, T)

function _eval_layer_matrix(layer, ps, snapshots, ::Type{T_out})::Matrix{T_out} where {T_out}
    n_snaps = length(snapshots)
    n_terms = output_dimension(layer)
    Θ = Matrix{T_out}(undef, n_snaps, n_terms)
    @inbounds for (i, snap) in enumerate(snapshots)
        y = layer(_snapshot(snap), ps)
        for k in 1:n_terms
            Θ[i, k] = convert(T_out, y[k])
        end
    end
    return Θ
end

function _eval_layer_vector(
        layer, ps, snap,
        ::Type{T_out})::LinearAlgebra.Transpose{T_out, Vector{T_out}} where {T_out}
    n_terms = output_dimension(layer)
    y = layer(_snapshot(snap), ps)
    out = Vector{T_out}(undef, n_terms)
    @inbounds for k in 1:n_terms
        out[k] = convert(T_out, y[k])
    end
    return transpose(out)
end

function _eval_heterogeneous_matrix(layer, ps, snapshots)
    n_snaps = length(snapshots)
    n_terms = output_dimension(layer)
    rows = Vector{Any}(undef, n_snaps)
    @inbounds for (i, snap) in enumerate(snapshots)
        rows[i] = layer(_snapshot(snap), ps)
    end
    T_out = mapreduce(_element_type, promote_type, rows; init = Union{})
    T_eff = isconcretetype(T_out) ? T_out : Any
    Θ = Matrix{T_eff}(undef, n_snaps, n_terms)
    @inbounds for i in 1:n_snaps
        r = rows[i]
        for k in 1:n_terms
            Θ[i, k] = r[k]
        end
    end
    return Θ
end

function _validate_eval_matrix(data::AbstractMatrix)
    Base.require_one_based_indexing(data)
    d, n = size(data)
    n > 0 || throw(ArgumentError("cannot evaluate a basis on an empty data set"))
    d > 0 || throw(ArgumentError("cannot evaluate a basis on 0-dimensional states"))
    return (d, n)
end

function _validate_eval_vov(data::AbstractVector{<:AbstractVector})
    Base.require_one_based_indexing(data)
    isempty(data) &&
        throw(ArgumentError("cannot evaluate a basis on an empty data set"))
    first_snap = first(data)
    Base.require_one_based_indexing(first_snap)
    d = length(first_snap)
    d > 0 || throw(ArgumentError("cannot evaluate a basis on 0-dimensional states"))
    for (j, snap) in enumerate(data)
        Base.require_one_based_indexing(snap)
        length(snap) == d || throw(DimensionMismatch(
            "snapshot $j has length $(length(snap)), expected $d"))
    end
    return (d, length(data))
end

function _evaluate_matrix_concrete(data::AbstractMatrix{T}, basis::AbstractBasis,
        d::Int, n::Int)::Matrix{_basis_eltype(basis, T)} where {T}
    T_out = _basis_eltype(basis, T)
    layer = _basis_to_layer(basis, d)
    layer === nothing && return Matrix{T_out}(undef, n, 0)
    return _eval_layer_matrix(layer, _zero_layer_params(layer), eachcol(data), T_out)
end

function _evaluate_vector_concrete(data::AbstractVector{T}, basis::AbstractBasis,
        d::Int)::LinearAlgebra.Transpose{_basis_eltype(basis, T),
        Vector{_basis_eltype(basis, T)}} where {T}
    T_out = _basis_eltype(basis, T)
    layer = _basis_to_layer(basis, d)
    layer === nothing && return transpose(Vector{T_out}(undef, 0))
    return _eval_layer_vector(layer, _zero_layer_params(layer), data, T_out)
end

function _evaluate_vov_concrete(data::AbstractVector{<:AbstractVector{T}},
        basis::AbstractBasis, d::Int, n::Int)::Matrix{_basis_eltype(basis, T)} where {T}
    T_out = _basis_eltype(basis, T)
    layer = _basis_to_layer(basis, d)
    layer === nothing && return Matrix{T_out}(undef, n, 0)
    return _eval_layer_matrix(layer, _zero_layer_params(layer), data, T_out)
end

function _evaluate_matrix_dispatch(::Val{true}, data::AbstractMatrix, basis::AbstractBasis,
        d::Int, n::Int)
    return _evaluate_matrix_concrete(data, basis, d, n)
end

function _evaluate_matrix_dispatch(
        ::Val{false}, data::AbstractMatrix, basis::AbstractBasis,
        d::Int, n::Int)
    T_in = _element_type(data)
    if isconcretetype(T_in) && T_in <: Number
        return _evaluate_matrix_concrete(Matrix{T_in}(data), basis, d, n)
    end
    layer = _basis_to_layer(basis, d)
    layer === nothing && return Matrix{Float64}(undef, n, 0)
    return _eval_heterogeneous_matrix(layer, _zero_layer_params(layer), eachcol(data))
end

function _evaluate_vector_dispatch(::Val{true}, data::AbstractVector, basis::AbstractBasis,
        d::Int)
    return _evaluate_vector_concrete(data, basis, d)
end

function _evaluate_vector_dispatch(
        ::Val{false}, data::AbstractVector, basis::AbstractBasis,
        d::Int)
    T_in = _element_type(data)
    if isconcretetype(T_in) && T_in <: Number
        return _evaluate_vector_concrete(Vector{T_in}(data), basis, d)
    end
    layer = _basis_to_layer(basis, d)
    layer === nothing && return transpose(Vector{Float64}(undef, 0))
    return transpose(layer(_snapshot(data), _zero_layer_params(layer)))
end

function _evaluate_vov_dispatch(::Val{true}, data::AbstractVector{<:AbstractVector},
        basis::AbstractBasis, d::Int, n::Int)
    return _evaluate_vov_concrete(data, basis, d, n)
end

function _evaluate_vov_dispatch(::Val{false}, data::AbstractVector{<:AbstractVector},
        basis::AbstractBasis, d::Int, n::Int)
    T_in = _data_eltype(data)
    if isconcretetype(T_in) && T_in <: Number
        return _evaluate_vov_concrete(Vector{T_in}[Vector{T_in}(s) for s in data], basis, d, n)
    end
    layer = _basis_to_layer(basis, d)
    layer === nothing && return Matrix{Float64}(undef, n, 0)
    return _eval_heterogeneous_matrix(layer, _zero_layer_params(layer), data)
end

"""
    evaluate(data, basis)

Evaluate every candidate function of `basis` (an [`AbstractBasis`](@ref) or parameterless
`AbstractNeuralNetworks.Chain`) on every snapshot of `data`.

`data` is a matrix whose columns are snapshots, a vector of state vectors, or a single state
vector. The result `Θ` has one row per snapshot and one column per candidate function.

# Examples

```jldoctest
julia> Θ = evaluate([1.0 2.0; 3.0 4.0], CompoundBasis(polyorder = 1));

julia> size(Θ)      # 2 snapshots × (1 constant + 2 linear) terms
(2, 3)
```
"""
function evaluate(data::AbstractMatrix, basis::AbstractBasis)
    d, n = _validate_eval_matrix(data)
    return _evaluate_matrix_dispatch(Val(isconcretetype(eltype(data))), data, basis, d, n)
end

function evaluate(data::AbstractVector{<:Number}, basis::AbstractBasis)
    Base.require_one_based_indexing(data)
    d = length(data)
    d > 0 || throw(ArgumentError("cannot evaluate a basis on 0-dimensional states"))
    return _evaluate_vector_dispatch(Val(isconcretetype(eltype(data))), data, basis, d)
end

function evaluate(data::AbstractVector{<:AbstractVector}, basis::AbstractBasis)
    d, n = _validate_eval_vov(data)
    return _evaluate_vov_dispatch(
        Val(isconcretetype(eltype(eltype(data)))), data, basis, d, n)
end

@inline function _needs_chain_widen(::Type{T_cur}, yi) where {T_cur}
    T_i = eltype(yi)
    T_i === T_cur && return false
    promote_type(T_cur, T_i) === T_cur && return false
    T_actual = isconcretetype(T_i) ? T_i : _element_type(yi)
    return T_actual !== T_cur && promote_type(T_cur, T_actual) !== T_cur
end

function _chain_eval_matrix_widen(
        chain::Chain, ps, snapshots, Θ_prev::Matrix{T_prev},
        start_i::Int, y_start) where {T_prev}
    n_snaps, n_terms = size(Θ_prev)
    T_start = isconcretetype(eltype(y_start)) ? eltype(y_start) : _element_type(y_start)
    T_new = promote_type(T_prev, T_start)
    if !isconcretetype(T_new)
        return _eval_heterogeneous_matrix(chain, ps, snapshots)
    end
    Θ = if T_new === T_prev
        Θ_prev
    else
        M = Matrix{T_new}(undef, n_snaps, n_terms)
        @inbounds for r in 1:(start_i - 1), k in 1:n_terms

            M[r, k] = Θ_prev[r, k]
        end
        M
    end
    @inbounds for k in 1:n_terms
        Θ[start_i, k] = y_start[k]
    end
    for i in (start_i + 1):n_snaps
        yi = chain(_snapshot(snapshots[i]), ps)
        if _needs_chain_widen(T_new, yi)
            return _chain_eval_matrix_widen(chain, ps, snapshots, Θ, i, yi)
        end
        @inbounds for k in 1:n_terms
            Θ[i, k] = yi[k]
        end
    end
    return Θ
end

function _chain_eval_matrix(chain::Chain, ps, snapshots)
    n_snaps = length(snapshots)
    y1 = chain(_snapshot(first(snapshots)), ps)
    T_cur = eltype(y1)
    if !isconcretetype(T_cur)
        return _eval_heterogeneous_matrix(chain, ps, snapshots)
    end
    n_terms = length(y1)
    Θ = Matrix{T_cur}(undef, n_snaps, n_terms)
    @inbounds for k in 1:n_terms
        Θ[1, k] = y1[k]
    end
    for i in 2:n_snaps
        yi = chain(_snapshot(snapshots[i]), ps)
        if _needs_chain_widen(T_cur, yi)
            return _chain_eval_matrix_widen(chain, ps, snapshots, Θ, i, yi)
        end
        @inbounds for k in 1:n_terms
            Θ[i, k] = yi[k]
        end
    end
    return Θ
end

function evaluate(data::AbstractMatrix, chain::Chain)
    _validate_parameterless_chain(chain, "evaluate")
    d, _ = _validate_eval_matrix(data)
    d_in = input_dimension(chain)
    d == d_in || throw(DimensionMismatch(
        "Chain expects input dimension $d_in, got $d"))
    T = eltype(data)
    if isconcretetype(T)
        ps = initialparameters(
            Random.Xoshiro(0), GlorotUniform(), chain, CPU(), real(float(T)))
        return _chain_eval_matrix(chain, ps, eachcol(data))
    end
    T_in = _element_type(data)
    if isconcretetype(T_in) && T_in <: Number
        return evaluate(Matrix{T_in}(data), chain)
    end
    ps = initialparameters(Random.Xoshiro(0), GlorotUniform(), chain, CPU(), Float64)
    return _eval_heterogeneous_matrix(chain, ps, eachcol(data))
end

function evaluate(data::AbstractVector{<:Number}, chain::Chain)
    _validate_parameterless_chain(chain, "evaluate")
    Base.require_one_based_indexing(data)
    d = length(data)
    d > 0 || throw(ArgumentError("cannot evaluate a basis on 0-dimensional states"))
    d_in = input_dimension(chain)
    d == d_in || throw(DimensionMismatch(
        "Chain expects input dimension $d_in, got $d"))
    T = eltype(data)
    if isconcretetype(T)
        ps = initialparameters(
            Random.Xoshiro(0), GlorotUniform(), chain, CPU(), real(float(T)))
        return transpose(chain(_snapshot(data), ps))
    end
    T_in = _element_type(data)
    if isconcretetype(T_in) && T_in <: Number
        return evaluate(Vector{T_in}(data), chain)
    end
    ps = initialparameters(Random.Xoshiro(0), GlorotUniform(), chain, CPU(), Float64)
    return transpose(chain(_snapshot(data), ps))
end

function evaluate(data::AbstractVector{<:AbstractVector}, chain::Chain)
    _validate_parameterless_chain(chain, "evaluate")
    d, _ = _validate_eval_vov(data)
    d_in = input_dimension(chain)
    d == d_in || throw(DimensionMismatch(
        "Chain expects input dimension $d_in, got $d"))
    T = eltype(eltype(data))
    if isconcretetype(T)
        ps = initialparameters(
            Random.Xoshiro(0), GlorotUniform(), chain, CPU(), real(float(T)))
        return _chain_eval_matrix(chain, ps, data)
    end
    T_in = _data_eltype(data)
    if isconcretetype(T_in) && T_in <: Number
        return evaluate(Vector{T_in}[Vector{T_in}(s) for s in data], chain)
    end
    ps = initialparameters(Random.Xoshiro(0), GlorotUniform(), chain, CPU(), Float64)
    return _eval_heterogeneous_matrix(chain, ps, data)
end
