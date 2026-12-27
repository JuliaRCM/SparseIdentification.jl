
"""
    SINDy(basis; λ = 0.05, nloops = 10, normalize_columns = false, γ = zero(λ))

Sparse Identification of Nonlinear Dynamics (Brunton, Proctor & Kutz, PNAS 2016) with optional
column normalisation and STRidge ℓ² regularisation.

Fits `ẋ = Θ(x) Ξ` over the fixed library `basis` and sparsifies `Ξ` by sequentially thresholded
least squares (or sequentially thresholded ridge regression when `γ > 0`): threshold every
coefficient below `λ` to zero, refit on the surviving support, and repeat until the support stops
changing or `nloops` is reached.

When `normalize_columns = true`, nonzero columns of `Θ` are equilibrated by their Euclidean norms
before solving and thresholding (`‖Θ[:, k]‖₂ |Ξ[k, j]| < λ`), and returned coefficients are
un-rescaled to physical coordinates. When `γ > 0`, every pass minimises
`‖Θ x - b‖₂² + γ ‖x‖₂²` via stacked `[Θ; √γ I]` augmentation.

Apply it to a [`SINDyData`](@ref) problem with [`identify`](@ref), optionally passing structural
equality constraints via `constraints::LinearConstraints` (or a per-component vector of
`Union{Nothing, LinearConstraints}`).

# Examples

```jldoctest
julia> using Random; Random.seed!(1234);

julia> A = [-0.1 2.0; -2.0 -0.1];

julia> x = randn(2, 500);

julia> result = identify(SINDyData(x, A * x), SINDy(CompoundBasis(polyorder = 3)));

julia> isapprox(parameters(result)[2:3, :], A'; atol = 1e-10)
true
```
"""
struct SINDy{T, BT <: AbstractBasis} <: SparsificationMethod
    basis::BT
    λ::T
    nloops::Int
    normalize_columns::Bool
    γ::T

    function SINDy(basis::BT; λ = DEFAULT_LAMBDA,
            nloops::Int = DEFAULT_NLOOPS,
            normalize_columns::Bool = false,
            γ = zero(λ)) where {BT <: AbstractBasis}
        (isfinite(λ) && λ ≥ 0) ||
            throw(ArgumentError("sparsity threshold λ must be finite and ≥ 0, got $λ"))
        (isfinite(γ) && γ ≥ 0) ||
            throw(ArgumentError("ridge penalty γ must be finite and ≥ 0, got $γ"))
        nloops ≥ 0 ||
            throw(ArgumentError("nloops must be ≥ 0, got $nloops"))
        T = promote_type(typeof(λ), typeof(γ))
        new{T, BT}(basis, convert(T, λ), nloops, normalize_columns, convert(T, γ))
    end
end

GeometricBase.name(::SINDy) = "SINDy"
GeometricBase.description(::SINDy) = "Sparse Identification of Nonlinear Dynamics"
function GeometricBase.reference(::SINDy)
    "Brunton, Proctor & Kutz, PNAS 113(15), 3932-3937, 2016. doi:10.1073/pnas.1517384113"
end

# The identified model is a general vector field: nothing constrains it to conserve anything.
issymplectic(::SINDy) = false
isenergypreserving(::SINDy) = false
# The regression is a direct linear solve.
isexplicit(::SINDy) = true
isimplicit(::SINDy) = false

"""
    SINDyResult

The outcome of [`identify`](@ref) with [`SINDy`](@ref).

Carries the coefficient matrix and the method that produced it. Reach the coefficients with
`parameters` and the basis they refer to with `basis`; convert to a
`GeometricEquations.ODEProblem` to integrate the identified system.
"""
struct SINDyResult{DT, CT <: AbstractArray{DT}, MT <: SINDy}
    method::MT
    coefficients::CT

    function SINDyResult(method::MT,
            coefficients::CT) where {DT, MT <: SINDy, CT <: AbstractArray{DT}}
        new{DT, CT, MT}(method, coefficients)
    end
end

GeometricBase.parameters(result::SINDyResult) = result.coefficients
# The basis is the method's; a result cannot refer to a different one than it was fitted with.
GeometricBase.basis(result::SINDyResult) = result.method.basis
GeometricBase.datatype(::SINDyResult{DT}) where {DT} = DT
method(result::SINDyResult) = result.method

"""
    nterms(result)

The number of library terms retained after sparsification.
"""
nterms(result::SINDyResult) = count(!iszero, result.coefficients)

function Base.show(io::IO, result::SINDyResult)
    print(io, "SINDy result: ", nterms(result), " of ",
        length(result.coefficients), " coefficients retained")
end

function _validate_sindy_constraints(constraints, n_cols::Int, n_comp::Int)
    constraints === nothing && return nothing
    if constraints isa LinearConstraints
        size(constraints.C, 2) == n_cols || throw(DimensionMismatch(
            "LinearConstraints has $(size(constraints.C, 2)) columns, expected $n_cols"))
        return constraints
    elseif constraints isa AbstractVector
        Base.require_one_based_indexing(constraints)
        length(constraints) == n_comp || throw(DimensionMismatch(
            "constraints vector has length $(length(constraints)), expected $n_comp"))
        for c in constraints
            if c isa LinearConstraints
                size(c.C, 2) == n_cols || throw(DimensionMismatch(
                    "LinearConstraints has $(size(c.C, 2)) columns, expected $n_cols"))
            elseif c !== nothing
                throw(ArgumentError(
                    "constraints must be nothing, a LinearConstraints, or a vector of " *
                    "Union{Nothing, LinearConstraints}, got element of type $(typeof(c))"))
            end
        end
        return constraints
    else
        throw(ArgumentError(
            "constraints must be nothing, a LinearConstraints, or a vector of " *
            "Union{Nothing, LinearConstraints}, got $(typeof(constraints))"))
    end
end

function _sindy_work_type(Θ, ẋ, γ, constraints)
    T = _promoted_solve_float_type(Θ, ẋ)
    if !iszero(γ)
        T = float(promote_type(T, typeof(γ)))
    end
    if constraints isa LinearConstraints
        T = float(promote_type(T, eltype(constraints.C)))
    elseif constraints isa AbstractVector
        for c in constraints
            c isa LinearConstraints && (T = float(promote_type(T, eltype(c.C))))
        end
    end
    return T
end

function _solve_sindy_constrained_component(
        Θ_work::Matrix{T}, b_j::Vector{T}, active::BitVector,
        C_eff::Matrix{T}, d_eff::Vector{T}, γ::Real, solver) where {T}
    a_p_sub, Z_sub = _nullspace_parametrization(view(C_eff, :, active), d_eff)
    ã = zeros(T, size(Θ_work, 2))
    if size(Z_sub, 2) == 0
        ã[active] .= a_p_sub
    else
        Θ_sub = Θ_work[:, active]
        A_red = Θ_sub * Z_sub
        b_red = b_j - Θ_sub * a_p_sub
        w = _ridge_solve(A_red, b_red, γ, solver)
        ã[active] .= a_p_sub + Z_sub * w
    end
    return ã
end

"""
    sparsify(method::SINDy, Θ, ẋ, solver; constraints = nothing)

Sequentially thresholded least squares (or STRidge when `ridge_penalty(method) > 0`), with
optional column normalisation and linear equality constraints `constraints`.

Returns the coefficient matrix `Ξ` with `size(Ξ) == (size(Θ, 2), size(ẋ, 1))`.
"""
function sparsify(method::SINDy, Θ, ẋ, solver; constraints = nothing)
    n_cols = size(Θ, 2)
    n_comp = size(ẋ, 1)
    _validate_sindy_constraints(constraints, n_cols, n_comp)

    use_norm = normalize_columns(method)
    γ = ridge_penalty(method)

    # Direct STLSQ path when column normalisation, ridge penalty, and constraints are inactive.
    if !use_norm && iszero(γ) && constraints === nothing
        Ξ = solve(Θ, transpose(ẋ), solver)

        for _ in 1:nloops(method)
            smallinds = abs.(Ξ) .< sparsity_threshold(method)
            all(Ξ[smallinds] .== 0) && break
            Ξ[smallinds] .= 0

            for ind in axes(ẋ, 1)
                biginds = .~(smallinds[:, ind])
                Ξ[biginds, ind] .= solve(Θ[:, biginds], ẋ[ind, :], solver)
            end
        end

        return Ξ
    end

    T = _sindy_work_type(Θ, ẋ, γ, constraints)
    R = real(T)
    Θ_work = Matrix{T}(Θ)
    ẋ_work = Matrix{T}(ẋ)

    if use_norm
        col_norms = Vector{R}(undef, n_cols)
        s_eff = Vector{R}(undef, n_cols)
        for k in 1:n_cols
            sk = LinearAlgebra.norm(view(Θ_work, :, k))
            col_norms[k] = sk
            if iszero(sk)
                s_eff[k] = one(R)
            else
                s_eff[k] = sk
                Θ_work[:, k] ./= sk
            end
        end
    else
        col_norms = nothing
        s_eff = nothing
    end

    has_active_constraints = if constraints isa LinearConstraints
        size(constraints.C, 1) > 0
    elseif constraints isa AbstractVector
        any(c -> c isa LinearConstraints && size(c.C, 1) > 0, constraints)
    else
        false
    end

    if !has_active_constraints
        active_cols = use_norm ? BitVector(.!iszero.(col_norms)) : trues(n_cols)
        Ξ = zeros(T, n_cols, n_comp)
        if any(active_cols)
            Ξ[active_cols, :] .= _ridge_solve(
                Θ_work[:, active_cols], Matrix{T}(transpose(ẋ_work)), γ, solver)
        end

        for _ in 1:nloops(method)
            smallinds = abs.(Ξ) .< sparsity_threshold(method)
            if use_norm
                smallinds[.!active_cols, :] .= true
            end
            all(iszero, Ξ[smallinds]) && break
            Ξ[smallinds] .= zero(T)

            for ind in axes(ẋ_work, 1)
                biginds = .~(smallinds[:, ind])
                if any(biginds)
                    Ξ[biginds, ind] .= _ridge_solve(
                        Θ_work[:, biginds], Vector{T}(view(ẋ_work, ind, :)), γ, solver)
                end
            end
        end

        if use_norm
            Ξ ./= s_eff
        end
        return Ξ
    end

    Ξ = Matrix{T}(undef, n_cols, n_comp)
    for j in 1:n_comp
        c_j = constraints isa LinearConstraints ? constraints : constraints[j]
        b_j = Vector{T}(view(ẋ_work, j, :))
        if c_j === nothing || size(c_j.C, 1) == 0
            active = use_norm ? BitVector(.!iszero.(col_norms)) : trues(n_cols)
            ã = zeros(T, n_cols)
            if any(active)
                ã[active] .= _ridge_solve(Θ_work[:, active], b_j, γ, solver)
            end
            for _ in 1:nloops(method)
                small = active .& (abs.(ã) .< sparsity_threshold(method))
                (!any(small) || all(iszero, view(ã, small))) && break
                active[small] .= false
                ã[small] .= zero(T)
                any(active) || break
                ã[active] .= _ridge_solve(Θ_work[:, active], b_j, γ, solver)
            end
        else
            C_eff, d_eff = s_eff !== nothing ? _scale_constraints(c_j, s_eff, T) :
                           (Matrix{T}(c_j.C), Vector{T}(c_j.d))
            active = if col_norms !== nothing
                BitVector([!iszero(col_norms[k]) || any(!iszero, view(C_eff, :, k))
                           for k in 1:n_cols])
            else
                trues(n_cols)
            end
            ã = _solve_sindy_constrained_component(
                Θ_work, b_j, active, C_eff, d_eff, γ, solver)
            for _ in 1:nloops(method)
                candidates = findall(
                    k -> active[k] && abs(ã[k]) < sparsity_threshold(method), 1:n_cols)
                isempty(candidates) && break
                sort!(candidates; by = k -> abs(ã[k]))
                new_active = copy(active)
                dropped = Int[]
                for k in candidates
                    new_active[k] = false
                    if _is_constraints_feasible(C_eff, d_eff, new_active)
                        push!(dropped, k)
                    else
                        new_active[k] = true
                    end
                end
                isempty(dropped) && break
                active = new_active
                all(iszero, view(ã, dropped)) && break
                ã = _solve_sindy_constrained_component(
                    Θ_work, b_j, active, C_eff, d_eff, γ, solver)
            end
        end

        if use_norm
            Ξ[:, j] .= ã ./ s_eff
        else
            Ξ[:, j] .= ã
        end
    end

    return Ξ
end

function identify(problem::SINDyData, method::SINDy;
        solver::AbstractSolver = JuliaLeastSquare(), constraints = nothing)
    # evaluate the library of candidate functions on the training data
    Θ = evaluate(problem.x, method.basis)

    # `sparsify` indexes the derivatives as a matrix, one column per snapshot. `SINDyData`
    # also accepts a vector of state vectors, which is the shape `SINDyData(solution)` builds.
    Ξ = sparsify(method, Θ, _as_matrix_of_states(problem.ẋ), solver; constraints)

    SINDyResult(method, Ξ)
end

"""
    SINDyVectorField(result)

The identified vector field, callable as `vf(dy, y)` and in the `GeometricEquations`
convention `vf(dy, t, y, params)`.
"""
struct SINDyVectorField{DT, BT, CT} <: VectorField
    basis::BT
    coefficients::CT

    function SINDyVectorField(basis::BT,
            coefficients::CT) where {DT, BT <: AbstractBasis, CT <: AbstractArray{DT}}
        new{DT, BT, CT}(basis, coefficients)
    end
end

SINDyVectorField(result::SINDyResult) = SINDyVectorField(basis(result), result.coefficients)

function (vf::SINDyVectorField)(dy, y)
    yPool = evaluate(y, vf.basis)
    ẏ = yPool * vf.coefficients
    @assert axes(dy, 1) == axes(ẏ, 2)
    for index in eachindex(dy)
        dy[index] = ẏ[1, index]
    end
    return dy
end

# GeometricEquations calls a vector field as `v(v, t, q, params)`. That is the only calling
# convention supported: the SciML `f(du, u, p, t)` order is deliberately not provided, since
# accepting both makes a transposed call silently do the wrong thing rather than error.
(vf::SINDyVectorField)(dy, t::Number, y::AbstractVector, params) = vf(dy, y)
