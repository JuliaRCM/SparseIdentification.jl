
"""
    SINDy(basis; λ = 0.05, nloops = 10, normalize_columns = false, γ = zero(λ))

Sparse Identification of Nonlinear Dynamics (Brunton, Proctor & Kutz, PNAS 2016) with optional
column normalisation and STRidge ℓ² regularisation.

Fits `ẋ = Θ(x) Ξ` over a fixed library `basis` (an [`AbstractBasis`](@ref) or parameterless
`AbstractNeuralNetworks.Chain`) and sparsifies `Ξ` by sequentially thresholded least squares
(or sequentially thresholded ridge regression when `γ > 0`): threshold every coefficient below
`λ` to zero, refit on the surviving support, and repeat until the support stops changing or
`nloops` is reached. Also accepts a parametric `AbstractNeuralNetworks.Chain` model, fitting
nonlinear and linear parameters via `GeometricSolvers.VariableProjection` (or linear
regression when all parameters are linear) with sequential thresholding on linear readout
weights.

When `normalize_columns = true`, nonzero columns of `Θ` are equilibrated by their Euclidean norms
before solving and thresholding (`‖Θ[:, k]‖₂ |Ξ[k, j]| < λ`), and returned coefficients are
un-rescaled to physical coordinates. When `γ > 0`, every pass minimises
`‖Θ x - b‖₂² + γ ‖x‖₂²` via stacked `[Θ; √γ I]` augmentation.

Apply it to a [`SINDyData`](@ref) or [`WeakData`](@ref) problem with [`identify`](@ref),
optionally passing structural equality constraints via `constraints::LinearConstraints` (or a
per-component vector of `Union{Nothing, LinearConstraints}`).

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
struct SINDy{T, BT <: Union{AbstractBasis, Chain}} <: SparsificationMethod
    basis::BT
    λ::T
    nloops::Int
    normalize_columns::Bool
    γ::T

    function SINDy(basis::BT; λ = DEFAULT_LAMBDA,
            nloops::Int = DEFAULT_NLOOPS,
            normalize_columns::Bool = false,
            γ = zero(λ)) where {BT <: Union{AbstractBasis, Chain}}
        basis isa Chain && _validate_nonempty_chain(basis)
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

Carries the fitted coefficients (a matrix for fixed libraries, or a parameter vector for
parametric `Chain` models) and the method that produced them. Reach the coefficients with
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
    T_raw = promote_type(_element_type(Θ), _element_type(ẋ))
    if !iszero(γ)
        T_raw = promote_type(T_raw, typeof(γ))
    end
    if constraints isa LinearConstraints
        T_raw = promote_type(T_raw, eltype(constraints.C))
    elseif constraints isa AbstractVector
        for c in constraints
            c isa LinearConstraints && (T_raw = promote_type(T_raw, eltype(c.C)))
        end
    end
    return _concrete_numeric_float_type(T_raw)
end

function _solve_sindy_constrained_component(
        Θ_work::Matrix{T}, b_j::Vector{T}, active::BitVector,
        C::Matrix{T}, d::Vector{T}, s_eff::Union{Nothing, AbstractVector},
        γ::Real, solver) where {T}
    s_sub = s_eff === nothing ? nothing : view(s_eff, active)
    cp = _constrained_parametrization(view(C, :, active), d, s_sub)
    a = zeros(T, size(Θ_work, 2))
    if size(cp.Z_rot, 2) == 0
        a[active] .= cp.a_p
    else
        Θ_sub = Θ_work[:, active]
        A_red = Θ_sub * cp.Q_B
        b_red = b_j .- Θ_sub * cp.ã_p_perp
        y_sol = _ridge_solve(A_red, b_red, γ, solver)
        a[active] .= _map_constrained_to_phys(y_sol, cp, real(T))
    end
    return a
end

function _linear_sparsify(Θ::AbstractMatrix, ẋ::AbstractMatrix, λ, n_loops::Int,
        use_norm::Bool, γ, solver, constraints)
    n_cols = size(Θ, 2)
    n_comp = size(ẋ, 1)

    # Direct STLSQ path when column normalisation, ridge penalty, and constraints are inactive.
    if !use_norm && iszero(γ) && constraints === nothing
        Ξ = solve(Θ, transpose(ẋ), solver)

        for _ in 1:n_loops
            smallinds = abs.(Ξ) .< λ
            all(Ξ[smallinds] .== 0) && break
            Ξ[smallinds] .= 0

            for ind in axes(ẋ, 1)
                biginds = .~(smallinds[:, ind])
                if any(biginds)
                    Ξ[biginds, ind] .= solve(Θ[:, biginds], ẋ[ind, :], solver)
                end
            end
        end

        return Ξ
    end

    T = _sindy_work_type(Θ, ẋ, γ, constraints)
    R = real(T)
    Θ_work = Matrix{T}(Θ)
    ẋ_work = Matrix{T}(ẋ)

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

        for _ in 1:n_loops
            smallinds = abs.(Ξ) .< λ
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

        if s_eff !== nothing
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
            for _ in 1:n_loops
                small = active .& (abs.(ã) .< λ)
                (!any(small) || all(iszero, view(ã, small))) && break
                active[small] .= false
                ã[small] .= zero(T)
                any(active) || break
                ã[active] .= _ridge_solve(Θ_work[:, active], b_j, γ, solver)
            end
            if s_eff !== nothing
                Ξ[:, j] .= ã ./ s_eff
            else
                Ξ[:, j] .= ã
            end
        else
            C_mat = Matrix{T}(c_j.C)
            d_vec = Vector{T}(c_j.d)
            active = _initial_constrained_active(col_norms, C_mat, n_cols)
            a = _solve_sindy_constrained_component(
                Θ_work, b_j, active, C_mat, d_vec, s_eff, γ, solver)
            for _ in 1:n_loops
                ã = s_eff !== nothing ? (s_eff .* a) : a
                active, needs_refit = _prune_constrained_support(
                    active, ã, C_mat, d_vec, λ)
                needs_refit || break
                a = _solve_sindy_constrained_component(
                    Θ_work, b_j, active, C_mat, d_vec, s_eff, γ, solver)
            end
            Ξ[:, j] .= a
        end
    end

    return Ξ
end

"""
    sparsify(method::SINDy, Θ, ẋ, solver; constraints = nothing)

Sequentially thresholded least squares (or STRidge when `ridge_penalty(method) > 0`), with
optional column normalisation and linear equality constraints `constraints`.

Returns the coefficient matrix `Ξ` with `size(Ξ) == (size(Θ, 2), size(ẋ, 1))`.
"""
function sparsify(method::SINDy, Θ, ẋ, solver; constraints = nothing)
    Base.require_one_based_indexing(Θ, ẋ)
    size(Θ, 1) == size(ẋ, 2) || throw(DimensionMismatch(
        "Θ has $(size(Θ, 1)) rows, but ẋ has $(size(ẋ, 2)) columns"))
    _validate_sindy_constraints(constraints, size(Θ, 2), size(ẋ, 1))
    return _linear_sparsify(Θ, ẋ, sparsity_threshold(method), nloops(method),
        normalize_columns(method), ridge_penalty(method), solver, constraints)
end

# ─────────────────────────────────────────────────────────────────────────────────────────────
# Parametric `Chain` / `NestedSymbolicChain` helpers (shared with Weak and Hamiltonian SINDy)
# ─────────────────────────────────────────────────────────────────────────────────────────────

_is_parametric_chain(b) = b isa Chain && parameterlength(b) > 0
_is_linear_only_solver(s) = s isa Union{JuliaLeastSquare, LinearLeastSquaresSolver}

function _validate_solver_arg(solver)
    (solver === nothing || solver isa AbstractSolver) || throw(ArgumentError(
        "solver must be nothing or an AbstractSolver, got $(typeof(solver))"))
    return solver
end

function _prepare_parametric_initial_params(
        chain::Chain, ::Type{T}, initial_params, rng::Random.AbstractRNG) where {T}
    n_p = parameterlength(chain)
    ps_template = initialparameters(rng, GlorotUniform(), chain, CPU(), T)
    θ_default, layout = flatten(T, ps_template)
    part = parameter_partition(chain, ps_template)

    θ_init = if initial_params === nothing
        θ_default
    elseif initial_params isa NetworkParameters
        θ_raw, _ = flatten(initial_params)
        length(θ_raw) == n_p || throw(DimensionMismatch(
            "initial_params has length $(length(θ_raw)), expected $n_p"))
        all(isfinite, θ_raw) || throw(ArgumentError(
            "initial_params contains non-finite values"))
        if !(T <: Complex) && any(x -> x isa Complex, θ_raw)
            throw(ArgumentError(
                "initial_params contains complex values for a real-valued ($T) problem"))
        end
        θ_buf = Vector{T}(undef, n_p)
        flatten!(θ_buf, initial_params, layout)
        all(isfinite, θ_buf) || throw(ArgumentError(
            "initial_params overflows to non-finite values when converted to $T"))
        θ_buf
    elseif initial_params isa AbstractVector
        Base.require_one_based_indexing(initial_params)
        length(initial_params) == n_p || throw(DimensionMismatch(
            "initial_params has length $(length(initial_params)), expected $n_p"))
        all(x -> x isa Number && isfinite(x), initial_params) || throw(ArgumentError(
            "initial_params contains non-finite values"))
        if !(T <: Complex) && any(x -> x isa Complex, initial_params)
            throw(ArgumentError(
                "initial_params contains complex values for a real-valued ($T) problem"))
        end
        θ_buf = Vector{T}(initial_params)
        all(isfinite, θ_buf) || throw(ArgumentError(
            "initial_params overflows to non-finite values when converted to $T"))
        θ_buf
    else
        throw(ArgumentError(
            "initial_params must be nothing, a NetworkParameters, or an AbstractVector, " *
            "got $(typeof(initial_params))"))
    end
    return (θ_init, layout, part)
end

function _resolve_parametric_solver(
        solver, has_nonlinear::Bool, constraints, use_normalize::Bool = false;
        default_linear_solver = JuliaLeastSquare())
    _validate_solver_arg(solver)
    eff_solver = if solver === nothing
        has_nonlinear ? NonlinearLeastSquaresSolver() : default_linear_solver
    else
        solver
    end
    if has_nonlinear
        _is_linear_only_solver(eff_solver) && throw(ArgumentError(
            "parametric Chain with nonlinear parameters requires a nonlinear solver, " *
            "got $(typeof(eff_solver))"))
        constraints !== nothing && throw(ArgumentError(
            "constraints are not supported for parametric Chain with nonlinear parameters"))
        use_normalize && throw(ArgumentError(
            "normalize_columns = true is not supported for parametric Chain with nonlinear parameters"))
    end
    return eff_solver
end

function _scatter_parametric_sub(
        θ_sub::AbstractVector{ET}, n_total::Int,
        nl_range::UnitRange{Int}, active_lin_indices::Vector{Int}) where {ET}
    θ_full = zeros(ET, n_total)
    n_nl = length(nl_range)
    @inbounds for i in 1:n_nl
        θ_full[nl_range[i]] = θ_sub[i]
    end
    @inbounds for (k, idx) in enumerate(active_lin_indices)
        θ_full[idx] = θ_sub[n_nl + k]
    end
    return θ_full
end

function _solve_parametric_step(
        prob, x₀::Vector{T}, solver, data_scale::R) where {T, R}
    if solver isa NonlinearLeastSquaresSolver
        x_sol, status = solve(prob, x₀, solver.method, nothing; options = solver.options)
        if solver.check_convergence && status.code != SUCCESS
            floor_tol = R(64) * eps(R) * data_scale
            accepted_floor = status.code == STALLED && all(isfinite, x_sol) &&
                             isfinite(data_scale) && data_scale ≥ zero(R) &&
                             isfinite(floor_tol) &&
                             isfinite(status.fnorm) && status.fnorm ≤ floor_tol
            accepted_floor ||
                error("NonlinearLeastSquaresSolver did not converge: " *
                      "code = $(status.code), iterations = $(status.iterations), " *
                      "fnorm = $(status.fnorm)")
        end
        return x_sol
    end
    return solve(prob, x₀, solver)
end

function _solve_parametric_nonlinear(
        eval_residual!::F, m::Int, θ_init::Vector{T}, part,
        λ, n_loops::Int, γ, solver; use_vp::Bool = true,
        data_scale::Real = one(real(T))) where {F, T}
    R = real(T)
    scale_R = R(data_scale)
    n_total = length(θ_init)
    nl_range = part.nonlinear
    lin_range = part.linear
    n_nl = length(nl_range)
    γ_R = R(γ)
    sγ = iszero(γ_R) ? zero(R) : sqrt(γ_R)

    # Case C: purely nonlinear parameters (empty linear partition) — never call VariableProjection.
    if isempty(lin_range)
        out_len = iszero(γ_R) ? m : m + n_total
        function res_c!(r, θ, _)
            eval_residual!(r, θ)
            if !iszero(γ_R)
                @inbounds for i in 1:n_total
                    r[m + i] = sγ * θ[i]
                end
            end
            return r
        end
        return _solve_parametric_step(
            LeastSquaresProblem(res_c!, out_len), θ_init, solver, scale_R)
    end

    # Case A: both nonlinear and linear partitions are non-empty.
    active_lin = collect(Int, lin_range)
    θ_cur = copy(θ_init)

    function solve_active(cur_θ::Vector{T}, act_lin::Vector{Int})
        n_act = length(act_lin)
        out_len = iszero(γ_R) ? m : m + n_act
        function res_a!(r, θ_sub, _)
            θ_full = _scatter_parametric_sub(θ_sub, n_total, nl_range, act_lin)
            eval_residual!(r, θ_full)
            if !iszero(γ_R)
                @inbounds for k in 1:n_act
                    r[m + k] = sγ * θ_sub[n_nl + k]
                end
            end
            return r
        end
        θ_sub_0 = Vector{T}(undef, n_nl + n_act)
        @inbounds for i in 1:n_nl
            θ_sub_0[i] = cur_θ[nl_range[i]]
        end
        @inbounds for (k, idx) in enumerate(act_lin)
            θ_sub_0[n_nl + k] = cur_θ[idx]
        end
        ls_prob = LeastSquaresProblem(res_a!, out_len)
        θ_sub_sol = if use_vp
            inner_idx = (n_nl + 1):(n_nl + n_act)
            outer_idx = 1:n_nl
            vp_prob = VariableProjection(ls_prob, inner_idx;
                outer = outer_idx, linsolve = SVDFactorization(),
                jacobian_mode = :kaufman, linear_inner = true)
            _solve_parametric_step(vp_prob, θ_sub_0, solver, scale_R)
        else
            _solve_parametric_step(ls_prob, θ_sub_0, solver, scale_R)
        end
        return _scatter_parametric_sub(θ_sub_sol, n_total, nl_range, act_lin)
    end

    θ_cur = solve_active(θ_cur, active_lin)

    for _ in 1:n_loops
        keep = Int[]
        any_dropped = false
        all_dropped_zero = true
        for idx in active_lin
            if abs(θ_cur[idx]) < λ
                any_dropped = true
                iszero(θ_cur[idx]) || (all_dropped_zero = false)
                θ_cur[idx] = zero(T)
            else
                push!(keep, idx)
            end
        end
        (!any_dropped || all_dropped_zero) && break
        active_lin = keep
        isempty(active_lin) && break
        θ_cur = solve_active(θ_cur, active_lin)
    end

    return θ_cur
end

function _sindy_parametric_design_matrix(
        chain::Chain, layout, X_mat::Matrix{T}, n_p::Int) where {T}
    d, N = size(X_mat)
    Θ = Matrix{T}(undef, d * N, n_p)
    e_k = zeros(T, n_p)
    for k in 1:n_p
        e_k[k] = one(T)
        ps_k = unflatten(layout, e_k)
        offset = 0
        for j in 1:N
            yj = chain(view(X_mat, :, j), ps_k)
            @inbounds for i in 1:d
                Θ[offset + i, k] = T(yj[i])
            end
            offset += d
        end
        e_k[k] = zero(T)
    end
    return Θ
end

function _identify_parametric_sindy(
        problem::SINDyData, method::SINDy, solver, constraints, initial_params, rng)
    chain = method.basis::Chain
    d = statedimension(problem)
    input_dimension(chain) == d || throw(DimensionMismatch(
        "parametric Chain expects input dimension $(input_dimension(chain)), got $d"))
    output_dimension(chain) == d || throw(DimensionMismatch(
        "parametric Chain for SINDy expects output dimension $d, got $(output_dimension(chain))"))

    T = _concrete_numeric_float_type(
        promote_type(_data_eltype(problem.x), _data_eltype(problem.ẋ)))
    X_mat = _as_typed_matrix(problem.x, T)
    dX_mat = _as_typed_matrix(problem.ẋ, T)
    all(isfinite, X_mat) ||
        throw(ArgumentError("state data x contains non-finite values"))
    all(isfinite, dX_mat) ||
        throw(ArgumentError("derivative data ẋ contains non-finite values"))

    θ_init, layout, part = _prepare_parametric_initial_params(
        chain, T, initial_params, rng)
    has_nonlinear = !isempty(part.nonlinear)
    eff_solver = _resolve_parametric_solver(
        solver, has_nonlinear, constraints, normalize_columns(method))

    if !has_nonlinear
        # Case B: purely linear parameters — solve via linear design matrix without VariableProjection.
        n_p = length(θ_init)
        if constraints !== nothing
            constraints isa LinearConstraints || throw(ArgumentError(
                "constraints must be nothing or a LinearConstraints for parametric Chain, " *
                "got $(typeof(constraints))"))
            size(constraints.C, 2) == n_p || throw(DimensionMismatch(
                "LinearConstraints has $(size(constraints.C, 2)) columns, expected $n_p"))
        end
        Θ_lin = _sindy_parametric_design_matrix(chain, layout, X_mat, n_p)
        all(isfinite, Θ_lin) || throw(ArgumentError(
            "parametric Chain design matrix contains non-finite values"))
        b_lin = vec(dX_mat)
        θ_sol = vec(_linear_sparsify(Θ_lin, reshape(b_lin, 1, :),
            sparsity_threshold(method), nloops(method), normalize_columns(method),
            ridge_penalty(method), eff_solver, constraints))
        return SINDyResult(method, θ_sol)
    end

    N = size(X_mat, 2)
    m = d * N
    function eval_res!(r, θ)
        ps = unflatten(layout, θ)
        offset = 0
        for j in 1:N
            yj = chain(view(X_mat, :, j), ps)
            @inbounds for i in 1:d
                r[offset + i] = yj[i] - dX_mat[i, j]
            end
            offset += d
        end
        return r
    end

    θ_sol = _solve_parametric_nonlinear(eval_res!, m, θ_init, part,
        sparsity_threshold(method), nloops(method), ridge_penalty(method), eff_solver;
        use_vp = true, data_scale = LinearAlgebra.norm(dX_mat))
    return SINDyResult(method, θ_sol)
end

function identify(problem::SINDyData, method::SINDy;
        solver = nothing, constraints = nothing,
        initial_params = nothing, rng::Random.AbstractRNG = Random.Xoshiro(0))
    if _is_parametric_chain(method.basis)
        return _identify_parametric_sindy(
            problem, method, solver, constraints, initial_params, rng)
    end
    initial_params === nothing || throw(ArgumentError(
        "initial_params is only supported for parametric Chain bases"))
    _validate_solver_arg(solver)
    eff_solver = something(solver, JuliaLeastSquare())

    # Evaluate the library of candidate functions on the training data.
    Θ = evaluate(problem.x, method.basis)

    # `sparsify` indexes the derivatives as a matrix, one column per snapshot. `SINDyData`
    # also accepts a vector of state vectors, which is the shape `SINDyData(solution)` builds.
    Ξ = sparsify(method, Θ, _as_matrix_of_states(problem.ẋ), eff_solver; constraints)

    SINDyResult(method, Ξ)
end

# ─────────────────────────────────────────────────────────────────────────────────────────────
# `symbolic_chain` and `GeometricBase.equations` for SINDy
# ─────────────────────────────────────────────────────────────────────────────────────────────

"""
    symbolic_chain(result::SINDyResult)

Return `(chain, ps)` representing the identified model as an `AbstractNeuralNetworks.Chain`
and `NeuralNetworkParameters.NetworkParameters`.

For an [`AbstractBasis`](@ref) or parameterless `Chain`, `chain` is a `NestedSymbolicChain`
ending in `MaskedAffine(support; use_bias = false)` with `parameterlength(chain) == nterms(result)`
and `ps` holding the active nonzero weights in column-major `findall(support)` order. For a
parametric `Chain`, returns `(basis(result), ps)` with the fitted unflattened parameters.
"""
function symbolic_chain(result::SINDyResult)
    b = basis(result)
    if b isa Chain && parameterlength(b) > 0
        θ = parameters(result)
        θ isa AbstractVector || throw(ArgumentError(
            "symbolic_chain for a parametric Chain requires a coefficient vector, " *
            "got $(typeof(θ))"))
        Base.require_one_based_indexing(θ)
        n_p = parameterlength(b)
        length(θ) == n_p || throw(DimensionMismatch(
            "coefficients has length $(length(θ)), expected $n_p"))
        T_el = _element_type(θ)
        T_tmpl = (T_el !== Union{} && isconcretetype(T_el) && T_el <: Number) ?
                 real(float(T_el)) : Float64
        ps_template = initialparameters(
            Random.Xoshiro(0), GlorotUniform(), b, CPU(), T_tmpl)
        _, layout = flatten(T_tmpl, ps_template)
        return (b, unflatten(layout, θ))
    end

    Ξ = parameters(result)
    Ξ isa AbstractMatrix || throw(ArgumentError(
        "symbolic_chain requires a coefficient matrix, got $(typeof(Ξ))"))
    Base.require_one_based_indexing(Ξ)
    n_terms, d = size(Ξ)
    n_terms ≥ 1 || throw(ArgumentError(
        "symbolic_chain requires a basis with at least one term, got 0 terms"))
    d ≥ 1 || throw(ArgumentError(
        "symbolic_chain requires at least 1 state dimension, got $d"))

    feat_layers = if b isa AbstractBasis
        expected = nterms(b, d)
        n_terms == expected || throw(DimensionMismatch(
            "coefficients has $n_terms rows, expected $expected for basis with state dimension $d"))
        _as_feature_layers(_basis_to_layer(b, d))
    else
        _validate_parameterless_chain(b, "symbolic_chain")
        d_in = input_dimension(b)
        d_in == d || throw(DimensionMismatch(
            "Chain expects input dimension $d_in, got $d"))
        d_out = output_dimension(b)
        n_terms == d_out || throw(DimensionMismatch(
            "coefficients has $n_terms rows, expected $d_out for Chain"))
        _as_feature_layers(b)
    end

    support = BitMatrix(transpose(.!iszero.(Ξ)))
    readout = MaskedAffine(support; use_bias = false)
    chain = NestedSymbolicChain(feat_layers..., readout)

    T = eltype(Ξ)
    entries = findall(support)
    w = T[Ξ[I[2], I[1]] for I in entries]
    feat_ps = map(
        l -> initialparameters(Random.Xoshiro(0), GlorotUniform(), l, CPU(), T),
        feat_layers)
    n_layers = length(feat_layers) + 1
    layer_keys = ntuple(i -> Symbol("L", i), n_layers)
    ps = NetworkParameters(NamedTuple{layer_keys}((feat_ps..., (w = w,))))
    return (chain, ps)
end

# Private branch-free complex symbolic wrapper for evaluating parametric `Chain` layers with
# complex parameters when `Base` elementary functions on `Complex{Num}` hit boolean guards.
struct _SymbolicComplex <: Number
    re::Num
    im::Num
end
_SymbolicComplex(x::Real) = _SymbolicComplex(Num(x), Num(0))
_SymbolicComplex(x::Num) = _SymbolicComplex(x, Num(0))
_SymbolicComplex(z::Complex) = _SymbolicComplex(Num(real(z)), Num(imag(z)))
_SymbolicComplex(z::_SymbolicComplex) = z

Base.real(z::_SymbolicComplex) = z.re
Base.imag(z::_SymbolicComplex) = z.im
Base.conj(z::_SymbolicComplex) = _SymbolicComplex(z.re, -z.im)
Base.abs2(z::_SymbolicComplex) = z.re^2 + z.im^2
Base.abs(z::_SymbolicComplex) = hypot(z.re, z.im)
Base.angle(z::_SymbolicComplex) = atan(z.im, z.re)
Base.zero(::Type{_SymbolicComplex}) = _SymbolicComplex(Num(0), Num(0))
Base.one(::Type{_SymbolicComplex}) = _SymbolicComplex(Num(1), Num(0))
Base.zero(::_SymbolicComplex) = zero(_SymbolicComplex)
Base.one(::_SymbolicComplex) = one(_SymbolicComplex)
Base.promote_rule(::Type{_SymbolicComplex}, ::Type{<:Number}) = _SymbolicComplex
Base.promote_rule(::Type{_SymbolicComplex}, ::Type{Num}) = _SymbolicComplex
Base.convert(::Type{_SymbolicComplex}, x::Number) = _SymbolicComplex(x)
Base.convert(::Type{_SymbolicComplex}, z::_SymbolicComplex) = z

Base.:+(a::_SymbolicComplex) = a
Base.:-(a::_SymbolicComplex) = _SymbolicComplex(-a.re, -a.im)
function Base.:+(a::_SymbolicComplex, b::_SymbolicComplex)
    _SymbolicComplex(a.re + b.re, a.im + b.im)
end
function Base.:-(a::_SymbolicComplex, b::_SymbolicComplex)
    _SymbolicComplex(a.re - b.re, a.im - b.im)
end
function Base.:*(a::_SymbolicComplex, b::_SymbolicComplex)
    return _SymbolicComplex(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
end
function Base.:/(a::_SymbolicComplex, b::_SymbolicComplex)
    use_re = abs(b.re) >= abs(b.im)
    br_safe = ifelse(use_re, ifelse(b.re == 0, Num(1), b.re), Num(1))
    bi_safe = ifelse(use_re, Num(1), ifelse(b.im == 0, Num(1), b.im))
    r = ifelse(use_re, b.im / br_safe, b.re / bi_safe)
    d = ifelse(use_re, b.re + b.im * r, b.im + b.re * r)
    return _SymbolicComplex(
        ifelse(use_re, a.re + a.im * r, a.re * r + a.im) / d,
        ifelse(use_re, a.im - a.re * r, a.im * r - a.re) / d)
end
Base.:\(a::_SymbolicComplex, b::_SymbolicComplex) = b / a
function Base.inv(z::_SymbolicComplex)
    use_re = abs(z.re) >= abs(z.im)
    zr_safe = ifelse(use_re, ifelse(z.re == 0, Num(1), z.re), Num(1))
    zi_safe = ifelse(use_re, Num(1), ifelse(z.im == 0, Num(1), z.im))
    r = ifelse(use_re, z.im / zr_safe, z.re / zi_safe)
    d = ifelse(use_re, z.re + z.im * r, z.im + z.re * r)
    return _SymbolicComplex(
        ifelse(use_re, Num(1), r) / d, ifelse(use_re, -r, Num(-1)) / d)
end
function _sym_pow_pos(z::_SymbolicComplex, n::Integer)
    res = one(z)
    base = z
    k = n
    while k > 0
        isodd(k) && (res = res * base)
        k >>= 1
        k > 0 && (base = base * base)
    end
    return res
end
function Base.:^(z::_SymbolicComplex, n::Integer)
    n == 0 && return one(z)
    n < 0 && return _sym_pow_pos(inv(z), -Int128(n))
    return _sym_pow_pos(z, n)
end
Base.:^(z::_SymbolicComplex, p::Real) = exp(p * log(z))
Base.:^(z::_SymbolicComplex, p::Rational) = exp(p * log(z))
Base.:^(z::_SymbolicComplex, p::_SymbolicComplex) = exp(p * log(z))

function Base.exp(z::_SymbolicComplex)
    e = exp(z.re)
    return _SymbolicComplex(e * cos(z.im), e * sin(z.im))
end
function Base.exp2(z::_SymbolicComplex)
    e = exp2(z.re)
    t = z.im * log(2)
    return _SymbolicComplex(e * cos(t), e * sin(t))
end
function Base.exp10(z::_SymbolicComplex)
    e = exp10(z.re)
    t = z.im * log(10)
    return _SymbolicComplex(e * cos(t), e * sin(t))
end
Base.expm1(z::_SymbolicComplex) = exp(z) - one(z)
function Base.cis(z::_SymbolicComplex)
    v = exp(-z.im)
    return _SymbolicComplex(v * cos(z.re), v * sin(z.re))
end
function Base.cispi(z::_SymbolicComplex)
    v = exp(-π * z.im)
    return _SymbolicComplex(v * cospi(z.re), v * sinpi(z.re))
end
Base.log(z::_SymbolicComplex) = _SymbolicComplex(log(abs(z)), angle(z))
Base.log1p(z::_SymbolicComplex) = log(one(z) + z)
function Base.sin(z::_SymbolicComplex)
    return _SymbolicComplex(sin(z.re) * cosh(z.im), cos(z.re) * sinh(z.im))
end
function Base.cos(z::_SymbolicComplex)
    return _SymbolicComplex(cos(z.re) * cosh(z.im), -sin(z.re) * sinh(z.im))
end
function Base.tan(z::_SymbolicComplex)
    sx, cx, thy = sin(z.re), cos(z.re), tanh(z.im)
    d = cx^2 + (sx * thy)^2
    return _SymbolicComplex(sx * cx * (1 - thy^2) / d, thy / d)
end
function Base.sinpi(z::_SymbolicComplex)
    return _SymbolicComplex(sinpi(z.re) * cosh(π * z.im), cospi(z.re) * sinh(π * z.im))
end
function Base.cospi(z::_SymbolicComplex)
    return _SymbolicComplex(cospi(z.re) * cosh(π * z.im), -sinpi(z.re) * sinh(π * z.im))
end
function Base.sinc(z::_SymbolicComplex)
    is_zero = (z.re == 0) & (z.im == 0)
    z_safe = _SymbolicComplex(
        ifelse(is_zero, Num(1), z.re), ifelse(is_zero, Num(0), z.im))
    q = sinpi(z) / _SymbolicComplex(π * z_safe.re, π * z_safe.im)
    return _SymbolicComplex(ifelse(is_zero, Num(1), q.re), ifelse(is_zero, Num(0), q.im))
end
function Base.sinh(z::_SymbolicComplex)
    return _SymbolicComplex(sinh(z.re) * cos(z.im), cosh(z.re) * sin(z.im))
end
function Base.cosh(z::_SymbolicComplex)
    return _SymbolicComplex(cosh(z.re) * cos(z.im), sinh(z.re) * sin(z.im))
end
function Base.tanh(z::_SymbolicComplex)
    thx, sy, cy = tanh(z.re), sin(z.im), cos(z.im)
    d = cy^2 + (thx * sy)^2
    return _SymbolicComplex(thx / d, sy * cy * (1 - thx^2) / d)
end
function Base.sqrt(z::_SymbolicComplex)
    r = abs(z)
    w = sqrt(r / 2 + abs(z.re) / 2)
    w_safe = ifelse(w == 0, Num(1), w)
    q = ifelse(w == 0, Num(0), z.im / (2 * w_safe))
    re_part = ifelse(z.re >= 0, w, abs(q))
    im_part = ifelse(z.re >= 0, q, ifelse(z.im >= 0, w, -w))
    return _SymbolicComplex(re_part, im_part)
end

function _sindy_equations(b::Union{AbstractBasis, Chain}, coefficients::AbstractArray)
    Base.require_one_based_indexing(coefficients)
    T_coeff = _element_type(coefficients)
    ET_sym = (eltype(coefficients) <: Complex ||
              (T_coeff !== Union{} && T_coeff <: Complex) ||
              (!isconcretetype(eltype(coefficients)) &&
               any(x -> x isa Complex, coefficients))) ? Complex{Num} : Num
    if b isa Chain && parameterlength(b) > 0
        coefficients isa AbstractVector || throw(ArgumentError(
            "equations for a parametric Chain requires a coefficient vector, " *
            "got $(typeof(coefficients))"))
        n_p = parameterlength(b)
        length(coefficients) == n_p || throw(DimensionMismatch(
            "coefficients has length $(length(coefficients)), expected $n_p"))
        d = input_dimension(b)
        z = _symbolic_state(d)
        T_tmpl = (T_coeff !== Union{} && isconcretetype(T_coeff) && T_coeff <: Number) ?
                 real(float(T_coeff)) : Float64
        ps_template = initialparameters(
            Random.Xoshiro(0), GlorotUniform(), b, CPU(), T_tmpl)
        _, layout = flatten(T_tmpl, ps_template)
        part = parameter_partition(b, ps_template)
        if ET_sym === Complex{Num}
            θ_sym = Vector{_SymbolicComplex}(undef, n_p)
            for k in 1:n_p
                c = coefficients[k]
                θ_sym[k] = (k in part.linear && iszero(c)) ? zero(_SymbolicComplex) :
                           _SymbolicComplex(c)
            end
            ps_sym = unflatten(layout, θ_sym)
            raw = b(collect(z), ps_sym)
            return Complex{Num}[Complex{Num}(real(v), imag(v)) for v in raw]
        end
        θ_sym = Vector{ET_sym}(undef, n_p)
        for k in 1:n_p
            c = coefficients[k]
            θ_sym[k] = (k in part.linear && iszero(c)) ? zero(ET_sym) : convert(ET_sym, c)
        end
        ps_sym = unflatten(layout, θ_sym)
        return ET_sym.(b(collect(z), ps_sym))
    end

    coefficients isa AbstractMatrix || throw(ArgumentError(
        "equations requires a coefficient matrix, got $(typeof(coefficients))"))
    n_terms, d = size(coefficients)
    z = _symbolic_state(d)
    φ = basis_functions(b, z)
    n_terms == length(φ) || throw(DimensionMismatch(
        "coefficients has $n_terms rows, expected $(length(φ)) for basis with state dimension $d"))
    eqs = Vector{ET_sym}(undef, d)
    for j in 1:d
        terms = ET_sym[]
        for k in 1:n_terms
            c = coefficients[k, j]
            iszero(c) || push!(terms, c * φ[k])
        end
        eqs[j] = isempty(terms) ? zero(ET_sym) : convert(ET_sym, sum(terms))
    end
    return eqs
end

function GeometricBase.equations(result::SINDyResult)
    _sindy_equations(
        basis(result), result.coefficients)
end

# ─────────────────────────────────────────────────────────────────────────────────────────────
# Zero-allocation compiled `SINDyVectorField`
# ─────────────────────────────────────────────────────────────────────────────────────────────

struct _ZeroVectorField end
function (::_ZeroVectorField)(dy, z, c)
    fill!(dy, zero(eltype(dy)))
    return dy
end

function _compile_sindy_vectorfield(
        b::Union{AbstractBasis, Chain}, coefficients::AbstractMatrix{DT}) where {DT}
    Base.require_one_based_indexing(coefficients)
    n_terms, d = size(coefficients)
    d ≥ 1 || throw(ArgumentError(
        "SINDyVectorField requires at least 1 state dimension, got $d"))
    expected = nterms(b, d)
    n_terms == expected || throw(DimensionMismatch(
        "coefficients has $n_terms rows, expected $expected for basis with state dimension $d"))

    active_indices = findall(!iszero, coefficients)
    if isempty(active_indices)
        return (_ZeroVectorField(), DT[], d)
    end

    z_sym = _symbolic_state(d)
    φ = basis_functions(b, z_sym)
    n_active = length(active_indices)
    c_vec = Symbolics.variables(:c, 1:n_active)
    active_coeffs = DT[coefficients[I] for I in active_indices]

    col_terms = [Num[] for _ in 1:d]
    for (idx, I) in enumerate(active_indices)
        push!(col_terms[I[2]], c_vec[idx] * φ[I[1]])
    end
    dy_expr = [isempty(col_terms[j]) ? Num(0) : Num(sum(col_terms[j])) for j in 1:d]
    f! = @RuntimeGeneratedFunction(build_function(dy_expr, collect(z_sym), c_vec)[2])
    return (f!, active_coeffs, d)
end

function _compile_sindy_vectorfield(
        chain::Chain, coefficients::AbstractVector{DT}) where {DT}
    Base.require_one_based_indexing(coefficients)
    _validate_nonempty_chain(chain)
    n_p = parameterlength(chain)
    n_p > 0 || throw(ArgumentError(
        "SINDyVectorField with a vector of coefficients requires a parametric Chain " *
        "(parameterlength > 0); pass a coefficient matrix for a parameterless Chain"))
    length(coefficients) == n_p || throw(DimensionMismatch(
        "coefficients has length $(length(coefficients)), expected $n_p"))
    d = input_dimension(chain)
    output_dimension(chain) == d || throw(DimensionMismatch(
        "SINDyVectorField expects output dimension $d, got $(output_dimension(chain))"))

    ps_template = initialparameters(
        Random.Xoshiro(0), GlorotUniform(), chain, CPU(), real(float(DT)))
    _, layout = flatten(real(float(DT)), ps_template)
    part = parameter_partition(chain, ps_template)

    active_indices = Int[]
    for k in 1:n_p
        if !(k in part.linear) || !iszero(coefficients[k])
            push!(active_indices, k)
        end
    end
    if !isempty(part.linear) && all(k -> iszero(coefficients[k]), part.linear)
        return (_ZeroVectorField(), DT[], d)
    end

    z_sym = _symbolic_state(d)
    n_active = length(active_indices)
    c_vec = Symbolics.variables(:c, 1:n_active)
    active_coeffs = DT[coefficients[k] for k in active_indices]

    θ_sym = fill(Num(0), n_p)
    for (idx, k) in enumerate(active_indices)
        θ_sym[k] = c_vec[idx]
    end
    ps_sym = unflatten(layout, θ_sym)
    dy_expr = Num.(chain(collect(z_sym), ps_sym))
    if all(e -> isequal(e, Num(0)), dy_expr)
        return (_ZeroVectorField(), DT[], d)
    end
    f! = @RuntimeGeneratedFunction(build_function(dy_expr, collect(z_sym), c_vec)[2])
    return (f!, active_coeffs, d)
end

function _validate_sindy_vf_state(dy, y, statedim::Int)
    Base.require_one_based_indexing(dy, y)
    length(y) == statedim || throw(DimensionMismatch(
        "SINDyVectorField expects state vector y of length $statedim, got $(length(y))"))
    length(dy) == statedim || throw(DimensionMismatch(
        "SINDyVectorField expects output vector dy of length $statedim, got $(length(dy))"))
    return nothing
end

"""
    SINDyVectorField(result)

The identified vector field, compiled over its active nonzero terms into an in-place
evaluator callable as `vf(dy, y)` and in the `GeometricEquations` convention
`vf(dy, t, y, params)`.

Stores a defensive copy of `coefficients`. Disjoint `(dy, y)` calls allocate `0 B`; when `dy`
and `y` alias or overlap in memory, `y` is copied before evaluating so `dy` is never corrupted.
"""
struct SINDyVectorField{
    DT, BT <: Union{AbstractBasis, Chain}, CT <: AbstractArray{DT}, FT} <:
       VectorField
    basis::BT
    coefficients::CT
    statedim::Int
    f!::FT
    active_coeffs::Vector{DT}

    function SINDyVectorField(basis::BT,
            coefficients::CT) where {
            DT, BT <: Union{AbstractBasis, Chain}, CT <: AbstractArray{DT}}
        basis isa Chain && _validate_nonempty_chain(basis)
        coeffs_copy = copy(coefficients)
        f!, active_coeffs, d = _compile_sindy_vectorfield(basis, coeffs_copy)
        new{DT, BT, typeof(coeffs_copy), typeof(f!)}(
            basis, coeffs_copy, d, f!, active_coeffs)
    end
end

SINDyVectorField(result::SINDyResult) = SINDyVectorField(basis(result), result.coefficients)

GeometricBase.equations(vf::SINDyVectorField) = _sindy_equations(vf.basis, vf.coefficients)

@inline _unwrap_state(x) = (x, Val(:same))
@inline _unwrap_state(x::Array) = (x, Val(:same))
@inline _mark_unwrapped(r::Tuple{Any, Val{:same}}) = (first(r), Val(:exact))
@inline _mark_unwrapped(r::Tuple{Any, Union{Val{:exact}, Val{:coarse}}}) = r
@inline _unwrap_state(x::GeometricBase.StateVariable) = _mark_unwrapped(_unwrap_state(parent(x)))
@inline _unwrap_subarray(x::SubArray, ::Tuple{Any, Val{:same}}) = (x, Val(:same))
@inline function _unwrap_subarray(x::SubArray, r::Tuple{Any, Val{:exact}})
    return (view(first(r), parentindices(x)...), Val(:exact))
end
@inline _unwrap_subarray(::SubArray, r::Tuple{Any, Val{:coarse}}) = r
@inline _unwrap_state(x::SubArray) = _unwrap_subarray(x, _unwrap_state(parent(x)))
@inline function _unwrap_wrapper(x, ::Tuple{Any, Val{:same}})
    return Base.mightalias(x, parent(x)) ? (x, Val(:same)) : (parent(x), Val(:coarse))
end
@inline function _unwrap_wrapper(_, r::Tuple{Any, Union{Val{:exact}, Val{:coarse}}})
    return (first(r), Val(:coarse))
end
@inline function _unwrap_state(x::AbstractArray)
    p = parent(x)
    p === x && return (x, Val(:same))
    return _unwrap_wrapper(x, _unwrap_state(p))
end

@inline function _arrays_might_alias(a, b)
    return Base.mightalias(first(_unwrap_state(a)), first(_unwrap_state(b)))
end

function (vf::SINDyVectorField)(dy, y)
    _validate_sindy_vf_state(dy, y, vf.statedim)
    if _arrays_might_alias(dy, y)
        vf.f!(dy, collect(y), vf.active_coeffs)
    else
        vf.f!(dy, y, vf.active_coeffs)
    end
    return dy
end

# GeometricEquations calls a vector field as `v(v, t, q, params)`. That is the only calling
# convention supported: the SciML `f(du, u, p, t)` order is deliberately not provided, since
# accepting both makes a transposed call silently do the wrong thing rather than error.
(vf::SINDyVectorField)(dy, t::Number, y::AbstractVector, params) = vf(dy, y)
