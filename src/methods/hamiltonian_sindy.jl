
"""
    HamiltonianSINDy(basis; λ = 0.05, integrator_timestep = 0.01, nloops = 10,
                     picard_iterations = 4, normalize_columns = false, γ = zero(λ))
    HamiltonianSINDy(; polyorder = 3, trigonometric = 0, kwargs...)

Sparse identification of a *Hamiltonian* system (Khan 2023) with optional column normalisation
and STRidge ℓ² regularisation.

A scalar Hamiltonian is parametrised over a library of candidate functions,
`H(z; a) = Σₖ aₖ φₖ(z)`, and the vector field is obtained as `ż = J ∇H(z)`. The identified dynamics
is therefore Hamiltonian **by construction** rather than by penalty: every candidate the fit
considers is a symplectic gradient field, whatever the coefficients happen to be.

The coefficients are fitted by matching the flow map — minimising `Σⱼ ‖Φ_Δt(zⱼ; a) − zⱼ₊₁‖²` where
`Φ_Δt` is an implicit-midpoint step. When `normalize_columns = true`, coefficients are scaled by
the Euclidean norms of the symplectic-gradient columns `[J∇φₖ(z₁); …; J∇φₖ(zₙ)]` during
regression and thresholding, then un-rescaled back to physical coordinates. When `γ > 0`, the
nonlinear residual is augmented with `√γ` times the active free parameters.

Apply it to a [`TrajectoryData`](@ref) problem with [`identify`](@ref), optionally passing
structural equality constraints via `constraints::LinearConstraints`. The states of a
`TrajectoryData` are taken to be canonical `(q, p)`, in that order, and its `Δt` must be
`integrator_timestep` to `√eps`; any other step raises an `ArgumentError`.

The basis may be given directly, which is what the systems the thesis treats require — a Toda
lattice needs `exp` of a *difference* of positions, a point vortex `log` of one:

```julia
HamiltonianSINDy(hamiltonian_basis(polyorder = 2) ⊕
                 ExponentialBasis(Differences(1:4; consecutive = true); rates = (-1.0,)))
```

The keyword form `HamiltonianSINDy(; polyorder, trigonometric)` builds the polynomial and
trigonometric library and is equivalent to passing [`hamiltonian_basis`](@ref).

!!! note "Matching the vector field is cheaper when `ż` is available"
    `J∇H` is *linear* in `a`, so fitting against measured derivatives is an ordinary linear sparse
    regression with no optimiser at all. That formulation is not implemented yet.
"""
struct HamiltonianSINDy{T, BT <: AbstractBasis} <: SparsificationMethod
    basis::BT

    λ::T
    integrator_timestep::T

    nloops::Int
    picard_iterations::Int

    normalize_columns::Bool
    γ::T

    function HamiltonianSINDy(basis::BT;
            λ = DEFAULT_LAMBDA,
            integrator_timestep = DEFAULT_INTEGRATOR_TIMESTEP,
            nloops::Int = DEFAULT_NLOOPS,
            picard_iterations::Int = DEFAULT_PICARD_ITERATIONS,
            normalize_columns::Bool = false,
            γ = zero(λ)) where {BT <: AbstractBasis}
        (isfinite(λ) && λ ≥ 0) ||
            throw(ArgumentError("sparsity threshold λ must be finite and ≥ 0, got $λ"))
        (isfinite(integrator_timestep) && integrator_timestep > 0) ||
            throw(ArgumentError(
                "integrator_timestep must be finite and > 0, got $integrator_timestep"))
        (isfinite(γ) && γ ≥ 0) ||
            throw(ArgumentError("ridge penalty γ must be finite and ≥ 0, got $γ"))
        nloops ≥ 0 ||
            throw(ArgumentError("nloops must be ≥ 0, got $nloops"))
        picard_iterations ≥ 0 ||
            throw(ArgumentError("picard_iterations must be ≥ 0, got $picard_iterations"))
        T = promote_type(typeof(λ), typeof(integrator_timestep), typeof(γ))
        new{T, BT}(basis, convert(T, λ), convert(T, integrator_timestep), nloops,
            picard_iterations, normalize_columns, convert(T, γ))
    end
end

function HamiltonianSINDy(; polyorder::Int = 3, trigonometric::Int = 0, kwargs...)
    polyorder ≥ 0 || throw(ArgumentError("polyorder must be ≥ 0, got $polyorder"))
    trigonometric ≥ 0 ||
        throw(ArgumentError("trigonometric must be ≥ 0, got $trigonometric"))
    HamiltonianSINDy(hamiltonian_basis(; polyorder, trigonometric); kwargs...)
end

GeometricBase.name(::HamiltonianSINDy) = "HamiltonianSINDy"
function GeometricBase.description(::HamiltonianSINDy)
    "Sparse identification of a Hamiltonian, preserving the symplectic structure by construction"
end
function GeometricBase.reference(::HamiltonianSINDy)
    "N. B. Khan, Sparse Identification of Symplectic Hamiltonian Dynamics for Predictive " *
    "Modeling and Analysis, MSc thesis, TU München, 2023. mediaTUM 1747893"
end

# The identified model is J∇H for a scalar H, so it is symplectic and conserves H exactly,
# whatever the fitted coefficients turn out to be. This is the whole point of the method.
issymplectic(::HamiltonianSINDy) = true
isenergypreserving(::HamiltonianSINDy) = true
# The regression goes through an implicit-midpoint step, so it is not a direct solve.
isexplicit(::HamiltonianSINDy) = false
isimplicit(::HamiltonianSINDy) = true

"""
    HamiltonianSINDyResult

The outcome of [`identify`](@ref) with [`HamiltonianSINDy`](@ref).

Reach the coefficients with `parameters` and the compiled Hamiltonian and its symplectic
gradient with `functions`. Convert to a `GeometricEquations.HODEProblem` to integrate the
identified system with a symplectic integrator.
"""
struct HamiltonianSINDyResult{DT, CT <: AbstractVector{DT}, FT, MT <: HamiltonianSINDy}
    method::MT
    coefficients::CT
    hamiltonian::FT

    function HamiltonianSINDyResult(method::MT, coefficients::CT,
            hamiltonian::FT) where {
            DT, MT <: HamiltonianSINDy, CT <: AbstractVector{DT}, FT}
        new{DT, CT, FT, MT}(method, coefficients, hamiltonian)
    end
end

GeometricBase.parameters(result::HamiltonianSINDyResult) = result.coefficients
GeometricBase.functions(result::HamiltonianSINDyResult) = result.hamiltonian
GeometricBase.datatype(::HamiltonianSINDyResult{DT}) where {DT} = DT
method(result::HamiltonianSINDyResult) = result.method

"""
    degreesoffreedom(result)

The number of degrees of freedom `d`; the phase space has `2d` dimensions.
"""
degreesoffreedom(result::HamiltonianSINDyResult) = result.hamiltonian.d

"""
    nterms(result)

The number of Hamiltonian basis terms retained after sparsification.
"""
nterms(result::HamiltonianSINDyResult) = count(!iszero, result.coefficients)

function Base.show(io::IO, result::HamiltonianSINDyResult)
    print(io, "Hamiltonian SINDy result: ", nterms(result), " of ",
        length(result.coefficients), " coefficients retained, ",
        degreesoffreedom(result), " degrees of freedom")
end

function _states_eltype(xs)
    T = eltype(eltype(xs))
    isconcretetype(T) && return T
    return mapreduce(_element_type, promote_type, xs; init = Union{})
end

function _validate_hamiltonian_constraints(constraints, nparam::Int)
    constraints === nothing && return nothing
    constraints isa LinearConstraints || throw(ArgumentError(
        "constraints must be nothing or a LinearConstraints, got $(typeof(constraints))"))
    size(constraints.C, 2) == nparam || throw(DimensionMismatch(
        "LinearConstraints has $(size(constraints.C, 2)) columns, expected $nparam"))
    return constraints
end

function _solve_hamiltonian_pass(
        active::BitVector, C_eff::Union{Nothing, Matrix{T}},
        d_eff::Union{Nothing, Vector{T}}, s_eff::Union{Nothing, Vector{R}},
        γ_T::R, m::Int, nparam::Int, state_norm::R, flow_residual!, solver,
        ::Type{T}) where {T, R}
    if C_eff === nothing || size(C_eff, 1) == 0
        n_free = count(active)
        n_free == 0 && return zeros(T, nparam)
        out_len = iszero(γ_T) ? m : m + n_free
        sγ = iszero(γ_T) ? zero(R) : sqrt(γ_T)

        function unconstrained_residual!(r, w, _)
            ET = eltype(w)
            a_phys = zeros(ET, nparam)
            idx = 0
            if s_eff === nothing
                for k in 1:nparam
                    if active[k]
                        idx += 1
                        a_phys[k] = w[idx]
                    end
                end
            else
                for k in 1:nparam
                    if active[k]
                        idx += 1
                        a_phys[k] = w[idx] / s_eff[k]
                    end
                end
            end
            flow_residual!(r, a_phys)
            if !iszero(γ_T)
                for i in 1:n_free
                    r[m + i] = sγ * w[i]
                end
            end
            return r
        end

        w_sol = solve(
            LeastSquaresProblem(unconstrained_residual!, out_len), zeros(T, n_free), solver)
        ã = zeros(T, nparam)
        ã[active] .= w_sol
        return ã
    end

    a_p_sub, Z_sub = _nullspace_parametrization(view(C_eff, :, active), d_eff)
    n_free = size(Z_sub, 2)
    if n_free == 0
        ã = zeros(T, nparam)
        ã[active] .= a_p_sub
        return ã
    end

    out_len = iszero(γ_T) ? m : m + n_free
    sγ = iszero(γ_T) ? zero(R) : sqrt(γ_T)

    function constrained_residual!(r, w, _)
        ET = eltype(w)
        ã_sub = a_p_sub .+ Z_sub * w
        a_phys = zeros(ET, nparam)
        idx = 0
        if s_eff === nothing
            for k in 1:nparam
                if active[k]
                    idx += 1
                    a_phys[k] = ã_sub[idx]
                end
            end
        else
            for k in 1:nparam
                if active[k]
                    idx += 1
                    a_phys[k] = ã_sub[idx] / s_eff[k]
                end
            end
        end
        flow_residual!(r, a_phys)
        if !iszero(γ_T)
            for i in 1:n_free
                r[m + i] = sγ * w[i]
            end
        end
        return r
    end

    # When `a_p` already matches the flow map to the floating-point cancellation floor of `x̃ - x₁`
    # and `w = 0` achieves zero ridge penalty, `w = 0` is already optimal; invoking a relative-
    # tolerance nonlinear solver from a round-off-floor residual would stall without reducing it.
    if out_len ≥ n_free
        r0 = Vector{T}(undef, out_len)
        constrained_residual!(r0, zeros(T, n_free), nothing)
        if LinearAlgebra.norm(r0) ≤ 8 * eps(R) * state_norm
            ã = zeros(T, nparam)
            ã[active] .= a_p_sub
            return ã
        end
    end

    w_sol = solve(
        LeastSquaresProblem(constrained_residual!, out_len), zeros(T, n_free), solver)
    ã = zeros(T, nparam)
    ã[active] .= a_p_sub .+ Z_sub * w_sol
    return ã
end

"""
    sparsify(method::HamiltonianSINDy, hfuns, problem::TrajectoryData, solver;
             verbose = false, constraints = nothing)

Sequentially thresholded regression of the Hamiltonian coefficients against the flow map, with
optional column normalisation, STRidge ℓ² regularisation, and structural linear constraints.
"""
function sparsify(method::HamiltonianSINDy, hfuns::HamiltonianFunctions,
        problem::TrajectoryData, solver; verbose = false, constraints = nothing)
    # The coefficient count comes from the compiled basis itself, so the solver searches
    # exactly the coefficients the vector field reads. A second, independent count of the same
    # quantity is what lets the two disagree.
    nparam = hfuns.nparam
    _validate_hamiltonian_constraints(constraints, nparam)

    fθ = hfuns.ż
    xs, ys = _as_vector_of_states(problem.x), _as_vector_of_states(problem.y)
    T = float(promote_type(_states_eltype(xs), _states_eltype(ys),
        typeof(method.integrator_timestep), typeof(method.λ), typeof(method.γ)))
    if constraints isa LinearConstraints
        T = float(promote_type(T, eltype(constraints.C)))
    end
    R = real(T)
    nd = statedimension(problem)
    xs_T = [Vector{T}(x) for x in xs]
    ys_T = [Vector{T}(y) for y in ys]
    Δt = T(method.integrator_timestep)
    m = length(xs_T) * nd
    state_norm = max(LinearAlgebra.norm(LinearAlgebra.norm.(xs_T)),
        LinearAlgebra.norm(LinearAlgebra.norm.(ys_T)))
    use_norm = normalize_columns(method)
    γ_T = R(ridge_penalty(method))

    function flow_residual!(r, a)
        ET = eltype(a)
        x̄ = Vector{ET}(undef, nd)
        x̃ = Vector{ET}(undef, nd)
        f = Vector{ET}(undef, nd)
        offset = 0
        for (x₀, x₁) in zip(xs_T, ys_T)
            # gradient at the current state; explicit Euler for the first guess
            fθ(f, x₀, a)
            x̃ .= x₀ .+ Δt .* f

            # fixed-point iteration for the implicit midpoint step
            for _ in 1:(method.picard_iterations)
                x̄ .= (x₀ .+ x̃) ./ 2
                fθ(f, x̄, a)
                x̃ .= x₀ .+ Δt .* f
            end

            for k in 1:nd
                r[offset + k] = x̃[k] - x₁[k]
            end
            offset += nd
        end
        return r
    end

    if use_norm
        col_norms = Vector{R}(undef, nparam)
        s_eff = Vector{R}(undef, nparam)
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
            sk = LinearAlgebra.norm(col_buf)
            col_norms[k] = sk
            s_eff[k] = iszero(sk) ? one(R) : sk
            e_k[k] = zero(T)
        end
    else
        col_norms = nothing
        s_eff = nothing
    end

    has_constraints = constraints isa LinearConstraints && size(constraints.C, 1) > 0
    if has_constraints
        C_eff, d_eff = s_eff !== nothing ? _scale_constraints(constraints, s_eff, T) :
                       (Matrix{T}(constraints.C), Vector{T}(constraints.d))
        active = if col_norms !== nothing
            BitVector([!iszero(col_norms[k]) || any(!iszero, view(C_eff, :, k))
                       for k in 1:nparam])
        else
            trues(nparam)
        end
    else
        C_eff = nothing
        d_eff = nothing
        active = col_norms !== nothing ? BitVector(.!iszero.(col_norms)) : trues(nparam)
    end

    verbose && println("Initial guess...")
    ã = _solve_hamiltonian_pass(
        active, C_eff, d_eff, s_eff, γ_T, m, nparam, state_norm, flow_residual!, solver, T)

    for n in 1:nloops(method)
        verbose && println("Iteration #$n...")

        if !has_constraints
            small = active .& (abs.(ã) .< sparsity_threshold(method))
            (!any(small) || all(iszero, view(ã, small))) && break
            active[small] .= false
            ã[small] .= zero(T)
            any(active) || break
        else
            candidates = findall(
                k -> active[k] && abs(ã[k]) < sparsity_threshold(method), 1:nparam)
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
        end

        ã = _solve_hamiltonian_pass(
            active, C_eff, d_eff, s_eff, γ_T, m, nparam, state_norm, flow_residual!, solver, T)
    end

    return use_norm ? (ã ./ s_eff) : ã
end

function identify(problem::TrajectoryData, method::HamiltonianSINDy;
        solver = NonlinearLeastSquaresSolver(), verbose = false, constraints = nothing)
    nd = statedimension(problem)
    iseven(nd) ||
        throw(ArgumentError("a Hamiltonian system needs an even state dimension, got $nd"))

    # `sparsify` integrates at the method's step and never reads the data's.
    Δt = timestep(problem)
    isapprox(Δt, method.integrator_timestep; rtol = √eps(float(typeof(Δt)))) ||
        throw(ArgumentError("the step of the data is $Δt, but HamiltonianSINDy integrates at " *
                            "`integrator_timestep = $(method.integrator_timestep)` and never " *
                            "reads the step of the data"))

    hfuns = hamiltonian_functions(method.basis, nd ÷ 2)
    coeffs = sparsify(method, hfuns, problem, solver; verbose, constraints)

    HamiltonianSINDyResult(method, coeffs, hfuns)
end

"""
    HamiltonianSINDyVectorField(result)

The identified Hamiltonian vector field `J∇H`, callable as `vf(dz, z)` and in the
`GeometricEquations` convention `vf(dz, t, z, params)`.
"""
struct HamiltonianSINDyVectorField{DT, CT, GHT} <: VectorField
    coefficients::CT
    fθ::GHT

    function HamiltonianSINDyVectorField(coefficients::CT,
            fθ::GHT) where {DT, CT <: AbstractVector{DT}, GHT}
        new{DT, CT, GHT}(coefficients, fθ)
    end
end

function HamiltonianSINDyVectorField(result::HamiltonianSINDyResult)
    HamiltonianSINDyVectorField(result.coefficients, result.hamiltonian.ż)
end

function (vf::HamiltonianSINDyVectorField)(dz, z)
    vf.fθ(dz, z, vf.coefficients)
    return dz
end

(vf::HamiltonianSINDyVectorField)(dz, t::Number, z::AbstractVector, params) = vf(dz, z)
