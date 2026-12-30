
# ─────────────────────────────────────────────────────────────────────────────────────────────
# Symplectic flow-map steppers for TrajectoryData regression
# ─────────────────────────────────────────────────────────────────────────────────────────────

function _is_valid_stepper_linsolve(
        ::Union{LUFactorization{TF}, QRFactorization{TF}, SVDFactorization{TF}}) where {TF}
    TF === Nothing || TF === Float32 || TF === Float64
end
_is_valid_stepper_linsolve(_) = false

_is_valid_picard_globalization(::Union{Static, Backtracking, Bisection, StrongWolfe}) = true
_is_valid_picard_globalization(_) = false

_is_valid_stepper_solver(m::Picard) = _is_valid_picard_globalization(m.globalization)
_is_valid_stepper_solver(m::Newton) = _is_valid_stepper_linsolve(m.linsolve)
_is_valid_stepper_solver(_) = false

function _stepper_solver_summary(solver)
    if solver isa Newton
        ls = solver.linsolve
        ls_name = nameof(typeof(ls))
        if ls isa Union{LUFactorization, QRFactorization, SVDFactorization}
            TF = typeof(ls).parameters[1]
            tf_str = TF isa DataType ? string(nameof(TF)) : string(TF)
            return "Newton(linsolve = $(ls_name){$tf_str})"
        end
        return "Newton(linsolve = $ls_name)"
    elseif solver isa Picard
        return "Picard(globalization = $(nameof(typeof(solver.globalization))))"
    end
    return string(nameof(typeof(solver)))
end

function _stepper_abstol_summary(abstol)
    if abstol isa BigInt
        return abs(abstol) ≤ 10^18 ? string(abstol) : "BigInt value"
    elseif abstol isa Rational{BigInt}
        return (abs(numerator(abstol)) ≤ 10^18 && denominator(abstol) ≤ 10^18) ?
               string(abstol) : "Rational{BigInt} value"
    elseif abstol isa BigFloat && precision(abstol) > 256
        return "BigFloat value"
    end
    s = string(abstol)
    return ncodeunits(s) ≤ 40 ? s : "$(nameof(typeof(abstol))) value"
end

function _validate_stepper_args(nsubsteps::Int, abstol, maxiter::Int, solver)
    nsubsteps ≥ 1 ||
        throw(ArgumentError("nsubsteps must be ≥ 1, got $nsubsteps"))
    (abstol isa Real && !(abstol isa Bool) && isfinite(abstol) && abstol > 0) ||
        throw(ArgumentError(
            "abstol must be finite and > 0, got $(_stepper_abstol_summary(abstol))"))
    maxiter ≥ 1 ||
        throw(ArgumentError("maxiter must be ≥ 1, got $maxiter"))
    _is_valid_stepper_solver(solver) || throw(ArgumentError(
        "stepper solver must be Picard or Newton with a dense general factorisation " *
        "(LU/QR/SVD; line-search for Picard), got $(_stepper_solver_summary(solver))"))
    return nothing
end

"""
    AbstractFlowMapStepper

Supertype of symplectic Runge–Kutta steppers used by [`HamiltonianSINDy`](@ref) to evaluate
the discrete flow map `Φ_Δt(z; a)` on [`TrajectoryData`](@ref) problems.

Concrete subtypes are [`ImplicitMidpointStep`](@ref) (1-stage, order 2) and
[`Gauss2Step`](@ref) (2-stage Gauss–Legendre, order 4).
"""
abstract type AbstractFlowMapStepper end

"""
    ImplicitMidpointStep(; nsubsteps = 1, abstol = 1e-12, maxiter = 50, solver = Newton())

Converged 1-stage, 2nd-order symplectic implicit midpoint stepper for [`HamiltonianSINDy`](@ref)
flow-map regression.

Each substep of width `h = Δt / nsubsteps` solves `k₁ - f_θ(x + (h / 2) k₁, a) = 0` via
`GeometricSolvers.NonlinearProblem` with increment `Δx = h k₁`. `solver` must be `Picard`
(with a line-search globalization: `Static`, `Backtracking`, `Bisection`, or `StrongWolfe`)
or `Newton` with a dense general factorisation (`LUFactorization`, `QRFactorization`, or
`SVDFactorization` in `Float32`, `Float64`, or default precision).
"""
struct ImplicitMidpointStep{AT <: Real, MT <: NonlinearMethod} <: AbstractFlowMapStepper
    nsubsteps::Int
    abstol::AT
    maxiter::Int
    solver::MT

    function ImplicitMidpointStep(nsubsteps::Int, abstol, maxiter::Int, solver)
        _validate_stepper_args(nsubsteps, abstol, maxiter, solver)
        return new{typeof(abstol), typeof(solver)}(nsubsteps, abstol, maxiter, solver)
    end
end

function ImplicitMidpointStep(;
        nsubsteps::Int = 1,
        abstol = 1e-12,
        maxiter::Int = 50,
        solver = Newton())
    return ImplicitMidpointStep(nsubsteps, abstol, maxiter, solver)
end

"""
    Gauss2Step(; nsubsteps = 1, abstol = 1e-12, maxiter = 50, solver = Newton())

Converged 2-stage, 4th-order symplectic Gauss–Legendre stepper for [`HamiltonianSINDy`](@ref)
flow-map regression.

Each substep of width `h = Δt / nsubsteps` solves the coupled stage equations
`kᵢ - f_θ(x + h Σⱼ aᵢⱼ kⱼ, a) = 0` (`i = 1, 2`) with Butcher coefficients
`a₁₁ = a₂₂ = 1/4`, `a₁₂ = 1/4 - √3/6`, `a₂₁ = 1/4 + √3/6`, and increment
`Δx = (h / 2)(k₁ + k₂)`. `solver` must be `Picard` (with a line-search globalization:
`Static`, `Backtracking`, `Bisection`, or `StrongWolfe`) or `Newton` with a dense general
factorisation (`LUFactorization`, `QRFactorization`, or `SVDFactorization` in `Float32`,
`Float64`, or default precision).
"""
struct Gauss2Step{AT <: Real, MT <: NonlinearMethod} <: AbstractFlowMapStepper
    nsubsteps::Int
    abstol::AT
    maxiter::Int
    solver::MT

    function Gauss2Step(nsubsteps::Int, abstol, maxiter::Int, solver)
        _validate_stepper_args(nsubsteps, abstol, maxiter, solver)
        return new{typeof(abstol), typeof(solver)}(nsubsteps, abstol, maxiter, solver)
    end
end

function Gauss2Step(;
        nsubsteps::Int = 1,
        abstol = 1e-12,
        maxiter::Int = 50,
        solver = Newton())
    return Gauss2Step(nsubsteps, abstol, maxiter, solver)
end

"""
    HamiltonianSINDy(basis; λ = 0.05, integrator_timestep = 0.01, nloops = 10,
                     normalize_columns = false, γ = zero(λ),
                     structure = CanonicalSymplectic(), stepper = ImplicitMidpointStep())
    HamiltonianSINDy(; polyorder = 3, trigonometric = 0, kwargs...)

Sparse identification of a *Hamiltonian* or *Poisson* system (Khan 2023) with optional
column normalisation, STRidge ℓ² regularisation, pluggable skew-symmetric structure
matrix `B(z)`, and converged symplectic flow-map steppers.

A scalar Hamiltonian is parametrised over a library of candidate functions,
`H(z; a) = Σₖ aₖ φₖ(z)`, and the vector field is obtained as `ż = B(z) ∇H(z)`. Because
`B(z)ᵀ = -B(z)`, energy conservation `dH/dt = ∇Hᵀ B(z) ∇H ≡ 0` holds **by construction**
whatever the coefficients happen to be. The `structure` keyword accepts
[`CanonicalSymplectic`](@ref) (default, canonical `(q, p)` coordinates),
[`ConstantStructure`](@ref) or a bare skew-symmetric `AbstractMatrix`, or
[`PoissonStructure`](@ref) for state-dependent brackets (including odd-dimensional phase
spaces).

When `normalize_columns = true`, coefficients are scaled by the norms of the design
columns (`[B(z₁)∇φₖ(z₁); …; B(zₙ)∇φₖ(zₙ)]`, scaled by `1 / √N` on [`TrajectoryData`](@ref),
or their weak-form integrals) during regression and thresholding, then un-rescaled back to
physical coordinates. When `γ > 0`, each pass adds an ℓ² ridge penalty via stacked `√γ`
augmentation: `γ ‖a‖₂²` without normalisation or constraints, `γ ‖diag(s) a‖₂²` when
`normalize_columns = true` (where `s` holds the column norms, with `1` for zero columns),
and `γ ‖y‖₂²` on the free coordinates `y` of the constrained nullspace parametrisation when
`constraints` are supplied.

Apply it to [`SINDyData`](@ref) (linear vector-field matching against measured derivatives,
defaulting to [`JuliaLeastSquare`](@ref) and ignoring `integrator_timestep`),
[`TrajectoryData`](@ref) (nonlinear flow-map matching minimising
`(1 / N) Σⱼ ‖Φ_Δt(zⱼ; a) − zⱼ₊₁‖²` over the converged symplectic `stepper` —
[`ImplicitMidpointStep`](@ref) by default, or [`Gauss2Step`](@ref) — where `Δt` must match
`integrator_timestep` to `√eps`), or [`WeakData`](@ref) (Galerkin weak-form linear regression
on uniform or non-uniform trajectories) with [`identify`](@ref), optionally passing structural
equality constraints via `constraints::LinearConstraints`.

The basis may be given directly, which is what the systems the thesis treats require — a Toda
lattice needs `exp` of a *difference* of positions, a point vortex `log` of one:

```julia
HamiltonianSINDy(hamiltonian_basis(polyorder = 2) ⊕
                 ExponentialBasis(Differences(1:4; consecutive = true); rates = (-1.0,)))
```

The keyword form `HamiltonianSINDy(; polyorder, trigonometric)` builds the polynomial and
trigonometric library and is equivalent to passing [`hamiltonian_basis`](@ref). `basis` also
accepts an `AbstractNeuralNetworks.Chain` — either a parameterless feature library or a
scalar-output parametric Hamiltonian model.
"""
struct HamiltonianSINDy{T, BT <: Union{AbstractBasis, Chain},
    ST <: AbstractSymplecticStructure,
    FMS <: AbstractFlowMapStepper} <: SparsificationMethod
    basis::BT

    λ::T
    integrator_timestep::T

    nloops::Int

    normalize_columns::Bool
    γ::T

    structure::ST
    stepper::FMS

    function HamiltonianSINDy(basis::BT;
            λ = DEFAULT_LAMBDA,
            integrator_timestep = DEFAULT_INTEGRATOR_TIMESTEP,
            nloops::Int = DEFAULT_NLOOPS,
            normalize_columns::Bool = false,
            γ = zero(λ),
            structure = CanonicalSymplectic(),
            stepper = ImplicitMidpointStep()) where {BT <: Union{AbstractBasis, Chain}}
        basis isa Chain && _validate_nonempty_chain(basis)
        (isfinite(λ) && λ ≥ 0) ||
            throw(ArgumentError("sparsity threshold λ must be finite and ≥ 0, got $λ"))
        (isfinite(integrator_timestep) && integrator_timestep > 0) ||
            throw(ArgumentError(
                "integrator_timestep must be finite and > 0, got $integrator_timestep"))
        (isfinite(γ) && γ ≥ 0) ||
            throw(ArgumentError("ridge penalty γ must be finite and ≥ 0, got $γ"))
        nloops ≥ 0 ||
            throw(ArgumentError("nloops must be ≥ 0, got $nloops"))
        stepper isa AbstractFlowMapStepper ||
            throw(ArgumentError(
                "stepper must be an AbstractFlowMapStepper, got $(typeof(stepper))"))
        s = _normalize_structure(structure)
        T = promote_type(typeof(λ), typeof(integrator_timestep), typeof(γ))
        new{T, BT, typeof(s), typeof(stepper)}(
            basis, convert(T, λ), convert(T, integrator_timestep), nloops,
            normalize_columns, convert(T, γ), s, stepper)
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
    "Sparse identification of a Hamiltonian or Poisson system, preserving its canonical \
     symplectic structure or any valid noncanonical/Poisson bracket by construction"
end
function GeometricBase.reference(::HamiltonianSINDy)
    "N. B. Khan, Sparse Identification of Symplectic Hamiltonian Dynamics for Predictive " *
    "Modeling and Analysis, MSc thesis, TU München, 2023. mediaTUM 1747893"
end

# Every skew-symmetric structure `B(z)ᵀ = -B(z)` conserves `H` identically; canonical
# symplecticity holds specifically for `CanonicalSymplectic`.
issymplectic(method::HamiltonianSINDy) = method.structure isa CanonicalSymplectic
isenergypreserving(::HamiltonianSINDy) = true
# The flow-map regression goes through an implicit symplectic stepper, so it is not a direct solve.
isexplicit(::HamiltonianSINDy) = false
isimplicit(::HamiltonianSINDy) = true

"""
    HamiltonianSINDyResult

The outcome of [`identify`](@ref) with [`HamiltonianSINDy`](@ref).

Reach the coefficients with `parameters`, the compiled Hamiltonian and its vector field
with `functions`, and the state dimension with [`statedimension`](@ref). Convert to a
`GeometricEquations.HODEProblem` (canonical systems) or `GeometricEquations.ODEProblem`
(canonical, noncanonical, and Poisson systems) to integrate the identified dynamics.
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

statedimension(result::HamiltonianSINDyResult) = statedimension(result.hamiltonian)

"""
    degreesoffreedom(result)

The number of degrees of freedom `d` for a canonical Hamiltonian result (phase-space
dimension `2d`). Raises an `ArgumentError` for noncanonical or Poisson structures; use
[`statedimension`](@ref) instead.
"""
function degreesoffreedom(result::HamiltonianSINDyResult)
    result.hamiltonian.structure isa CanonicalSymplectic || throw(ArgumentError(
        "degreesoffreedom is only defined for canonical Hamiltonian systems " *
        "(got $(typeof(result.hamiltonian.structure))); use statedimension(result) instead"))
    return result.hamiltonian.d
end

"""
    nterms(result)

The number of Hamiltonian basis terms retained after sparsification.
"""
nterms(result::HamiltonianSINDyResult) = count(!iszero, result.coefficients)

function Base.show(io::IO, result::HamiltonianSINDyResult)
    if result.hamiltonian.structure isa CanonicalSymplectic
        print(io, "Hamiltonian SINDy result: ", nterms(result), " of ",
            length(result.coefficients), " coefficients retained, ",
            degreesoffreedom(result), " degrees of freedom")
    else
        print(io, "Hamiltonian SINDy result: ", nterms(result), " of ",
            length(result.coefficients), " coefficients retained, state dimension ",
            statedimension(result), " (", nameof(typeof(result.hamiltonian.structure)), ")")
    end
end

function _states_eltype(xs)
    return _data_eltype(xs)
end

function _linear_hamiltonian_ridge(
        method::HamiltonianSINDy, ::Type{T}, constraints) where {T}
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

function _promote_trajectory_timestep_type(::Type{T}, dt) where {T}
    R = real(T)
    dt_R = R(dt)
    if isfinite(dt_R) && dt_R >= floatmin(R)
        return T
    end
    return float(promote_type(T, typeof(dt)))
end

function _validate_hamiltonian_constraints(constraints, nparam::Int)
    constraints === nothing && return nothing
    constraints isa LinearConstraints || throw(ArgumentError(
        "constraints must be nothing or a LinearConstraints, got $(typeof(constraints))"))
    size(constraints.C, 2) == nparam || throw(DimensionMismatch(
        "LinearConstraints has $(size(constraints.C, 2)) columns, expected $nparam"))
    return constraints
end

function _hamiltonian_functions_for_dim(method::HamiltonianSINDy, nd::Int)
    s = method.structure
    if s isa CanonicalSymplectic
        iseven(nd) || throw(ArgumentError(
            "a Hamiltonian system needs an even state dimension, got $nd"))
        return hamiltonian_functions(method.basis, nd ÷ 2; structure = s)
    end
    return hamiltonian_functions(method.basis, nd; structure = s)
end

function _check_hfuns_dimension(
        hfuns::HamiltonianFunctions, nd::Int, problem_name::AbstractString)
    expected = statedimension(hfuns)
    nd == expected && return nothing
    if hfuns.structure isa CanonicalSymplectic
        throw(DimensionMismatch(
            "$problem_name has state dimension $nd, expected $expected for " *
            "HamiltonianFunctions with $(hfuns.d) degrees of freedom"))
    end
    throw(DimensionMismatch(
        "$problem_name has state dimension $nd, expected $expected for " *
        "HamiltonianFunctions with state dimension $expected"))
end

# Assemble the coupled symplectic-gradient design matrix Θ_H ∈ T^{(nd * N) × nparam} whose k-th
# column stacks `hfuns.ż(z_j, e_k)` across snapshots `j = 1:N`.
function _hamiltonian_design_matrix(
        hfuns::HamiltonianFunctions, xs::AbstractVector{<:AbstractVector}, ::Type{T}) where {T}
    nd = statedimension(hfuns)
    N = length(xs)
    nparam = hfuns.nparam
    Θ_H = Matrix{T}(undef, nd * N, nparam)
    e_k = zeros(T, nparam)
    f_buf = Vector{T}(undef, nd)
    fθ = hfuns.ż
    for k in 1:nparam
        e_k[k] = one(T)
        offset = 0
        for x in xs
            fθ(f_buf, x, e_k)
            @inbounds for i in 1:nd
                Θ_H[offset + i, k] = f_buf[i]
            end
            offset += nd
        end
        e_k[k] = zero(T)
    end
    return Θ_H
end

function _scatter_active(active::BitVector, vals::AbstractVector{ET},
        nparam::Int, s_eff::Union{Nothing, AbstractVector}) where {ET}
    a_phys = zeros(ET, nparam)
    idx = 0
    @inbounds for k in 1:nparam
        if active[k]
            idx += 1
            a_phys[k] = s_eff === nothing ? vals[idx] : vals[idx] / s_eff[k]
        end
    end
    return a_phys
end

function _residual_at_roundoff_floor(
        r0::AbstractVector{T}, xs::Vector{Vector{T}}, ys::Vector{Vector{T}}) where {T}
    isempty(xs) && return true
    R = real(T)
    tol = 8 * eps(R) * inv(sqrt(R(length(xs))))
    offset = 0
    @inbounds for (x₀, x₁) in zip(xs, ys)
        for k in eachindex(x₀, x₁)
            rk = r0[offset + k]
            xk0 = x₀[k]
            xk1 = x₁[k]
            (isfinite(rk) && isfinite(xk0) && isfinite(xk1)) || return false
            abs(rk) ≤ tol * max(abs(xk0), abs(xk1)) || return false
        end
        offset += length(x₀)
    end
    return true
end

# Check whether a `STALLED` nonlinear least-squares iterate sits at the floating-point
# stationarity floor of `r = (Δx_model - (x₁ - x₀)) / √N`. Because `Δx_model - (x₁ - x₀)`
# cancels `O(‖x₁ - x₀‖)` terms down to `‖r‖`, the residual norm carries `O(eps(R) * max(Δx_rms, ‖r‖))`
# evaluation noise; once the steepest-descent predicted norm reduction `½ * gradratio² * ‖r‖`
# falls below that noise floor, line-search/trust-region ratios cannot resolve further progress.
function _stationary_at_roundoff_floor(
        gradratio::Real, r_sol::AbstractVector{T},
        xs::Vector{Vector{T}}, ys::Vector{Vector{T}}) where {T}
    R = real(T)
    g = R(gradratio)
    (isfinite(g) && g ≥ zero(R) && g ≤ R(0.05)) || return false
    all(isfinite, r_sol) || return false
    r_norm = LinearAlgebra.norm(r_sol)
    (isfinite(r_norm) && r_norm > zero(R)) || return false
    isempty(xs) && return true
    # Compute `Δx_rms = √(∑ ‖x₁ - x₀‖₂² / N)` with max-scaling so extreme snapshots cannot overflow.
    smax = zero(R)
    @inbounds for (x₀, x₁) in zip(xs, ys)
        for k in eachindex(x₀, x₁)
            d = x₁[k] - x₀[k]
            ad = max(abs(R(real(d))), abs(R(imag(d))))
            isfinite(ad) || return false
            ad > smax && (smax = ad)
        end
    end
    Δx_rms = if smax > zero(R)
        sq = zero(R)
        @inbounds for (x₀, x₁) in zip(xs, ys)
            for k in eachindex(x₀, x₁)
                d = (x₁[k] - x₀[k]) / smax
                sq += abs2(d)
            end
        end
        smax * sqrt(sq / R(length(xs)))
    else
        zero(R)
    end
    isfinite(Δx_rms) || return false
    scale = max(Δx_rms, r_norm)
    return R(0.5) * g * g ≤ R(4) * eps(R) * (scale / r_norm)
end

@inline function _get_dual_scratch(
        cache::Dict{DataType, Any}, ::Type{ET}, nd::Int) where {ET}
    bufs = get(cache, ET, nothing)
    if bufs === nothing
        new_bufs = (Vector{ET}(undef, nd), Vector{ET}(undef, nd))
        cache[ET] = new_bufs
        return new_bufs
    end
    return bufs::Tuple{Vector{ET}, Vector{ET}}
end

@inline function _fill_nan_range!(r, m::Int, ::Type{ET}) where {ET}
    nan_val = zero(ET) / zero(ET)
    @inbounds for j in 1:m
        r[j] = nan_val
    end
    return r
end

@inline function _scalar_primal_abs(x::Real, ::Type{R}) where {R <: AbstractFloat}
    isfinite(x) || return R(Inf)
    ax = abs(x)
    ax > floatmin(R) || return zero(R)
    e = min(exponent(ax), exponent(floatmax(R)) - 1)
    return ldexp(R(2), e)
end

@inline function _scalar_primal_abs(x::Complex, ::Type{R}) where {R <: AbstractFloat}
    return max(_scalar_primal_abs(real(x), R), _scalar_primal_abs(imag(x), R))
end

@inline function _stage_scale(k::AbstractVector{T}, ::Type{R}) where {T, R <: AbstractFloat}
    s = zero(R)
    if T === R
        @inbounds for x in k
            ax = abs(x)
            isfinite(ax) || return R(Inf)
            ax > s && (s = ax)
        end
    elseif T === Complex{R}
        @inbounds for x in k
            ax = max(abs(real(x)), abs(imag(x)))
            isfinite(ax) || return R(Inf)
            ax > s && (s = ax)
        end
    else
        @inbounds for x in k
            ax = _scalar_primal_abs(x, R)
            isfinite(ax) || return R(Inf)
            ax > s && (s = ax)
        end
    end
    scaled = s * sqrt(R(length(k)))
    return isfinite(scaled) ? scaled : floatmax(R)
end

function _stepper_options(
        stepper::AbstractFlowMapStepper, ::Type{R}, k_scale::R = one(R)) where {R}
    abstol_R = R(stepper.abstol)
    isfinite(abstol_R) || throw(ArgumentError(
        "stepper abstol $(_stepper_abstol_summary(stepper.abstol)) overflows working precision $R"))
    tol_eff = max(abstol_R, R(16) * eps(R))
    f_abs = isfinite(k_scale) ? max(abstol_R, (R(16) * eps(R)) * k_scale) : tol_eff
    return Options(R;
        f_abstol = f_abs,
        f_reltol = tol_eff,
        x_abstol = zero(R),
        x_reltol = zero(R),
        max_iterations = stepper.maxiter)
end

_stage_count(::ImplicitMidpointStep) = 1
_stage_count(::Gauss2Step) = 2

@inline function _init_stage_guess!(
        ::ImplicitMidpointStep, k, _f_tmp, fθ::FT, x_cur, a, ::Int) where {FT}
    fθ(k, x_cur, a)
    return nothing
end

@inline function _init_stage_guess!(
        ::Gauss2Step, k, f_tmp, fθ::FT, x_cur, a, nd::Int) where {FT}
    fθ(f_tmp, x_cur, a)
    @inbounds for i in 1:nd
        fi = f_tmp[i]
        k[i] = fi
        k[nd + i] = fi
    end
    return nothing
end

@inline function _accum_stage_increment!(
        ::ImplicitMidpointStep, Δx, k_sol, h, _half_h, nd::Int)
    @inbounds for i in 1:nd
        Δx[i] += h * k_sol[i]
    end
    return nothing
end

@inline function _accum_stage_increment!(
        ::Gauss2Step, Δx, k_sol, _h, half_h, nd::Int)
    @inbounds for i in 1:nd
        # Multiply each stage by `half_h` before summing so `k₁ + k₂` cannot overflow
        # when both stage derivatives sit near `floatmax(T) / 2`.
        Δx[i] += half_h * k_sol[i] + half_h * k_sol[nd + i]
    end
    return nothing
end

function _build_flow_map_residual(stepper::S, stage_residual!::SR, fθ::FT,
        xs_T::Vector{Vector{T}}, ys_T::Vector{Vector{T}}, Δt::T, nparam::Int,
        ::Type{T}) where {S <: AbstractFlowMapStepper, SR, FT, T}
    R = real(T)
    nd = length(first(xs_T))
    m = length(xs_T) * nd
    inv_sqrt_N = inv(sqrt(R(length(xs_T))))
    nsub = stepper.nsubsteps
    h = Δt / R(nsub)
    half_h = h / R(2)
    nstage = _stage_count(stepper)
    nl_method = stepper.solver
    nl_options = _stepper_options(stepper, R)

    nl_prob = NonlinearProblem(stage_residual!)
    a_primal = zeros(T, nparam)
    x_cur_primal = copy(first(xs_T))
    Δx_primal = Vector{T}(undef, nd)
    f_tmp_primal = Vector{T}(undef, nd)
    k_primal = zeros(T, nstage * nd)
    nl_solver = init(
        nl_prob, k_primal, nl_method, (a_primal, x_cur_primal); options = nl_options)

    function flow_residual!(r, a)
        ET = eltype(a)
        if ET === T
            copyto!(a_primal, a)
            offset = 0
            try
                @inbounds for (x₀, x₁) in zip(xs_T, ys_T)
                    copyto!(x_cur_primal, x₀)
                    fill!(Δx_primal, zero(T))
                    for step in 1:nsub
                        _init_stage_guess!(
                            stepper, k_primal, f_tmp_primal, fθ, x_cur_primal, a_primal, nd)
                        step_opts = _stepper_options(stepper, R, _stage_scale(k_primal, R))
                        k_sol, status = solve!(
                            nl_solver, k_primal, (a_primal, x_cur_primal);
                            refactorize = true, options = step_opts)
                        if status.code !== SUCCESS
                            return _fill_nan_range!(r, m, T)
                        end
                        _accum_stage_increment!(stepper, Δx_primal, k_sol, h, half_h, nd)
                        if step < nsub
                            for i in 1:nd
                                x_cur_primal[i] = x₀[i] + Δx_primal[i]
                            end
                        end
                    end
                    # Accumulate `Δx - (x₁ - x₀)` rather than `(x₀ + Δx) - x₁` to avoid losing low
                    # bits of `Δx` against a large state `x₀`.
                    for i in 1:nd
                        r[offset + i] = inv_sqrt_N * (Δx_primal[i] - (x₁[i] - x₀[i]))
                    end
                    offset += nd
                end
            catch err
                err isa DomainError || rethrow()
                return _fill_nan_range!(r, m, T)
            end
            return r
        else
            x_cur = Vector{ET}(undef, nd)
            Δx = Vector{ET}(undef, nd)
            f_tmp = Vector{ET}(undef, nd)
            k_init = Vector{ET}(undef, nstage * nd)
            offset = 0
            try
                for (x₀, x₁) in zip(xs_T, ys_T)
                    @inbounds for i in 1:nd
                        x_cur[i] = x₀[i]
                        Δx[i] = zero(ET)
                    end
                    for step in 1:nsub
                        _init_stage_guess!(stepper, k_init, f_tmp, fθ, x_cur, a, nd)
                        step_opts = _stepper_options(stepper, R, _stage_scale(k_init, R))
                        k_sol, status = solve(
                            nl_prob, k_init, nl_method, (a, x_cur); options = step_opts)
                        if status.code !== SUCCESS
                            return _fill_nan_range!(r, m, ET)
                        end
                        _accum_stage_increment!(stepper, Δx, k_sol, h, half_h, nd)
                        if step < nsub
                            @inbounds for i in 1:nd
                                x_cur[i] = x₀[i] + Δx[i]
                            end
                        end
                    end
                    @inbounds for i in 1:nd
                        r[offset + i] = inv_sqrt_N * (Δx[i] - (x₁[i] - x₀[i]))
                    end
                    offset += nd
                end
            catch err
                err isa DomainError || rethrow()
                return _fill_nan_range!(r, m, ET)
            end
            return r
        end
    end

    return flow_residual!
end

function _flow_map_residual(stepper::ImplicitMidpointStep, fθ::FT,
        xs_T::Vector{Vector{T}}, ys_T::Vector{Vector{T}}, Δt::T, nparam::Int,
        ::Type{T}) where {FT, T}
    R = real(T)
    nd = length(first(xs_T))
    half_h = (Δt / R(stepper.nsubsteps)) / R(2)

    z_primal = Vector{T}(undef, nd)
    f_primal = Vector{T}(undef, nd)
    dual_cache = Dict{DataType, Any}()

    function stage_residual!(res, k, p)
        a_p, x_p = p
        ET = eltype(res)
        z_buf, f_buf = ET === T ? (z_primal, f_primal) :
                       _get_dual_scratch(dual_cache, ET, nd)
        @inbounds for i in 1:nd
            z_buf[i] = x_p[i] + half_h * k[i]
        end
        fθ(f_buf, z_buf, a_p)
        @inbounds for i in 1:nd
            res[i] = k[i] - f_buf[i]
        end
        return res
    end

    return _build_flow_map_residual(
        stepper, stage_residual!, fθ, xs_T, ys_T, Δt, nparam, T)
end

function _flow_map_residual(stepper::Gauss2Step, fθ::FT,
        xs_T::Vector{Vector{T}}, ys_T::Vector{Vector{T}}, Δt::T, nparam::Int,
        ::Type{T}) where {FT, T}
    R = real(T)
    nd = length(first(xs_T))
    h = Δt / R(stepper.nsubsteps)
    s3_6 = sqrt(R(3)) / R(6)
    a11 = R(1) / R(4)
    a12 = a11 - s3_6
    a21 = a11 + s3_6
    a22 = a11

    z_primal = Vector{T}(undef, nd)
    f_primal = Vector{T}(undef, nd)
    dual_cache = Dict{DataType, Any}()

    function stage_residual!(res, k, p)
        a_p, x_p = p
        ET = eltype(res)
        z_buf, f_buf = ET === T ? (z_primal, f_primal) :
                       _get_dual_scratch(dual_cache, ET, nd)
        @inbounds for i in 1:nd
            z_buf[i] = x_p[i] + h * (a11 * k[i] + a12 * k[nd + i])
        end
        fθ(f_buf, z_buf, a_p)
        @inbounds for i in 1:nd
            res[i] = k[i] - f_buf[i]
        end
        @inbounds for i in 1:nd
            z_buf[i] = x_p[i] + h * (a21 * k[i] + a22 * k[nd + i])
        end
        fθ(f_buf, z_buf, a_p)
        @inbounds for i in 1:nd
            res[nd + i] = k[nd + i] - f_buf[i]
        end
        return res
    end

    return _build_flow_map_residual(
        stepper, stage_residual!, fθ, xs_T, ys_T, Δt, nparam, T)
end

function _solve_hamiltonian_pass(
        active::BitVector, ::Nothing, ::Nothing, s_eff::Union{Nothing, Vector{R}},
        γ_T::R, m::Int, nparam::Int, ::Vector{Vector{T}}, ::Vector{Vector{T}},
        flow_residual!, solver, ::Type{T}) where {T, R}
    n_free = count(active)
    n_free == 0 && return zeros(T, nparam)
    out_len = iszero(γ_T) ? m : m + n_free
    sγ = iszero(γ_T) ? zero(R) : sqrt(γ_T)

    function unconstrained_residual!(r, w, _)
        a_phys = _scatter_active(active, w, nparam, s_eff)
        flow_residual!(r, a_phys)
        if !iszero(γ_T)
            @inbounds for i in 1:n_free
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

function _solve_hamiltonian_pass(
        active::BitVector, C_mat::Matrix{T}, d_vec::Vector{T},
        s_eff::Union{Nothing, Vector{R}}, γ_T::R, m::Int, nparam::Int,
        xs_T::Vector{Vector{T}}, ys_T::Vector{Vector{T}},
        flow_residual!, solver, ::Type{T}) where {T, R}
    s_sub = s_eff === nothing ? nothing : view(s_eff, active)
    cp = _constrained_parametrization(view(C_mat, :, active), d_vec, s_sub)
    n_free = size(cp.Z_rot, 2)
    if n_free == 0
        a = zeros(T, nparam)
        a[active] .= cp.a_p
        return a
    end

    out_len = iszero(γ_T) ? m : m + n_free
    sγ = iszero(γ_T) ? zero(R) : sqrt(γ_T)

    function constrained_residual!(r, y, _)
        a_sub = _map_constrained_to_phys(y, cp, R)
        a_phys = _scatter_active(active, a_sub, nparam, nothing)
        flow_residual!(r, a_phys)
        if !iszero(γ_T)
            @inbounds for i in 1:n_free
                r[m + i] = sγ * y[i]
            end
        end
        return r
    end

    # Bypass optimisation only when `y = 0` achieves an exact zero residual (its ridge tail
    # `sγ * y0` is also identically zero, so `y = 0` is globally optimal). Any nonzero residual
    # runs the nonlinear solver; if `NonlinearLeastSquaresSolver` stalls after reaching the
    # per-coordinate round-off floor or the floating-point stationarity floor without worsening
    # `‖r‖`, accept `y_sol`.
    y0 = zeros(T, n_free)
    r0 = out_len ≥ n_free ? constrained_residual!(Vector{T}(undef, out_len), y0, nothing) :
         nothing
    if r0 !== nothing && all(iszero, r0)
        a = zeros(T, nparam)
        a[active] .= _map_constrained_to_phys(y0, cp, R)
        return a
    end

    prob = LeastSquaresProblem(constrained_residual!, out_len)
    y_sol = if solver isa NonlinearLeastSquaresSolver
        x_sol, status = solve(prob, y0, solver.method, nothing; options = solver.options)
        if solver.check_convergence && status.code != SUCCESS
            accepted_floor = false
            if status.code == STALLED && r0 !== nothing && all(isfinite, x_sol)
                r_sol = constrained_residual!(Vector{T}(undef, out_len), x_sol, nothing)
                r_norm = LinearAlgebra.norm(r_sol)
                accepted_floor = isfinite(r_norm) &&
                                 r_norm ≤ LinearAlgebra.norm(r0) &&
                                 (_residual_at_roundoff_floor(r_sol, xs_T, ys_T) ||
                                  _stationary_at_roundoff_floor(
                                     status.gradratio, r_sol, xs_T, ys_T))
            end
            accepted_floor ||
                error("NonlinearLeastSquaresSolver did not converge: " *
                      "code = $(status.code), iterations = $(status.iterations), " *
                      "fnorm = $(status.fnorm)")
        end
        x_sol
    else
        solve(prob, y0, solver)
    end
    a = zeros(T, nparam)
    a[active] .= _map_constrained_to_phys(y_sol, cp, R)
    return a
end

function _scaled_col_norm!(
        col_buf::AbstractVector, inv_sqrt_N::R) where {R <: AbstractFloat}
    smax = zero(R)
    @inbounds for x in col_buf
        ax = max(abs(R(real(x))), abs(R(imag(x))))
        isfinite(ax) || return ax
        ax > smax && (smax = ax)
    end
    iszero(smax) && return zero(R)
    # Scale by `smax` before calling `norm` so `‖col_buf‖₂` cannot overflow when the
    # `1 / √N`-scaled norm is finite (nor underflow for subnormal entries).
    @inbounds for i in eachindex(col_buf)
        col_buf[i] = col_buf[i] / smax
    end
    return smax * (inv_sqrt_N * LinearAlgebra.norm(col_buf))
end

function _sparsify_hamiltonian_trajectory(
        method::HamiltonianSINDy, hfuns::HamiltonianFunctions,
        xs, ys, solver, verbose::Bool, constraints, γ_eff, ::Type{T}) where {T}
    nd = statedimension(hfuns)
    nparam = hfuns.nparam
    fθ = hfuns.ż
    R = real(T)
    xs_T = [Vector{T}(x) for x in xs]
    ys_T = [Vector{T}(y) for y in ys]
    _validate_structure_on_states(hfuns.structure, xs_T, nd)
    _validate_structure_on_states(hfuns.structure, ys_T, nd)
    Δt = T(method.integrator_timestep)
    m = length(xs_T) * nd
    inv_sqrt_N = inv(sqrt(R(length(xs_T))))
    use_norm = normalize_columns(method)
    γ_T = R(γ_eff)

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
                "symplectic-gradient column $k has non-finite norm $sk; cannot normalise columns"))
            cn[k] = sk
            se[k] = iszero(sk) ? one(R) : sk
            e_k[k] = zero(T)
        end
        (cn, se)
    else
        (nothing, nothing)
    end

    flow_residual! = _flow_map_residual(method.stepper, fθ, xs_T, ys_T, Δt, nparam, T)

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
    nd = statedimension(problem)
    _check_hfuns_dimension(hfuns, nd, "TrajectoryData")
    nparam = hfuns.nparam
    _validate_hamiltonian_constraints(constraints, nparam)

    xs, ys = _as_vector_of_states(problem.x), _as_vector_of_states(problem.y)
    T_data = _structure_work_type(
        _concrete_numeric_float_type(promote_type(_states_eltype(xs), _states_eltype(ys))),
        hfuns.structure)
    γ_eff = _linear_hamiltonian_ridge(method, T_data, constraints)
    T_base = iszero(γ_eff) ? T_data : float(promote_type(T_data, typeof(γ_eff)))
    T = constraints isa LinearConstraints ?
        float(promote_type(T_base, eltype(constraints.C))) : T_base
    T = _promote_trajectory_timestep_type(T, method.integrator_timestep)
    return _sparsify_hamiltonian_trajectory(
        method, hfuns, xs, ys, solver, Bool(verbose), constraints, γ_eff, T)
end

function _validate_parametric_hamiltonian_chain(chain::Chain, nd::Int, s)
    input_dimension(chain) == nd || throw(DimensionMismatch(
        "parametric Chain expects input dimension $(input_dimension(chain)), got $nd"))
    output_dimension(chain) == 1 || throw(DimensionMismatch(
        "parametric Chain for HamiltonianSINDy expects output dimension 1, got $(output_dimension(chain))"))
    if s isa CanonicalSymplectic
        iseven(nd) || throw(ArgumentError(
            "a Hamiltonian system needs an even state dimension, got $nd"))
    end
    return nothing
end

function _check_trajectory_timestep(problem::TrajectoryData, method::HamiltonianSINDy)
    Δt = timestep(problem)
    isapprox(Δt, method.integrator_timestep; rtol = √eps(float(typeof(Δt)))) ||
        throw(ArgumentError(
            "the step of the data is $Δt::$(typeof(Δt)), but HamiltonianSINDy integrates at " *
            "`integrator_timestep = $(method.integrator_timestep)::$(typeof(method.integrator_timestep))` " *
            "and never reads the step of the data"))
    return nothing
end

function _identify_parametric_hamiltonian_trajectory(
        problem::TrajectoryData, method::HamiltonianSINDy, solver, constraints,
        initial_params, rng)
    chain = method.basis::Chain
    nd = statedimension(problem)
    _validate_parametric_hamiltonian_chain(chain, nd, method.structure)

    _check_trajectory_timestep(problem, method)

    xs = _as_vector_of_states(problem.x)
    ys = _as_vector_of_states(problem.y)
    T_data = _structure_work_type(
        _concrete_numeric_float_type(promote_type(_states_eltype(xs), _states_eltype(ys))),
        method.structure)
    γ_eff = _linear_hamiltonian_ridge(method, T_data, nothing)
    T = iszero(γ_eff) ? T_data : float(promote_type(T_data, typeof(γ_eff)))
    T = _promote_trajectory_timestep_type(T, method.integrator_timestep)
    xs_T = [Vector{T}(x) for x in xs]
    ys_T = [Vector{T}(y) for y in ys]
    (all(x -> all(isfinite, x), xs_T) && all(y -> all(isfinite, y), ys_T)) ||
        throw(ArgumentError("TrajectoryData contains non-finite values"))
    _validate_structure_on_states(method.structure, xs_T, nd)
    _validate_structure_on_states(method.structure, ys_T, nd)

    θ_init, layout, part = _prepare_parametric_initial_params(
        chain, T, initial_params, rng)
    has_nonlinear = !isempty(part.nonlinear)
    eff_solver = _resolve_parametric_solver(
        solver, has_nonlinear, constraints, normalize_columns(method);
        default_linear_solver = NonlinearLeastSquaresSolver())

    hfuns = _build_parametric_hamiltonian_functions(chain, nd, method.structure, layout)
    if !has_nonlinear
        coeffs = sparsify(method, hfuns, problem, eff_solver; constraints)
        return HamiltonianSINDyResult(method, coeffs, hfuns)
    end

    Δt = T(method.integrator_timestep)
    m = length(xs_T) * nd
    flow_residual! = _flow_map_residual(
        method.stepper, hfuns.ż, xs_T, ys_T, Δt, hfuns.nparam, T)

    # On TrajectoryData, the implicit symplectic flow map is nonlinear in all parameters,
    # so solve via LeastSquaresProblem + sequential thresholding of `part.linear`.
    coeffs = _solve_parametric_nonlinear(flow_residual!, m, θ_init, part,
        sparsity_threshold(method), nloops(method), γ_eff, eff_solver;
        use_vp = false, data_scale = maximum(LinearAlgebra.norm, ys_T))
    return HamiltonianSINDyResult(method, coeffs, hfuns)
end

function identify(problem::TrajectoryData, method::HamiltonianSINDy;
        solver = nothing, verbose = false, constraints = nothing,
        initial_params = nothing, rng::Random.AbstractRNG = Random.Xoshiro(0))
    if _is_parametric_chain(method.basis)
        return _identify_parametric_hamiltonian_trajectory(
            problem, method, solver, constraints, initial_params, rng)
    end
    initial_params === nothing || throw(ArgumentError(
        "initial_params is only supported for parametric Chain bases"))
    _validate_solver_arg(solver)
    eff_solver = something(solver, NonlinearLeastSquaresSolver())

    nd = statedimension(problem)
    if method.structure isa CanonicalSymplectic
        iseven(nd) || throw(ArgumentError(
            "a Hamiltonian system needs an even state dimension, got $nd"))
    end

    # `sparsify` integrates at the method's step and never reads the data's.
    _check_trajectory_timestep(problem, method)

    hfuns = _hamiltonian_functions_for_dim(method, nd)
    coeffs = sparsify(method, hfuns, problem, eff_solver; verbose, constraints)

    HamiltonianSINDyResult(method, coeffs, hfuns)
end

function _identify_parametric_hamiltonian_sindydata(
        problem::SINDyData, method::HamiltonianSINDy, solver, constraints,
        initial_params, rng)
    chain = method.basis::Chain
    nd = statedimension(problem)
    _validate_parametric_hamiltonian_chain(chain, nd, method.structure)

    T = _structure_work_type(
        _concrete_numeric_float_type(
            promote_type(_data_eltype(problem.x), _data_eltype(problem.ẋ))),
        method.structure)
    X_mat = _as_typed_matrix(problem.x, T)
    dX_mat = _as_typed_matrix(problem.ẋ, T)
    all(isfinite, X_mat) ||
        throw(ArgumentError("state data x contains non-finite values"))
    all(isfinite, dX_mat) ||
        throw(ArgumentError("derivative data ẋ contains non-finite values"))
    _validate_structure_on_states(method.structure, eachcol(X_mat), nd)

    θ_init, layout, part = _prepare_parametric_initial_params(
        chain, T, initial_params, rng)
    has_nonlinear = !isempty(part.nonlinear)
    eff_solver = _resolve_parametric_solver(
        solver, has_nonlinear, constraints, normalize_columns(method))

    hfuns = _build_parametric_hamiltonian_functions(chain, nd, method.structure, layout)
    if !has_nonlinear
        # Case B: purely linear parameters — reuse linear Hamiltonian sparsify without VariableProjection.
        coeffs = sparsify(method, hfuns, problem, eff_solver; constraints)
        return HamiltonianSINDyResult(method, coeffs, hfuns)
    end

    N = size(X_mat, 2)
    m = nd * N
    fθ = hfuns.ż
    function eval_res!(r, θ)
        ET = eltype(θ)
        f_buf = Vector{ET}(undef, nd)
        offset = 0
        for j in 1:N
            fθ(f_buf, view(X_mat, :, j), θ)
            @inbounds for i in 1:nd
                r[offset + i] = f_buf[i] - dX_mat[i, j]
            end
            offset += nd
        end
        return r
    end

    γ_eff = _linear_hamiltonian_ridge(method, T, nothing)
    coeffs = _solve_parametric_nonlinear(eval_res!, m, θ_init, part,
        sparsity_threshold(method), nloops(method), γ_eff, eff_solver;
        use_vp = true, data_scale = LinearAlgebra.norm(dX_mat))
    return HamiltonianSINDyResult(method, coeffs, hfuns)
end

"""
    sparsify(method::HamiltonianSINDy, hfuns, problem::SINDyData, solver;
             constraints = nothing)

Sequentially thresholded linear regression of the Hamiltonian coefficients against measured
derivatives `ż = B(z) ∇H(z; a)`, with optional column normalisation, STRidge ℓ² regularisation,
and structural linear constraints.
"""
function sparsify(method::HamiltonianSINDy, hfuns::HamiltonianFunctions,
        problem::SINDyData, solver; constraints = nothing)
    nd = statedimension(problem)
    _check_hfuns_dimension(hfuns, nd, "SINDyData")
    _validate_hamiltonian_constraints(constraints, hfuns.nparam)

    T = _structure_work_type(
        _concrete_numeric_float_type(
            promote_type(_data_eltype(problem.x), _data_eltype(problem.ẋ))),
        hfuns.structure)
    X_mat = _as_typed_matrix(problem.x, T)
    dX_mat = _as_typed_matrix(problem.ẋ, T)
    all(isfinite, X_mat) ||
        throw(ArgumentError("state data x contains non-finite values"))
    all(isfinite, dX_mat) ||
        throw(ArgumentError("derivative data ẋ contains non-finite values"))
    _validate_structure_on_states(hfuns.structure, eachcol(X_mat), nd)

    Θ_H = _hamiltonian_design_matrix(hfuns, eachcol(X_mat), T)
    all(isfinite, Θ_H) || throw(ArgumentError(
        "symplectic-gradient design matrix Θ_H contains non-finite values"))

    b_H = vec(dX_mat)
    γ_eff = _linear_hamiltonian_ridge(method, T, constraints)
    coeffs = vec(_linear_sparsify(
        Θ_H, reshape(b_H, 1, :), sparsity_threshold(method), nloops(method),
        normalize_columns(method), γ_eff, solver, constraints))
    all(isfinite, coeffs) || throw(ArgumentError(
        "linear Hamiltonian SINDy regression produced non-finite coefficients"))
    return coeffs
end

function identify(problem::SINDyData, method::HamiltonianSINDy;
        solver = nothing, constraints = nothing,
        initial_params = nothing, rng::Random.AbstractRNG = Random.Xoshiro(0))
    if _is_parametric_chain(method.basis)
        return _identify_parametric_hamiltonian_sindydata(
            problem, method, solver, constraints, initial_params, rng)
    end
    initial_params === nothing || throw(ArgumentError(
        "initial_params is only supported for parametric Chain bases"))
    _validate_solver_arg(solver)
    eff_solver = something(solver, JuliaLeastSquare())

    nd = statedimension(problem)
    hfuns = _hamiltonian_functions_for_dim(method, nd)
    coeffs = sparsify(method, hfuns, problem, eff_solver; constraints)

    HamiltonianSINDyResult(method, coeffs, hfuns)
end

function _extract_hamiltonian_coefficients(parameters, nparam::Int)
    (hasproperty(parameters, :a) && parameters.a isa AbstractVector) || throw(ArgumentError(
        "parameters must provide an AbstractVector field :a matching the Hamiltonian " *
        "coefficients, got $(typeof(parameters))"))
    a = parameters.a
    Base.require_one_based_indexing(a)
    length(a) == nparam || throw(DimensionMismatch(
        "parameters.a has length $(length(a)), expected $nparam"))
    return a
end

function _validate_vectorfield_state(dz, z, statedim::Int)
    Base.require_one_based_indexing(dz, z)
    length(z) == statedim || throw(DimensionMismatch(
        "HamiltonianSINDyVectorField expects state vector z of length $statedim, " *
        "got $(length(z))"))
    length(dz) == statedim || throw(DimensionMismatch(
        "HamiltonianSINDyVectorField expects output vector dz of length $statedim, " *
        "got $(length(dz))"))
    return nothing
end

"""
    HamiltonianSINDyVectorField(result)

The identified Hamiltonian or Poisson vector field `B(z) ∇H`, callable as `vf(dz, z)` and
in the `GeometricEquations` convention `vf(dz, t, z, params)`.

In the four-argument form, `params.a` supplies the coefficients when `params` is neither
`nothing` nor `GeometricBase.NullParameters`; otherwise the stored `vf.coefficients` are
used.
"""
struct HamiltonianSINDyVectorField{
    DT, CT, GHT, AT <: Union{Nothing, Vector{Num}}, SZT <: Union{Nothing, Vector{Num}}} <:
       VectorField
    coefficients::CT
    fθ::GHT
    statedim::Int
    a_vars::AT
    symbolic_ż::SZT

    function HamiltonianSINDyVectorField(coefficients::CT, fθ::GHT,
            statedim::Int,
            symbolic_ż::SZT = nothing,
            a_vars::AT = nothing) where {
            DT, CT <: AbstractVector{DT}, GHT,
            AT <: Union{Nothing, Vector{Num}}, SZT <: Union{Nothing, Vector{Num}}}
        Base.require_one_based_indexing(coefficients)
        statedim ≥ 2 || throw(ArgumentError(
            "HamiltonianSINDyVectorField state dimension must be ≥ 2, got $statedim"))
        if a_vars !== nothing && length(a_vars) != length(coefficients)
            throw(DimensionMismatch(
                "a_vars has length $(length(a_vars)), expected $(length(coefficients)) " *
                "to match coefficients"))
        end
        coeffs_copy = copy(coefficients)
        new{DT, typeof(coeffs_copy), GHT, AT, SZT}(
            coeffs_copy, fθ, statedim, a_vars, symbolic_ż)
    end
end

function HamiltonianSINDyVectorField(result::HamiltonianSINDyResult)
    length(result.coefficients) == result.hamiltonian.nparam || throw(DimensionMismatch(
        "result.coefficients has length $(length(result.coefficients)), " *
        "expected $(result.hamiltonian.nparam)"))
    hf = result.hamiltonian
    if hf.ż_expr !== nothing && hf.a_vars !== nothing
        return HamiltonianSINDyVectorField(
            result.coefficients, hf.ż, statedimension(result), hf.ż_expr, hf.a_vars)
    end
    return HamiltonianSINDyVectorField(
        result.coefficients, hf.ż, statedimension(result), nothing, nothing)
end

function GeometricBase.equations(result::HamiltonianSINDyResult)
    H_sym = _hamiltonian_symbolic_H(result.hamiltonian, result.coefficients)
    H_sym === nothing && throw(ArgumentError(
        "symbolic Hamiltonian expression is unavailable for this HamiltonianSINDyResult"))
    return H_sym
end

function GeometricBase.equations(vf::HamiltonianSINDyVectorField)
    vf.symbolic_ż === nothing && throw(ArgumentError(
        "symbolic equations are unavailable for this HamiltonianSINDyVectorField"))
    if vf.a_vars !== nothing
        subs = _hamiltonian_symbolic_subs(vf.a_vars, vf.coefficients)
        return Num[Num(substitute(e, subs)) for e in vf.symbolic_ż]
    end
    return copy(vf.symbolic_ż)
end

function (vf::HamiltonianSINDyVectorField)(dz, z)
    _validate_vectorfield_state(dz, z, vf.statedim)
    vf.fθ(dz, z, vf.coefficients)
    return dz
end

function (vf::HamiltonianSINDyVectorField)(dz, t::Number, z::AbstractVector, params)
    _validate_vectorfield_state(dz, z, vf.statedim)
    coeffs = (params === nothing || params isa GeometricBase.NullParameters) ?
             vf.coefficients :
             _extract_hamiltonian_coefficients(params, length(vf.coefficients))
    vf.fθ(dz, z, coeffs)
    return dz
end
