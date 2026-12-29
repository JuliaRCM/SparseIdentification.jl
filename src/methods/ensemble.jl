# ─────────────────────────────────────────────────────────────────────────────────────────────
# Ensemble-SINDy (bagging / subsampling) and Pareto / information-criterion model selection
#
# Ensemble-SINDy aggregates sparse fits across data subsamples to estimate empirical term
# inclusion probabilities, median/mean coefficients, and parameter uncertainties (Fasel, Kutz,
# Brunton & Brunton, Proc. R. Soc. A 478(2260), 20210904, 2022. doi:10.1098/rspa.2021.0904).
# Pareto model selection sweeps the sparsity threshold λ and scores each model by AICc, BIC, or
# held-out trajectory rollout error.
# ─────────────────────────────────────────────────────────────────────────────────────────────

# ── pure-Julia ensemble statistics (avoids adding Statistics to [deps]) ──────────────────────

function _median_real!(buf::Vector{R}) where {R <: Real}
    any(isnan, buf) && return R(NaN)
    sort!(buf)
    n = length(buf)
    mid = n ÷ 2
    if isodd(n)
        return buf[mid + 1]
    end
    a = buf[mid]
    b = buf[mid + 1]
    s = a + b
    return isfinite(s) ? s / R(2) : (a / R(2) + b / R(2))
end

function _mean_component(
        samples::Vector{CT}, i, f::F, ::Type{R}, n_R::R) where {CT, F, R <: Real}
    acc = zero(R)
    @inbounds for s in samples
        acc += f(s[i])
    end
    isfinite(acc) && return acc / n_R
    has_pos_inf = false
    has_neg_inf = false
    max_a = zero(R)
    @inbounds for s in samples
        v = f(s[i])
        isnan(v) && return R(NaN)
        if isinf(v)
            v > zero(R) ? (has_pos_inf = true) : (has_neg_inf = true)
        else
            a = abs(v)
            a > max_a && (max_a = a)
        end
    end
    if has_pos_inf || has_neg_inf
        return (has_pos_inf && has_neg_inf) ? R(NaN) : (has_pos_inf ? R(Inf) : R(-Inf))
    end
    scaled = zero(R)
    @inbounds for s in samples
        scaled += f(s[i]) / max_a
    end
    return max_a * (scaled / n_R)
end

function _ensemble_mean(samples::Vector{CT}) where {CT}
    T = eltype(CT)
    R = real(T)
    n_R = R(length(samples))
    μ = similar(samples[1])
    if T <: Real
        @inbounds for i in eachindex(μ)
            μ[i] = _mean_component(samples, i, identity, R, n_R)
        end
    else
        @inbounds for i in eachindex(μ)
            μ[i] = complex(
                _mean_component(samples, i, real, R, n_R),
                _mean_component(samples, i, imag, R, n_R))
        end
    end
    return μ
end

function _ensemble_median(samples::Vector{CT}) where {CT}
    n = length(samples)
    T = eltype(CT)
    med = similar(samples[1])
    if T <: Real
        buf = Vector{T}(undef, n)
        @inbounds for i in eachindex(med)
            for m in 1:n
                buf[m] = samples[m][i]
            end
            med[i] = _median_real!(buf)
        end
    else
        R = real(T)
        rbuf = Vector{R}(undef, n)
        ibuf = Vector{R}(undef, n)
        @inbounds for i in eachindex(med)
            for m in 1:n
                v = samples[m][i]
                rbuf[m] = real(v)
                ibuf[m] = imag(v)
            end
            med[i] = complex(_median_real!(rbuf), _median_real!(ibuf))
        end
    end
    return med
end

function _ensemble_std(samples::Vector{CT}, μ::CT) where {CT}
    n = length(samples)
    R = real(eltype(CT))
    out = similar(μ, R)
    if n ≤ 1
        fill!(out, zero(R))
        return out
    end
    denom = R(n - 1)
    hi_thresh = floatmax(R) / R(4)
    @inbounds for i in eachindex(out)
        μi = μ[i]
        has_nonfinite = !isfinite(μi)
        v1 = samples[1][i]
        all_equal = true
        max_a = max(abs(R(real(μi))), abs(R(imag(μi))))
        for s in samples
            si = s[i]
            if !isfinite(si)
                has_nonfinite = true
                break
            end
            si == v1 || (all_equal = false)
            a = max(abs(R(real(si))), abs(R(imag(si))))
            a > max_a && (max_a = a)
        end
        if has_nonfinite
            out[i] = R(NaN)
        elseif all_equal
            out[i] = zero(R)
        else
            scale = max_a > hi_thresh ? R(4) : one(R)
            μs = μi / scale
            max_d = zero(R)
            for s in samples
                d = abs(s[i] / scale - μs)
                d > max_d && (max_d = d)
            end
            if iszero(max_d)
                out[i] = zero(R)
            else
                acc = zero(R)
                for s in samples
                    acc += abs2((s[i] / scale - μs) / max_d)
                end
                out[i] = scale * (max_d * sqrt(acc / denom))
            end
        end
    end
    return out
end

function _inclusion_probabilities(samples::Vector{CT}) where {CT}
    n = length(samples)
    R = real(eltype(CT))
    n_R = R(n)
    probs = similar(samples[1], R)
    @inbounds for i in eachindex(probs)
        c = 0
        has_nan = false
        for s in samples
            si = s[i]
            if isnan(si)
                has_nan = true
                break
            end
            iszero(si) || (c += 1)
        end
        probs[i] = has_nan ? R(NaN) : (R(c) / n_R)
    end
    return probs
end

# ── subsampling helpers ──────────────────────────────────────────────────────────────────────

_all_states_finite(x::AbstractMatrix) = all(isfinite, x)
_all_states_finite(x::AbstractVector{<:AbstractVector}) = all(v -> all(isfinite, v), x)

function _check_problem_finite(problem::SINDyData)
    (_all_states_finite(problem.x) && _all_states_finite(problem.ẋ)) ||
        throw(ArgumentError("SINDyData contains non-finite values"))
end

function _check_problem_finite(problem::TrajectoryData)
    (_all_states_finite(problem.x) && _all_states_finite(problem.y)) ||
        throw(ArgumentError("TrajectoryData contains non-finite values"))
end

function _check_problem_finite(problem::WeakData)
    _all_states_finite(problem.x) ||
        throw(ArgumentError("WeakData contains non-finite values"))
end

_slice_states(x::AbstractMatrix, idx::Vector{Int}) = x[:, idx]
_slice_states(x::AbstractVector{<:AbstractVector}, idx::Vector{Int}) = x[idx]

function _subsample_problem(problem::SINDyData, idx::Vector{Int})
    return SINDyData(_slice_states(problem.x, idx), _slice_states(problem.ẋ, idx))
end

function _subsample_problem(problem::TrajectoryData, idx::Vector{Int})
    return TrajectoryData(
        _slice_states(problem.x, idx), _slice_states(problem.y, idx), problem.Δt)
end

function _subsample_problem(problem::WeakData, idx::Vector{Int})
    return WeakData(problem.t[idx], _slice_states(problem.x, idx))
end

function _draw_indices(
        N::Int, k::Int, with_replacement::Bool, rng::Random.AbstractRNG)
    if with_replacement
        return rand(rng, 1:N, k)
    end
    return sort!(Random.randperm(rng, N)[1:k])
end

_consensus_result(res::SINDyResult, coeffs) = SINDyResult(res.method, coeffs)
function _consensus_result(res::HamiltonianSINDyResult, coeffs)
    return HamiltonianSINDyResult(res.method, coeffs, res.hamiltonian)
end
function _consensus_result(res::MetriplecticSINDyResult, coeffs)
    return MetriplecticSINDyResult(res.method, coeffs, res.metriplectic)
end

# ── EnsembleResult and ensemble_identify ─────────────────────────────────────────────────────

"""
    EnsembleResult

The aggregated outcome of [`ensemble_identify`](@ref).

Holds the consensus `coefficients` (entries of `median_coefficients` whose
`inclusion_probabilities` meet or exceed `inclusion_threshold`, zero elsewhere), the element-wise
`median_coefficients`, `mean_coefficients`, `std_coefficients`, and `inclusion_probabilities`,
the individual ensemble fits in `samples`, and the consensus `result` (`SINDyResult`,
`HamiltonianSINDyResult`, or `MetriplecticSINDyResult`). Reach the consensus coefficients with
`parameters`, the element type with `datatype`, and the active term count with `nterms`.
"""
struct EnsembleResult{
    DT,
    RT <: Real,
    CT <: AbstractArray{DT},
    RT_ARR <: AbstractArray{RT},
    FT <: AbstractFloat,
    MT <: SparsificationMethod,
    RES
}
    method::MT
    coefficients::CT
    median_coefficients::CT
    mean_coefficients::CT
    std_coefficients::RT_ARR
    inclusion_probabilities::RT_ARR
    samples::Vector{CT}
    nmodels::Int
    fraction::FT
    inclusion_threshold::RT
    result::RES
end

GeometricBase.parameters(result::EnsembleResult) = result.coefficients
GeometricBase.basis(result::EnsembleResult) = basis(result.method)
GeometricBase.datatype(::EnsembleResult{DT}) where {DT} = DT
method(result::EnsembleResult) = result.method
nterms(result::EnsembleResult) = count(!iszero, result.coefficients)

function Base.show(io::IO, result::EnsembleResult)
    print(io, "EnsembleResult (", result.nmodels, " models, fraction = ",
        result.fraction, ", threshold = ", result.inclusion_threshold, "): ",
        nterms(result), " of ", length(result.coefficients), " coefficients retained")
end

"""
    ensemble_identify(problem, method;
        nmodels = 100, fraction = 0.8, inclusion_threshold = 0.5,
        rng = Random.default_rng(), kwargs...) -> EnsembleResult

Bagging / subsampling Ensemble-SINDy identification (Fasel, Kutz, Brunton & Brunton,
Proc. R. Soc. A 478(2260), 20210904, 2022. doi:10.1098/rspa.2021.0904).

Draws `nmodels` subsamples of `problem` using `rng`, fits each subsample via
`identify(subproblem, method; kwargs...)`, and aggregates the fitted coefficient arrays into an
[`EnsembleResult`](@ref). When `fraction < 1`, each draw samples `k = max(1, round(Int, fraction * N))`
distinct indices without replacement in sorted order; when `fraction == 1`, `SINDyData` and
`TrajectoryData` draw a bootstrap sample of size `N` with replacement, while `WeakData` always
samples without replacement in sorted timestamp order (requiring `k ≥ 4`).

The consensus `coefficients` equal `median_coefficients` where
`inclusion_probabilities ≥ inclusion_threshold` and `zero(T)` elsewhere, preserving the working
precision `T` of the fitted parameters. Any `constraints` passed via `kwargs` are enforced on each
individual draw; component-wise median aggregation and inclusion thresholding preserve
zero-exclusion constraints but need not preserve general coupled affine constraints `C * a = d` on
the consensus `coefficients`.

# Examples

```jldoctest
julia> using Random; rng = MersenneTwister(1234);

julia> A = [-0.2 1.7; -1.7 -0.2]; x = randn(rng, 2, 120);

julia> er = ensemble_identify(SINDyData(x, A * x), SINDy(CompoundBasis(polyorder = 2); λ = 0.05);
           nmodels = 10, fraction = 0.8, rng = MersenneTwister(42));

julia> nterms(er)
4
```
"""
function ensemble_identify(problem::IdentificationProblem, method::SparsificationMethod;
        nmodels = 100,
        fraction = 0.8,
        inclusion_threshold = 0.5,
        rng = Random.default_rng(),
        kwargs...)
    problem isa Union{SINDyData, TrajectoryData, WeakData} || throw(ArgumentError(
        "ensemble_identify supports SINDyData, TrajectoryData, and WeakData, " *
        "got $(typeof(problem))"))
    (nmodels isa Integer && !(nmodels isa Bool) && nmodels ≥ 1 && nmodels ≤ typemax(Int)) ||
        throw(ArgumentError(
            "nmodels must be an integer ≥ 1 and ≤ typemax(Int), got $(repr(nmodels))"))
    (fraction isa Real && !(fraction isa Bool) && isfinite(fraction) &&
     zero(fraction) < fraction ≤ one(fraction)) ||
        throw(ArgumentError(
            "fraction must be finite with 0 < fraction ≤ 1, got $(repr(fraction))"))
    (inclusion_threshold isa Real && !(inclusion_threshold isa Bool) &&
     isfinite(inclusion_threshold) &&
     zero(inclusion_threshold) ≤ inclusion_threshold ≤ one(inclusion_threshold)) ||
        throw(ArgumentError(
            "inclusion_threshold must be finite with 0 ≤ inclusion_threshold ≤ 1, " *
            "got $(repr(inclusion_threshold))"))
    rng isa Random.AbstractRNG ||
        throw(ArgumentError("rng must be a Random.AbstractRNG, got $(typeof(rng))"))
    _check_problem_finite(problem)

    nmodels_int = Int(nmodels)
    FT = float(typeof(fraction))
    fraction_ft = FT(fraction)
    threshold_ft = float(typeof(inclusion_threshold))(inclusion_threshold)

    N = nsamples(problem)
    k = clamp(round(Int, fraction_ft * float(N)), 1, N)
    if problem isa WeakData && k < 4
        throw(ArgumentError(
            "WeakData ensemble subsampling requires at least 4 samples, got $k " *
            "(from fraction = $fraction and N = $N)"))
    end

    with_replacement = !(problem isa WeakData) && (fraction == one(fraction))

    idx1 = _draw_indices(N, k, with_replacement, rng)
    first_sub = _subsample_problem(problem, idx1)
    first_res = identify(first_sub, method; kwargs...)
    p1 = copy(parameters(first_res))
    CT = typeof(p1)
    samples = Vector{CT}(undef, nmodels_int)
    samples[1] = p1
    res_template = first_res

    for m in 2:nmodels_int
        idx = _draw_indices(N, k, with_replacement, rng)
        sub = _subsample_problem(problem, idx)
        res_m = identify(sub, method; kwargs...)
        pm = copy(parameters(res_m))
        if pm isa eltype(samples)
            samples[m] = pm
        else
            T_new = promote_type(eltype(eltype(samples)), eltype(pm))
            pm_conv = convert(Array{T_new}, pm)
            CT_new = typeof(pm_conv)
            if CT_new === eltype(samples)
                samples[m] = pm_conv
            else
                widened = Vector{CT_new}(undef, nmodels_int)
                for j in 1:(m - 1)
                    widened[j] = convert(CT_new, samples[j])
                end
                widened[m] = pm_conv
                samples = widened
                if eltype(parameters(res_m)) === T_new
                    res_template = res_m
                end
            end
        end
    end

    T = eltype(eltype(samples))
    R = real(T)
    threshold_r = R(threshold_ft)
    med = _ensemble_median(samples)
    μ = _ensemble_mean(samples)
    σ = _ensemble_std(samples, μ)
    probs = _inclusion_probabilities(samples)
    consensus = map(probs, med) do p, m
        (isnan(p) || isnan(m)) ? T(NaN) : (p ≥ threshold_r ? m : zero(T))
    end
    cons_res = _consensus_result(res_template, consensus)

    return EnsembleResult(
        method, consensus, med, μ, σ, probs, samples,
        nmodels_int, fraction_ft, threshold_r, cons_res)
end

# ── ParetoSweepResult and pareto_sweep ───────────────────────────────────────────────────────

function _with_lambda(method::SINDy, λ)
    return SINDy(method.basis;
        λ = λ,
        nloops = method.nloops,
        normalize_columns = method.normalize_columns,
        γ = method.γ)
end

function _with_lambda(method::HamiltonianSINDy, λ)
    return HamiltonianSINDy(method.basis;
        λ = λ,
        integrator_timestep = method.integrator_timestep,
        nloops = method.nloops,
        normalize_columns = method.normalize_columns,
        γ = method.γ,
        structure = method.structure,
        stepper = method.stepper)
end

function _with_lambda(method::SparsificationMethod, _)
    throw(ArgumentError("pareto_sweep does not support method type $(typeof(method))"))
end

# Overflow- and underflow-safe root-mean-square norm in concrete real precision R.
function _rms_norm(arr::AbstractArray, ::Type{R}) where {R <: AbstractFloat}
    n = length(arr)
    n == 0 && return zero(R)
    max_a = zero(R)
    @inbounds for x in arr
        a = max(abs(R(real(x))), abs(R(imag(x))))
        isfinite(a) || return R(Inf)
        a > max_a && (max_a = a)
    end
    iszero(max_a) && return zero(R)
    acc = zero(R)
    @inbounds for x in arr
        acc += abs2(R(real(x)) / max_a) + abs2(R(imag(x)) / max_a)
    end
    return max_a * sqrt(acc / R(n))
end

function _eval_weak_hamiltonian_system(
        problem::WeakData, hfuns::HamiltonianFunctions, test_basis::WeakTestBasis,
        ::Type{T}) where {T}
    R = real(T)
    X_mat = _as_typed_matrix(problem.x, T)
    all(isfinite, X_mat) ||
        throw(ArgumentError("WeakData state data x contains non-finite values"))
    starts, K, w_ψ, w_dψ = _weak_quadrature(test_basis, problem.t, R)
    Θ_H = _hamiltonian_design_matrix(hfuns, eachcol(X_mat), T)
    all(isfinite, Θ_H) || throw(ArgumentError(
        "symplectic-gradient design matrix Θ_H contains non-finite values"))

    nd = statedimension(hfuns)
    M = length(starts)
    nparam = hfuns.nparam
    G_H = Matrix{T}(undef, M * nd, nparam)
    @inbounds for k in 1:nparam
        for m in 1:M
            i1 = starts[m]
            row_offset = (m - 1) * nd
            for i in 1:nd
                acc = zero(T)
                for l in 1:K
                    acc += w_ψ[l, m] * Θ_H[(i1 + l - 2) * nd + i, k]
                end
                G_H[row_offset + i, k] = acc
            end
        end
    end
    b_H = vec(_weak_integrate_rhs(X_mat, starts, K, w_dψ))
    return (G_H, b_H)
end

# Precompute evaluation design matrix / target once per sweep for :aicc / :bic.
function _prepare_residual_eval(
        eval_problem::SINDyData, first_res::SINDyResult, ::Type{T}, kwargs) where {T}
    R = real(T)
    X_mat = _as_typed_matrix(eval_problem.x, T)
    dX_mat = _as_typed_matrix(eval_problem.ẋ, T)
    (all(isfinite, X_mat) && all(isfinite, dX_mat)) ||
        throw(ArgumentError("evaluation SINDyData contains non-finite values"))
    if _is_parametric_chain(basis(first_res))
        chain = basis(first_res)::Chain
        d, N = size(X_mat)
        ps_template = initialparameters(
            Random.Xoshiro(0), GlorotUniform(), chain, CPU(), real(float(T)))
        _, layout = flatten(real(float(T)), ps_template)
        n_obs = length(dX_mat)
        target_rms = _rms_norm(dX_mat, R)
        r = Matrix{T}(undef, d, N)
        return function (res::SINDyResult)
            θ = convert(Vector{T}, parameters(res))
            ps = unflatten(layout, θ)
            for j in 1:N
                yj = chain(view(X_mat, :, j), ps)
                @inbounds for i in 1:d
                    r[i, j] = T(yj[i]) - dX_mat[i, j]
                end
            end
            return (_rms_norm(r, R), n_obs, target_rms)
        end
    end
    Θ = convert(Matrix{T}, evaluate(X_mat, basis(first_res)))::Matrix{T}
    target = Matrix{T}(transpose(dX_mat))
    n_obs = length(target)
    target_rms = _rms_norm(target, R)
    return function (res::SINDyResult)
        res_mat = Θ * convert(Matrix{T}, parameters(res)) .- target
        return (_rms_norm(res_mat, R), n_obs, target_rms)
    end
end

function _prepare_residual_eval(
        eval_problem::SINDyData, first_res::HamiltonianSINDyResult, ::Type{T},
        kwargs) where {T}
    R = real(T)
    X_mat = _as_typed_matrix(eval_problem.x, T)
    dX_mat = _as_typed_matrix(eval_problem.ẋ, T)
    (all(isfinite, X_mat) && all(isfinite, dX_mat)) ||
        throw(ArgumentError("evaluation SINDyData contains non-finite values"))
    if _is_parametric_chain(first_res.method.basis)
        fθ = first_res.hamiltonian.ż
        nd, N = size(X_mat)
        n_obs = length(dX_mat)
        target_rms = _rms_norm(dX_mat, R)
        f_buf = Vector{T}(undef, nd)
        r = Matrix{T}(undef, nd, N)
        return function (res::HamiltonianSINDyResult)
            a = convert(Vector{T}, parameters(res))
            for j in 1:N
                fθ(f_buf, view(X_mat, :, j), a)
                @inbounds for i in 1:nd
                    r[i, j] = f_buf[i] - dX_mat[i, j]
                end
            end
            return (_rms_norm(r, R), n_obs, target_rms)
        end
    end
    Θ_H = _hamiltonian_design_matrix(first_res.hamiltonian, eachcol(X_mat), T)
    b_H = vec(dX_mat)
    n_obs = length(b_H)
    target_rms = _rms_norm(b_H, R)
    return function (res::HamiltonianSINDyResult)
        r = Θ_H * convert(Vector{T}, parameters(res)) .- b_H
        return (_rms_norm(r, R), n_obs, target_rms)
    end
end

function _prepare_residual_eval(
        eval_problem::WeakData, first_res::SINDyResult, ::Type{T}, kwargs) where {T}
    R = real(T)
    test_basis = get(kwargs, :test_basis, WeakTestBasis())
    test_basis isa WeakTestBasis || throw(ArgumentError(
        "test_basis must be a WeakTestBasis, got $(typeof(test_basis))"))
    X_mat = _as_typed_matrix(eval_problem.x, T)
    all(isfinite, X_mat) ||
        throw(ArgumentError("WeakData state data x contains non-finite values"))
    starts, K, w_ψ, w_dψ = _weak_quadrature(test_basis, eval_problem.t, R)
    B = _weak_integrate_rhs(X_mat, starts, K, w_dψ)
    if _is_parametric_chain(basis(first_res))
        chain = basis(first_res)::Chain
        d, N = size(X_mat)
        M = length(starts)
        n_obs = length(B)
        target_rms = _rms_norm(B, R)
        ps_template = initialparameters(
            Random.Xoshiro(0), GlorotUniform(), chain, CPU(), real(float(T)))
        _, layout = flatten(real(float(T)), ps_template)
        Y_pred = Matrix{T}(undef, d, N)
        r = Matrix{T}(undef, d, M)
        return function (res::SINDyResult)
            θ = convert(Vector{T}, parameters(res))
            ps = unflatten(layout, θ)
            for j in 1:N
                yj = chain(view(X_mat, :, j), ps)
                @inbounds for i in 1:d
                    Y_pred[i, j] = T(yj[i])
                end
            end
            @inbounds for m_idx in 1:M
                i1 = starts[m_idx]
                for i in 1:d
                    acc = zero(T)
                    for l in 1:K
                        acc += w_ψ[l, m_idx] * Y_pred[i, i1 + l - 1]
                    end
                    r[i, m_idx] = acc - B[i, m_idx]
                end
            end
            return (_rms_norm(r, R), n_obs, target_rms)
        end
    end
    Θ = evaluate(X_mat, basis(first_res))
    G = _weak_integrate_basis(Θ, starts, K, w_ψ, T)
    target = Matrix{T}(transpose(B))
    n_obs = length(target)
    target_rms = _rms_norm(target, R)
    return function (res::SINDyResult)
        res_mat = G * convert(Matrix{T}, parameters(res)) .- target
        return (_rms_norm(res_mat, R), n_obs, target_rms)
    end
end

function _prepare_residual_eval(
        eval_problem::WeakData, first_res::HamiltonianSINDyResult, ::Type{T},
        kwargs) where {T}
    R = real(T)
    test_basis = get(kwargs, :test_basis, WeakTestBasis())
    test_basis isa WeakTestBasis || throw(ArgumentError(
        "test_basis must be a WeakTestBasis, got $(typeof(test_basis))"))
    if _is_parametric_chain(first_res.method.basis)
        X_mat = _as_typed_matrix(eval_problem.x, T)
        all(isfinite, X_mat) ||
            throw(ArgumentError("WeakData state data x contains non-finite values"))
        starts, K, w_ψ, w_dψ = _weak_quadrature(test_basis, eval_problem.t, R)
        B_rhs = _weak_integrate_rhs(X_mat, starts, K, w_dψ)
        nd, N = size(X_mat)
        M = length(starts)
        n_obs = length(B_rhs)
        target_rms = _rms_norm(B_rhs, R)
        fθ = first_res.hamiltonian.ż
        f_buf = Vector{T}(undef, nd)
        F_all = Matrix{T}(undef, nd, N)
        r = Matrix{T}(undef, nd, M)
        return function (res::HamiltonianSINDyResult)
            a = convert(Vector{T}, parameters(res))
            for j in 1:N
                fθ(f_buf, view(X_mat, :, j), a)
                @inbounds for i in 1:nd
                    F_all[i, j] = f_buf[i]
                end
            end
            @inbounds for m_idx in 1:M
                i1 = starts[m_idx]
                for i in 1:nd
                    acc = zero(T)
                    for l in 1:K
                        acc += w_ψ[l, m_idx] * F_all[i, i1 + l - 1]
                    end
                    r[i, m_idx] = acc - B_rhs[i, m_idx]
                end
            end
            return (_rms_norm(r, R), n_obs, target_rms)
        end
    end
    G_H, b_H = _eval_weak_hamiltonian_system(
        eval_problem, first_res.hamiltonian, test_basis, T)
    n_obs = length(b_H)
    target_rms = _rms_norm(b_H, R)
    return function (res::HamiltonianSINDyResult)
        r = G_H * convert(Vector{T}, parameters(res)) .- b_H
        return (_rms_norm(r, R), n_obs, target_rms)
    end
end

function _prepare_residual_eval(
        eval_problem::TrajectoryData, first_res::HamiltonianSINDyResult, ::Type{T},
        kwargs) where {T}
    R = real(T)
    X_mat = _as_typed_matrix(eval_problem.x, T)
    Y_mat = _as_typed_matrix(eval_problem.y, T)
    (all(isfinite, X_mat) && all(isfinite, Y_mat)) ||
        throw(ArgumentError("evaluation TrajectoryData contains non-finite values"))
    nd, N = size(X_mat)
    xs_T = [Vector{T}(view(X_mat, :, j)) for j in 1:N]
    ys_T = [Vector{T}(view(Y_mat, :, j)) for j in 1:N]
    Δt = T(timestep(eval_problem))
    n_obs = nd * N
    diffs = Y_mat .- X_mat
    target_rms = _rms_norm(diffs, R)
    sqrt_N = sqrt(R(N))
    flow_residual! = _flow_map_residual(first_res.method.stepper,
        first_res.hamiltonian.ż, xs_T, ys_T, Δt, first_res.hamiltonian.nparam, T)
    r = Vector{T}(undef, n_obs)
    return function (res::HamiltonianSINDyResult)
        a = convert(Vector{T}, parameters(res))
        flow_residual!(r, a)
        return (_rms_norm(r, R) * sqrt_N, n_obs, target_rms)
    end
end

function _prepare_residual_eval(eval_problem, first_res, ::Type, kwargs)
    throw(ArgumentError(
        "cannot evaluate residual loss for $(typeof(first_res).name.name) on " *
        "$(typeof(eval_problem).name.name)"))
end

# ── RK4 trajectory rollout evaluator (for criterion = :rollout) ──────────────────────────────

function _eval_rollout_vf!(vf::F, k::Vector{T}, u::Vector{T}) where {F, T}
    try
        vf(k, u)
    catch err
        err isa DomainError || rethrow()
        return false
    end
    return all(isfinite, k)
end

function _rk4_step!(u::Vector{T}, vf, h::R, div_bound::R,
        k1::Vector{T}, k2::Vector{T}, k3::Vector{T}, k4::Vector{T},
        tmp::Vector{T}) where {T, R <: AbstractFloat}
    (all(isfinite, u) && LinearAlgebra.norm(u) ≤ div_bound) || return false
    _eval_rollout_vf!(vf, k1, u) || return false

    half_h = h / R(2)
    @. tmp = u + half_h * k1
    (all(isfinite, tmp) && LinearAlgebra.norm(tmp) ≤ div_bound) || return false
    _eval_rollout_vf!(vf, k2, tmp) || return false

    @. tmp = u + half_h * k2
    (all(isfinite, tmp) && LinearAlgebra.norm(tmp) ≤ div_bound) || return false
    _eval_rollout_vf!(vf, k3, tmp) || return false

    @. tmp = u + h * k3
    (all(isfinite, tmp) && LinearAlgebra.norm(tmp) ≤ div_bound) || return false
    _eval_rollout_vf!(vf, k4, tmp) || return false

    sixth_h = h / R(6)
    @. tmp = k1 + R(2) * k2 + R(2) * k3 + k4
    if all(isfinite, tmp)
        @. u = u + sixth_h * tmp
    else
        third_h = h / R(3)
        @. u = u + (sixth_h * k1 + third_h * k2 + third_h * k3 + sixth_h * k4)
    end
    return all(isfinite, u) && LinearAlgebra.norm(u) ≤ div_bound
end

@inline function _accum_ssq(scale::R, ssq::R, e) where {R <: AbstractFloat}
    a = R(abs(e))
    isfinite(a) || return (R(Inf), one(R))
    iszero(a) && return (scale, ssq)
    if a > scale
        r = scale / a
        return (a, ssq * (r * r) + one(R))
    else
        r = a / scale
        return (scale, ssq + r * r)
    end
end

@inline function _scaled_mse(scale::R, ssq::R, n::Int) where {R <: AbstractFloat}
    isfinite(scale) || return R(Inf)
    iszero(scale) && return zero(R)
    mse = scale * (scale * (ssq / R(n)))
    return isfinite(mse) ? mse : R(Inf)
end

_result_vector_field(res::SINDyResult) = SINDyVectorField(res)
_result_vector_field(res::HamiltonianSINDyResult) = HamiltonianSINDyVectorField(res)

function _rk4_workspace(::Type{T}, d::Int) where {T}
    return (Vector{T}(undef, d), Vector{T}(undef, d), Vector{T}(undef, d),
        Vector{T}(undef, d), Vector{T}(undef, d))
end

function _rollout_mse(validation::WeakData, res, ::Type{T}) where {T}
    R = real(T)
    X = _as_typed_matrix(validation.x, T)
    all(isfinite, X) ||
        throw(ArgumentError("validation WeakData state data contains non-finite values"))
    d, N = size(X)
    t_grid = _weak_time_grid(validation.t, R)
    max_val_norm = zero(R)
    for j in 1:N
        nj = LinearAlgebra.norm(view(X, :, j))
        nj > max_val_norm && (max_val_norm = nj)
    end
    div_bound = R(1e6) * max(one(R), max_val_norm)

    vf = _result_vector_field(res)
    u = Vector{T}(view(X, :, 1))
    k1, k2, k3, k4, tmp = _rk4_workspace(T, d)

    scale = zero(R)
    ssq = zero(R)
    for j in 1:(N - 1)
        h = t_grid[j + 1] - t_grid[j]
        (isfinite(h) && h > zero(R)) || throw(ArgumentError(
            "validation WeakData time step t[$(j + 1)] - t[$j] is non-positive or non-finite in $R"))
        ok = _rk4_step!(u, vf, h, div_bound, k1, k2, k3, k4, tmp)
        ok || return R(Inf)
        @inbounds for i in 1:d
            scale, ssq = _accum_ssq(scale, ssq, u[i] - X[i, j + 1])
        end
        isfinite(scale) || return R(Inf)
    end
    return _scaled_mse(scale, ssq, d * (N - 1))
end

function _rollout_mse(validation::TrajectoryData, res, ::Type{T}) where {T}
    R = real(T)
    X = _as_typed_matrix(validation.x, T)
    Y = _as_typed_matrix(validation.y, T)
    (all(isfinite, X) && all(isfinite, Y)) ||
        throw(ArgumentError("validation TrajectoryData contains non-finite values"))
    d, N = size(X)
    h = R(timestep(validation))
    (isfinite(h) && h > zero(R)) || throw(ArgumentError(
        "validation TrajectoryData time step Δt is non-positive or non-finite in $R"))

    max_val_norm = zero(R)
    for j in 1:N
        nx = LinearAlgebra.norm(view(X, :, j))
        ny = LinearAlgebra.norm(view(Y, :, j))
        nx > max_val_norm && (max_val_norm = nx)
        ny > max_val_norm && (max_val_norm = ny)
    end
    div_bound = R(1e6) * max(one(R), max_val_norm)

    is_contiguous = N ≥ 2 && all(1:(N - 1)) do j
        view(X, :, j + 1) == view(Y, :, j)
    end

    vf = _result_vector_field(res)
    u = Vector{T}(view(X, :, 1))
    k1, k2, k3, k4, tmp = _rk4_workspace(T, d)

    scale = zero(R)
    ssq = zero(R)
    for j in 1:N
        if !is_contiguous && j > 1
            copyto!(u, view(X, :, j))
        end
        ok = _rk4_step!(u, vf, h, div_bound, k1, k2, k3, k4, tmp)
        ok || return R(Inf)
        @inbounds for i in 1:d
            scale, ssq = _accum_ssq(scale, ssq, u[i] - Y[i, j])
        end
        isfinite(scale) || return R(Inf)
    end
    return _scaled_mse(scale, ssq, d * N)
end

function _information_criterion(
        criterion::Symbol, res_rms::R, k::Int, n_obs::Int, target_rms::R) where {
        R <: AbstractFloat}
    (isfinite(res_rms) && isfinite(target_rms)) || return R(Inf)
    n_eff = max(1, n_obs)
    log_rms_floor = iszero(target_rms) ? log(eps(R)) : log(eps(R)) + log(target_rms)
    log_mse_eff = R(2) *
                  (iszero(res_rms) ? log_rms_floor : max(log(res_rms), log_rms_floor))
    n_R = R(n_eff)
    k_R = R(k)
    if criterion === :aicc
        if k == 0
            return n_R * log_mse_eff
        end
        denom = n_eff - k - 1
        denom ≤ 0 && return R(Inf)
        return n_R * log_mse_eff + R(2) * k_R +
               (R(2) * k_R * (k_R + one(R))) / R(denom)
    else
        return n_R * log_mse_eff + k_R * log(n_R)
    end
end

function _select_best_pareto(scores::Vector{R}, nterms_vec::Vector{Int}) where {
        R <: AbstractFloat}
    best_idx = 1
    @inbounds for i in 2:length(scores)
        si = scores[i]
        sb = scores[best_idx]
        if isnan(sb) && !isnan(si)
            best_idx = i
        elseif si < sb || (si == sb && nterms_vec[i] < nterms_vec[best_idx])
            best_idx = i
        end
    end
    return best_idx
end

"""
    ParetoSweepResult

The outcome of [`pareto_sweep`](@ref).

Stores the candidate `lambdas` in user-supplied order, the fitted `results`, the active term
counts `nterms`, the residual or rollout `losses`, the model-selection `scores` for
`criterion`, and `best_index` minimising `scores` (breaking ties by fewest `nterms`).
`parameters(psr)`, `datatype(psr)`, and `nterms(psr)` delegate to `psr.results[psr.best_index]`.
"""
struct ParetoSweepResult{LT <: Real, RT, ST <: AbstractFloat}
    lambdas::Vector{LT}
    results::Vector{RT}
    nterms::Vector{Int}
    losses::Vector{ST}
    scores::Vector{ST}
    criterion::Symbol
    best_index::Int
end

GeometricBase.parameters(r::ParetoSweepResult) = parameters(r.results[r.best_index])
GeometricBase.datatype(r::ParetoSweepResult) = datatype(r.results[r.best_index])
nterms(r::ParetoSweepResult) = r.nterms[r.best_index]

function Base.show(io::IO, r::ParetoSweepResult)
    idx = r.best_index
    print(io, "ParetoSweepResult (", length(r.lambdas), " λ values, criterion = :",
        r.criterion, "): best λ = ", r.lambdas[idx], " (", r.nterms[idx],
        " terms, score = ", r.scores[idx], ")")
end

function _collect_lambdas(λs)
    if λs isa AbstractArray && ndims(λs) != 1
        throw(ArgumentError(
            "λs must be a 1-dimensional collection, got $(ndims(λs))-dimensional array"))
    end
    if λs isa Number
        throw(ArgumentError(
            "λs must be a 1-dimensional collection, got scalar $(typeof(λs))"))
    end
    vals = collect(λs)
    if ndims(vals) != 1
        throw(ArgumentError(
            "λs must be a 1-dimensional collection, got $(ndims(vals))-dimensional collection"))
    end
    isempty(vals) && throw(ArgumentError("λs must be non-empty"))
    for λ in vals
        (λ isa Real && !(λ isa Bool) && isfinite(λ) && λ ≥ zero(λ)) ||
            throw(ArgumentError(
                "every λ in λs must be a finite non-negative real number, got $(repr(λ))"))
    end
    LT = _element_type(vals)
    if !(isconcretetype(LT) && LT <: Real)
        LT = mapreduce(typeof, promote_type, vals)
    end
    return convert(Vector{LT}, vals)
end

_eval_problem_eltype(p::SINDyData) = promote_type(_data_eltype(p.x), _data_eltype(p.ẋ))
function _eval_problem_eltype(p::TrajectoryData)
    promote_type(_data_eltype(p.x), _data_eltype(p.y))
end
_eval_problem_eltype(p::WeakData) = promote_type(_element_type(p.t), _data_eltype(p.x))

"""
    pareto_sweep(problem, method, λs;
        criterion = :aicc, validation = nothing, kwargs...) -> ParetoSweepResult

Sweep candidate sparsity thresholds `λs` (preserving user-supplied order) and score each fitted
model on the sparsity–accuracy Pareto front.

For each `λ ∈ λs`, reconstructs `method` with threshold `λ` while preserving all other fields
(including `normalize_columns` and `γ`), calls `identify(problem, m_λ; kwargs...)`, and scores
the fitted model using `criterion`:

  - `:aicc`: corrected Akaike information criterion
    `n_obs * log_mse_eff + 2k + 2k(k + 1) / (n_obs - k - 1)` (`n_obs * log_mse_eff` when
    `k == 0`, returning `+Inf` when `k > 0` and `n_obs ≤ k + 1`), evaluated in log-RMS space as
    `log_mse_eff = 2 * max(log(res_rms), log_rms_floor)` with
    `log_rms_floor = iszero(target_rms) ? log(eps(R)) : log(eps(R)) + log(target_rms)` (using
    `log_rms_floor` when `res_rms == 0` and returning `+Inf` when `res_rms` or `target_rms` is
    non-finite);
  - `:bic`: Bayesian information criterion `n_obs * log_mse_eff + k * log(n_obs)` using the
    same log-RMS `log_mse_eff`;
  - `:rollout`: mean-squared RK4 trajectory rollout error against `validation` (`WeakData` or
    `TrajectoryData`), returning `+Inf` if the rollout diverges or becomes non-finite.

When `test_basis` is passed in `kwargs`, it is forwarded to `identify` when `problem` is a
[`WeakData`](@ref) dataset and applied to `validation` when `validation` is a [`WeakData`](@ref)
dataset under `:aicc` / `:bic`. To preserve `Float32` working precision when `γ > 0` or on
[`TrajectoryData`](@ref), pass `λs` in `Float32` matching the data precision.

Selects `best_index` minimising `scores` and breaking ties by fewest `nterms`.

# Examples

```jldoctest
julia> using Random; rng = MersenneTwister(1234);

julia> A = [-0.2 1.7; -1.7 -0.2]; x = randn(rng, 2, 120);

julia> psr = pareto_sweep(SINDyData(x, A * x .+ 0.02 .* randn(rng, 2, 120)),
           SINDy(CompoundBasis(polyorder = 2)), [0.0, 0.1, 10.0]; criterion = :bic);

julia> psr.nterms[psr.best_index]
4
```
"""
function pareto_sweep(problem::IdentificationProblem, method::SparsificationMethod, λs;
        criterion = :aicc,
        validation = nothing,
        kwargs...)
    lambdas = _collect_lambdas(λs)
    (criterion === :aicc || criterion === :bic || criterion === :rollout) ||
        throw(ArgumentError(
            "criterion must be :aicc, :bic, or :rollout, got $(repr(criterion))"))

    if criterion === :rollout
        validation === nothing && throw(ArgumentError(
            "criterion = :rollout requires a validation dataset (WeakData or TrajectoryData)"))
        validation isa Union{WeakData, TrajectoryData} || throw(ArgumentError(
            "criterion = :rollout requires validation to be WeakData or TrajectoryData, " *
            "got $(typeof(validation))"))
    else
        (validation === nothing || validation isa IdentificationProblem) ||
            throw(ArgumentError(
                "validation must be nothing or an IdentificationProblem, " *
                "got $(typeof(validation))"))
        if validation isa TrajectoryData && method isa SINDy
            throw(ArgumentError(
                "SINDy cannot evaluate :$(criterion) residual loss on TrajectoryData; " *
                "use SINDyData, WeakData, or criterion = :rollout"))
        end
    end

    if validation !== nothing && statedimension(validation) != statedimension(problem)
        throw(DimensionMismatch(
            "validation has state dimension $(statedimension(validation)), " *
            "expected $(statedimension(problem)) to match problem"))
    end
    problem isa Union{SINDyData, TrajectoryData, WeakData} && _check_problem_finite(problem)

    eval_problem = validation === nothing ? problem : validation
    if eval_problem isa WeakData && criterion !== :rollout && haskey(kwargs, :test_basis)
        tb = kwargs[:test_basis]
        tb isa WeakTestBasis || throw(ArgumentError(
            "test_basis must be a WeakTestBasis, got $(typeof(tb))"))
    end
    fit_kwargs = (!(problem isa WeakData) && validation isa WeakData &&
                  criterion !== :rollout && haskey(kwargs, :test_basis)) ?
                 (k => v for (k, v) in kwargs if k !== :test_basis) : kwargs

    nλ = length(lambdas)
    first_res = identify(problem, _with_lambda(method, lambdas[1]); fit_kwargs...)
    RT = typeof(first_res)
    results = Vector{RT}(undef, nλ)
    results[1] = first_res
    for i in 2:nλ
        results[i] = identify(problem, _with_lambda(method, lambdas[i]); fit_kwargs...)
    end

    nterms_vec = Int[nterms(r) for r in results]
    T_res = eltype(parameters(first_res))
    T_eval = _concrete_numeric_float_type(
        promote_type(T_res, _eval_problem_eltype(eval_problem)))
    R = real(T_eval)

    losses = Vector{R}(undef, nλ)
    scores = Vector{R}(undef, nλ)

    if criterion === :rollout
        for i in 1:nλ
            mse = _rollout_mse(eval_problem, results[i], T_eval)
            losses[i] = mse
            scores[i] = mse
        end
    else
        eval_fn = _prepare_residual_eval(eval_problem, first_res, T_eval, kwargs)
        for i in 1:nλ
            res_rms, n_obs, target_rms = eval_fn(results[i])
            losses[i] = isfinite(res_rms) ? res_rms * res_rms : R(Inf)
            scores[i] = _information_criterion(
                criterion, res_rms, nterms_vec[i], n_obs, target_rms)
        end
    end

    best_idx = _select_best_pareto(scores, nterms_vec)
    return ParetoSweepResult(
        lambdas, results, nterms_vec, losses, scores, criterion, best_idx)
end
