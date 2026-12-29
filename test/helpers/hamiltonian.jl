# Shared test fixtures for canonical, noncanonical, Poisson, and flow-map Hamiltonian SINDy tests.

struct RecordingNLSSolver{ST <: NonlinearLeastSquaresSolver} <: AbstractSolver
    inner::ST
    output_lengths::Vector{Int}
    param_lengths::Vector{Int}
end

function SparseIdentification.solve(prob::LeastSquaresProblem, x₀::AbstractVector,
        solver::RecordingNLSSolver; p = nothing)
    push!(solver.output_lengths, prob.output_length)
    push!(solver.param_lengths, length(x₀))
    return solve(prob, x₀, solver.inner; p)
end

struct ZeroBasedSkewMatrix{T, M <: AbstractMatrix{T}} <: AbstractMatrix{T}
    parent::M
end
Base.size(a::ZeroBasedSkewMatrix) = size(a.parent)
Base.axes(a::ZeroBasedSkewMatrix) = map(n -> 0:(n - 1), size(a.parent))
Base.getindex(a::ZeroBasedSkewMatrix, i::Int, j::Int) = a.parent[i + 1, j + 1]

struct ZeroBasedStateVector{T, V <: AbstractVector{T}} <: AbstractVector{T}
    parent::V
end
Base.size(a::ZeroBasedStateVector) = size(a.parent)
Base.axes(a::ZeroBasedStateVector) = (0:(length(a.parent) - 1),)
Base.getindex(a::ZeroBasedStateVector, i::Int) = a.parent[i + 1]

# Converged implicit-midpoint step matching `ImplicitMidpointStep()` to machine precision.
function _noncanon_midpoint_step(rhs, z0::Vector{T}, Δt::T) where {T}
    half_dt = Δt / T(2)
    f = rhs(z0)
    for _ in 1:50
        f_next = rhs(z0 .+ half_dt .* f)
        norm(f_next .- f) ≤ T(16) * eps(T) * max(one(T), norm(f_next)) &&
            return z0 .+ Δt .* f_next
        f = f_next
    end
    return z0 .+ Δt .* f
end

# Charged particle equations in (x₁, x₂, v₁, v₂) with H = (v₁² + v₂²)/2 - E₀ x₁ and B₃(x₁) = B₀ + B₁ x₁.
function _charged_particle_B(z, B0, B1)
    b3 = B0 + B1 * z[1]
    z0 = zero(b3)
    o1 = one(b3)
    return [z0 z0 o1 z0; z0 z0 z0 o1; -o1 z0 z0 b3; z0 -o1 -b3 z0]
end

function _charged_particle_B_numeric(z::AbstractVector{<:Real}, B0, B1)
    # Branch on scalar ordering so Symbolics.Num throws and forces the numeric-only fallback path,
    # while real floats and ForwardDiff.Dual still propagate cleanly.
    b3 = z[1] > -Inf ? (B0 + B1 * z[1]) : (B0 + B1 * z[1])
    z0 = zero(b3)
    o1 = one(b3)
    return [z0 z0 o1 z0; z0 z0 z0 o1; -o1 z0 z0 b3; z0 -o1 -b3 z0]
end

function _charged_particle_rhs(z, E0, B0, B1)
    b3 = B0 + B1 * z[1]
    return [z[3], z[4], E0 + b3 * z[4], -b3 * z[3]]
end

# 3D free rigid body on so(3)*: L̇ = L × (I⁻¹ L) = B(L) ∇H(L).
function _rigid_body_B(L)
    z0 = zero(L[1])
    return [z0 -L[3] L[2]; L[3] z0 -L[1]; -L[2] L[1] z0]
end

function _rigid_body_B_numeric(L::AbstractVector{<:Real})
    z0 = L[1] > -Inf ? zero(L[1]) : zero(L[1])
    return [z0 -L[3] L[2]; L[3] z0 -L[1]; -L[2] L[1] z0]
end

function _rigid_body_rhs(L, invI)
    Ω1, Ω2, Ω3 = L[1] * invI[1], L[2] * invI[2], L[3] * invI[3]
    return [L[2] * Ω3 - L[3] * Ω2, L[3] * Ω1 - L[1] * Ω3, L[1] * Ω2 - L[2] * Ω1]
end
