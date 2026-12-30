using GeometricSolvers: LeastSquaresProblem, Options
using LinearAlgebra
using Random
using SparseIdentification
using Test

include(joinpath(@__DIR__, "..", "helpers", "hamiltonian.jl"))

@testset "HamiltonianSINDy column normalisation and two-body gravitational rescue" begin
    # 1D gravitational two-body Hamiltonian:
    #   H(q₁, q₂, p₁, p₂) = p₁²/(2m) + p₂²/(2m) - G m² / |q₁ - q₂|
    # with m = 10^7, G = 1 => a_kin = 5e-8, a_grav = -1e14 (raw ratio 2e21 > 10^20).
    rng = MersenneTwister(4001)
    mass = 1.0e7
    G_const = 1.0
    a_kin64 = 1.0 / (2.0 * mass)
    a_grav64 = -G_const * mass^2
    basis = hamiltonian_basis(polyorder = 2) ⊕
            RationalBasis(Differences(1:2; consecutive = true); powers = (1,))

    function twobody_rhs(z)
        q1, q2, p1, p2 = z
        dq = q2 - q1
        force = G_const * mass^2 * sign(dq) / (dq^2)
        return [p1 / mass, p2 / mass, force, -force]
    end

    function twobody_midpoint(z0, dt)
        z = z0 .+ dt .* twobody_rhs(z0)
        for _ in 1:12
            z = z0 .+ dt .* twobody_rhs((z0 .+ z) ./ 2.0)
        end
        return z
    end

    # Generate 60 diverse well-separated orbital states at scale q_i ~ 1e7, p_i ~ 1e7.
    x64 = Vector{Vector{Float64}}(undef, 60)
    for i in 1:60
        q1 = (1.0 + 0.3 * randn(rng)) * 1.0e7
        sep = (1.8 + 0.4 * rand(rng)) * 1.0e7
        q2 = q1 + sep
        p1 = (0.4 + 0.8 * randn(rng)) * 1.0e7
        p2 = (-0.4 + 0.8 * randn(rng)) * 1.0e7
        x64[i] = [q1, q2, p1, p2]
    end
    dt64 = 1.0e5
    y64 = [twobody_midpoint(z, dt64) for z in x64]

    for T in (Float32, Float64)
        Δt = T(dt64)
        x = [T.(z) for z in x64]
        y = [T.(z) for z in y64]
        data = TrajectoryData(x, y, Δt)

        # Without column normalisation, kinetic terms (5e-8 < λ = 0.05) are deleted.
        res_raw = identify(data,
            HamiltonianSINDy(basis; λ = T(0.05), integrator_timestep = Δt,
                normalize_columns = false))
        a_raw = parameters(res_raw)
        @test a_raw[12] == zero(T)
        @test a_raw[14] == zero(T)

        # With column normalisation, exact 3-term support (12, 14, 15) is recovered and un-rescaled.
        res_norm = identify(data,
            HamiltonianSINDy(basis; λ = T(0.05), integrator_timestep = Δt,
                normalize_columns = true))
        a_norm = parameters(res_norm)
        @test eltype(a_norm) === T
        @test nterms(res_norm) == 3
        @test all(iszero, a_norm[setdiff(1:15, [12, 14, 15])])
        rtol = T === Float32 ? 5.0f-2 : 1e-3
        @test isapprox(a_norm[12], T(a_kin64); rtol)
        @test isapprox(a_norm[14], T(a_kin64); rtol)
        @test isapprox(a_norm[15], T(a_grav64); rtol)
    end

    # Zero-gradient / degenerate-state snapshots with normalize_columns = true.
    for T in (Float32, Float64)
        Δt = T(0.01)
        # All q == 0 => ∂(q²)/∂q = 2q == 0 at every snapshot, so column 3 has exact zero norm
        # and must be excluded from the nonlinear solve (4 active parameters instead of 5).
        p_vals = T.(randn(rng, 20))
        x_deg = [T[zero(T), p] for p in p_vals]
        y_deg = [T[Δt * p, p] for p in p_vals]
        rec_deg = RecordingNLSSolver(NonlinearLeastSquaresSolver(), Int[], Int[])
        res_deg = identify(TrajectoryData(x_deg, y_deg, Δt),
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                normalize_columns = true); solver = rec_deg)
        a_deg = parameters(res_deg)
        @test eltype(a_deg) === T
        @test all(isfinite, a_deg)
        @test a_deg[3] === zero(T)
        @test first(rec_deg.param_lengths) == 4

        # All-zero snapshots: every quadratic column has zero norm, linear columns stay finite.
        x_zero = [zeros(T, 2) for _ in 1:10]
        y_zero = [zeros(T, 2) for _ in 1:10]
        res_zero = identify(TrajectoryData(x_zero, y_zero, Δt),
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                normalize_columns = true))
        a_zero = parameters(res_zero)
        @test eltype(a_zero) === T
        @test all(isfinite, a_zero)
        @test all(iszero, a_zero)

        # Basis containing only quadratic terms on all-zero snapshots: EVERY column has zero norm
        # so the nonlinear solver is bypassed completely.
        rec_allzero = RecordingNLSSolver(NonlinearLeastSquaresSolver(), Int[], Int[])
        res_allzero = identify(TrajectoryData(x_zero, y_zero, Δt),
            HamiltonianSINDy(PolynomialBasis(2); λ = T(0.05), integrator_timestep = Δt,
                normalize_columns = true); solver = rec_allzero)
        a_allzero = parameters(res_allzero)
        @test eltype(a_allzero) === T
        @test all(isfinite, a_allzero)
        @test all(iszero, a_allzero)
        @test isempty(rec_allzero.param_lengths)
    end
end

@testset "HamiltonianSINDy STRidge l2 regularisation" begin
    rng = MersenneTwister(4002)
    x64 = [randn(rng, 2) for _ in 1:40]

    # Independent central-FD Jacobian of `r_fn!(r, a)` for KKT stationarity checks.
    function _fd_jacobian(r_fn!, a::Vector{T}, m::Int) where {T}
        n = length(a)
        J = Matrix{T}(undef, m, n)
        rp = Vector{T}(undef, m)
        rm = Vector{T}(undef, m)
        ap = copy(a)
        am = copy(a)
        for k in 1:n
            δ = cbrt(eps(T)) * max(one(T), abs(a[k]))
            copyto!(ap, a)
            copyto!(am, a)
            ap[k] += δ
            am[k] -= δ
            r_fn!(rp, ap)
            r_fn!(rm, am)
            J[:, k] .= (rp .- rm) ./ (T(2) * δ)
        end
        return J
    end

    for T in (Float32, Float64)
        Δt = T(0.05)
        R = T[cos(Δt) sin(Δt); -sin(Δt) cos(Δt)]
        x = [T.(v) for v in x64]
        y = [R * v for v in x]
        data = TrajectoryData(x, y, Δt)
        data_dup = TrajectoryData(vcat(x, x), vcat(y, y), Δt)
        hfuns = hamiltonian_functions(hamiltonian_basis(polyorder = 2), 1)
        m = length(x) * 2
        inv_sqrt_N = inv(sqrt(T(length(x))))
        stepper = ImplicitMidpointStep()
        flow_res! = SparseIdentification._flow_map_residual(
            stepper, hfuns.ż, x, y, Δt, hfuns.nparam, T)

        # Unconstrained nonlinear 1/√N KKT stationarity with γ = 4.0 (distinguishes √γ = 2
        # from γ = 4 and catches dropping 1/√N residual normalisation).
        γ_exact = T(4.0)
        res_ridge = identify(data,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, γ = γ_exact))
        a_ridge = parameters(res_ridge)
        @test eltype(a_ridge) === T
        r_star = Vector{T}(undef, m)
        flow_res!(r_star, a_ridge)
        J_star = _fd_jacobian(flow_res!, a_ridge, m)
        kkt_uncon = J_star' * r_star .+ γ_exact .* a_ridge
        kkt_tol = T === Float32 ? 1.0f-3 : 1e-7
        @test norm(kkt_uncon) ≤ kkt_tol * (one(T) + norm(γ_exact .* a_ridge))

        # Duplicating every snapshot preserves the exact 1/√N normalised ridge optimum.
        a_ridge_dup = parameters(identify(data_dup,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, γ = γ_exact)))
        @test isapprox(a_ridge_dup, a_ridge; rtol = T === Float32 ? 1.0f-3 : 1e-8)

        # Nonlinear flow map: γ > 0 shrinks parameter norms monotonically.
        a_g0 = parameters(identify(data,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, γ = zero(T))))
        a_g1 = parameters(identify(data,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, γ = T(1e-3))))
        a_g2 = parameters(identify(data,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, γ = T(1e-1))))
        @test eltype(a_g0) === T
        @test eltype(a_g1) === T
        @test eltype(a_g2) === T
        @test norm(a_g2) < norm(a_g1) < norm(a_g0)

        # Sparse recovery with nloops > 0 and γ > 0.
        res_sp = identify(data,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 10, γ = T(1e-6)))
        a_sp = parameters(res_sp)
        @test eltype(a_sp) === T
        @test nterms(res_sp) == 2
        @test all(iszero, a_sp[[1, 2, 4]])
        @test isapprox(a_sp[3], T(0.5); atol = T === Float32 ? 2.0f-2 : 2e-3)
        @test isapprox(a_sp[5], T(0.5); atol = T === Float32 ? 2.0f-2 : 2e-3)

        # Combined normalize_columns = true and γ = 4.0: exact nonlinear KKT stationarity in
        # RMS-normalised coordinates `w = s .* a` (where `s_k = ‖col_k‖ / √N`) + duplication invariance.
        Θ_raw = SparseIdentification._hamiltonian_design_matrix(hfuns, x, T)
        s_cols = [inv_sqrt_N * norm(view(Θ_raw, :, k)) for k in 1:(hfuns.nparam)]
        res_nc = identify(data,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, normalize_columns = true, γ = γ_exact))
        a_nc = parameters(res_nc)
        @test eltype(a_nc) === T
        @test all(isfinite, a_nc)
        flow_res!(r_star, a_nc)
        J_nc = _fd_jacobian(flow_res!, a_nc, m)
        kkt_nc = (J_nc ./ transpose(s_cols))' * r_star .+ γ_exact .* (s_cols .* a_nc)
        @test norm(kkt_nc) ≤ kkt_tol * (one(T) + norm(γ_exact .* (s_cols .* a_nc)))
        @test !isapprox(zeros(T, hfuns.nparam), a_nc; atol = T(1e-4))

        a_nc_dup = parameters(identify(data_dup,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, normalize_columns = true, γ = γ_exact)))
        @test isapprox(a_nc_dup, a_nc; rtol = T === Float32 ? 1.0f-3 : 1e-8)

        # Constrained normalised STRidge with γ = 4.0 on non-unit-norm columns: verifies the
        # ridge penalty acts on RMS-normalised coordinates `D * a` and is invariant to duplication.
        x_sc_r = [T[T(4.0) * v[1], T(0.25) * v[2]] for v in x64]
        y_sc_r = [R * v for v in x_sc_r]
        data_sc_r = TrajectoryData(x_sc_r, y_sc_r, Δt)
        data_sc_r_dup = TrajectoryData(vcat(x_sc_r, x_sc_r), vcat(y_sc_r, y_sc_r), Δt)
        Θ_sc = SparseIdentification._hamiltonian_design_matrix(hfuns, x_sc_r, T)
        s_sc = [inv_sqrt_N * norm(view(Θ_sc, :, k)) for k in 1:(hfuns.nparam)]
        flow_sc! = SparseIdentification._flow_map_residual(
            stepper, hfuns.ż, x_sc_r, y_sc_r, Δt, hfuns.nparam, T)
        C_nr = T[0 0 1 0 1]
        d_nr = T[T(1.0)]
        C_nr_eff = C_nr ./ transpose(s_sc)
        ã_p_nr, Z_nr = SparseIdentification._nullspace_parametrization(C_nr_eff, d_nr)
        a_nr = parameters(identify(data_sc_r,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, normalize_columns = true, γ = γ_exact);
            constraints = LinearConstraints(C_nr, d_nr)))
        @test eltype(a_nr) === T
        @test norm(C_nr * a_nr - d_nr) ≤ 64 * eps(T) * (1 + norm(d_nr))
        flow_sc!(r_star, a_nr)
        J_nr = _fd_jacobian(flow_sc!, a_nr, m)
        ã_nr = s_sc .* a_nr
        kkt_nr = Z_nr' *
                 ((J_nr ./ transpose(s_sc))' * r_star .+ γ_exact .* (ã_nr .- ã_p_nr))
        @test norm(kkt_nr) ≤ kkt_tol * (one(T) + norm(γ_exact .* (ã_nr .- ã_p_nr)))

        a_nr_dup = parameters(identify(data_sc_r_dup,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, normalize_columns = true, γ = γ_exact);
            constraints = LinearConstraints(C_nr, d_nr)))
        @test isapprox(a_nr_dup, a_nr; rtol = T === Float32 ? 1.0f-3 : 1e-8)

        # Underdetermined snapshots (m = 2 < n_free = 5) regularised by γ = 4.0 satisfy KKT.
        data_under = TrajectoryData(x[1:1], y[1:1], Δt)
        flow_under! = SparseIdentification._flow_map_residual(
            stepper, hfuns.ż, x[1:1], y[1:1], Δt, hfuns.nparam, T)
        res_under = identify(data_under,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, γ = γ_exact))
        a_under = parameters(res_under)
        @test eltype(a_under) === T
        @test all(isfinite, a_under)
        r_u = Vector{T}(undef, 2)
        flow_under!(r_u, a_under)
        J_u = _fd_jacobian(flow_under!, a_under, 2)
        @test norm(J_u' * r_u .+ γ_exact .* a_under) ≤
              kkt_tol * (one(T) + norm(γ_exact .* a_under))

        # Constrained STRidge nonlinear KKT stationarity with `fixed`.
        c_cr = fixed(5, 5 => T(0.5))
        a_p_cr, Z_cr = SparseIdentification._nullspace_parametrization(
            Matrix{T}(c_cr.C), Vector{T}(c_cr.d))
        a_cr_unreg = parameters(identify(data,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, γ = zero(T));
            constraints = c_cr))
        a_cr = parameters(identify(data,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                nloops = 0, γ = γ_exact);
            constraints = c_cr))
        @test eltype(a_cr) === T
        flow_res!(r_star, a_cr)
        J_cr = _fd_jacobian(flow_res!, a_cr, m)
        kkt_cr = Z_cr' * (J_cr' * r_star .+ γ_exact .* (a_cr .- a_p_cr))
        @test norm(kkt_cr) ≤ kkt_tol * (one(T) + norm(γ_exact .* (a_cr .- a_p_cr)))
        @test !(a_cr ≈ a_cr_unreg)
    end
end

@testset "HamiltonianSINDy with LinearConstraints" begin
    rng = MersenneTwister(4003)
    x64 = [randn(rng, 2) for _ in 1:50]

    for T in (Float32, Float64)
        Δt = T(0.01)
        h_half = Δt / T(2)
        denom_mid = one(T) + h_half^2
        mid_step(v) = T[((one(T) - h_half ^ 2) * v[1] + Δt * v[2]) / denom_mid,
            (-Δt * v[1] + (one(T) - h_half ^ 2) * v[2]) / denom_mid]
        x = [T.(v) for v in x64]
        y = [mid_step(v) for v in x]
        data = TrajectoryData(x, y, Δt)
        method = HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2)
        tol = 64 * eps(T)
        atol_fit = T === Float32 ? 1.0f-2 : 1e-4

        # `fixed(5, 5 => T(0.5))` (known kinetic energy).
        res_fix = identify(data, method; constraints = fixed(5, 5 => T(0.5)))
        a_fix = parameters(res_fix)
        @test eltype(a_fix) === T
        @test isapprox(a_fix[5], T(0.5); atol = tol)
        @test isapprox(a_fix[3], T(0.5); atol = atol_fit)
        @test all(iszero, a_fix[[1, 2, 4]])
        @test nterms(res_fix) == 2

        # `exclude(5, 1, 2)` preserves Float32 precision and zeros linear terms.
        res_exc = identify(data, method; constraints = exclude(5, 1, 2))
        a_exc = parameters(res_exc)
        @test eltype(a_exc) === T
        @test a_exc[1] == zero(T)
        @test a_exc[2] == zero(T)
        @test isapprox(a_exc[3], T(0.5); atol = atol_fit)
        @test isapprox(a_exc[5], T(0.5); atol = atol_fit)

        # Exchange symmetry a[3] - a[5] = 0.
        C_sym = T[0 0 1 0 -1]
        d_sym = T[0]
        res_sym = identify(data, method; constraints = LinearConstraints(C_sym, d_sym))
        a_sym = parameters(res_sym)
        @test eltype(a_sym) === T
        @test isapprox(a_sym[3], a_sym[5]; atol = tol * (1 + abs(a_sym[3])))
        @test isapprox(a_sym[3], T(0.5); atol = atol_fit)

        # `vcat(fixed(...), exclude(...))`.
        c_vcat = vcat(fixed(5, 5 => T(0.5)), exclude(5, 1, 2))
        res_vcat = identify(data, method; constraints = c_vcat)
        a_vcat = parameters(res_vcat)
        @test eltype(a_vcat) === T
        @test isapprox(a_vcat[5], T(0.5); atol = tol)
        @test a_vcat[1] == zero(T)
        @test a_vcat[2] == zero(T)

        # Nonzero fixed value below threshold (0 < |v| < λ): protected while spurious terms drop.
        v_below = T(0.01)
        res_prot = identify(data, method; constraints = fixed(5, 1 => v_below))
        a_prot = parameters(res_prot)
        @test eltype(a_prot) === T
        @test isapprox(a_prot[1], v_below; atol = tol)
        @test a_prot[2] == zero(T)
        @test a_prot[4] == zero(T)

        # Combined normalize_columns = true + LinearConstraints + γ > 0 on non-unit-norm columns.
        # Scale q ~ 4, p ~ 0.25 so s_3 != s_5 != 1 (forgetting constraint scaling breaks C * a = d).
        x_sc = [T[T(4.0) * v[1], T(0.25) * v[2]] for v in x64]
        y_sc = [mid_step(v) for v in x_sc]
        data_sc = TrajectoryData(x_sc, y_sc, Δt)
        C_sum = T[0 0 1 0 1]
        d_sum = T[T(1.0)]
        res_sum0 = identify(data_sc,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                normalize_columns = true);
            constraints = LinearConstraints(C_sum, d_sum))
        a_sum0 = parameters(res_sum0)
        @test eltype(a_sum0) === T
        @test isapprox(C_sum * a_sum0, d_sum; atol = tol * (1 + norm(d_sum)))
        @test isapprox(a_sum0[3], T(0.5); atol = atol_fit)
        @test isapprox(a_sum0[5], T(0.5); atol = atol_fit)

        # With γ = 1e-7 and Δt = 0.01, normalised ridge bias is O(γ / Δt²) = 1e-3.
        res_sum = identify(data_sc,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                normalize_columns = true, γ = T(1e-7));
            constraints = LinearConstraints(C_sum, d_sum))
        a_sum = parameters(res_sum)
        @test eltype(a_sum) === T
        @test isapprox(C_sum * a_sum, d_sum; atol = tol * (1 + norm(d_sum)))
        @test isapprox(a_sum[3], T(0.5); atol = T === Float32 ? 1.0f-2 : 1e-3)
        @test isapprox(a_sum[5], T(0.5); atol = T === Float32 ? 1.0f-2 : 1e-3)

        # Combined normalize_columns = true + below-threshold `fixed` + γ > 0.
        res_prot_ng = identify(data_sc,
            HamiltonianSINDy(λ = T(0.5), integrator_timestep = Δt, polyorder = 2,
                normalize_columns = true, γ = T(1e-7));
            constraints = fixed(5, 1 => T(0.005)))
        a_prot_ng = parameters(res_prot_ng)
        @test eltype(a_prot_ng) === T
        @test isapprox(a_prot_ng[1], T(0.005); atol = tol)
        @test a_prot_ng[2] == zero(T)
        @test a_prot_ng[4] == zero(T)

        # Constrained system whose particular solution `a_p` sits at the exact midpoint round-off
        # floor (generated by the converged implicit-midpoint map).
        y_mid = y_sc
        data_mid = data_sc
        C_comb = T[0 0 1 0 -1; 0 0 0 0 1]
        d_comb = T[T(0.0), T(0.5)]
        res_comb = identify(data_mid,
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                normalize_columns = true, γ = T(1e-7));
            constraints = LinearConstraints(C_comb, d_comb))
        a_comb = parameters(res_comb)
        @test eltype(a_comb) === T
        @test isapprox(C_comb * a_comb, d_comb; atol = tol * (1 + norm(d_comb)))
        @test isapprox(a_comb[3], T(0.5); atol = tol)
        @test isapprox(a_comb[5], T(0.5); atol = tol)

        # Non-finite target on exact-midpoint data (all other residuals at 0): `_residual_at_roundoff_floor`
        # must reject `Inf` instead of passing `Inf ≤ tol * Inf` and silently returning `a_p`.
        y_mid_inf = copy(y_mid)
        y_mid_inf[1] = T[T(Inf), y_mid[1][2]]
        @test_throws r"^NonlinearLeastSquaresSolver did not converge: code = NONFINITE" identify(
            TrajectoryData(x_sc, y_mid_inf, Δt),
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                normalize_columns = true, γ = T(1e-7));
            constraints = LinearConstraints(C_comb, d_comb))

        # Exchange symmetry under normalize_columns = true with extreme column scale ratio (q ~ 100, p ~ 0.01).
        # With 1/√N RMS column scaling, `s_5 * a_5 ≈ 0.01`, so choose `λ = 0.005` below the true
        # RMS-normalised magnitude of `p²` and above the spurious terms.
        x_ex = [T[T(100.0) * v[1], T(0.01) * v[2]] for v in x64]
        y_ex = [mid_step(v) for v in x_ex]
        res_ex = identify(TrajectoryData(x_ex, y_ex, Δt),
            HamiltonianSINDy(λ = T(0.005), integrator_timestep = Δt, polyorder = 2,
                normalize_columns = true);
            constraints = LinearConstraints(C_sym, d_sym))
        a_ex = parameters(res_ex)
        @test eltype(a_ex) === T
        @test norm(C_sym * a_ex - d_sym) ≤ tol * (1 + norm(d_sym))
        @test isapprox(a_ex[3], T(0.5); atol = T === Float32 ? 2.0f-2 : 1e-3)

        # `_residual_at_roundoff_floor` accounts for `1 / √N` residual normalisation:
        # for N = 16 (`√N = 4`), `8 * eps(T) / 4 = 2 * eps(T)` separates `eps(T)` from `4 * eps(T)`.
        xs_rf = [T[one(T), one(T)] for _ in 1:16]
        ys_rf = [T[one(T), one(T)] for _ in 1:16]
        @test SparseIdentification._residual_at_roundoff_floor(
            fill(eps(T), 32), xs_rf, ys_rf)
        @test !SparseIdentification._residual_at_roundoff_floor(
            fill(T(4) * eps(T), 32), xs_rf, ys_rf)

        # `_stationary_at_roundoff_floor` accepts cancellation-floor stalls and rejects genuine stalls.
        xs_st = [T[T(4.0), T(0.25)] for _ in 1:16]
        ys_st = [T[T(4.0) + T(0.01) * T(0.25), T(0.25) - T(0.01) * T(4.0)] for _ in 1:16]
        r_cancel = fill(T(1e-7), 32)
        @test SparseIdentification._stationary_at_roundoff_floor(
            T(2) * sqrt(eps(T)), r_cancel, xs_st, ys_st)
        @test !SparseIdentification._stationary_at_roundoff_floor(
            T(0.01), fill(T(0.05), 32), xs_st, ys_st)
        @test !SparseIdentification._stationary_at_roundoff_floor(
            T(0.1), r_cancel, xs_st, ys_st)
        @test !SparseIdentification._stationary_at_roundoff_floor(
            T(-1e-8), r_cancel, xs_st, ys_st)
        @test !SparseIdentification._stationary_at_roundoff_floor(
            T(NaN), r_cancel, xs_st, ys_st)
        @test !SparseIdentification._stationary_at_roundoff_floor(
            T(2) * sqrt(eps(T)), vcat(T[T(Inf)], fill(T(1e-7), 31)), xs_st, ys_st)
        # Empty snapshots fall back to `scale = r_norm` and still test `½ g² ≤ 4 ε`.
        @test !SparseIdentification._stationary_at_roundoff_floor(
            T(0.05), T[T(10.0), T(10.0)], Vector{T}[], Vector{T}[])
        @test SparseIdentification._stationary_at_roundoff_floor(
            zero(T), T[T(10.0), T(10.0)], Vector{T}[], Vector{T}[])
        # Overflow safety on extreme-scale snapshots (`abs2(Δx)` would overflow without scaling).
        big_sc = T === Float32 ? Float32(1e25) : 1e200
        xs_big = [T[zero(T), zero(T)]]
        ys_big = [T[big_sc, big_sc]]
        @test SparseIdentification._stationary_at_roundoff_floor(
            sqrt(eps(T)), T[big_sc * T(1e-4), big_sc * T(1e-4)], xs_big, ys_big)
        @test !SparseIdentification._stationary_at_roundoff_floor(
            T(0.02), T[big_sc, big_sc], xs_big, ys_big)

        # Continuous-flow harmonic oscillator snapshots (irreducible O(Δt³)/O(Δt⁵) discretisation
        # residual) converge cleanly with both ImplicitMidpointStep and Gauss2Step (#62).
        c_ex = cos(Float64(Δt))
        s_ex = sin(Float64(Δt))
        exact_flow(v) = T[T(c_ex * Float64(v[1]) + s_ex * Float64(v[2])),
            T(-s_ex * Float64(v[1]) + c_ex * Float64(v[2]))]
        for stepper_ex in (ImplicitMidpointStep(), Gauss2Step())
            for seed_ex in (1, 6, 8, 11)
                rng_ex = MersenneTwister(seed_ex)
                x_cf = [T[T(4.0) * T(randn(rng_ex)), T(0.25) * T(randn(rng_ex))]
                        for _ in 1:40]
                y_cf = [exact_flow(v) for v in x_cf]
                res_cf = identify(TrajectoryData(x_cf, y_cf, Δt),
                    HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                        normalize_columns = true, γ = T(1e-7), stepper = stepper_ex);
                    constraints = LinearConstraints(C_comb, d_comb))
                a_cf = parameters(res_cf)
                @test eltype(a_cf) === T
                @test isapprox(a_cf, T[0, 0, 0.5, 0, 0.5]; atol = tol)
            end
        end

        # Mixed-scale snapshots with a huge equilibrium state must not falsely trigger the
        # round-off-floor early exit under redundant constraints.
        big_val = T === Float32 ? Float32(1e6) : 1e14
        x_fp = vcat([T.(v) for v in x64[1:40]], [T[big_val, zero(T)]])
        y_fp = vcat([T[v[1] + Δt * v[2], v[2]] for v in x_fp[1:40]], [T[big_val, zero(T)]])
        res_fp = identify(TrajectoryData(x_fp, y_fp, Δt), method;
            constraints = exclude(5, 1))
        a_fp = parameters(res_fp)
        @test eltype(a_fp) === T
        @test isapprox(a_fp[5], T(0.5); rtol = T === Float32 ? 1.0f-2 : 1e-4)

        # Fully constrained (rank(C) == 5) bypasses nonlinear solve cleanly.
        c_full = fixed(5, 1 => zero(T), 2 => zero(T), 3 => T(0.5), 4 => zero(T),
            5 => T(0.5))
        res_full = identify(data, method; constraints = c_full)
        a_full = parameters(res_full)
        @test eltype(a_full) === T
        @test isapprox(a_full, T[0, 0, 0.5, 0, 0.5]; atol = tol)

        # Empty 0 × 5 constraint matches unconstrained result.
        c_empty = LinearConstraints(Matrix{T}(undef, 0, 5), T[])
        res_empty = identify(data, method; constraints = c_empty)
        res_uncon = identify(data, method)
        @test parameters(res_empty) == parameters(res_uncon)

        # Error handling: inconsistent constraints, wrong column count, wrong type, non-finite inputs.
        @test_throws r"^ArgumentError: .*inconsistent" identify(data, method;
            constraints = LinearConstraints(T[1 0 0 0 0; 1 0 0 0 0], T[1, 2]))
        @test_throws r"^DimensionMismatch: LinearConstraints has 4 columns, expected 5$" identify(
            data, method; constraints = exclude(4, 1))
        @test_throws r"^ArgumentError: constraints must be nothing or a LinearConstraints" identify(
            data, method; constraints = :bad)
        y_inf = copy(y)
        y_inf[1] = T[T(Inf), T(0.5)]
        @test_throws r"^NonlinearLeastSquaresSolver did not converge: code = NONFINITE" identify(
            TrajectoryData(x, y_inf, Δt), method; constraints = fixed(5, 5 => T(0.5)))
        x_inf = copy(x)
        x_inf[1] = T[T(Inf), T(0.5)]
        @test_throws r"^ArgumentError: symplectic-gradient column \d+ has non-finite norm" identify(
            TrajectoryData(x_inf, y, Δt),
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                normalize_columns = true);
            constraints = fixed(5, 5 => T(0.5)))
    end

    # Subnormal state component under normalize_columns = true + fixed (no LAPACK crash).
    Δt32 = 0.01f0
    x_sub = [Float32[1.0f-40, Float32(i)] for i in 1:20]
    y_sub = [Float32[1.0f-40 + Δt32 * Float32(i), Float32(i)] for i in 1:20]
    a_sub = parameters(identify(TrajectoryData(x_sub, y_sub, Δt32),
        HamiltonianSINDy(λ = 0.05f0, integrator_timestep = Δt32, polyorder = 2,
            normalize_columns = true);
        constraints = fixed(5, 3 => 1.0f0)))
    @test eltype(a_sub) === Float32
    @test all(isfinite, a_sub)
    @test isapprox(a_sub[3], 1.0f0; rtol = 64 * eps(Float32))

    # Multi-scale coupled constraints in HamiltonianSINDy: C couples two large-scale quadratic
    # terms to a smaller-scale linear term without injecting O(s * eps) error into ã_p_perp.
    for (T, scale_q) in ((Float32, 1.0f9), (Float64, 1.0e14))
        Δt_ms = scale_q
        rng_ms = MersenneTwister(4011)
        x_ms = [T.(scale_q .* randn(rng_ms, 2)) for _ in 1:25]
        # Exact implicit midpoint step for H = (1 + 1/s) q + (1/s) q² + (1/s) p² at Δt = s:
        # (q₁ - q₀)/s = (p₀ + p₁)/s and (p₁ - p₀)/s = -(1 + 1/s) - (q₀ + q₁)/s.
        y_ms = [T[x₀[2] - (scale_q + one(T)) / T(2), -x₀[1] - (scale_q + one(T)) / T(2)]
                for x₀ in x_ms]
        C_ms = T[0 0 1 0 -1; -1 0 0 0 1]
        d_ms = T[zero(T), -one(T)]
        a_ms = parameters(identify(TrajectoryData(x_ms, y_ms, Δt_ms),
            HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt_ms, polyorder = 2,
                nloops = 0, normalize_columns = true);
            constraints = LinearConstraints(C_ms, d_ms),
            solver = NonlinearLeastSquaresSolver(;
                options = Options(T; f_reltol = zero(T), f_abstol = zero(T),
                x_abstol = zero(T)))))
        @test eltype(a_ms) === T
        @test isapprox(a_ms[1], one(T) + inv(scale_q); rtol = 64 * eps(T))
        @test isapprox(a_ms[3], inv(scale_q); rtol = 64 * eps(T))
        @test isapprox(a_ms[5], inv(scale_q); rtol = 64 * eps(T))
    end

    # Translated Float32 trajectory whose nonzero displacement sits below 8 * eps(Float32) * |x₀|
    # must still invoke the nonlinear solver and recover H = 0.5 p rather than returning zero.
    d_trans_big = TrajectoryData(
        [Float32[1_000_000.0f0, 0.0f0]], [Float32[1_000_000.5f0, 0.0f0]], 1.0f0)
    d_trans_zero = TrajectoryData(
        [Float32[0.0f0, 0.0f0]], [Float32[0.5f0, 0.0f0]], 1.0f0)
    m_trans = HamiltonianSINDy(; polyorder = 1, λ = 0.05f0, integrator_timestep = 1.0f0)
    a_trans_big = parameters(identify(d_trans_big, m_trans; constraints = exclude(2, 1)))
    a_trans_zero = parameters(identify(d_trans_zero, m_trans; constraints = exclude(2, 1)))
    @test eltype(a_trans_big) === Float32
    @test a_trans_big[1] === 0.0f0
    @test isapprox(a_trans_big[2], 0.5f0; rtol = 1.0f-4)
    @test isapprox(a_trans_big, a_trans_zero; rtol = 1.0f-4)
end
