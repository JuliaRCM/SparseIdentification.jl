using AbstractNeuralNetworks: Linear, NestedSymbolicChain, PolynomialLayer
using GeometricBase: GeometricBase
using GeometricEquations: GeometricEquations, HODEProblem, ODEProblem
using GeometricIntegrators: ImplicitMidpoint, integrate
using GeometricSolvers: LeastSquaresProblem
using LinearAlgebra
using Random
using SparseIdentification
using Symbolics: Symbolics, Differential, Num, expand_derivatives, substitute
using Test

include(joinpath(@__DIR__, "..", "helpers", "allocations.jl"))
include(joinpath(@__DIR__, "..", "helpers", "hamiltonian.jl"))

@testset "3D free rigid body on so(3)* (odd-dimensional Poisson)" begin
    rng = MersenneTwister(5201)
    I_moments64 = (1.0, 2.0, 4.0)
    invI64 = 1.0 ./ I_moments64
    L_samples64 = [randn(rng, 3) for _ in 1:80]

    # Basis PolynomialBasis(2) in 3 variables (L₁, L₂, L₃):
    #   1: L₁², 2: L₁L₂, 3: L₁L₃, 4: L₂², 5: L₂L₃, 6: L₃²
    # True H = 0.5 L₁² + 0.25 L₂² + 0.125 L₃²; Casimir C = L₁² + L₂² + L₃².
    basis_rb = PolynomialBasis(2)

    for T in (Float32, Float64)
        invI = T.(invI64)
        a_true = T[0.5, 0.0, 0.0, 0.25, 0.0, 0.125]
        L_vec = [T.(v) for v in L_samples64]
        L_mat = reduce(hcat, L_vec)
        dL_mat = reduce(hcat, [_rigid_body_rhs(L, invI) for L in L_vec])
        sd_rb = SINDyData(L_mat, dL_mat)

        ps_rb = PoissonStructure(_rigid_body_B)
        ps_rb_num = PoissonStructure(_rigid_body_B_numeric)
        atol_lin = T === Float32 ? 1.0f-3 : 1e-5
        atol_flow = T === Float32 ? 1.0f-3 : 1e-4

        # SINDyData unconstrained (modulo Casimir ‖L‖²): exact relative differences and vector field.
        res_unc = identify(sd_rb, HamiltonianSINDy(basis_rb; λ = T(0.05), structure = ps_rb))
        a_unc = parameters(res_unc)
        @test eltype(a_unc) === T
        @test statedimension(res_unc) == 3
        @test all(iszero, a_unc[[2, 3, 5]])
        @test isapprox(a_unc[1] - a_unc[6], T(0.375); atol = atol_lin)
        @test isapprox(a_unc[4] - a_unc[6], T(0.125); atol = atol_lin)
        vf_unc = HamiltonianSINDyVectorField(res_unc)
        for L in L_vec[1:10]
            @test isapprox(vf_unc(zeros(T, 3), L), _rigid_body_rhs(L, invI); atol = atol_lin)
        end

        # SINDyData Casimir-gauge-fixed via `fixed`: recovers exact 1/(2 I_k) coefficients.
        res_fix = identify(
            sd_rb, HamiltonianSINDy(basis_rb; λ = T(0.05), structure = ps_rb);
            constraints = fixed(6, 6 => T(0.125)))
        a_fix = parameters(res_fix)
        @test eltype(a_fix) === T
        @test nterms(res_fix) == 3
        @test all(iszero, a_fix[[2, 3, 5]])
        @test isapprox(a_fix, a_true; atol = atol_lin)

        # Non-concrete Matrix{Real} snapshots on 3D rigid body.
        res_real = identify(SINDyData(Matrix{Real}(L_mat), Matrix{Real}(dL_mat)),
            HamiltonianSINDy(basis_rb; λ = T(0.05), structure = ps_rb);
            constraints = fixed(6, 6 => T(0.125)))
        @test eltype(parameters(res_real)) === T
        @test isapprox(parameters(res_real), a_true; atol = atol_lin)

        # TrajectoryData flow-map (implicit midpoint pairs, multi-seed, symbolic & numeric-only).
        Δt = T(0.02)
        rhs_rb(L) = _rigid_body_rhs(L, invI)
        for seed in (5211, 5212, 5213)
            rng_s = MersenneTwister(seed)
            xs_rb = [T.(randn(rng_s, 3)) for _ in 1:60]
            ys_rb = [_noncanon_midpoint_step(rhs_rb, x, Δt) for x in xs_rb]
            td_rb = TrajectoryData(xs_rb, ys_rb, Δt)

            res_trb = identify(td_rb,
                HamiltonianSINDy(basis_rb; λ = T(0.05), integrator_timestep = Δt,
                    structure = ps_rb);
                constraints = fixed(6, 6 => T(0.125)))
            a_trb = parameters(res_trb)
            @test eltype(a_trb) === T
            @test nterms(res_trb) == 3
            @test all(iszero, a_trb[[2, 3, 5]])
            @test isapprox(a_trb, a_true; atol = atol_flow)

            if seed == 5211
                # Unconstrained TrajectoryData modulo Casimir (using γ = 1e-8 for rank-deficient nullspace).
                res_trb_unc = identify(td_rb,
                    HamiltonianSINDy(basis_rb; λ = T(0.05), integrator_timestep = Δt,
                        γ = T(1e-8), structure = ps_rb))
                a_tu = parameters(res_trb_unc)
                @test eltype(a_tu) === T
                @test all(iszero, a_tu[[2, 3, 5]])
                @test isapprox(a_tu[1] - a_tu[6], T(0.375); atol = atol_flow)
                @test isapprox(a_tu[4] - a_tu[6], T(0.125); atol = atol_flow)

                # Numeric-only PoissonStructure on 3D rigid body TrajectoryData.
                res_trb_num = identify(td_rb,
                    HamiltonianSINDy(basis_rb; λ = T(0.05), integrator_timestep = Δt,
                        structure = ps_rb_num);
                    constraints = fixed(6, 6 => T(0.125)))
                @test eltype(parameters(res_trb_num)) === T
                @test isapprox(parameters(res_trb_num), a_true; atol = atol_flow)
            end
        end

        # ODEProblem round-trip integration: preserves both H(L) and Casimir ‖L‖² to < 1e-4.
        L0 = T[1.2, 0.7, -0.5]
        prob_rb = ODEProblem(res_fix, (zero(T), T(2.0)), T(0.01), L0)
        @test prob_rb isa ODEProblem
        inv_rb = GeometricEquations.invariants(prob_rb)
        @test haskey(inv_rb, :H)
        sol_rb = integrate(prob_rb, ImplicitMidpoint())
        @test all(n -> all(isfinite, sol_rb.q[n]), eachindex(sol_rb.q))

        H0 = inv_rb.H(zero(T), sol_rb.q[0], prob_rb.parameters)
        C0 = sum(abs2, sol_rb.q[0])
        H_drift = maximum(
            abs(inv_rb.H(sol_rb.t[n], sol_rb.q[n], prob_rb.parameters) - H0) / abs(H0)
        for n in eachindex(sol_rb.q))
        C_drift = maximum(abs(sum(abs2, sol_rb.q[n]) - C0) / C0
        for n in eachindex(sol_rb.q))
        @test H_drift < T(1e-4)
        @test C_drift < T(1e-4)

        _, H_rel_err = SparseIdentification.GeometricSolutions.compute_invariant_error(
            sol_rb.t, sol_rb.q, prob_rb.parameters, inv_rb.H)
        @test maximum(abs, H_rel_err) < T(1e-4)

        # HODEProblem and degreesoffreedom refuse odd-dimensional Poisson result.
        @test_throws r"^ArgumentError: degreesoffreedom is only defined for canonical Hamiltonian systems" degreesoffreedom(
            res_fix)
        @test_throws r"^ArgumentError: HODEProblem requires a canonical HamiltonianSINDyResult" HODEProblem(
            res_fix, (zero(T), T(1.0)), T(0.01), L0, L0)
    end
end

@testset "HamiltonianSINDyVectorField bounds and parameter updates" begin
    basis2 = hamiltonian_basis(polyorder = 2)
    B2_const = [0.0 1.0; -1.0 0.0]

    for T in (Float32, Float64)
        # Canonical 2D harmonic oscillator: H = 0.5 (q² + p²), rescaled via `similar`.
        hf_can = hamiltonian_functions(basis2, 1)
        m_can = HamiltonianSINDy(basis2; λ = T(0.05))
        a_can = T[0.0, 0.0, 0.5, 0.0, 0.5]
        res_can = HamiltonianSINDyResult(m_can, a_can, hf_can)

        prob_can = ODEProblem(res_can, (zero(T), T(1.0)), T(0.01), T[1.0, 0.0])
        a_new_can = T[0.0, 0.0, 2.0, 0.0, 2.0]
        prob_can_sim = similar(prob_can; parameters = (a = a_new_can,))
        dz_orig = zeros(T, 2)
        dz_sim = zeros(T, 2)
        z_probe = T[0.7, -0.4]
        prob_can.functions.v(dz_orig, zero(T), z_probe, prob_can.parameters)
        prob_can_sim.functions.v(dz_sim, zero(T), z_probe, prob_can_sim.parameters)
        @test isapprox(dz_sim, T(4) .* dz_orig; rtol = 16 * eps(T))
        sol_can_sim = integrate(prob_can_sim, ImplicitMidpoint())
        # With H = 2(q² + p²), ω = 4 so (q(1), p(1)) = (cos(4), -sin(4)).
        @test isapprox(sol_can_sim.q[end], T[cos(4.0), -sin(4.0)]; atol = T(1e-2))
        inv_can = GeometricEquations.invariants(prob_can_sim)
        H0_can = inv_can.H(zero(T), sol_can_sim.q[0], prob_can_sim.parameters)
        @test isapprox(H0_can, T(2.0); rtol = 16 * eps(T))
        H_drift_can = maximum(
            abs(inv_can.H(sol_can_sim.t[n], sol_can_sim.q[n], prob_can_sim.parameters) -
                H0_can) / abs(H0_can) for n in eachindex(sol_can_sim.q))
        @test H_drift_can < T(1e-4)

        # Noncanonical 3D rigid body: `similar` updates both dynamics and invariant H.
        basis_rb = PolynomialBasis(2)
        hf_rb = hamiltonian_functions(
            basis_rb, 3; structure = PoissonStructure(_rigid_body_B))
        m_rb = HamiltonianSINDy(
            basis_rb; λ = T(0.05), structure = PoissonStructure(_rigid_body_B))
        a_rb = T[0.5, 0.0, 0.0, 0.25, 0.0, 0.125]
        res_rb = HamiltonianSINDyResult(m_rb, a_rb, hf_rb)
        L0 = T[1.2, 0.7, -0.5]
        prob_rb = ODEProblem(res_rb, (zero(T), T(1.0)), T(0.01), L0)
        a_new_rb = T[1.0, 0.0, 0.0, 0.5, 0.0, 0.25]
        prob_rb_sim = similar(prob_rb; parameters = (a = a_new_rb,))
        dL_orig = zeros(T, 3)
        dL_sim = zeros(T, 3)
        prob_rb.functions.v(dL_orig, zero(T), L0, prob_rb.parameters)
        prob_rb_sim.functions.v(dL_sim, zero(T), L0, prob_rb_sim.parameters)
        @test isapprox(dL_sim, T(2) .* dL_orig; rtol = 16 * eps(T))
        sol_rb_sim = integrate(prob_rb_sim, ImplicitMidpoint())
        inv_rb = GeometricEquations.invariants(prob_rb_sim)
        H0_rb = inv_rb.H(zero(T), sol_rb_sim.q[0], prob_rb_sim.parameters)
        H0_rb_orig = GeometricEquations.invariants(prob_rb).H(
            zero(T), L0, prob_rb.parameters)
        @test isapprox(H0_rb, T(2) * H0_rb_orig; rtol = 16 * eps(T))
        H_drift_rb = maximum(
            abs(inv_rb.H(sol_rb_sim.t[n], sol_rb_sim.q[n], prob_rb_sim.parameters) -
                H0_rb) /
            abs(H0_rb) for n in eachindex(sol_rb_sim.q))
        @test H_drift_rb < T(1e-4)

        # 4-arg callback uses stored coefficients for `nothing` and `NullParameters()`,
        # validates non-null `params`, and allocates 0 B on valid 2-arg and 4-arg calls.
        vf_can = HamiltonianSINDyVectorField(res_can)
        dz_2 = vf_can(zeros(T, 2), z_probe)
        dz_nothing = vf_can(zeros(T, 2), zero(T), z_probe, nothing)
        dz_null = vf_can(zeros(T, 2), zero(T), z_probe, GeometricBase.NullParameters())
        @test dz_nothing == dz_2
        @test dz_null == dz_2
        dz_alloc = zeros(T, 2)
        p_can = (a = a_can,)
        @test min_allocated(vf_can, dz_alloc, z_probe) == 0
        @test min_allocated(vf_can, dz_alloc, zero(T), z_probe, nothing) == 0
        @test min_allocated(vf_can, dz_alloc, zero(T), z_probe, p_can) == 0
        vf_rb = HamiltonianSINDyVectorField(res_rb)
        dL_alloc = zeros(T, 3)
        p_rb = (a = a_rb,)
        @test min_allocated(vf_rb, dL_alloc, L0) == 0
        @test min_allocated(vf_rb, dL_alloc, zero(T), L0, p_rb) == 0
        @test_throws r"^ArgumentError: parameters must provide an AbstractVector field :a" vf_can(
            zeros(T, 2), zero(T), z_probe, (b = one(T),))
        @test_throws r"^DimensionMismatch: parameters\.a has length 2, expected 5$" vf_can(
            zeros(T, 2), zero(T), z_probe, (a = T[1.0, 2.0],))
        @test_throws r"^ArgumentError: offset arrays are not supported" vf_can(
            zeros(T, 2), zero(T), z_probe, (a = ZeroBasedStateVector(a_can),))
    end

    # Bounds and 1-based indexing checks across canonical, constant, symbolic Poisson,
    # and numeric Poisson vector fields (2-arg, 4-arg, and via ODEProblem).
    let
        hf_can = hamiltonian_functions(basis2, 1)
        res_can = HamiltonianSINDyResult(
            HamiltonianSINDy(basis2; λ = 0.05), [0.0, 0.0, 0.5, 0.0, 0.5], hf_can)

        hf_cs = hamiltonian_functions(basis2, 2; structure = ConstantStructure(B2_const))
        res_cs = HamiltonianSINDyResult(
            HamiltonianSINDy(basis2; λ = 0.05, structure = ConstantStructure(B2_const)),
            [0.0, 0.0, 0.5, 0.0, 0.5], hf_cs)

        basis_rb = PolynomialBasis(2)
        hf_psym = hamiltonian_functions(
            basis_rb, 3; structure = PoissonStructure(_rigid_body_B))
        res_psym = HamiltonianSINDyResult(
            HamiltonianSINDy(basis_rb; λ = 0.05, structure = PoissonStructure(_rigid_body_B)),
            [0.5, 0.0, 0.0, 0.25, 0.0, 0.125], hf_psym)

        hf_pnum = hamiltonian_functions(
            basis_rb, 3; structure = PoissonStructure(_rigid_body_B_numeric))
        res_pnum = HamiltonianSINDyResult(
            HamiltonianSINDy(
                basis_rb; λ = 0.05, structure = PoissonStructure(_rigid_body_B_numeric)),
            [0.5, 0.0, 0.0, 0.25, 0.0, 0.125], hf_pnum)

        for (res, nd) in ((res_can, 2), (res_cs, 2), (res_psym, 3), (res_pnum, 3))
            vf = HamiltonianSINDyVectorField(res)
            z_ok = ones(Float64, nd)
            dz_ok = zeros(Float64, nd)
            z_short = ones(Float64, nd - 1)
            z_long = ones(Float64, nd + 1)
            dz_short = zeros(Float64, nd - 1)
            dz_long = zeros(Float64, nd + 1)
            params = (a = parameters(res),)

            z_short_rx = Regex(
                "^DimensionMismatch: HamiltonianSINDyVectorField expects state vector z of length $nd, got $(nd - 1)\$")
            z_long_rx = Regex(
                "^DimensionMismatch: HamiltonianSINDyVectorField expects state vector z of length $nd, got $(nd + 1)\$")
            dz_short_rx = Regex(
                "^DimensionMismatch: HamiltonianSINDyVectorField expects output vector dz of length $nd, got $(nd - 1)\$")
            dz_long_rx = Regex(
                "^DimensionMismatch: HamiltonianSINDyVectorField expects output vector dz of length $nd, got $(nd + 1)\$")

            # 2-argument and 4-argument length checks.
            @test_throws z_short_rx vf(dz_ok, z_short)
            @test_throws z_long_rx vf(dz_ok, z_long)
            @test_throws dz_short_rx vf(dz_short, z_ok)
            @test_throws dz_long_rx vf(dz_long, z_ok)
            @test_throws z_short_rx vf(dz_ok, 0.0, z_short, params)
            @test_throws z_long_rx vf(dz_ok, 0.0, z_long, params)
            @test_throws dz_short_rx vf(dz_short, 0.0, z_ok, params)
            @test_throws dz_long_rx vf(dz_long, 0.0, z_ok, params)

            # 1-based indexing checks on z and dz.
            @test_throws r"^ArgumentError: offset arrays are not supported" vf(
                dz_ok, ZeroBasedStateVector(z_ok))
            @test_throws r"^ArgumentError: offset arrays are not supported" vf(
                ZeroBasedStateVector(dz_ok), z_ok)
            @test_throws r"^ArgumentError: offset arrays are not supported" vf(
                dz_ok, 0.0, ZeroBasedStateVector(z_ok), params)
            @test_throws r"^ArgumentError: offset arrays are not supported" vf(
                ZeroBasedStateVector(dz_ok), 0.0, z_ok, params)

            # Short initial condition via ODEProblem throws DimensionMismatch instead of OOB.
            prob_short = ODEProblem(res, (0.0, 0.05), 0.01, z_short)
            @test_throws z_short_rx prob_short.functions.v(
                zeros(Float64, nd - 1), 0.0, z_short, prob_short.parameters)
            @test_throws z_short_rx integrate(prob_short, ImplicitMidpoint())
        end

        # Constructor guards for invalid statedim, offset coefficients, or mismatched result coefficients.
        @test_throws r"^ArgumentError: HamiltonianSINDyVectorField state dimension must be ≥ 2, got 1$" HamiltonianSINDyVectorField(
            parameters(res_can), hf_can.ż, 1)
        @test_throws r"^ArgumentError: offset arrays are not supported" HamiltonianSINDyVectorField(
            ZeroBasedStateVector(parameters(res_can)), hf_can.ż, 2)
        res_bad_coeffs = HamiltonianSINDyResult(
            HamiltonianSINDy(basis2; λ = 0.05), [0.5, 0.5], hf_can)
        @test_throws r"^DimensionMismatch: result\.coefficients has length 2, expected 5$" HamiltonianSINDyVectorField(
            res_bad_coeffs)
    end
end

@testset "Complex ConstantStructure with real data and Float32 precision" begin
    rng = MersenneTwister(5301)
    X64 = randn(rng, 2, 50)
    dX64 = reduce(hcat, [[X64[2, j], -X64[1, j]] for j in 1:50])
    Δt64 = 0.01
    xs64 = [randn(rng, 2) for _ in 1:50]
    ys64 = [_noncanon_midpoint_step(z -> [z[2], -z[1]], x, Δt64) for x in xs64]

    # For B = [0 im; -im 0] and H = -0.5im (q² + p²), B ∇H = [p, -q] (real dynamics).
    # Complex ConstantStructure promotes T to complex(T) while preserving real precision T.
    for (T_real, T_struct, T_exp) in (
        (Float64, ComplexF64, ComplexF64),
        (Float32, ComplexF32, ComplexF32),
        (Float32, ComplexF64, ComplexF32)
    )
        B_c = T_struct[0 im; -im 0]
        a_expected = T_exp[0, 0, -T_exp(0.5im), 0, -T_exp(0.5im)]
        atol_lin = T_real === Float32 ? 1.0f-3 : 1e-6
        atol_flow = T_real === Float32 ? 1.0f-2 : 1e-4

        sd = SINDyData(T_real.(X64), T_real.(dX64))
        res_sd = identify(sd,
            HamiltonianSINDy(λ = T_real(0.05), polyorder = 2;
                structure = ConstantStructure(B_c)))
        @test eltype(parameters(res_sd)) === T_exp
        @test isapprox(parameters(res_sd), a_expected; atol = atol_lin)

        Δt = T_real(Δt64)
        td = TrajectoryData([T_real.(x) for x in xs64], [T_real.(y) for y in ys64], Δt)
        res_td = identify(td,
            HamiltonianSINDy(λ = T_real(0.05), integrator_timestep = Δt, polyorder = 2;
                structure = ConstantStructure(B_c)))
        @test eltype(parameters(res_td)) === T_exp
        @test isapprox(parameters(res_td), a_expected; atol = atol_flow)
    end

    # Real Float64 or Int ConstantStructure on Float32 data MUST preserve Float32 precision.
    sd32 = SINDyData(Float32.(X64), Float32.(dX64))
    td32 = TrajectoryData(
        [Float32.(x) for x in xs64], [Float32.(y) for y in ys64], 0.01f0)
    a32_expected = Float32[0.0, 0.0, 0.5, 0.0, 0.5]
    for B_real in (Float64[0 1; -1 0], Int[0 1; -1 0])
        res_sd32 = identify(sd32,
            HamiltonianSINDy(λ = 0.05f0, polyorder = 2;
                structure = ConstantStructure(B_real)))
        @test eltype(parameters(res_sd32)) === Float32
        @test isapprox(parameters(res_sd32), a32_expected; atol = 1.0f-3)

        res_td32 = identify(td32,
            HamiltonianSINDy(λ = 0.05f0, integrator_timestep = 0.01f0, polyorder = 2;
                structure = ConstantStructure(B_real)))
        @test eltype(parameters(res_td32)) === Float32
        @test isapprox(parameters(res_td32), a32_expected; atol = 1.0f-2)
    end
end

@testset "GeometricBase.equations for HamiltonianSINDyResult and HamiltonianSINDyVectorField" begin
    rng = MersenneTwister(5401)
    # 1) Canonical Hamiltonian: H = 0.7 q² + 1.3 p² => q̇ = +2.6 p, ṗ = -1.4 q.
    X2_64 = randn(rng, 2, 80)
    dX2_64 = vcat(2.6 .* X2_64[2:2, :], -1.4 .* X2_64[1:1, :])
    q_sym = Symbolics.variables(:q, 1:1)
    p_sym = Symbolics.variables(:p, 1:1)

    for T in (Float32, Float64)
        res_can = identify(SINDyData(T.(X2_64), T.(dX2_64)),
            HamiltonianSINDy(λ = T(0.05), polyorder = 2))
        vf_can = HamiltonianSINDyVectorField(res_can)

        H_eq = equations(res_can)
        ż_eq = equations(vf_can)
        @test H_eq isa Num
        @test ż_eq isa Vector{Num}
        @test length(ż_eq) == 2

        # Inactive cross-term q*p is absent.
        @test isequal(
            expand_derivatives(Differential(q_sym[1])(Differential(p_sym[1])(H_eq))),
            Num(0))

        # Numerical substitution agrees with H and B∇H (with sign q̇ = +∂H/∂p, ṗ = -∂H/∂q).
        zv = T[0.9, -0.4]
        dz = zeros(T, 2)
        vf_can(dz, zv)
        subs = Dict(q_sym[1] => zv[1], p_sym[1] => zv[2])
        H_val = T(Symbolics.value(substitute(H_eq, subs; fold = Val(true))))
        H_num = res_can.hamiltonian.H(
            zero(T), T[zv[1]], T[zv[2]], (a = parameters(res_can),))
        @test isapprox(H_val, H_num; rtol = 8 * eps(T), atol = 8 * eps(T))

        ż_vals = [T(Symbolics.value(substitute(e, subs; fold = Val(true)))) for e in ż_eq]
        @test isapprox(ż_vals, dz; rtol = 8 * eps(T), atol = 8 * eps(T))
        # Ensure B∇H differs from raw ∇H = [1.4 q, 2.6 p].
        @test !(ż_vals ≈ T[1.4 * zv[1], 2.6 * zv[2]])

        # ODEProblem attaches live symbolic equations synced with prob.functions.v.coefficients.
        prob_can = ODEProblem(res_can, (zero(T), one(T)), T(0.1), zv)
        @test isequal(equations(prob_can.functions.v), ż_eq)
        prob_can.functions.v.coefficients .= zero(T)
        @test all(e -> isequal(e, Num(0)), equations(prob_can.functions.v))

        # All-zero coefficients give exact Num(0) and [Num(0), Num(0)].
        res_zero = HamiltonianSINDyResult(
            res_can.method, zeros(T, res_can.hamiltonian.nparam), res_can.hamiltonian)
        vf_zero = HamiltonianSINDyVectorField(res_zero)
        @test isequal(equations(res_zero), Num(0))
        @test all(e -> isequal(e, Num(0)), equations(vf_zero))
    end

    # 2) ConstantStructure in 3D: B skew with non-unit entries.
    B_const = [0.0 1.2 -0.5; -1.2 0.0 0.8; 0.5 -0.8 0.0]
    X3 = randn(rng, 3, 100)
    ∇H3(z) = [1.4 * z[1], 0.6 * z[2], 2.2 * z[3]]
    dX3 = reduce(hcat, [B_const * ∇H3(X3[:, j]) for j in axes(X3, 2)])
    res_const = identify(SINDyData(X3, dX3),
        HamiltonianSINDy(λ = 0.05, polyorder = 2; structure = ConstantStructure(B_const)))
    vf_const = HamiltonianSINDyVectorField(res_const)
    z3_sym = Symbolics.variables(:z, 1:3)
    H_c = equations(res_const)
    ż_c = equations(vf_const)
    @test H_c isa Num
    @test ż_c isa Vector{Num}
    @test length(ż_c) == 3
    zv3 = [0.7, -0.5, 1.1]
    dz3 = zeros(3)
    vf_const(dz3, zv3)
    subs3 = Dict(z3_sym[i] => zv3[i] for i in 1:3)
    @test isapprox(
        [Symbolics.value(substitute(e, subs3; fold = Val(true))) for e in ż_c], dz3;
        rtol = 8 * eps(Float64), atol = 8 * eps(Float64))

    # 3) Symbolic PoissonStructure: rigid body B(z) = [0 -z3 z2; z3 0 -z1; -z2 z1 0].
    B_rb(z) = [zero(z[1]) -z[3] z[2]; z[3] zero(z[1]) -z[1]; -z[2] z[1] zero(z[1])]
    dX_rb = reduce(hcat, [B_rb(X3[:, j]) * ∇H3(X3[:, j]) for j in axes(X3, 2)])
    res_rb = identify(SINDyData(X3, dX_rb),
        HamiltonianSINDy(λ = 0.05, polyorder = 2; structure = PoissonStructure(B_rb)))
    vf_rb = HamiltonianSINDyVectorField(res_rb)
    H_rb = equations(res_rb)
    ż_rb = equations(vf_rb)
    @test H_rb isa Num
    @test ż_rb isa Vector{Num}
    dz_rb = zeros(3)
    vf_rb(dz_rb, zv3)
    @test isapprox(
        [Symbolics.value(substitute(e, subs3; fold = Val(true))) for e in ż_rb], dz_rb;
        rtol = 8 * eps(Float64), atol = 8 * eps(Float64))

    # 4) Numeric-only PoissonStructure: equations(result) works, equations(vf) throws.
    B_num_only(z) = (
        zf = Float64.(z); [0.0 -zf[3] zf[2]; zf[3] 0.0 -zf[1]; -zf[2] zf[1] 0.0])
    res_num = identify(SINDyData(X3, dX_rb),
        HamiltonianSINDy(λ = 0.05, polyorder = 2; structure = PoissonStructure(B_num_only)))
    vf_num = HamiltonianSINDyVectorField(res_num)
    @test equations(res_num) isa Num
    @test_throws r"^ArgumentError: symbolic equations are unavailable for this HamiltonianSINDyVectorField" equations(
        vf_num)

    # 5) Raw 3-arg HamiltonianSINDyVectorField without symbolic expressions throws,
    #    and 5-arg constructor validates a_vars length against coefficients.
    hf_raw = hamiltonian_functions(1, 2, 0)
    vf_raw = HamiltonianSINDyVectorField(ones(hf_raw.nparam), hf_raw.ż, 2)
    @test_throws r"^ArgumentError: symbolic equations are unavailable for this HamiltonianSINDyVectorField" equations(
        vf_raw)
    @test_throws r"^DimensionMismatch: a_vars has length 2, expected 5 to match coefficients$" HamiltonianSINDyVectorField(
        ones(5), hf_raw.ż, 2, hf_raw.ż_expr, hf_raw.a_vars[1:2])
    @test_throws r"^DimensionMismatch: a_vars has length 5, expected 2 to match coefficients$" HamiltonianSINDyVectorField(
        ones(2), hf_raw.ż, 2, hf_raw.ż_expr, hf_raw.a_vars)

    # 6) Defensive copy of caller coefficients & synchronization of equations(vf) with vf.coefficients.
    let
        c_mut = copy(parameters(res_rb))
        res_mut = HamiltonianSINDyResult(res_rb.method, c_mut, res_rb.hamiltonian)
        vf_mut = HamiltonianSINDyVectorField(res_mut)
        eq_orig = equations(vf_mut)
        c_mut .= 0.0
        @test vf_mut.coefficients == parameters(res_rb)
        @test isequal(equations(vf_mut), eq_orig)
        # Mutating vf.coefficients in place keeps equations(vf) in sync with vf(dz, z).
        vf_mut.coefficients .= 0.0
        @test all(e -> isequal(e, Num(0)), equations(vf_mut))
    end

    # 7) Parameterless Chain dispatch in strip_constants and hamiltonian_functions.
    let
        z2 = Symbolics.variables(:z, 1:2)
        ch_const = NestedSymbolicChain(PolynomialLayer(2, 1; include_constant = true))
        φ_stripped = strip_constants(ch_const, z2)
        @test length(φ_stripped) == 2
        @test isequal(φ_stripped, Num[z2[1], z2[2]])

        ch_poly2 = NestedSymbolicChain(PolynomialLayer(2, 2; include_constant = true))
        hf_ch = hamiltonian_functions(ch_poly2, 1)
        @test hf_ch.nparam == 5
        dz_ch = zeros(2)
        hf_ch.ż(dz_ch, [1.5, -0.7], [0.0, 0.0, 0.5, 0.0, 0.5])
        @test isapprox(dz_ch, [-0.7, -1.5]; rtol = 8 * eps(Float64))
    end

    # 8) Parametric Chain HamiltonianSINDy with ConstantStructure (real & complex) and
    #    PoissonStructure (symbolic & numeric-only).
    let
        ch3 = NestedSymbolicChain(
            PolynomialLayer(3, 2; include_constant = false), Linear(9, 1))
        res_p_const = identify(SINDyData(X3, dX3),
            HamiltonianSINDy(ch3; λ = 0.05, structure = ConstantStructure(B_const)))
        vf_p_const = HamiltonianSINDyVectorField(res_p_const)
        @test equations(res_p_const) isa Num
        ż_pc = equations(vf_p_const)
        @test ż_pc isa Vector{Num}
        @test length(ż_pc) == 3
        dz_pc = zeros(3)
        vf_p_const(dz_pc, zv3)
        @test isapprox(dz_pc, B_const * ∇H3(zv3); atol = 1e-6)
        @test isapprox(
            [Symbolics.value(substitute(e, subs3; fold = Val(true))) for e in ż_pc], dz_pc;
            rtol = 8 * eps(Float64), atol = 8 * eps(Float64))

        # Complex ConstantStructure with parametric Chain hits non-real _ConstantPoissonField branch.
        ch2 = NestedSymbolicChain(
            PolynomialLayer(2, 2; include_constant = false), Linear(5, 1))
        B_im = ComplexF64[0 im; -im 0]
        dX2_im = vcat(X2_64[2:2, :], -X2_64[1:1, :])
        res_p_im = identify(SINDyData(X2_64, dX2_im),
            HamiltonianSINDy(ch2; λ = 0.05, structure = ConstantStructure(B_im)))
        vf_p_im = HamiltonianSINDyVectorField(res_p_im)
        @test eltype(parameters(res_p_im)) === ComplexF64
        @test equations(res_p_im) isa Num
        @test_throws r"^ArgumentError: symbolic equations are unavailable for this HamiltonianSINDyVectorField" equations(
            vf_p_im)

        # Symbolic PoissonStructure with parametric Chain.
        res_p_rb = identify(SINDyData(X3, dX_rb),
            HamiltonianSINDy(ch3; λ = 0.05, structure = PoissonStructure(B_rb)))
        vf_p_rb = HamiltonianSINDyVectorField(res_p_rb)
        @test equations(res_p_rb) isa Num
        ż_prb = equations(vf_p_rb)
        @test ż_prb isa Vector{Num}
        dz_prb = zeros(3)
        vf_p_rb(dz_prb, zv3)
        @test isapprox(dz_prb, B_rb(zv3) * ∇H3(zv3); atol = 1e-6)
        @test isapprox(
            [Symbolics.value(substitute(e, subs3; fold = Val(true))) for e in ż_prb],
            dz_prb; rtol = 8 * eps(Float64), atol = 8 * eps(Float64))

        # Numeric-only PoissonStructure with parametric Chain hits _NumericPoissonField branch.
        res_p_num = identify(SINDyData(X3, dX_rb),
            HamiltonianSINDy(ch3; λ = 0.05, structure = PoissonStructure(B_num_only)))
        vf_p_num = HamiltonianSINDyVectorField(res_p_num)
        dz_pnum = zeros(3)
        vf_p_num(dz_pnum, zv3)
        @test isapprox(dz_pnum, B_rb(zv3) * ∇H3(zv3); atol = 1e-6)
        @test equations(res_p_num) isa Num
        @test_throws r"^ArgumentError: symbolic equations are unavailable for this HamiltonianSINDyVectorField" equations(
            vf_p_num)
    end
end
