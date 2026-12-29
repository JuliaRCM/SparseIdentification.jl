using GeometricSolvers: LeastSquaresProblem, Newton, Picard, QRFactorization,
                        SVDFactorization
using LinearAlgebra
using Random
using SparseIdentification
using Test

include(joinpath(@__DIR__, "..", "helpers", "hamiltonian.jl"))

@testset "Flow-map steppers on canonical and noncanonical systems (Float32 and Float64)" begin
    # Helper: converged 2-stage 4th-order Gauss-Legendre step in precision T.
    function _gauss2_step(rhs, z0::Vector{T}, Δt::T) where {T}
        s3_6 = sqrt(T(3)) / T(6)
        a11 = T(1) / T(4)
        a12 = a11 - s3_6
        a21 = a11 + s3_6
        a22 = a11
        k1 = rhs(z0)
        k2 = copy(k1)
        for _ in 1:50
            k1_n = rhs(z0 .+ Δt .* (a11 .* k1 .+ a12 .* k2))
            k2_n = rhs(z0 .+ Δt .* (a21 .* k1 .+ a22 .* k2))
            err = max(norm(k1_n .- k1), norm(k2_n .- k2))
            k1, k2 = k1_n, k2_n
            err ≤ T(16) * eps(T) * max(one(T), norm(k1), norm(k2)) && break
        end
        return z0 .+ (Δt / T(2)) .* (k1 .+ k2)
    end

    # (a) Canonical nonlinear oscillator H = 0.5 q² + 0.5 p² + 0.25 q⁴ across steppers & solvers.
    nl_rhs(z) = [z[2], -z[1] - z[1]^3]
    for T in (Float32, Float64)
        Δt = T(0.05)
        a_nl_true = zeros(T, 14)
        a_nl_true[3] = T(0.5)
        a_nl_true[5] = T(0.5)
        a_nl_true[10] = T(0.25)
        atol_nl = T === Float32 ? 2.0f-3 : 1e-4

        for seed in (6401, 6402)
            rng = MersenneTwister(seed)
            xs_nl = [T.(0.8 .* randn(rng, 2)) for _ in 1:80]
            ys_mid = [_noncanon_midpoint_step(nl_rhs, x, Δt) for x in xs_nl]
            ys_g2 = [_gauss2_step(nl_rhs, x, Δt) for x in xs_nl]
            td_mid = TrajectoryData(xs_nl, ys_mid, Δt)
            td_g2 = TrajectoryData(xs_nl, ys_g2, Δt)

            for st in (
                ImplicitMidpointStep(; solver = Newton()),
                ImplicitMidpointStep(; solver = Picard()),
                ImplicitMidpointStep(; solver = Newton(; linsolve = QRFactorization())),
                ImplicitMidpointStep(; solver = Newton(; linsolve = SVDFactorization())))
                res = identify(td_mid,
                    HamiltonianSINDy(;
                        λ = T(0.05), integrator_timestep = Δt, polyorder = 4,
                        stepper = st))
                a = parameters(res)
                @test eltype(a) === T
                @test nterms(res) == 3
                @test all(iszero, a[setdiff(1:14, [3, 5, 10])])
                @test isapprox(a, a_nl_true; atol = atol_nl)
            end

            for st in (
                Gauss2Step(; solver = Newton()),
                Gauss2Step(; solver = Picard()),
                Gauss2Step(; solver = Newton(; linsolve = QRFactorization())),
                Gauss2Step(; solver = Newton(; linsolve = SVDFactorization())))
                res = identify(td_g2,
                    HamiltonianSINDy(;
                        λ = T(0.05), integrator_timestep = Δt, polyorder = 4,
                        stepper = st))
                a = parameters(res)
                @test eltype(a) === T
                @test nterms(res) == 3
                @test all(iszero, a[setdiff(1:14, [3, 5, 10])])
                @test isapprox(a, a_nl_true; atol = atol_nl)
            end

            if seed == 6401
                # Gauss2Step with normalize_columns, γ > 0, and LinearConstraints.
                res_combo = identify(td_g2,
                    HamiltonianSINDy(;
                        λ = T(0.05), integrator_timestep = Δt, polyorder = 4,
                        normalize_columns = true, γ = T(1e-8), stepper = Gauss2Step());
                    constraints = fixed(14, 5 => T(0.5)))
                a_c = parameters(res_combo)
                @test eltype(a_c) === T
                @test nterms(res_combo) == 3
                @test isapprox(a_c, a_nl_true; atol = atol_nl)
            end
        end
    end

    # (b) Noncanonical charged particle & 3D rigid body with ImplicitMidpointStep and Gauss2Step
    # (both Newton and Picard) in Float32 & Float64.
    for T in (Float32, Float64)
        Δt = T(0.02)
        E0, B0, B1 = T(0.5), T(1.0), T(0.5)
        a_cp_true = zeros(T, 14)
        a_cp_true[1] = -E0
        a_cp_true[12] = T(0.5)
        a_cp_true[14] = T(0.5)
        ps_cp = PoissonStructure(z -> _charged_particle_B(z, B0, B1))
        rhs_cp(z) = _charged_particle_rhs(z, E0, B0, B1)
        atol_nc = T === Float32 ? 2.0f-3 : 1e-4

        for seed in (6411, 6412)
            rng = MersenneTwister(seed)
            xs_cp = [T.(randn(rng, 4)) for _ in 1:60]
            ys_cp_mid = [_noncanon_midpoint_step(rhs_cp, x, Δt) for x in xs_cp]
            ys_cp_g2 = [_gauss2_step(rhs_cp, x, Δt) for x in xs_cp]
            td_cp_mid = TrajectoryData(xs_cp, ys_cp_mid, Δt)
            td_cp_g2 = TrajectoryData(xs_cp, ys_cp_g2, Δt)
            for (td_cp, st_cp) in (
                (td_cp_mid, ImplicitMidpointStep(; solver = Newton())),
                (td_cp_mid, ImplicitMidpointStep(; solver = Picard())),
                (td_cp_g2, Gauss2Step(; solver = Newton())),
                (td_cp_g2, Gauss2Step(; solver = Picard())))
                res_cp = identify(td_cp,
                    HamiltonianSINDy(;
                        λ = T(0.05), integrator_timestep = Δt, polyorder = 2,
                        structure = ps_cp, stepper = st_cp))
                a_cp = parameters(res_cp)
                @test eltype(a_cp) === T
                @test nterms(res_cp) == 3
                @test all(iszero, a_cp[setdiff(1:14, [1, 12, 14])])
                @test isapprox(a_cp, a_cp_true; atol = atol_nc)
            end
        end

        invI = T.(1.0 ./ (1.0, 2.0, 4.0))
        a_rb_true = T[0.5, 0.0, 0.0, 0.25, 0.0, 0.125]
        ps_rb = PoissonStructure(_rigid_body_B)
        rhs_rb(L) = _rigid_body_rhs(L, invI)
        basis_rb = PolynomialBasis(2)
        for seed in (6421, 6422)
            rng = MersenneTwister(seed)
            xs_rb = [T.(randn(rng, 3)) for _ in 1:60]
            ys_rb_mid = [_noncanon_midpoint_step(rhs_rb, x, Δt) for x in xs_rb]
            ys_rb_g2 = [_gauss2_step(rhs_rb, x, Δt) for x in xs_rb]
            td_rb_mid = TrajectoryData(xs_rb, ys_rb_mid, Δt)
            td_rb_g2 = TrajectoryData(xs_rb, ys_rb_g2, Δt)
            for (td_rb, st_rb) in (
                (td_rb_mid, ImplicitMidpointStep(; solver = Newton())),
                (td_rb_mid, ImplicitMidpointStep(; solver = Picard())),
                (td_rb_g2, Gauss2Step(; solver = Newton())),
                (td_rb_g2, Gauss2Step(; solver = Picard())))
                res_rb = identify(td_rb,
                    HamiltonianSINDy(basis_rb; λ = T(0.05), integrator_timestep = Δt,
                        structure = ps_rb, stepper = st_rb);
                    constraints = fixed(6, 6 => T(0.125)))
                a_rb = parameters(res_rb)
                @test eltype(a_rb) === T
                @test nterms(res_rb) == 3
                @test all(iszero, a_rb[[2, 3, 5]])
                @test isapprox(a_rb, a_rb_true; atol = atol_nc)
            end
        end
    end
end
