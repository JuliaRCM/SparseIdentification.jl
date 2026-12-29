using GeometricBase: interface_violations
using GeometricEquations: GeometricEquations, HODEProblem, ODEProblem
using GeometricIntegrators: ImplicitMidpoint, integrate
using GeometricSolvers: LeastSquaresProblem
using LinearAlgebra
using Random
using SparseIdentification
using Test

using SparseIdentification: isenergypreserving, issymplectic

include(joinpath(@__DIR__, "..", "helpers", "hamiltonian.jl"))

# ── Noncanonical and Poisson structure matrices B(z) ─────────────────────────────────────────

struct GradedFieldFunctor{T}
    B0::T
    B1::T
end
function (g::GradedFieldFunctor)(z)
    b3 = g.B0 + g.B1 * z[1]
    z0 = zero(b3)
    o1 = one(b3)
    return [z0 z0 o1 z0; z0 z0 z0 o1; -o1 z0 z0 b3; z0 -o1 -b3 z0]
end

struct NonCallableStructure end

@testset "Symplectic and Poisson structure types, guards, traits, and accessors" begin
    # Exported hierarchy.
    @test CanonicalSymplectic() isa AbstractSymplecticStructure
    @test ConstantStructure([0 1; -1 0]) isa AbstractSymplecticStructure
    @test PoissonStructure(_rigid_body_B) isa AbstractSymplecticStructure

    # ConstantStructure accepts valid skew matrices across numeric types and scales.
    for T in (Float16, Float32, Float64, BigFloat)
        B = T[0 1; -1 0]
        cs = ConstantStructure(B)
        @test cs.B isa Matrix{T}
        @test cs.B == B
    end
    let
        cs_int = ConstantStructure([0 1; -1 0])
        @test cs_int.B isa Matrix{Int}
        cs_rat = ConstantStructure([0//1 1//2; -1//2 0//1])
        @test cs_rat.B isa Matrix{Rational{Int}}
        cs_real = ConstantStructure(Matrix{Real}([0.0 1.0; -1.0 0.0]))
        @test cs_real.B isa Matrix{Float64}
    end

    # Complex skew-symmetric (Bᵀ = -B, NOT skew-Hermitian B' = -B) distinguishes transpose vs adjoint.
    let
        B_cskew = ComplexF64[0 im; -im 0]
        @test ConstantStructure(B_cskew).B == B_cskew
        B_csym = ComplexF64[0 im; im 0]
        @test_throws r"^ArgumentError: ConstantStructure must be skew-symmetric" ConstantStructure(B_csym)
    end

    # Scale extremes and skew-symmetry tolerance bracket (64 * eps(R) * max(1, norm(B))).
    for T in (Float32, Float64)
        for s in (T(1e-8), T(1e8), T === Float32 ? Float32(1e30) : 1e300)
            B_sc = s .* T[0 1; -1 0]
            @test ConstantStructure(B_sc).B == B_sc
        end
        # Scale extremes near floatmax: valid skew passes while non-skew whose norm overflows fails.
        fm = floatmax(T)
        @test ConstantStructure(T[0 T(0.8)*fm; -T(0.8)*fm 0]) isa ConstantStructure{T}
        @test_throws r"^ArgumentError: ConstantStructure must be skew-symmetric" ConstantStructure(
            T[0 T(0.8)*fm; -T(0.7)*fm 0])
        # Near-skew matrix strictly inside tolerance passes; strictly outside tolerance fails.
        δ_ok = T(10) * eps(T)
        δ_bad = T(200) * eps(T)
        @test ConstantStructure(T[0 1; -(1 + δ_ok) 0]) isa ConstantStructure{T}
        @test_throws r"^ArgumentError: ConstantStructure must be skew-symmetric" ConstantStructure(
            T[0 1; -(1 + δ_bad) 0])
    end

    # Defensive copy: mutating caller's matrix after construction does not mutate ConstantStructure.
    let
        B_mut = [0.0 1.0; -1.0 0.0]
        cs = ConstantStructure(B_mut)
        B_mut[1, 2] = 999.0
        @test cs.B[1, 2] == 1.0
    end

    # Invalid ConstantStructure inputs: non-square, < 2×2, offset, non-numeric, non-finite, non-skew.
    @test_throws r"^DimensionMismatch: ConstantStructure must be square, got size \(2, 3\)$" ConstantStructure(
        zeros(2, 3))
    @test_throws r"^DimensionMismatch: ConstantStructure must be square, got size \(3, 2\)$" ConstantStructure(
        zeros(3, 2))
    @test_throws r"^ArgumentError: ConstantStructure must have dimension ≥ 2, got 0$" ConstantStructure(
        zeros(0, 0))
    @test_throws r"^ArgumentError: ConstantStructure must have dimension ≥ 2, got 1$" ConstantStructure(
        zeros(1, 1))
    @test_throws r"^ArgumentError: offset arrays are not supported" ConstantStructure(
        ZeroBasedSkewMatrix([0.0 1.0; -1.0 0.0]))
    @test_throws r"^ArgumentError: ConstantStructure must have numeric entries" ConstantStructure(
        ["a" "b"; "c" "d"])
    for bad_val in (NaN, Inf, -Inf)
        @test_throws r"^ArgumentError: ConstantStructure contains non-finite entries$" ConstantStructure(
            [0.0 bad_val; -bad_val 0.0])
    end
    @test_throws r"^ArgumentError: ConstantStructure must be skew-symmetric" ConstantStructure(
        [0.0 1.0; 1.0 0.0])
    @test_throws r"^ArgumentError: ConstantStructure must be skew-symmetric" ConstantStructure(
        [1.0 0.0; 0.0 1.0])
    @test_throws r"^ArgumentError: ConstantStructure must be skew-symmetric" ConstantStructure(
        Float16[0 1; 1 0])
    @test_throws r"^ArgumentError: ConstantStructure must be skew-symmetric" ConstantStructure(
        [0 typemax(Int); typemax(Int) 0])

    # PoissonStructure accepts functions, closures, and functors; rejects non-callables.
    @test PoissonStructure(GradedFieldFunctor(1.0, 0.5)) isa PoissonStructure
    for bad_p in (42, :bad, [0 1; -1 0], CanonicalSymplectic(), NonCallableStructure())
        @test_throws r"^ArgumentError: PoissonStructure expects a callable B\(z\)" PoissonStructure(
            bad_p)
    end

    # hamiltonian_functions for canonical, ConstantStructure, bare matrix, and PoissonStructure.
    let
        basis = hamiltonian_basis(polyorder = 2)
        hf_can = hamiltonian_functions(basis, 1)
        @test hf_can.d == 1
        @test statedimension(hf_can) == 2
        @test hf_can.structure === CanonicalSymplectic()
        @test hf_can.v !== nothing && hf_can.f !== nothing
        @test hf_can.H(0.0, [2.0], [3.0], (a = [0.0, 0.0, 0.5, 0.0, 0.5],)) ≈ 6.5

        # 6-argument canonical constructor defaults to CanonicalSymplectic().
        hf_can6 = HamiltonianFunctions(
            hf_can.H, hf_can.v, hf_can.f, hf_can.ż, hf_can.d, hf_can.nparam)
        @test statedimension(hf_can6) == 2
        @test hf_can6.structure === CanonicalSymplectic()

        @test_throws r"^ArgumentError: number of degrees of freedom d must be ≥ 1, got 0$" hamiltonian_functions(
            basis, 0)

        # ConstantStructure and bare skew matrix.
        B4 = [0.0 0.0 1.0 0.0; 0.0 0.0 0.0 1.0; -1.0 0.0 0.0 1.5; 0.0 -1.0 -1.5 0.0]
        hf_const = hamiltonian_functions(basis, 4; structure = ConstantStructure(B4))
        hf_bare = hamiltonian_functions(basis, 4; structure = B4)
        @test hf_const.d == 0
        @test statedimension(hf_const) == 4
        @test hf_const.v === nothing && hf_const.f === nothing
        @test hf_bare.structure isa ConstantStructure
        a_cp = zeros(14)
        a_cp[1] = -0.5
        a_cp[12] = 0.5
        a_cp[14] = 0.5
        for T in (Float32, Float64)
            z = T[0.4, -0.7, 1.3, -0.9]
            out_c = zeros(T, 4)
            out_b = zeros(T, 4)
            hf_const.ż(out_c, z, T.(a_cp))
            hf_bare.ż(out_b, z, T.(a_cp))
            expected = _charged_particle_rhs(z, T(0.5), T(1.5), zero(T))
            @test isapprox(out_c, expected; rtol = 16 * eps(T))
            @test isapprox(out_b, expected; rtol = 16 * eps(T))
            @test isapprox(hf_const.H(zero(T), z, (a = T.(a_cp),)),
                T(0.5) * (z[3]^2 + z[4]^2) - T(0.5) * z[1]; rtol = 16 * eps(T))
        end

        # Complex ConstantStructure compiles, evaluates cleanly, and isolates post-construction B mutation.
        B_cmplx = ComplexF64[0 im; -im 0]
        cs_cmplx = ConstantStructure(B_cmplx)
        hf_cmplx = hamiltonian_functions(basis, 2; structure = cs_cmplx)
        out_cmplx = zeros(ComplexF64, 2)
        hf_cmplx.ż(out_cmplx, ComplexF64[1.2, -0.7], ComplexF64[0, 0, 0.5, 0, 0.5])
        @test isapprox(out_cmplx, B_cmplx * ComplexF64[1.2, -0.7]; rtol = 16 * eps(Float64))
        cs_cmplx.B[1, 2] = 99.0im
        out_cmplx_after = zeros(ComplexF64, 2)
        hf_cmplx.ż(out_cmplx_after, ComplexF64[1.2, -0.7], ComplexF64[0, 0, 0.5, 0, 0.5])
        @test out_cmplx_after == out_cmplx

        # Dimension mismatch on ConstantStructure.
        @test_throws r"^DimensionMismatch: state dimension 3 does not match ConstantStructure matrix size \(4, 4\)$" hamiltonian_functions(
            basis, 3; structure = ConstantStructure(B4))

        # Symbolic-traceable and numeric-only PoissonStructure.
        hf_psym = hamiltonian_functions(
            basis, 4; structure = PoissonStructure(z -> _charged_particle_B(z, 1.0, 0.5)))
        hf_pnum = hamiltonian_functions(basis, 4;
            structure = PoissonStructure(z -> _charged_particle_B_numeric(z, 1.0, 0.5)))
        @test !(hf_psym.ż isa SparseIdentification._NumericPoissonField)
        @test hf_pnum.ż isa SparseIdentification._NumericPoissonField
        @test hf_psym.d == 0 && statedimension(hf_psym) == 4
        @test hf_pnum.d == 0 && statedimension(hf_pnum) == 4
        @test hf_psym.v === nothing && hf_psym.f === nothing
        @test hf_pnum.v === nothing && hf_pnum.f === nothing
        for T in (Float32, Float64)
            z = T[0.8, -0.3, 1.1, -0.6]
            out_s = zeros(T, 4)
            out_n = zeros(T, 4)
            hf_psym.ż(out_s, z, T.(a_cp))
            hf_pnum.ż(out_n, z, T.(a_cp))
            expected = _charged_particle_rhs(z, T(0.5), T(1.0), T(0.5))
            @test isapprox(out_s, expected; rtol = 16 * eps(T))
            @test isapprox(out_n, expected; rtol = 16 * eps(T))
        end

        # 3-argument hamiltonian_functions forwards structure.
        hf_3arg = hamiltonian_functions(3, 2, 0; structure = PoissonStructure(_rigid_body_B))
        @test statedimension(hf_3arg) == 3

        # Invalid structure / dimension / Poisson return errors.
        @test_throws r"^ArgumentError: structure must be an AbstractSymplecticStructure or skew-symmetric AbstractMatrix" hamiltonian_functions(
            basis, 2; structure = :bad)
        @test_throws r"^ArgumentError: state dimension must be ≥ 2 for PoissonStructure, got 1$" hamiltonian_functions(
            basis, 1; structure = PoissonStructure(_rigid_body_B))
        @test_throws r"^DimensionMismatch: PoissonStructure B\(z\) returned size \(2, 2\), expected \(3, 3\)$" hamiltonian_functions(
            basis, 3; structure = PoissonStructure(z -> [0.0 1.0; -1.0 0.0]))
        @test_throws r"^ArgumentError: PoissonStructure callable B\(z\) must return an AbstractMatrix" hamiltonian_functions(
            basis, 2; structure = PoissonStructure(z -> 42))
        @test_throws r"^ArgumentError: offset arrays are not supported" hamiltonian_functions(
            basis, 2;
            structure = PoissonStructure(z -> ZeroBasedSkewMatrix([0.0 1.0; -1.0 0.0])))
        @test_throws r"^ArgumentError: offset arrays are not supported" hamiltonian_functions(
            basis, 2;
            structure = PoissonStructure(z -> ZeroBasedSkewMatrix(zeros(3, 3))))
        # ast-grep-ignore: test-throws-bare-type (InterruptException has no message field)
        @test_throws InterruptException hamiltonian_functions(
            basis, 2; structure = PoissonStructure(z -> throw(InterruptException())))

        # Numeric-only PoissonStructure returning wrong shape / non-matrix / offset matrix throws on call.
        hf_num_bad_sz = hamiltonian_functions(basis, 3;
            structure = PoissonStructure(z -> (z[1] > -Inf ? [0.0 1.0; -1.0 0.0] :
                                               [0.0 1.0; -1.0 0.0])))
        @test_throws r"^DimensionMismatch: PoissonStructure B\(z\) returned size \(2, 2\), expected \(3, 3\)$" hf_num_bad_sz.ż(
            zeros(3), ones(3), ones(hf_num_bad_sz.nparam))
        hf_num_nonmat = hamiltonian_functions(basis, 2;
            structure = PoissonStructure(z -> (z[1] > -Inf ? 42 : 42)))
        @test_throws r"^ArgumentError: PoissonStructure callable B\(z\) must return an AbstractMatrix" hf_num_nonmat.ż(
            zeros(2), ones(2), ones(hf_num_nonmat.nparam))
        hf_num_off = hamiltonian_functions(basis, 2;
            structure = PoissonStructure(z -> (z[1] > -Inf ?
                                               ZeroBasedSkewMatrix([0.0 1.0; -1.0 0.0]) :
                                               ZeroBasedSkewMatrix([0.0 1.0; -1.0 0.0]))))
        @test_throws r"^ArgumentError: offset arrays are not supported" hf_num_off.ż(
            zeros(2), ones(2), ones(hf_num_off.nparam))
        hf_num_off_sz = hamiltonian_functions(basis, 2;
            structure = PoissonStructure(z -> (
                Bool(z[1] > -Inf); ZeroBasedSkewMatrix(zeros(3, 3)))))
        @test_throws r"^ArgumentError: offset arrays are not supported" hf_num_off_sz.ż(
            zeros(2), ones(2), ones(hf_num_off_sz.nparam))

        # Symbolic expressions containing non-finite literals (NaN * z[1], Inf * z[1], etc.)
        # fall back to _NumericPoissonField rather than compiling into symbolic ż.
        for B_nonfin in (
            z -> [0 NaN * z[1]; -NaN * z[1] 0],
            z -> [0 Inf * z[1]; -Inf * z[1] 0],
            z -> [0 (-Inf) * z[1]; Inf * z[1] 0],
            z -> [0 sin(Inf * z[1]); -sin(Inf * z[1]) 0]
        )
            hf_nf = hamiltonian_functions(basis, 2; structure = PoissonStructure(B_nonfin))
            @test hf_nf.ż isa SparseIdentification._NumericPoissonField
        end
    end

    # HamiltonianSINDy structure storage, traits, GeometricBase interface, accessors, and show.
    let
        B2 = [0 1; -1 0]
        m_can = HamiltonianSINDy(polyorder = 2)
        m_cs = HamiltonianSINDy(polyorder = 2; structure = ConstantStructure(B2))
        m_bare = HamiltonianSINDy(polyorder = 2; structure = B2)
        m_pois = HamiltonianSINDy(polyorder = 2; structure = PoissonStructure(_rigid_body_B))

        @test m_can.structure === CanonicalSymplectic()
        @test m_cs.structure isa ConstantStructure{Int}
        @test m_bare.structure isa ConstantStructure{Int}
        @test m_pois.structure isa PoissonStructure

        @test issymplectic(m_can) === true
        @test issymplectic(m_cs) === false
        @test issymplectic(m_bare) === false
        @test issymplectic(m_pois) === false
        for m in (m_can, m_cs, m_bare, m_pois)
            @test isenergypreserving(m) === true
            @test isempty(interface_violations(m))
        end

        @test_throws r"^ArgumentError: structure must be an AbstractSymplecticStructure or skew-symmetric AbstractMatrix" HamiltonianSINDy(
            polyorder = 2; structure = :bad)

        # Result accessors and show for canonical and noncanonical results.
        hf_can = hamiltonian_functions(hamiltonian_basis(polyorder = 2), 1)
        res_can = HamiltonianSINDyResult(m_can, [0.0, 0.0, 0.5, 0.0, 0.5], hf_can)
        @test statedimension(res_can) == 2
        @test degreesoffreedom(res_can) == 1
        @test occursin("1 degrees of freedom", sprint(show, res_can))

        hf_rb = hamiltonian_functions(
            PolynomialBasis(2), 3; structure = PoissonStructure(_rigid_body_B))
        res_rb = HamiltonianSINDyResult(m_pois, [0.5, 0.0, 0.0, 0.25, 0.0, 0.125], hf_rb)
        @test statedimension(res_rb) == 3
        @test_throws r"^ArgumentError: degreesoffreedom is only defined for canonical Hamiltonian systems" degreesoffreedom(
            res_rb)
        s_rb = sprint(show, res_rb)
        @test occursin("state dimension 3", s_rb)
        @test occursin("PoissonStructure", s_rb)

        hf_cs2 = hamiltonian_functions(
            hamiltonian_basis(polyorder = 2), 2; structure = ConstantStructure(B2))
        res_cs2 = HamiltonianSINDyResult(m_cs, [0.0, 0.0, 0.5, 0.0, 0.5], hf_cs2)
        @test statedimension(res_cs2) == 2
        @test_throws r"^ArgumentError: degreesoffreedom is only defined for canonical Hamiltonian systems" degreesoffreedom(
            res_cs2)
        s_cs2 = sprint(show, res_cs2)
        @test occursin("state dimension 2", s_cs2)
        @test occursin("ConstantStructure", s_cs2)
        @test_throws r"^ArgumentError: HODEProblem requires a canonical HamiltonianSINDyResult" HODEProblem(
            res_cs2, (0.0, 1.0), 0.01, [1.0], [0.0])

        # Direct sparsify(::TrajectoryData) validates hfuns state dimension.
        td2 = TrajectoryData([[1.0, 0.0], [0.0, 1.0]], [[0.0, -1.0], [1.0, 0.0]], 0.01)
        @test_throws r"^DimensionMismatch: TrajectoryData has state dimension 2, expected 3 for HamiltonianFunctions with state dimension 3$" sparsify(
            m_pois, hf_rb, td2, NonlinearLeastSquaresSolver())
        hf_can2 = hamiltonian_functions(hamiltonian_basis(polyorder = 2), 2)
        @test_throws r"^DimensionMismatch: TrajectoryData has state dimension 2, expected 4 for HamiltonianFunctions with 2 degrees of freedom$" sparsify(
            m_can, hf_can2, td2, NonlinearLeastSquaresSolver())
    end
end

@testset "Noncanonical charged particle (uniform & graded B) and canonical control" begin
    rng = MersenneTwister(5101)
    E0_64 = 0.5
    B0_64 = 1.0
    B1_64 = 0.5
    B_const_64 = [0.0 0.0 1.0 0.0; 0.0 0.0 0.0 1.0; -1.0 0.0 0.0 B0_64;
                  0.0 -1.0 -B0_64 0.0]
    B_const_int = [0 0 1 0; 0 0 0 1; -1 0 0 1; 0 -1 -1 0]

    # Basis order for 4D hamiltonian_basis(polyorder = 2):
    #   1..4: x₁, x₂, v₁, v₂
    #   5..14: x₁², x₁x₂, x₁v₁, x₁v₂, x₂², x₂v₁, x₂v₂, v₁², v₁v₂, v₂²
    # True H = 0.5(v₁² + v₂²) - E₀ x₁ => a[1] = -0.5, a[12] = 0.5, a[14] = 0.5.
    z_samples64 = [randn(rng, 4) for _ in 1:80]

    for T in (Float32, Float64)
        E0, B0, B1 = T(E0_64), T(B0_64), T(B1_64)
        a_true = zeros(T, 14)
        a_true[1] = -E0
        a_true[12] = T(0.5)
        a_true[14] = T(0.5)
        atol_lin = T === Float32 ? 1.0f-3 : 1e-5
        atol_flow = T === Float32 ? 1.0f-3 : 1e-4

        z_vec = [T.(v) for v in z_samples64]
        Z_mat = reduce(hcat, z_vec)

        # ── (1) Uniform magnetic field B₃ = B₀ = 1.0 (ConstantStructure & bare matrix) ──
        dZ_unif = reduce(hcat, [_charged_particle_rhs(z, E0, B0, zero(T)) for z in z_vec])
        sd_unif = SINDyData(Z_mat, dZ_unif)

        for st in (ConstantStructure(T.(B_const_64)), T.(B_const_64),
            ConstantStructure(B_const_int))
            res_u = identify(sd_unif,
                HamiltonianSINDy(λ = T(0.05), polyorder = 2; structure = st))
            a_u = parameters(res_u)
            @test eltype(a_u) === T
            @test statedimension(res_u) == 4
            @test nterms(res_u) == 3
            @test all(iszero, a_u[setdiff(1:14, [1, 12, 14])])
            @test isapprox(a_u, a_true; atol = atol_lin)
        end

        # Flow-map TrajectoryData with uniform B₃ across multiple seeds (implicit midpoint pairs).
        Δt = T(0.02)
        rhs_u(z) = _charged_particle_rhs(z, E0, B0, zero(T))
        for seed in (5111, 5112, 5113)
            rng_s = MersenneTwister(seed)
            xs_u = [T.(randn(rng_s, 4)) for _ in 1:60]
            ys_u = [_noncanon_midpoint_step(rhs_u, x, Δt) for x in xs_u]
            res_tu = identify(TrajectoryData(xs_u, ys_u, Δt),
                HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2;
                    structure = ConstantStructure(T.(B_const_64))))
            a_tu = parameters(res_tu)
            @test eltype(a_tu) === T
            @test nterms(res_tu) == 3
            @test all(iszero, a_tu[setdiff(1:14, [1, 12, 14])])
            @test isapprox(a_tu, a_true; atol = atol_flow)
        end

        # Must-fail canonical control on the exact same noncanonical (x, v) data.
        res_can_sd = identify(sd_unif, HamiltonianSINDy(λ = T(0.05), polyorder = 2))
        vf_can = HamiltonianSINDyVectorField(res_can_sd)
        pred_can = reduce(hcat, [vf_can(zeros(T, 4), z) for z in z_vec])
        rel_err_can = norm(pred_can .- dZ_unif) / norm(dZ_unif)
        @test rel_err_can > T(0.1)
        @test !isapprox(parameters(res_can_sd), a_true; atol = T(0.1))

        # ── (2) Graded magnetic field B₃(x₁) = B₀ + B₁ x₁ (PoissonStructure, symbolic & numeric) ──
        dZ_grad = reduce(hcat, [_charged_particle_rhs(z, E0, B0, B1) for z in z_vec])
        sd_grad = SINDyData(Z_mat, dZ_grad)
        ps_sym = PoissonStructure(z -> _charged_particle_B(z, B0, B1))
        ps_num = PoissonStructure(z -> _charged_particle_B_numeric(z, B0, B1))
        ps_fun = PoissonStructure(GradedFieldFunctor(B0, B1))

        for ps in (ps_sym, ps_num, ps_fun)
            res_g = identify(sd_grad,
                HamiltonianSINDy(λ = T(0.05), polyorder = 2; structure = ps))
            a_g = parameters(res_g)
            @test eltype(a_g) === T
            @test statedimension(res_g) == 4
            @test nterms(res_g) == 3
            @test all(iszero, a_g[setdiff(1:14, [1, 12, 14])])
            @test isapprox(a_g, a_true; atol = atol_lin)
        end

        # Must-fail canonical control on graded-field (x, v) data.
        res_can_g = identify(sd_grad, HamiltonianSINDy(λ = T(0.05), polyorder = 2))
        vf_can_g = HamiltonianSINDyVectorField(res_can_g)
        pred_can_g = reduce(hcat, [vf_can_g(zeros(T, 4), z) for z in z_vec])
        @test norm(pred_can_g .- dZ_grad) / norm(dZ_grad) > T(0.1)

        # Flow-map TrajectoryData with graded B₃ (symbolic + numeric-only + multi-seed).
        rhs_g(z) = _charged_particle_rhs(z, E0, B0, B1)
        for seed in (5121, 5122, 5123)
            rng_s = MersenneTwister(seed)
            xs_g = [T.(randn(rng_s, 4)) for _ in 1:60]
            ys_g = [_noncanon_midpoint_step(rhs_g, x, Δt) for x in xs_g]
            td_g = TrajectoryData(xs_g, ys_g, Δt)

            res_tgs = identify(td_g,
                HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2;
                    structure = ps_sym))
            a_tgs = parameters(res_tgs)
            @test eltype(a_tgs) === T
            @test nterms(res_tgs) == 3
            @test all(iszero, a_tgs[setdiff(1:14, [1, 12, 14])])
            @test isapprox(a_tgs, a_true; atol = atol_flow)

            if seed == 5121
                res_tgn = identify(td_g,
                    HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2;
                        structure = ps_num))
                a_tgn = parameters(res_tgn)
                @test eltype(a_tgn) === T
                @test nterms(res_tgn) == 3
                @test all(iszero, a_tgn[setdiff(1:14, [1, 12, 14])])
                @test isapprox(a_tgn, a_true; atol = atol_flow)

                # Must-fail canonical control on TrajectoryData.
                res_can_td = identify(td_g,
                    HamiltonianSINDy(λ = T(0.05), integrator_timestep = Δt, polyorder = 2))
                vf_ctd = HamiltonianSINDyVectorField(res_can_td)
                pred_ctd = reduce(hcat, [vf_ctd(zeros(T, 4), z) for z in xs_g])
                true_ctd = reduce(hcat, [rhs_g(z) for z in xs_g])
                @test norm(pred_ctd .- true_ctd) / norm(true_ctd) > T(0.1)
            end
        end

        # Non-concrete Matrix{Real} / Vector{Real} snapshots, normalize_columns, γ, LinearConstraints.
        res_real = identify(SINDyData(Matrix{Real}(Z_mat), Matrix{Real}(dZ_grad)),
            HamiltonianSINDy(λ = T(0.05), polyorder = 2, normalize_columns = true,
                γ = T(1e-8); structure = ps_sym);
            constraints = fixed(14, 1 => -E0))
        a_real = parameters(res_real)
        @test eltype(a_real) === T
        @test nterms(res_real) == 3
        @test isapprox(a_real, a_true; atol = atol_lin)

        # ODEProblem round-trip integration and energy conservation, plus HODEProblem refusal.
        res_cp = identify(sd_grad,
            HamiltonianSINDy(λ = T(0.05), polyorder = 2; structure = ps_sym))
        z0_cp = T[0.2, -0.3, 1.1, 0.4]
        prob_cp = ODEProblem(res_cp, (zero(T), T(2.0)), T(0.01), z0_cp)
        @test prob_cp isa ODEProblem
        inv_cp = GeometricEquations.invariants(prob_cp)
        @test haskey(inv_cp, :H)
        sol_cp = integrate(prob_cp, ImplicitMidpoint())
        @test all(n -> all(isfinite, sol_cp.q[n]), eachindex(sol_cp.q))
        H0_cp = inv_cp.H(zero(T), sol_cp.q[0], prob_cp.parameters)
        H_err_cp = maximum(
            abs(inv_cp.H(sol_cp.t[n], sol_cp.q[n], prob_cp.parameters) - H0_cp) /
            max(one(T), abs(H0_cp)) for n in eachindex(sol_cp.q))
        @test H_err_cp < T(1e-4)
        _, inv_rel_err = SparseIdentification.GeometricSolutions.compute_invariant_error(
            sol_cp.t, sol_cp.q, prob_cp.parameters, inv_cp.H)
        @test maximum(abs, inv_rel_err) < T(1e-4)

        # ODEProblem honours custom `parameters = (a = ...)` consistently in v and H.
        prob_cp_scaled = ODEProblem(res_cp, (zero(T), T(1.0)), T(0.01), z0_cp;
            parameters = (a = T(2) .* parameters(res_cp),))
        dz_orig = zeros(T, 4)
        dz_scaled = zeros(T, 4)
        prob_cp.functions.v(dz_orig, zero(T), z0_cp, prob_cp.parameters)
        prob_cp_scaled.functions.v(dz_scaled, zero(T), z0_cp, prob_cp_scaled.parameters)
        @test isapprox(dz_scaled, T(2) .* dz_orig; rtol = 16 * eps(T))
        H_scaled = GeometricEquations.invariants(prob_cp_scaled).H(
            zero(T), z0_cp, prob_cp_scaled.parameters)
        @test isapprox(H_scaled, T(2) * H0_cp; rtol = 16 * eps(T))

        @test_throws r"^ArgumentError: HODEProblem requires a canonical HamiltonianSINDyResult" HODEProblem(
            res_cp, (zero(T), T(1.0)), T(0.01), z0_cp[1:2], z0_cp[3:4])

        # ODEProblem rejects missing, non-vector, offset, or wrong-length parameters.a, and
        # noncanonical invariant rejects wrong-length or offset state vectors and bad params.
        @test_throws r"^DimensionMismatch: parameters\.a has length 0, expected 14$" ODEProblem(
            res_cp, (zero(T), T(1.0)), T(0.01), z0_cp; parameters = (a = T[],))
        @test_throws r"^DimensionMismatch: parameters\.a has length 2, expected 14$" ODEProblem(
            res_cp, (zero(T), T(1.0)), T(0.01), z0_cp; parameters = (a = T[1, 2],))
        @test_throws r"^DimensionMismatch: parameters\.a has length 15, expected 14$" ODEProblem(
            res_cp, (zero(T), T(1.0)), T(0.01), z0_cp; parameters = (a = ones(T, 15),))
        @test_throws r"^ArgumentError: parameters must provide an AbstractVector field :a" ODEProblem(
            res_cp, (zero(T), T(1.0)), T(0.01), z0_cp; parameters = (b = one(T),))
        @test_throws r"^ArgumentError: parameters must provide an AbstractVector field :a" ODEProblem(
            res_cp, (zero(T), T(1.0)), T(0.01), z0_cp; parameters = (a = one(T),))
        @test_throws r"^ArgumentError: offset arrays are not supported" ODEProblem(
            res_cp, (zero(T), T(1.0)), T(0.01), z0_cp;
            parameters = (a = ZeroBasedStateVector(ones(T, 14)),))
        @test_throws r"^DimensionMismatch: Hamiltonian invariant expects state length 4, got 2$" inv_cp.H(
            zero(T), z0_cp[1:2], prob_cp.parameters)
        @test_throws r"^ArgumentError: offset arrays are not supported" inv_cp.H(
            zero(T), ZeroBasedStateVector(z0_cp), prob_cp.parameters)
        @test_throws r"^DimensionMismatch: parameters\.a has length 0, expected 14$" inv_cp.H(
            zero(T), z0_cp, (a = T[],))

        # ODEProblem also works on canonical HamiltonianSINDyResult and attaches 3-arg H invariant.
        z_ho = reduce(hcat, [T.(v[1:2]) for v in z_samples64])
        dz_ho = reduce(hcat, [T[z_ho[2, j], -z_ho[1, j]] for j in axes(z_ho, 2)])
        res_can_ho = identify(SINDyData(z_ho, dz_ho),
            HamiltonianSINDy(λ = T(0.05), polyorder = 2))
        prob_can_ode = ODEProblem(res_can_ho, (zero(T), T(1.0)), T(0.01), T[1.0, 0.2])
        inv_can = GeometricEquations.invariants(prob_can_ode)
        @test haskey(inv_can, :H)
        sol_can_ode = integrate(prob_can_ode, ImplicitMidpoint())
        _, inv_can_err = SparseIdentification.GeometricSolutions.compute_invariant_error(
            sol_can_ode.t, sol_can_ode.q, prob_can_ode.parameters, inv_can.H)
        @test maximum(abs, inv_can_err) < T(1e-4)

        # Canonical invariant and HODEProblem validate state length and parameters.a.
        @test_throws r"^DimensionMismatch: canonical Hamiltonian invariant expects state length 2, got 4$" inv_can.H(
            zero(T), T[1.0, 0.2, 999.0, 888.0], prob_can_ode.parameters)
        @test_throws r"^DimensionMismatch: canonical Hamiltonian invariant expects state length 2, got 1$" inv_can.H(
            zero(T), T[1.0], prob_can_ode.parameters)
        @test_throws r"^ArgumentError: offset arrays are not supported" inv_can.H(
            zero(T), ZeroBasedStateVector(T[1.0, 0.2]), prob_can_ode.parameters)
        @test_throws r"^DimensionMismatch: parameters\.a has length 0, expected 5$" inv_can.H(
            zero(T), T[1.0, 0.2], (a = T[],))
        @test_throws r"^DimensionMismatch: parameters\.a has length 0, expected 5$" HODEProblem(
            res_can_ho, (zero(T), T(1.0)), T(0.01), T[1.0], T[0.2];
            parameters = (a = T[],))
        @test_throws r"^DimensionMismatch: parameters\.a has length 2, expected 5$" HODEProblem(
            res_can_ho, (zero(T), T(1.0)), T(0.01), T[1.0], T[0.2];
            parameters = (a = T[1, 2],))
        @test_throws r"^ArgumentError: parameters must provide an AbstractVector field :a" HODEProblem(
            res_can_ho, (zero(T), T(1.0)), T(0.01), T[1.0], T[0.2];
            parameters = (b = one(T),))
        @test_throws r"^ArgumentError: offset arrays are not supported" HODEProblem(
            res_can_ho, (zero(T), T(1.0)), T(0.01), T[1.0], T[0.2];
            parameters = (a = ZeroBasedStateVector(ones(T, 5)),))
    end

    # Runtime validation errors on SINDyData and TrajectoryData for mismatched ConstantStructure
    # and invalid PoissonStructure (non-skew, wrong size, non-finite, offset).
    let
        Z2 = randn(rng, 2, 10)
        dZ2 = randn(rng, 2, 10)
        sd2 = SINDyData(Z2, dZ2)
        td2 = TrajectoryData(
            [Z2[:, j] for j in 1:10], [Z2[:, j] .+ 0.01 .* dZ2[:, j]
                                       for j in 1:10], 0.01)

        # ConstantStructure size mismatch.
        B3_skew = [0.0 1.0 0.0; -1.0 0.0 0.0; 0.0 0.0 0.0]
        @test_throws r"^DimensionMismatch: state dimension 2 does not match ConstantStructure matrix size \(3, 3\)$" identify(
            sd2, HamiltonianSINDy(polyorder = 2; structure = ConstantStructure(B3_skew)))
        @test_throws r"^DimensionMismatch: state dimension 2 does not match ConstantStructure matrix size \(3, 3\)$" identify(
            td2, HamiltonianSINDy(polyorder = 2; structure = ConstantStructure(B3_skew)))

        # Non-skew PoissonStructure (both symbolic-traceable and numeric-only).
        ps_nonskew_sym = PoissonStructure(z -> [0.0 1.0; 1.0 0.0])
        ps_nonskew_num = PoissonStructure(z -> (z[1] > -Inf ? [0.0 1.0; 1.0 0.0] :
                                                [0.0 1.0; 1.0 0.0]))
        for ps_bad in (ps_nonskew_sym, ps_nonskew_num)
            @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 1 must be skew-symmetric" identify(
                sd2, HamiltonianSINDy(polyorder = 2; structure = ps_bad))
            @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 1 must be skew-symmetric" identify(
                td2, HamiltonianSINDy(polyorder = 2; structure = ps_bad))
        end

        # PoissonStructure that becomes non-skew only at a later snapshot (catches checking only snapshot 1).
        ps_late_bad = PoissonStructure(z -> (z[1] > 10.0 ? [0.0 1.0; 1.0 0.0] :
                                             [0.0 1.0; -1.0 0.0]))
        Z2_late = copy(Z2)
        Z2_late[1, 5] = 20.0
        @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 5 must be skew-symmetric" identify(
            SINDyData(Z2_late, dZ2),
            HamiltonianSINDy(polyorder = 2; structure = ps_late_bad))

        # PoissonStructure returning NaN at runtime (both numeric-only and symbolic NaN/Inf * z[1]).
        ps_nan = PoissonStructure(z -> (z[1] > -Inf ? [0.0 NaN; -NaN 0.0] :
                                        [0.0 1.0; -1.0 0.0]))
        ps_sym_nan = PoissonStructure(z -> [0 NaN * z[1]; -NaN * z[1] 0])
        ps_sym_inf = PoissonStructure(z -> [0 Inf * z[1]; -Inf * z[1] 0])
        for ps_nf in (ps_nan, ps_sym_nan, ps_sym_inf)
            @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 1 contains non-finite entries$" identify(
                sd2, HamiltonianSINDy(polyorder = 2; structure = ps_nf))
            @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 1 contains non-finite entries$" identify(
                td2, HamiltonianSINDy(polyorder = 2; structure = ps_nf))
        end

        # TrajectoryData with valid skew-symmetric B(x) on every x in xs, but non-skew or
        # non-finite B(y) at snapshot 3 in ys.
        xs_ok = [clamp.(Z2[:, j], -5.0, 5.0) for j in 1:10]
        ys_bad = [copy(x) for x in xs_ok]
        ys_bad[3][1] = 20.0
        @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 3 must be skew-symmetric" identify(
            TrajectoryData(xs_ok, ys_bad, 0.01),
            HamiltonianSINDy(
                polyorder = 2; integrator_timestep = 0.01, structure = ps_late_bad))
        ps_late_nan = PoissonStructure(z -> (z[1] > 10.0 ? [0.0 NaN; -NaN 0.0] :
                                             [0.0 1.0; -1.0 0.0]))
        @test_throws r"^ArgumentError: PoissonStructure B\(z\) at snapshot 3 contains non-finite entries$" identify(
            TrajectoryData(xs_ok, ys_bad, 0.01),
            HamiltonianSINDy(
                polyorder = 2; integrator_timestep = 0.01, structure = ps_late_nan))
    end
end
