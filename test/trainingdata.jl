using Random
using SparseIdentification
using Test

Random.seed!(1234)

@testset "SINDyData" begin
    x = randn(4, 20)
    ẋ = randn(4, 20)
    data = SINDyData(x, ẋ)

    @test nsamples(data) == 20
    @test statedimension(data) == 4

    # Shapes are validated at construction, so a mismatch surfaces here rather than as a wrong
    # answer several layers down.
    @test_throws DimensionMismatch SINDyData(randn(4, 20), randn(4, 19))
    @test_throws DimensionMismatch SINDyData(randn(4, 20), randn(3, 20))
    @test_throws ArgumentError SINDyData(randn(4, 20), [randn(4) for _ in 1:20])
end

@testset "SINDyData from vectors of states" begin
    x = [randn(4) for _ in 1:12]
    ẋ = [randn(4) for _ in 1:12]
    data = SINDyData(x, ẋ)

    @test nsamples(data) == 12
    @test statedimension(data) == 4

    @test_throws DimensionMismatch SINDyData(x, [randn(4) for _ in 1:11])
    @test_throws DimensionMismatch SINDyData(x, [randn(3) for _ in 1:12])
end

@testset "TrajectoryData" begin
    x = [randn(2) for _ in 1:8]
    y = [randn(2) for _ in 1:8]
    data = TrajectoryData(x, y, 0.01)

    @test nsamples(data) == 8
    @test statedimension(data) == 2
    @test timestep(data) == 0.01

    @test_throws ArgumentError TrajectoryData(x, y, 0.0)
    @test_throws ArgumentError TrajectoryData(x, y, -0.01)
    @test_throws DimensionMismatch TrajectoryData(x, [randn(2) for _ in 1:7], 0.01)
end

@testset "Empty, zero-dimensional, and ragged data are refused" begin
    @test_throws r"^ArgumentError: x and ẋ must contain at least one snapshot, got 0 columns$" SINDyData(
        zeros(2, 0), zeros(2, 0))
    @test_throws r"^ArgumentError: x and ẋ must have positive state dimension, got 0 rows$" SINDyData(
        zeros(0, 5), zeros(0, 5))
    @test_throws r"^ArgumentError: x and ẋ must contain at least one snapshot, got 0$" SINDyData(
        Vector{Float64}[], Vector{Float64}[])
    @test_throws r"^ArgumentError: x and ẋ must have positive state dimension, got 0$" SINDyData(
        [Float64[]], [Float64[]])
    @test_throws r"^DimensionMismatch: x\[2\] has length 1, expected 2 to match x\[1\]$" SINDyData(
        [[1.0, 2.0], [1.0]], [[1.0, 2.0], [1.0]])
    @test_throws r"^DimensionMismatch: x\[2\] has length 2 but ẋ\[2\] has length 1$" SINDyData(
        [[1.0, 2.0], [1.0, 2.0]], [[1.0, 2.0], [1.0]])
    @test_throws r"^DimensionMismatch: x\[2\] has length 0, expected 2 to match x\[1\]$" SINDyData(
        [[1.0, 2.0], Float64[]], [[1.0, 2.0], Float64[]])
    @test_throws r"^DimensionMismatch: x has size \(2, 0\) but ẋ has size \(2, 1\)$" SINDyData(
        zeros(2, 0), zeros(2, 1))
    @test_throws r"^DimensionMismatch: x has 0 snapshots but ẋ has 1$" SINDyData(
        Vector{Float64}[], [[1.0, 2.0]])

    @test_throws r"^ArgumentError: x and y must contain at least one snapshot, got 0 columns$" TrajectoryData(
        zeros(2, 0), zeros(2, 0), 0.01)
    @test_throws r"^ArgumentError: x and y must have positive state dimension, got 0 rows$" TrajectoryData(
        zeros(0, 5), zeros(0, 5), 0.01)
    @test_throws r"^ArgumentError: x and y must contain at least one snapshot, got 0$" TrajectoryData(
        Vector{Float64}[], Vector{Float64}[], 0.01)
    @test_throws r"^ArgumentError: x and y must have positive state dimension, got 0$" TrajectoryData(
        [Float64[]], [Float64[]], 0.01)
    @test_throws r"^DimensionMismatch: x\[2\] has length 1, expected 2 to match x\[1\]$" TrajectoryData(
        [[1.0, 2.0], [1.0]], [[1.0, 2.0], [1.0]], 0.01)
    @test_throws r"^DimensionMismatch: x\[2\] has length 2 but y\[2\] has length 1$" TrajectoryData(
        [[1.0, 2.0], [1.0, 2.0]], [[1.0, 2.0], [1.0]], 0.01)
    @test_throws r"^DimensionMismatch: x\[2\] has length 0, expected 2 to match x\[1\]$" TrajectoryData(
        [[1.0, 2.0], Float64[]], [[1.0, 2.0], Float64[]], 0.01)
    @test_throws r"^DimensionMismatch: x has size \(2, 0\) but y has size \(2, 1\)$" TrajectoryData(
        zeros(2, 0), zeros(2, 1), 0.01)
    @test_throws r"^DimensionMismatch: x has 0 snapshots but y has 1$" TrajectoryData(
        Vector{Float64}[], [[1.0, 2.0]], 0.01)
end

@testset "TrajectoryData time step validation" begin
    x64 = [randn(2) for _ in 1:4]
    y64 = [randn(2) for _ in 1:4]

    for T in (Float32, Float64)
        x = [T.(v) for v in x64]
        y = [T.(v) for v in y64]

        for bad_dt in (zero(T), -zero(T), -T(0.01), T(NaN), T(Inf), -T(Inf))
            @test_throws r"^ArgumentError: time step Δt must be finite and positive, got " TrajectoryData(
                x, y, bad_dt)
        end

        for good_dt in (nextfloat(zero(T)), floatmin(T), eps(T), one(T), floatmax(T))
            data = TrajectoryData(x, y, good_dt)
            @test timestep(data) === good_dt
        end
    end
end

@testset "Non-concrete and integer training data" begin
    xr = [Real[1.0, 2.0], Real[3.0, 4.0]]
    dxr = [Real[0.1, 0.2], Real[0.3, 0.4]]
    dr = SINDyData(xr, dxr)
    @test nsamples(dr) == 2
    @test statedimension(dr) == 2

    di = SINDyData(Int[1 2; 3 4], Int[5 6; 7 8])
    @test nsamples(di) == 2
    @test statedimension(di) == 2
end

struct ZeroBasedTestArray{T, N, A <: AbstractArray{T, N}} <: AbstractArray{T, N}
    parent::A
end
Base.size(a::ZeroBasedTestArray) = size(a.parent)
Base.axes(a::ZeroBasedTestArray) = map(n -> 0:(n - 1), size(a.parent))
function Base.getindex(a::ZeroBasedTestArray{T, N}, I::Vararg{Int, N}) where {T, N}
    a.parent[(I .+ 1)...]
end

@testset "WeakData construction, accessors, and validation" begin
    rng = MersenneTwister(1235)
    t_unif64 = collect(range(0.0, 2.0; length = 21))
    t_nonunif64 = cumsum(vcat([0.0], 0.05 .+ 0.1 .* rand(rng, 20)))
    x64 = randn(rng, 3, 21)

    for T in (Float32, Float64)
        for t64 in (t_unif64, t_nonunif64)
            t = T.(t64)
            xm = T.(x64)
            xv = [xm[:, j] for j in axes(xm, 2)]

            wd_m = WeakData(t, xm)
            @test wd_m isa IdentificationProblem
            @test nsamples(wd_m) == 21
            @test statedimension(wd_m) == 3
            @test datatype(wd_m) === T
            @test arrtype(wd_m) === Matrix{T}
            s_m = sprint(show, wd_m)
            @test occursin("WeakData", s_m)
            @test occursin("21", s_m)
            @test occursin("3", s_m)

            wd_v = WeakData(t, xv)
            @test nsamples(wd_v) == 21
            @test statedimension(wd_v) == 3
            @test datatype(wd_v) === T
            @test arrtype(wd_v) === Vector{Vector{T}}
        end
    end

    # Complex, integer, 2-point minimum, range, and non-concrete Real containers.
    for CT in (ComplexF32, ComplexF64)
        RT = real(CT)
        tc = collect(range(zero(RT), one(RT); length = 6))
        xc = CT.(randn(rng, 2, 6) .+ im .* randn(rng, 2, 6))
        wd_c = WeakData(tc, xc)
        @test nsamples(wd_c) == 6
        @test statedimension(wd_c) == 2
        @test datatype(wd_c) === CT
    end

    wd_int = WeakData([0, 2, 5], Int[1 2 3; 4 5 6])
    @test nsamples(wd_int) == 3
    @test statedimension(wd_int) == 2
    @test datatype(wd_int) === Int

    wd_min = WeakData([0.0, 0.5], [1.0 2.0; 3.0 4.0])
    @test nsamples(wd_min) == 2
    @test statedimension(wd_min) == 2

    wd_range = WeakData(0.0:0.1:0.5, randn(rng, 2, 6))
    @test nsamples(wd_range) == 6

    wd_real_m = WeakData(Vector{Real}([0.0f0, 0.2f0, 0.5f0]),
        Matrix{Real}(Float32[1 2 3; 4 5 6]))
    @test nsamples(wd_real_m) == 3
    @test statedimension(wd_real_m) == 2

    wd_real_v = WeakData(Vector{Real}([0.0, 0.3, 0.9]),
        [Real[1.0, 2.0], Real[3.0, 4.0], Real[5.0, 6.0]])
    @test nsamples(wd_real_v) == 3
    @test statedimension(wd_real_v) == 2

    # Short grids (length(t) < 2) and snapshot-count mismatches are refused.
    @test_throws r"^ArgumentError: WeakData time grid t must contain at least 2 points, got 0$" WeakData(
        Float64[], zeros(2, 0))
    @test_throws r"^ArgumentError: WeakData time grid t must contain at least 2 points, got 1$" WeakData(
        [0.0], zeros(2, 1))
    @test_throws r"^DimensionMismatch: t has 4 time points but x has 3 columns$" WeakData(
        [0.0, 0.1, 0.2, 0.3], zeros(2, 3))
    @test_throws r"^DimensionMismatch: t has 4 time points but x has 3 snapshots$" WeakData(
        [0.0, 0.1, 0.2, 0.3], [zeros(2) for _ in 1:3])

    # Non-finite times (NaN, +Inf, -Inf) are refused in Float32 and Float64.
    for T in (Float32, Float64)
        for bad_t in (
            T[T(NaN), one(T), T(2)],
            T[zero(T), T(NaN), T(2)],
            T[zero(T), one(T), T(Inf)],
            T[-T(Inf), zero(T), one(T)]
        )
            @test_throws r"^ArgumentError: WeakData time grid t must contain finite values$" WeakData(
                bad_t, zeros(T, 2, 3))
        end
    end

    # Non-real time grid is rejected.
    @test_throws r"^ArgumentError: WeakData time grid t must contain real numbers" WeakData(
        ComplexF64[0.0 + 0.0im, 1.0 + 0.0im], zeros(2, 2))

    # Duplicate and decreasing times at start, interior, and end are refused.
    for bad_t in (
        [0.0, 0.0, 1.0],
        [0.0, 0.5, 0.5, 1.0],
        [0.0, 0.5, 1.0, 1.0],
        [1.0, 0.5, 0.8],
        [0.0, 1.0, 0.8, 2.0],
        [0.0, 1.0, 2.0, 1.5]
    )
        @test_throws r"^ArgumentError: WeakData time grid t must be strictly increasing" WeakData(
            bad_t, zeros(2, length(bad_t)))
    end

    # Zero state dimension, ragged vectors, unsupported container, and offset arrays.
    @test_throws r"^ArgumentError: x must have positive state dimension, got 0 rows$" WeakData(
        [0.0, 1.0], zeros(0, 2))
    @test_throws r"^ArgumentError: x must have positive state dimension, got 0$" WeakData(
        [0.0, 1.0], [Float64[], Float64[]])
    @test_throws r"^DimensionMismatch: x\[2\] has length 1, expected 2 to match x\[1\]$" WeakData(
        [0.0, 1.0], [[1.0, 2.0], [3.0]])
    @test_throws r"^DimensionMismatch: x\[2\] has length 0, expected 2 to match x\[1\]$" WeakData(
        [0.0, 1.0], [[1.0, 2.0], Float64[]])
    @test_throws r"^ArgumentError: x must be a matrix of snapshots or a vector of state vectors" WeakData(
        [0.0, 1.0], [1.0, 2.0])

    @test_throws r"^ArgumentError: offset arrays are not supported" WeakData(
        ZeroBasedTestArray([0.0, 1.0, 2.0]), zeros(2, 3))
    @test_throws r"^ArgumentError: offset arrays are not supported" WeakData(
        [0.0, 1.0, 2.0], ZeroBasedTestArray(zeros(2, 3)))
    @test_throws r"^ArgumentError: offset arrays are not supported" WeakData(
        [0.0, 1.0, 2.0], ZeroBasedTestArray([zeros(2) for _ in 1:3]))
    @test_throws r"^ArgumentError: offset arrays are not supported" WeakData(
        [0.0, 1.0], [ZeroBasedTestArray([1.0, 2.0]), ZeroBasedTestArray([3.0, 4.0])])
end
