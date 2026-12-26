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
