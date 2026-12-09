@testset "Forward Search" verbose = true begin

    @testset "Random data with contaminated observations" begin
        rng = MersenneTwister(12345)
        n = 100
        X = [ones(n) randn(rng, n, 2)]
        y = X * [1.0, 2.0, -1.0] .+ randn(rng, n)
        y[1:10] .+= 8.0

        result = forwardsearch(X, y)
        @test result["outliers"] == collect(1:10)
        @test result["signal.step"] == 90
        @test result["betas"] ≈ [1.0, 2.0, -1.0] atol = 0.5
        @test length(result["scaled.residuals"]) == n
        @test length(result["steps"]) == length(result["min.deletion.residuals"]) == length(result["envelope"])
        @test last(result["steps"]) == n - 1
        i = findfirst(==(result["signal.step"]), result["steps"])
        @test result["min.deletion.residuals"][i] > result["envelope"][i]
    end

    @testset "Clean data" begin
        rng = MersenneTwister(2024)
        n = 100
        X = [ones(n) randn(rng, n, 2)]
        y = X * [1.0, 2.0, -1.0] .+ randn(rng, n)

        result = forwardsearch(X, y)
        @test isempty(result["outliers"])
        @test isnothing(result["signal.step"])
        @test result["betas"] ≈ X \ y
    end

    @testset "Hawkins-Bradu-Kass data" begin
        Random.seed!(12345)
        reg = createRegressionSetting(@formula(y ~ x1 + x2 + x3), hbk)
        result = forwardsearch(reg)
        @test result["outliers"] == collect(1:10)
    end

    @testset "Phone data" begin
        Random.seed!(12345)
        reg = createRegressionSetting(@formula(calls ~ year), phones)
        result = forwardsearch(reg)
        @test all(in(result["outliers"]), 15:21)
    end

    @testset "Invalid input" begin
        X = [ones(10) collect(1.0:10.0)]
        y = randn(MersenneTwister(1), 10)
        @test_throws DimensionMismatch forwardsearch(X, y[1:9])
        @test_throws ArgumentError forwardsearch(X, y, alpha = 0.0)
        @test_throws ArgumentError forwardsearch(X, y, minsteps = 0)
        @test_throws ArgumentError forwardsearch(ones(3, 2), ones(3))
    end
end
