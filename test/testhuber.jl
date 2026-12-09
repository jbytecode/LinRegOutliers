@testset "Huber M-estimator" verbose = true begin

    @testset "Vertical outliers" begin
        rng = MersenneTwister(12345)
        n = 50
        x = collect(1.0:n)
        y = 5.0 .+ 2.0 .* x .+ randn(rng, n)
        y[[10, 20, 30]] .+= 80.0
        X = [ones(n) x]

        result = huber(X, y)
        olsbetas = X \ y
        @test result["converged"]
        @test result["betas"][2] ≈ 2.0 atol = 0.15
        @test abs(result["betas"][2] - 2.0) < abs(olsbetas[2] - 2.0)
        @test all(in(result["outliers"]), [10, 20, 30])
        @test length(result["scaled.residuals"]) == n
        @test all(0.0 .< result["weights"] .<= 1.0)
        @test all(result["weights"][[10, 20, 30]] .< 0.5)
        @test result["S"] > 0.0
    end

    @testset "Phone data" begin
        reg = createRegressionSetting(@formula(calls ~ year), phones)
        result = huber(reg)
        @test length(result["betas"]) == 2
        @test result["converged"]
        @test 1.0 < result["betas"][2] < 3.0
        @test all(in(result["outliers"]), 15:20)
        @test result["betas"][2] < (designMatrix(reg) \ responseVector(reg))[2]
    end

    @testset "Clean data equals OLS" begin
        x = collect(1.0:20.0)
        X = [ones(20) x]
        y = 1.0 .+ 0.5 .* x .+ 0.01 .* sin.(1.0:20.0)
        result = huber(X, y, k = 1e6)
        @test result["betas"] ≈ X \ y
    end

    @testset "Exact fit" begin
        X = [ones(10) collect(1.0:10.0)]
        y = 2.0 .+ 3.0 .* X[:, 2]
        result = huber(X, y)
        @test result["betas"] ≈ [2.0, 3.0]
        @test isempty(result["outliers"])
    end

    @testset "Invalid input" begin
        X = [ones(5) collect(1.0:5.0)]
        @test_throws DimensionMismatch huber(X, ones(4))
        @test_throws ArgumentError huber(X, ones(5), k = 0.0)
        @test_throws ArgumentError huber(ones(2, 3), ones(2))
    end
end
