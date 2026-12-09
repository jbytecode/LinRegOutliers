@testset "Robust PCR" verbose = true begin

    @testset "Random data with contaminated observations" begin
        rng = MersenneTwister(12345)
        n = 60
        x1 = randn(rng, n)
        x2 = x1 .+ 0.1 .* randn(rng, n)
        x3 = randn(rng, n)
        y = 1.0 .+ 2.0 .* x1 .- 1.0 .* x3 .+ 0.1 .* randn(rng, n)
        y[1:3] .+= 20.0
        df = DataFrame(x1 = x1, x2 = x2, x3 = x3, y = y)
        reg = createRegressionSetting(@formula(y ~ x1 + x2 + x3), df)

        result = robpcr(reg, ncomp = 3)
        @test result["ncomp"] == 3
        @test length(result["betas"]) == 4
        @test size(result["scores"]) == (n, 3)
        @test all(in(result["outliers"]), 1:3)
        @test result["outliers"] == sort(union(result["residual.outliers"], result["leverage.outliers"]))
        @test result["betas"][2] + result["betas"][3] ≈ 2.0 atol = 0.5
        @test result["betas"][4] ≈ -1.0 atol = 0.5

        # Fewer components: chosen by explained robust variance
        reduced = robpcr(reg, varthreshold = 0.6)
        @test 1 <= reduced["ncomp"] < 3
        @test size(reduced["loadings"], 2) == reduced["ncomp"]
        @test issorted(reduced["eigenvalues"], rev = true)
    end

    @testset "Hawkins-Bradu-Kass data" begin
        reg = createRegressionSetting(@formula(y ~ x1 + x2 + x3), hbk)
        result = robpcr(reg, ncomp = 3)
        @test all(in(result["outliers"]), 1:10)
        @test length(result["stdres"]) == 75
    end

    @testset "Invalid input" begin
        X = [ones(10) randn(MersenneTwister(1), 10, 2)]
        y = randn(MersenneTwister(2), 10)
        @test_throws ArgumentError robpcr(X, y, ncomp = 3)
        @test_throws ArgumentError robpcr(X, y, varthreshold = 0.0)
        @test_throws ArgumentError robpcr(ones(10, 1), y)
        @test_throws ArgumentError robpcr(randn(MersenneTwister(3), 10, 3), y)
        @test_throws DimensionMismatch robpcr(X, y[1:9])
    end
end
