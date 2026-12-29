@testset "LTD" verbose = true begin
    @testset "LTD recovers a clean line with a vertical outlier" begin
        x = Float64.(1:20)
        y = 2.0 .+ 3.0 .* x
        y[end] += 100.0
        X = hcat(ones(length(x)), x)

        Random.seed!(12345)
        result = ltd(X, y, iters = 1000)

        @test isapprox(result["betas"][1], 2.0, atol = 1e-8)
        @test isapprox(result["betas"][2], 3.0, atol = 1e-8)
        @test 20 in result["outliers"]
    end

    @testset "LTD is invariant to response translation" begin
        x = Float64.(1:12)
        X = hcat(ones(length(x)), x)
        y = 5.0 .+ 1.5 .* x

        Random.seed!(12345)
        result = ltd(X, y, iters = 500)
        Random.seed!(12345)
        translated = ltd(X, y .+ 17.0, iters = 500)

        @test isapprox(result["betas"][2], translated["betas"][2], atol = 1e-10)
        @test isapprox(result["S"], translated["S"], atol = 1e-10)
        @test result["objective"] == translated["objective"]
    end

    @testset "LTD accepts regression settings" begin
        data = DataFrame(x = Float64.(1:12), y = 2.0 .+ 3.0 .* (1:12))
        setting = createRegressionSetting(@formula(y ~ x), data)
        result = ltd(setting, iters = 100)
        @test length(result["betas"]) == 2
        @test length(result["scaled.residuals"]) == nrow(data)
    end
end
