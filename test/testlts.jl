@testset "LTS" verbose = true begin

    @testset "LTS - Algorithm - Random data" begin
        # Create simple data
        rng = MersenneTwister(12345)
        n = 50
        x = collect(1:n)
        e = randn(rng, n) .* 2.0
        y = 5 .+ 5 .* x .+ e
        y[n] = y[n] * 2.0
        y[n-1] = y[n-1] * 2.0
        y[n-2] = y[n-2] * 2.0
        x[n-3] = x[n-3] * 2.0
        df = DataFrame(x = x, y = y)
        reg = createRegressionSetting(@formula(y ~ x), df)
        outset = lms(reg)["outliers"]
        @test 48 in outset
        @test 49 in outset
        @test 50 in outset
    end

    @testset "LTS - Algorithm - Phone data" begin
        df = phones
        reg = createRegressionSetting(@formula(calls ~ year), df)
        outset = lts(reg)["outliers"]
        @test 15 in outset
        @test 16 in outset
        @test 17 in outset
        @test 18 in outset
        @test 19 in outset
        @test 20 in outset
        @test 21 in outset
    end

    @testset "LTS - Scale does not depend on the row order" begin
        X = hcat(ones(24), Float64.(phones[:, "year"]))
        y = Float64.(phones[:, "calls"])
        neworder = vcat(14:24, 1:13)  # outliers are in the first rows
        Random.seed!(12345)
        result = lts(X, y, iters = 1000)
        reordered = lts(X[neworder, :], y[neworder], iters = 1000)
        @test isapprox(result["S"], 1.35364, atol = 1e-3)
        @test isapprox(result["S"], reordered["S"], rtol = 1e-6)
        @test result["outliers"] == 14:21
        @test sort(neworder[reordered["outliers"]]) == 14:21
    end

    @testset "LTS - Hawkins, Bradu & Kass data" begin
        # The ten bad leverage points are in the first rows
        Random.seed!(12345)
        reg = createRegressionSetting(@formula(y ~ x1 + x2 + x3), hbk)
        result = lts(reg, iters = 1000)
        @test issubset(1:10, result["outliers"])
        @test isempty(intersect(11:14, result["outliers"]))
    end

    @testset "LTS - Scale is consistent for normal errors" begin
        rng = MersenneTwister(12345)
        n = 2000
        X = hcat(ones(n), randn(rng, n, 2))
        y = X * ones(3) .+ 3.0 .* randn(rng, n)
        result = lts(X, y)
        @test isapprox(result["S"], 3.0, rtol = 0.1)
        @test length(result["outliers"]) < 0.05 * n
        @test LinRegOutliers.LTS.consistencyfactor(n, n) == 1.0
        @test isapprox(LinRegOutliers.LTS.consistencyfactor(500, 1000), 2.6477, atol = 1e-3)
    end

    @testset "LTS - Stress test (n = 1000, p = 10)" begin
        n = 1000
        p = 10
        x = rand(Float64, n, p)
        y = rand(Float64, n)
        result = lts(x, y)
        @test true 
    end 

    @testset "LTS - Stress test (n = 10000, p = 10)" begin
        n = 10000
        p = 10
        x = rand(Float64, n, p)
        y = rand(Float64, n)
        result = lts(x, y)
        @test true 
    end 
end
