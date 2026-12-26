@testset "satman2015 - Algorithm - Phone data" begin
    @test dominates([1, 2, 4], [1, 2, 3])
    @test dominates([1, 2, 3], [0, 1, 2])
    @test !dominates([1, 2, 3], [1, 2, 3])
    @test !dominates([1, 2, 3], [1, 2, 4])

    df = phones
    reg = createRegressionSetting(@formula(calls ~ year), df)
    result = satman2015(reg)
    outliers = result["outliers"]
    for i = 15:20
        @test i in outliers
    end
end

@testset "satman2015 - Algorithm - Hawkins, Bradu & Kass data" begin
    reg = createRegressionSetting(@formula(y ~ x1 + x2 + x3), hbk)
    result = satman2015(reg)
    # The ten bad leverage points are outliers, the good leverage points 11-14 are not
    @test issubset(1:10, result["outliers"])
    @test isempty(intersect(11:14, result["outliers"]))
    @test isapprox(result["betas"], [-0.6239, 0.2422, 0.1028, -0.1321], atol = 1e-3)
end

@testset "satman2015 - Algorithm - Stackloss data" begin
    reg = createRegressionSetting(@formula(stackloss ~ airflow + watertemp + acidcond), stackloss)
    result = satman2015(reg)
    @test issubset([1, 2, 3, 4, 21], result["outliers"])
end

@testset "satman2015 - Initial subset does not depend on the first h rows" begin
    # Outliers are placed in the first rows of the data
    rng = MersenneTwister(12345)
    n = 100
    x = collect(1.0:n)
    y = 5.0 .+ 5.0 .* x .+ 0.1 .* randn(rng, n)
    x[1:30] .+= 1000.0
    X = hcat(ones(n), x)
    result = satman2015(X, y)
    @test issubset(1:30, result["outliers"])
    @test isapprox(result["betas"], [5.0, 5.0], atol = 0.2)

    # Estimates do not depend on the unit of y
    scaled = satman2015(X, y .* 1e-6)
    @test isapprox(scaled["betas"] .* 1e6, result["betas"], rtol = 1e-6)
end
