@testset "Affine equivariant robust hat matrix regression (robhatregics)" verbose = true begin

    fitted(X, result) = X * result["betas"]

    @testset "Hawkins & Bradu & Kass data" begin
        reg = createRegressionSetting(@formula(y ~ x1 + x2 + x3), hbk)
        for mcd in (false, true)
            result = robhatregics(reg, mcd = mcd)
            # observations 1-10 are the bad leverage points
            @test isempty(intersect(1:10, result["hsubset"]))
            @test length(result["hsubset"]) == 40
            @test isapprox(result["betas"], [-0.5190, 0.3320, 0.0453, -0.1278], atol = 1e-3)
        end
    end

    @testset "Phone data" begin
        reg = createRegressionSetting(@formula(calls ~ year), phones)
        result = robhatregics(reg)
        # 1964-1969 were recorded in a different unit
        @test isempty(intersect(15:20, result["hsubset"]))
        @test isapprox(result["betas"], [-54.967349441923226, 1.1406353489513064], atol = 1e-3)
    end

    @testset "Stars data" begin
        reg = createRegressionSetting(@formula(log_light ~ log_te), starscyg)
        for mcd in (false, true)
            result = robhatregics(reg, mcd = mcd)
            # the four giant stars
            @test isempty(intersect([11, 20, 30, 34], result["hsubset"]))
            @test result["betas"][2] > 0
        end
    end

    @testset "Stack loss data" begin
        reg = createRegressionSetting(@formula(stackloss ~ airflow + watertemp + acidcond), stackloss)
        for mcd in (false, true)
            result = robhatregics(reg, mcd = mcd)
            @test isempty(intersect([1, 3, 4, 21], result["hsubset"]))
        end
    end

    @testset "Wood gravity data" begin
        reg = createRegressionSetting(@formula(y ~ x1 + x2 + x3 + x4 + x5), woodgravity)
        for mcd in (false, true)
            result = robhatregics(reg, mcd = mcd)
            @test isempty(intersect([4, 6, 8, 19], result["hsubset"]))
        end
    end

    @testset "Deterministic and consistent interfaces" begin
        reg = createRegressionSetting(@formula(y ~ x1 + x2 + x3), hbk)
        X, y = @extractRegressionSetting reg
        r1 = robhatregics(reg)
        r2 = robhatregics(X, y)
        @test r1["betas"] == r2["betas"]
        @test r1["hsubset"] == r2["hsubset"]
        @test robhatregics(X, y)["betas"] == r2["betas"]
        # integer data are accepted
        Xi = hcat(ones(Int, 20), collect(1:20), [isodd(i) ? i^2 : 3i for i in 1:20])
        yi = vcat(2 .* collect(1:18) .+ 1, [100, 120])
        @test isempty(intersect([19, 20], robhatregics(Xi, yi)["hsubset"]))
        # LTS objective of the returned subset
        res = y .- X * r1["betas"]
        @test isapprox(r1["objective"], sum(sort(res .^ 2)[1:40]), rtol = 1e-8)
        # every start iterated to convergence
        r3 = robhatregics(X, y, presteps = 0)
        @test isempty(intersect(1:10, r3["hsubset"]))
    end

    @testset "Affine, regression and scale equivariance" begin
        X, y = @extractRegressionSetting createRegressionSetting(@formula(y ~ x1 + x2 + x3), hbk)
        n = size(X, 1)
        A = [2.0 0.5 -1.0; 0.0 10.0 3.0; 1.0 -4.0 100.0]
        b = [5.0, -20.0, 300.0]
        Xa = hcat(ones(n), X[:, 2:end] * A .+ transpose(b))
        g = [1.0, -2.0, 0.5, 3.0]
        for mcd in (false, true)
            r = robhatregics(X, y, mcd = mcd)
            # affine map of the predictors: same fitted values
            ra = robhatregics(Xa, y, mcd = mcd)
            @test ra["hsubset"] == r["hsubset"]
            @test isapprox(fitted(Xa, ra), fitted(X, r), atol = 1e-8)
            # regression equivariance
            rr = robhatregics(X, y .+ X * g, mcd = mcd)
            @test isapprox(rr["betas"], r["betas"] .+ g, atol = 1e-8)
            # scale equivariance
            rs = robhatregics(X, -3.0 .* y, mcd = mcd)
            @test isapprox(rs["betas"], -3.0 .* r["betas"], atol = 1e-8)
        end
    end

    @testset "Permutation invariance" begin
        X, y = @extractRegressionSetting createRegressionSetting(@formula(y ~ x1 + x2 + x3), hbk)
        perm = randperm(MersenneTwister(1), size(X, 1))
        for mcd in (false, true)
            r = robhatregics(X, y, mcd = mcd)
            rp = robhatregics(X[perm, :], y[perm], mcd = mcd)
            @test isapprox(rp["betas"], r["betas"], atol = 1e-8)
            @test sort(perm[rp["hsubset"]]) == r["hsubset"]
        end
    end

    @testset "Predictor with many tied values" begin
        # more than half of the observations share the value 0 in one predictor,
        # so MCD subsets can be singular; the fit must still be affine invariant
        rng = MersenneTwister(2)
        n = 120
        z1 = vcat(zeros(80), 5 .* rand(rng, 40))
        z2 = randn(rng, n)
        y = 1 .+ z1 .- z2 .+ 0.1 .* randn(rng, n)
        X = hcat(ones(n), z1, z2)
        Xa = hcat(ones(n), X[:, 2:end] * [3.0 1.0; -2.0 50.0] .+ transpose([10.0, -7.0]))
        for mcd in (false, true)
            r = robhatregics(X, y, mcd = mcd)
            ra = robhatregics(Xa, y, mcd = mcd)
            @test ra["hsubset"] == r["hsubset"]
            @test isapprox(r["betas"], [1.0, 1.0, -1.0], atol = 0.1)
        end
    end

    @testset "Bad leverage points in a larger data set" begin
        rng = MersenneTwister(3)
        n, p = 500, 6
        X = hcat(ones(n), randn(rng, n, p - 1))
        y = X * fill(5.0, p) .+ randn(rng, n)
        X[1:150, 2:end] .+= 10.0     # 30% bad leverage points, response unchanged
        result = robhatregics(X, y)
        @test isempty(intersect(1:150, result["hsubset"]))
        @test isapprox(result["betas"], fill(5.0, p), atol = 0.5)
    end

    @testset "Argument checks" begin
        X = hcat(ones(20), randn(MersenneTwister(4), 20, 2))
        y = randn(MersenneTwister(5), 20)
        @test_throws DimensionMismatch robhatregics(X, y[1:19])
        @test_throws ArgumentError robhatregics(X[:, 2:3], y)
        @test_throws ArgumentError robhatregics(X[1:6, :], y[1:6])
        @test_throws ArgumentError robhatregics(X, y, nkeep = 0)
    end
end
