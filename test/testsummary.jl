@testset "Summary" begin

    @testset "Without errors" begin
        smiley = " 😔 "
        methods = [
            "hs93",
            "ks89",
            "smr98",
            "lts",
            "sat13",
            "sat15",
            "asm20",
            "bch",
            "bacon",
            "imon2005"
        ]
        sett = LinRegOutliers.createRegressionSetting(@formula(calls ~ year), phones)
        result = LinRegOutliers.detectOutliers(sett, methods=methods)

        for i in 15:21
            @test result[:, "hs93"][i] == smiley
        end

        for i in 18:20
            @test result[:, "ks89"][i] == smiley
        end

        for i in 15:24
            @test result[:, "smr98"][i] == smiley
        end

        for i in 15:21
            @test result[:, "lts"][i] == smiley
        end

    end



    @testset "Newly added methods" begin
        smiley = " 😔 "
        methods = ["mm", "ccf", "py99", "robpcr", "robpls"]
        sett = LinRegOutliers.createRegressionSetting(@formula(y ~ x1 + x2 + x3), hbk)
        result = LinRegOutliers.detectOutliers(sett, methods=methods)

        @test names(result) == methods
        @test size(result, 1) == 75
        for i in 1:10
            @test result[:, "robpcr"][i] == smiley
            @test result[:, "robpls"][i] == smiley
        end
    end

    @testset "Unknown method" begin
        
        methods = [
            "unknown"
        ]
        
        sett = LinRegOutliers.createRegressionSetting(@formula(calls ~ year), phones)
        
        Test.@test_throws ErrorException LinRegOutliers.detectOutliers(sett, methods=methods)

    end
end