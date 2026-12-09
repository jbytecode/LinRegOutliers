module Summary

export detectOutliers


import ..Basis:
    RegressionSetting, @extractRegressionSetting, designMatrix, responseVector, applyColumns

import ..HS93: hs93
import ..PY95: py95
import ..KS89: ks89
import ..SMR98: majona, smr98
import ..LMS: lms
import ..LTS: lts
import ..ASM2000: asm2000
import ..LTA: lta
import ..Imon2005: imon2005
import ..Bacon: bacon
import ..BCH: bch
import ..Satman2013: satman2013
import ..Satman2015: satman2015
import ..Yohai87: mm
import ..CCF: ccf
import ..PY99: py99
import ..RobustPCR: robpcr
import ..RobustPLS: robpls

import DataFrames: DataFrame

function makeColorColumn(indices::Array{Int,1}, n::Int)::Array{String,1}
    colors = Array{String}(undef, n)
    for i = 1:n
        if i in indices
            colors[i] = " 😔 "
        else
            colors[i] = ""
        end
    end
    return colors
end

function detectOutliers(setting::RegressionSetting; methods = [])

    X = designMatrix(setting)
    y = responseVector(setting)
    return detectOutliers(X, y, methods = methods)

end


function detectOutliers(X::AbstractMatrix{Float64}, y::AbstractVector{Float64}; methods = [])
    if length(methods) == 0
        methods = [
            "hs93",
            "ks89",
            "py95",
            "smr98",
            "lts",
            "sat13",
            "sat15",
            "asm20",
            "bch",
            "bacon",
            "imon2005",
        ]
    end

    n, p = size(X)
    num_algs = length(methods)

    outlier_matrix = DataFrame()

    for method in methods
        if method == "hs93"
            try
                result = hs93(X, y)["outliers"]
            catch
                result = Int[]
            end
        elseif method == "ks89"
            try
                result = ks89(X, y)["outliers"]
            catch
                result = Int[]
            end
        elseif method == "py95"
            result = py95(X, y)["outliers"]
        elseif method == "smr98"
            result = smr98(X, y)["outliers"]
        elseif method == "lts"
            try
                result = lts(X, y)["outliers"]
            catch
                result = Int[]
            end
        elseif method == "sat13"
            result = satman2013(X, y)["outliers"]
        elseif method == "sat15"
            result = satman2015(X, y)["outliers"]
        elseif method == "asm20"
            try
                result = asm2000(X, y)["outliers"]
            catch
                result = Int[]
            end
        elseif method == "bch"
            try
                result = bch(X, y)["outliers"]
            catch
                result = Int[]
            end
        elseif method == "bacon"
            try
                p = size(X, 2)
                result = bacon(X, y, m = p + 1)["outliers"]
            catch
                result = Int[]
            end
        elseif method == "imon2005"
            try
                result = imon2005(X, y)["outliers"]
            catch
                result = Int[]
            end
        elseif method == "mm"
            try
                result = mm(X, y)["outliers"]
            catch
                result = Int[]
            end
        elseif method == "ccf"
            try
                result = ccf(X, y)["outliers"]
            catch
                result = Int[]
            end
        elseif method == "py99"
            try
                result = py99(X, y)["outliers"]
            catch
                result = Int[]
            end
        elseif method == "robpcr"
            try
                result = robpcr(X, y)["outliers"]
            catch
                result = Int[]
            end
        elseif method == "robpls"
            try
                result = robpls(X, y)["outliers"]
            catch
                result = Int[]
            end
        else
            throw(ErrorException("Method not found: $method"))
        end
        outlier_matrix[:, method] = makeColorColumn(result, n)
    end


    return outlier_matrix
end

end # end of module Summary 
