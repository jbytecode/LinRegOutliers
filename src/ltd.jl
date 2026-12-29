module LTD

export ltd

import ..Basis:
    RegressionSetting,
    @extractRegressionSetting,
    designMatrix,
    responseVector
import ..LTS: iterateCSteps, consistencyfactor
import ..OrdinaryLeastSquares: olsf

using LinearAlgebra: mul!
import Distributions: median, sample

function _pairwise_differences(
    X::AbstractMatrix{Float64},
    y::AbstractVector{Float64},
)
    n, p = size(X)
    npairs = n * (n - 1) ÷ 2
    pairX = Matrix{Float64}(undef, npairs, p)
    pairy = Vector{Float64}(undef, npairs)
    pairindices = Matrix{Int}(undef, npairs, 2)

    k = 0
    @inbounds for i in 1:(n - 1)
        for j in (i + 1):n
            k += 1
            pairindices[k, 1] = i
            pairindices[k, 2] = j
            pairy[k] = y[i] - y[j]
            pairX[k, :] .= X[i, :] .- X[j, :]
        end
    end
    return pairX, pairy, pairindices
end

"""
    ltd(setting; iters = nothing, crit = 2.5, earlystop = true)

Perform least trimmed differences regression.

The estimator fits LTS to all pairwise response and predictor differences,
using the smallest quartile of squared pairwise residual differences. The
intercept is then estimated as the median of the original residuals.

# Arguments
- `setting::RegressionSetting`: A regression setting object.
- `iters::Int`: Number of random initial subsets.
- `crit::Float64`: Threshold for standardized residuals classified as outliers.
- `earlystop::Bool`: Stop after 100 iterations without improving the objective.

# Output
- `"betas"`: Estimated regression coefficients.
- `"S"`: Robust residual scale estimate.
- `"outliers"`: Indices of observations whose standardized residual exceeds `crit`.
- `"scaled.residuals"`: Standardized original residuals.
- `"objective"`: Sum of the smallest quartile of squared pairwise residual differences.

# References
Stromberg, Arnold J., Ola Hössjer, and Douglas M. Hawkins. "The Least Trimmed
Differences Regression Estimator and Alternatives." Journal of the American
Statistical Association 95.451 (2000): 853-864.
"""
function ltd(
    setting::RegressionSetting;
    iters = nothing,
    crit = 2.5,
    earlystop = true,
)
    X, y = @extractRegressionSetting setting
    return ltd(X, y, iters = iters, crit = crit, earlystop = earlystop)
end

function ltd(
    X::AbstractMatrix{Float64},
    y::AbstractVector{Float64};
    iters = nothing,
    crit = 2.5,
    earlystop = true,
)
    n, p = size(X)
    n > p || throw(ArgumentError("LTD requires more observations than parameters"))

    constantcolumns = [
        j for j in 1:p if all(X[i, j] == X[1, j] for i in 2:n)
    ]
    length(constantcolumns) <= 1 ||
        throw(ArgumentError("LTD supports at most one intercept column"))
    slopecolumns = [j for j in 1:p if !(j in constantcolumns)]
    isempty(slopecolumns) && throw(ArgumentError("LTD requires a nonconstant predictor"))

    pairX, pairy, pairindices = _pairwise_differences(X[:, slopecolumns], y)
    npairs = length(pairy)
    slopecount = length(slopecolumns)
    h = max(slopecount, (npairs + slopecount + 1) ÷ 4)
    h > slopecount ||
        throw(ArgumentError("LTD requires more observations than parameters"))
    iters = isnothing(iters) ? min(5 * slopecount, 3000) : iters

    allindices = collect(1:npairs)
    bestobjective = Inf
    besthsubset = Int[]
    bestbetas = Vector{Float64}(undef, slopecount)
    unchanged = 0

    for _ in 1:iters
        subsetindices = sample(allindices, slopecount, replace = false)
        try
            objective, hsubset = iterateCSteps(pairX, pairy, subsetindices, h)
            if objective < bestobjective
                bestobjective = objective
                besthsubset = copy(hsubset)
                bestbetas = olsf(view(pairX, besthsubset, :), view(pairy, besthsubset))
                unchanged = 0
            else
                unchanged += 1
                if earlystop && unchanged >= 100
                    break
                end
            end
        catch err
            (
                err isa LinearAlgebra.SingularException ||
                err isa LinearAlgebra.LAPACKException
            ) || rethrow()
        end
    end

    isempty(besthsubset) && throw(ArgumentError("LTD could not find a nonsingular subset"))

    slope = bestbetas
    residuals = y - X[:, slopecolumns] * slope
    intercept = isempty(constantcolumns) ? 0.0 : median(residuals)
    betas = if length(constantcolumns) == 1
        result = copy(slope)
        insert!(result, constantcolumns[1], intercept)
        result
    else
        slope
    end
    originalresiduals = residuals .- intercept

    pairscale = sqrt(bestobjective / (h - slopecount)) * consistencyfactor(h, npairs)
    scale = pairscale / sqrt(2.0)
    scaledresiduals = originalresiduals / scale
    outliers = filter(i -> abs(scaledresiduals[i]) > crit, 1:n)

    return Dict(
        "objective" => bestobjective,
        "hsubset" => besthsubset,
        "pairindices" => pairindices,
        "betas" => betas,
        "S" => scale,
        "outliers" => outliers,
        "scaled.residuals" => scaledresiduals,
    )
end

end # module LTD
