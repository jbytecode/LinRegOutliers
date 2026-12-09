module RobustPCR

export robpcr

import ..Basis: RegressionSetting, @extractRegressionSetting, designMatrix, responseVector
import ..MVE: mcd
import ..LTS: lts

import Distributions: Chisq, quantile
import LinearAlgebra: eigen, Symmetric

"""
    robpcr(setting; ncomp = nothing, varthreshold = 0.9, alpha = 0.01, crit = 2.5, iters = nothing)

Perform Robust Principal Component Regression.

# Arguments
- `setting::RegressionSetting`: A regression setting object. The first column of the design matrix must be the intercept.
- `ncomp::Union{Nothing,Int}`: Number of principal components. If `nothing`, the smallest number of components explaining at least `varthreshold` of the robust variance is used.
- `varthreshold::Float64`: Proportion of robust variance to be explained when `ncomp` is not given.
- `alpha::Float64`: Probability used in the Chi-Squared quantile of the score distance threshold.
- `crit::Float64`: Critical value for standardized residuals.
- `iters::Union{Nothing,Int}`: Number of random starts of the LTS step. 

# Description
The predictors are centered by a robust location estimate and decomposed through the eigen decomposition
of a robust covariance matrix obtained by the Minimum Covariance Determinant estimator (`mcd`).
The response is then regressed on the leading robust principal component scores using the
Least Trimmed Squares estimator (`lts`). Estimated coefficients are transformed back to the original
predictor space. Observations are flagged as outliers if they have large standardized residuals (vertical outliers
and bad leverage points) or large robust score distances (leverage points).

# Output
- `["betas"]`: Estimated coefficients (intercept first) in the original predictor space.
- `["score.betas"]`: Coefficients of the intercept and the components in the score space.
- `["ncomp"]`: Number of components used.
- `["loadings"]`: Matrix of robust loadings (eigenvectors) of the used components.
- `["eigenvalues"]`: All robust eigenvalues in decreasing order.
- `["scores"]`: Matrix of robust scores.
- `["robust.location"]`: Robust location vector of predictors.
- `["robust.covariance"]`: Robust covariance matrix of predictors.
- `["score.distances"]`: Squared robust distances in the score space.
- `["chisq.crit"]`: Threshold of the squared score distances.
- `["stdres"]`: Standardized residuals of the regression on scores.
- `["S"]`: Scale estimate of the regression on scores.
- `["crit"]`: Threshold of the standardized residuals.
- `["residual.outliers"]`: Indices of observations with large standardized residuals.
- `["leverage.outliers"]`: Indices of observations with large score distances.
- `["outliers"]`: Union of residual and leverage outliers.

# References
Hubert, Mia, and Sabine Verboven. "A robust PCR method for high-dimensional regressors."
Journal of Chemometrics 17.8-9 (2003): 438-452.
"""
function robpcr(
    setting::RegressionSetting;
    ncomp = nothing,
    varthreshold = 0.9,
    alpha = 0.01,
    crit = 2.5,
    iters = nothing,
)
    X, y = @extractRegressionSetting setting
    return robpcr(
        X,
        y,
        ncomp = ncomp,
        varthreshold = varthreshold,
        alpha = alpha,
        crit = crit,
        iters = iters,
    )
end

function robpcr(
    X::AbstractMatrix{Float64},
    y::AbstractVector{Float64};
    ncomp = nothing,
    varthreshold = 0.9,
    alpha = 0.01,
    crit = 2.5,
    iters = nothing,
)
    n, p = size(X)
    n == length(y) || throw(DimensionMismatch("X and y must have the same number of rows"))
    p >= 2 || throw(ArgumentError("robpcr requires at least one predictor besides the intercept"))
    all(isone, view(X, :, 1)) || throw(ArgumentError("the first column of X must be an intercept"))
    0.0 < varthreshold <= 1.0 || throw(ArgumentError("varthreshold must be in (0, 1]"))
    q = p - 1
    n > q + 2 || throw(ArgumentError("not enough observations"))

    Z = Matrix{Float64}(X[:, 2:end])
    robust = mcd(Z, alpha = alpha)
    location = robust["robust.location"]
    covmatrix = robust["robust.covariance"]

    decomposition = eigen(Symmetric(covmatrix))
    order = sortperm(decomposition.values, rev = true)
    eigenvalues = decomposition.values[order]
    eigenvectors = decomposition.vectors[:, order]

    if isnothing(ncomp)
        explained = cumsum(eigenvalues) ./ sum(eigenvalues)
        ncomp = something(findfirst(>=(varthreshold - sqrt(eps())), explained), q)
    end
    1 <= ncomp <= q || throw(ArgumentError("ncomp must be between 1 and $q"))
    n > ncomp + 2 || throw(ArgumentError("not enough observations for $ncomp components"))

    loadings = eigenvectors[:, 1:ncomp]
    scores = (Z .- location') * loadings

    fit = lts([ones(n) scores], y, iters = iters, crit = crit)
    scorebetas = fit["betas"]
    slopes = loadings * scorebetas[2:end]
    betas = vcat(scorebetas[1] - sum(location .* slopes), slopes)

    scoredistances = vec(sum(abs2.(scores) ./ eigenvalues[1:ncomp]', dims = 2))
    chisqcrit = quantile(Chisq(ncomp), 1.0 - alpha)

    residualoutliers = Vector{Int}(fit["outliers"])
    leverageoutliers = filter(i -> scoredistances[i] > chisqcrit, 1:n)

    result = Dict{String,Any}()
    result["betas"] = betas
    result["score.betas"] = scorebetas
    result["ncomp"] = ncomp
    result["loadings"] = loadings
    result["eigenvalues"] = eigenvalues
    result["scores"] = scores
    result["robust.location"] = location
    result["robust.covariance"] = covmatrix
    result["score.distances"] = scoredistances
    result["chisq.crit"] = chisqcrit
    result["stdres"] = fit["scaled.residuals"]
    result["S"] = fit["S"]
    result["crit"] = crit
    result["residual.outliers"] = residualoutliers
    result["leverage.outliers"] = leverageoutliers
    result["outliers"] = sort!(union(residualoutliers, leverageoutliers))
    return result
end

end # end of module RobustPCR
