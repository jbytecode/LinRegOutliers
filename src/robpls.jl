module RobustPLS

export robpls

import ..Basis: RegressionSetting, @extractRegressionSetting, designMatrix, responseVector
import ..MVE: mcd

import Distributions: Chisq, quantile, median
import LinearAlgebra: dot, norm

"""
    robpls(setting; ncomp = 2, alpha = 0.01, crit = 2.5)

Perform Robust Partial Least Squares regression (SIMPLS algorithm on a robust covariance matrix).

# Arguments
- `setting::RegressionSetting`: A regression setting object. The first column of the design matrix must be the intercept.
- `ncomp::Int`: Number of PLS components. It must not exceed the number of predictors.
- `alpha::Float64`: Probability used in the Chi-Squared quantile of the score distance threshold.
- `crit::Float64`: Critical value for standardized residuals.

# Description
The location vector and the covariance matrix of the joint data (predictors and response) are estimated
by the Minimum Covariance Determinant estimator (`mcd`). The SIMPLS algorithm of de Jong (1993) is then
applied to the robust covariance blocks, instead of the classical sample covariances, to obtain the PLS
weights, scores and coefficients. Observations are flagged as outliers if they have large standardized
residuals (scaled by the MAD) or large robust score distances.

If `ncomp` equals the number of predictors, the estimator is equivalent to the regression based on the
robust covariance matrix.

# Output
- `["betas"]`: Estimated coefficients (intercept first) in the original predictor space.
- `["ncomp"]`: Number of components used.
- `["weights"]`: Matrix of weights (columns transform centered predictors into scores).
- `["loadings"]`: Matrix of predictor loadings.
- `["scores"]`: Matrix of robust scores.
- `["robust.location"]`: Robust location vector of the joint data (predictors first, response last).
- `["robust.covariance"]`: Robust covariance matrix of the joint data.
- `["score.distances"]`: Squared robust distances in the score space.
- `["chisq.crit"]`: Threshold of the squared score distances.
- `["stdres"]`: Standardized residuals.
- `["S"]`: Robust (MAD) scale estimate of residuals.
- `["crit"]`: Threshold of the standardized residuals.
- `["residual.outliers"]`: Indices of observations with large standardized residuals.
- `["leverage.outliers"]`: Indices of observations with large score distances.
- `["outliers"]`: Union of residual and leverage outliers.

# References
Hubert, Mia, and Karlien Vanden Branden. "Robust methods for partial least squares regression."
Journal of Chemometrics 17.10 (2003): 537-549.

de Jong, Sijmen. "SIMPLS: an alternative approach to partial least squares regression."
Chemometrics and Intelligent Laboratory Systems 18.3 (1993): 251-263.
"""
function robpls(setting::RegressionSetting; ncomp = 2, alpha = 0.01, crit = 2.5)
    X, y = @extractRegressionSetting setting
    return robpls(X, y, ncomp = ncomp, alpha = alpha, crit = crit)
end

function robpls(
    X::AbstractMatrix{Float64},
    y::AbstractVector{Float64};
    ncomp = 2,
    alpha = 0.01,
    crit = 2.5,
)
    n, p = size(X)
    n == length(y) || throw(DimensionMismatch("X and y must have the same number of rows"))
    p >= 2 || throw(ArgumentError("robpls requires at least one predictor besides the intercept"))
    all(isone, view(X, :, 1)) || throw(ArgumentError("the first column of X must be an intercept"))
    q = p - 1
    1 <= ncomp <= q || throw(ArgumentError("ncomp must be between 1 and $q"))
    n > q + 3 || throw(ArgumentError("not enough observations"))

    Z = Matrix{Float64}(X[:, 2:end])
    robust = mcd([Z y], alpha = alpha)
    jointlocation = robust["robust.location"]
    jointcov = robust["robust.covariance"]
    location = jointlocation[1:q]
    Sxx = jointcov[1:q, 1:q]
    Sxy = jointcov[1:q, q + 1]

    weights = Matrix{Float64}(undef, q, ncomp)
    loadings = Matrix{Float64}(undef, q, ncomp)
    basis = Matrix{Float64}(undef, q, ncomp)
    s = copy(Sxy)
    for a = 1:ncomp
        r = copy(s)
        r ./= sqrt(dot(r, Sxx * r))
        ploading = Sxx * r
        v = copy(ploading)
        for j = 1:(a - 1)
            v .-= dot(view(basis, :, j), ploading) .* view(basis, :, j)
        end
        v ./= norm(v)
        s .-= dot(v, s) .* v
        weights[:, a] = r
        loadings[:, a] = ploading
        basis[:, a] = v
    end

    slopes = weights * (weights' * Sxy)
    intercept = jointlocation[q + 1] - dot(location, slopes)
    betas = vcat(intercept, slopes)

    scores = (Z .- location') * weights
    scoredistances = vec(sum(abs2, scores, dims = 2))
    chisqcrit = quantile(Chisq(ncomp), 1.0 - alpha)

    res = y .- X * betas
    center = median(res)
    scale = 1.4826 * median(abs.(res .- center))
    stdres = (res .- center) ./ scale

    residualoutliers = filter(i -> abs(stdres[i]) > crit, 1:n)
    leverageoutliers = filter(i -> scoredistances[i] > chisqcrit, 1:n)

    result = Dict{String,Any}()
    result["betas"] = betas
    result["ncomp"] = ncomp
    result["weights"] = weights
    result["loadings"] = loadings
    result["scores"] = scores
    result["robust.location"] = jointlocation
    result["robust.covariance"] = jointcov
    result["score.distances"] = scoredistances
    result["chisq.crit"] = chisqcrit
    result["stdres"] = stdres
    result["S"] = scale
    result["crit"] = crit
    result["residual.outliers"] = residualoutliers
    result["leverage.outliers"] = leverageoutliers
    result["outliers"] = sort!(union(residualoutliers, leverageoutliers))
    return result
end

end # end of module RobustPLS
