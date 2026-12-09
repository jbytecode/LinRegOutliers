module HuberM

export huber

import ..Basis: RegressionSetting, @extractRegressionSetting, designMatrix, responseVector
import ..OrdinaryLeastSquares: ols, wls, coef

import Distributions: median
import LinearAlgebra: mul!

"""
    huber(setting; k = 1.345, crit = 2.5, maxiter = 100, atol = 1e-8)

Perform Huber's M-estimator of regression using iteratively reweighted least squares.

# Arguments
- `setting::RegressionSetting`: A regression setting object.
- `k::Float64`: Tuning constant of the Huber function, in units of the residual scale. The default gives 95% efficiency at the normal model.
- `crit::Float64`: Critical value for standardized residuals.
- `maxiter::Int`: Maximum number of iterations.
- `atol::Float64`: Convergence tolerance on the relative change of the coefficients.

# Description
Huber's M-estimator minimizes the sum of the Huber function of scaled residuals, which is quadratic
for small residuals and linear for large residuals. The estimator is computed by iteratively
reweighted least squares starting from the OLS fit. The residual scale is the normalized median
absolute deviation (MAD) of the current residuals. The estimator bounds the influence of vertical outliers
but not of leverage points, i.e. its breakdown point is asymptotically 0 in the presence of outlying
predictors.

# Output
- `["betas"]`: Estimated regression coefficients.
- `["S"]`: Robust scale estimate (MAD) of the residuals.
- `["weights"]`: Final IRLS weights.
- `["scaled.residuals"]`: Array of standardized residuals.
- `["crit"]`: Threshold value.
- `["outliers"]`: Indices of observations with absolute standardized residuals larger than `crit`.
- `["iterations"]`: Number of iterations performed.
- `["converged"]`: Whether the algorithm converged.

# Examples
```julia-repl
julia> reg = createRegressionSetting(@formula(calls ~ year), phones);

julia> result = huber(reg);

julia> result["betas"]
```

# References
Huber, Peter J. "Robust estimation of a location parameter." The Annals of Mathematical Statistics 35.1 (1964): 73-101.

Huber, Peter J. "Robust regression: asymptotics, conjectures and Monte Carlo." The Annals of Statistics 1.5 (1973): 799-821.
"""
function huber(
    setting::RegressionSetting;
    k::Float64 = 1.345,
    crit::Float64 = 2.5,
    maxiter::Int = 100,
    atol::Float64 = 1e-8,
)
    X, y = @extractRegressionSetting setting
    return huber(X, y, k = k, crit = crit, maxiter = maxiter, atol = atol)
end

function _madscale(res::AbstractVector{Float64})::Float64
    center = median(res)
    return 1.4826 * median(abs.(res .- center))
end

function huber(
    X::AbstractMatrix{Float64},
    y::AbstractVector{Float64};
    k::Float64 = 1.345,
    crit::Float64 = 2.5,
    maxiter::Int = 100,
    atol::Float64 = 1e-8,
)::Dict{String,Any}
    n, p = size(X)
    n == length(y) || throw(DimensionMismatch("X and y must have the same number of rows"))
    n > p || throw(ArgumentError("n must be larger than p"))
    k > 0.0 || throw(ArgumentError("k must be positive"))

    betas = coef(ols(X, y))
    res = Vector{Float64}(undef, n)
    weights = ones(n)
    scale = 0.0
    iterations = 0
    converged = false

    for iter = 1:maxiter
        iterations = iter
        mul!(res, X, betas)
        res .= y .- res
        scale = _madscale(res)
        if scale <= eps()
            converged = true
            break
        end

        @inbounds for i = 1:n
            u = abs(res[i]) / scale
            weights[i] = u <= k ? 1.0 : k / u
        end

        newbetas = coef(wls(X, y, weights))
        step = maximum(abs.(newbetas .- betas))
        betas = newbetas
        if step <= atol * max(1.0, maximum(abs.(betas)))
            converged = true
            break
        end
    end

    mul!(res, X, betas)
    res .= y .- res
    scale = _madscale(res)
    scaled = scale > eps() ? res ./ scale : zeros(n)

    result = Dict{String,Any}()
    result["betas"] = betas
    result["S"] = scale
    result["weights"] = weights
    result["scaled.residuals"] = scaled
    result["crit"] = crit
    result["outliers"] = filter(i -> abs(scaled[i]) > crit, 1:n)
    result["iterations"] = iterations
    result["converged"] = converged
    return result
end

end # end of module HuberM
