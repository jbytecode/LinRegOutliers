module ForwardSearch

export forwardsearch

import ..Basis: RegressionSetting, @extractRegressionSetting, designMatrix, responseVector
import ..OrdinaryLeastSquares: olsf

import ..LTS: lts

import Distributions: Beta, TDist, Normal, quantile, pdf
import LinearAlgebra: Symmetric, inv


# Consistency factor of the variance estimated from the m smallest of n squared residuals (truncated normal)
function _truncationfactor(m::Int, n::Int)::Float64
    c = quantile(Normal(), (n + m) / (2.0 * n))
    return 1.0 - 2.0 * n / m * c * pdf(Normal(), c)
end

# 1 - alpha envelope of the minimum deletion residual at subset size m in a sample of n observations
function _envelope(m::Int, n::Int, p::Int, alpha::Float64)::Float64
    u = quantile(Beta(m + 1, n - m), 1.0 - alpha)
    tq = quantile(TDist(m - p), (1.0 + u) / 2.0)
    return tq / sqrt(_truncationfactor(m, n))
end

"""
    forwardsearch(setting; alpha = 0.01, iters = nothing, minsteps = 2)

Perform the forward search of Atkinson and Riani with monitoring of the minimum deletion residual.

# Arguments
- `setting::RegressionSetting`: A regression setting object.
- `alpha::Float64`: Pointwise significance level of the envelope of the minimum deletion residual.
- `iters::Int`: Number of random starts of the LTS used to find the initial subset. 
- `minsteps::Int`: Number of consecutive steps at which the envelope must be exceeded to declare outliers.

# Description
The search starts from a robust subset of `h = floor((n + p + 1) / 2)` observations: the optimal
`h`-subset of the Least Trimmed Squares estimator (`lts`).
Hence the monitoring starts at `m = h` and up to about 50% of contamination can be handled. At each step the model is fitted to the current subset of size `m` and
the subset is enlarged by the `m + 1` observations with the smallest squared residuals. The minimum
deletion residual of observations outside of the subset is monitored. It is compared with the
`1 - alpha` quantile of the distribution of the corresponding order statistic of `|t|` variates
with `m - p` degrees of freedom. The envelope is corrected for the bias of the variance estimate
caused by the truncation of the subset. When the envelope is exceeded at `minsteps` consecutive steps,
a signal is declared. To avoid swamping by early signals, the signal is confirmed by testing, for increasing
sample sizes `n*`, whether the observation entering at step `n* - 1` is an outlier among `n*` observations.
The observations outside of the subset at the confirmed step are declared as outliers.
The envelope is an approximation, see the references for the exact treatment.

# Output
- `["betas"]`: Estimated regression coefficients using the non-outlying observations.
- `["S"]`: Standard error of regression using the non-outlying observations.
- `["scaled.residuals"]`: Residuals of all observations standardized with `["S"]`.
- `["outliers"]`: Indices of outliers.
- `["steps"]`: Subset sizes at which the minimum deletion residual is monitored.
- `["min.deletion.residuals"]`: Minimum deletion residuals at `["steps"]`.
- `["envelope"]`: Envelope values at `["steps"]`.
- `["signal.step"]`: Subset size at which the outliers are declared, or `nothing`.
- `["alpha"]`: Significance level.

# Examples
```julia-repl
julia> reg = createRegressionSetting(@formula(calls ~ year), phones);

julia> result = forwardsearch(reg);

julia> result["outliers"]
```

# References
Atkinson, Anthony, and Marco Riani. Robust diagnostic regression analysis. Springer Science & Business Media, 2000.

Riani, Marco, Anthony C. Atkinson, and Andrea Cerioli. "Finding an unknown number of multivariate outliers."
Journal of the Royal Statistical Society Series B 71.2 (2009): 447-466.
"""
function forwardsearch(
    setting::RegressionSetting;
    alpha = 0.01,
    iters = nothing,
    minsteps = 2,
)
    X, y = @extractRegressionSetting setting
    return forwardsearch(X, y, alpha = alpha, iters = iters, minsteps = minsteps)
end

function forwardsearch(
    X::AbstractMatrix{Float64},
    y::AbstractVector{Float64};
    alpha = 0.01,
    iters = nothing,
    minsteps = 2,
)::Dict{String,Any}
    n, p = size(X)
    n == length(y) || throw(DimensionMismatch("X and y must have the same number of rows"))
    n > p + 2 || throw(ArgumentError("not enough observations"))
    0.0 < alpha < 1.0 || throw(ArgumentError("alpha must lie in (0, 1)"))
    minsteps >= 1 || throw(ArgumentError("minsteps must be positive"))
    if isnothing(iters)
        iters = min(100 * p, 3000)
    end
    subset = sort(lts(X, y, iters = iters, earlystop = false)["hsubset"])

    steps = Int[]
    mindeletion = Float64[]
    envelope = Float64[]
    subsets = Vector{Vector{Int}}()

    while length(subset) < n
        m = length(subset)
        Xs = view(X, subset, :)
        betas = olsf(Xs, view(y, subset))
        res = y .- X * betas
        if m > p
            inside = falses(n)
            inside[subset] .= true
            rss = sum(abs2, res[subset])
            s2 = rss / (m - p)
            if s2 > 0.0
                A = inv(Symmetric(Xs' * Xs))
                h = vec(sum((X * A) .* X, dims = 2))
                dr = abs.(res) ./ sqrt.(s2 .* (1.0 .+ h))
                outside = findall(!, inside)
                push!(steps, m)
                push!(mindeletion, minimum(dr[outside]))
                push!(envelope, _envelope(m, n, p, alpha))
                push!(subsets, copy(subset))
            end
        end
        subset = sortperm(abs.(res))[1:(m + 1)]
    end

    signal = nothing
    exceeded = mindeletion .> envelope
    for i = 1:(length(steps) - minsteps + 1)
        if all(view(exceeded, i:(i + minsteps - 1)))
            signal = i
            break
        end
    end

    if isnothing(signal)
        cleansubset = collect(1:n)
        outlierindices = Int[]
        signalstep = nothing
    else
        # Confirmation: the first sample size nstar for which the observation entering at the
        # last step is an outlier among nstar observations. This prevents swamping by early signals.
        confirmed = signal
        for nstar = steps[signal]:n
            idx = findfirst(==(nstar - 1), steps)
            isnothing(idx) && continue
            if mindeletion[idx] > _envelope(nstar - 1, nstar, p, alpha)
                confirmed = idx
                break
            end
        end
        cleansubset = subsets[confirmed]
        outlierindices = setdiff(1:n, cleansubset)
        signalstep = steps[confirmed]
    end

    betas = olsf(view(X, cleansubset, :), view(y, cleansubset))
    res = y .- X * betas
    s = sqrt(sum(abs2, res[cleansubset]) / (length(cleansubset) - p))

    result = Dict{String,Any}()
    result["betas"] = betas
    result["S"] = s
    result["scaled.residuals"] = res ./ s
    result["outliers"] = sort(outlierindices)
    result["steps"] = steps
    result["min.deletion.residuals"] = mindeletion
    result["envelope"] = envelope
    result["signal.step"] = signalstep
    result["alpha"] = alpha
    return result
end

end # end of module ForwardSearch
