module RobustHatRegression


export robhatreg, robhatregics

import ..Basis: RegressionSetting, @extractRegressionSetting, designMatrix, responseVector
import ..OrdinaryLeastSquares: ols, residuals, coef
import ..LTS: iterateCSteps

import Distributions: quantile, median, mean, cov
import LinearAlgebra: inv, diag, Symmetric, cholesky, eigen, eigvals, rank


function trimean(u::AbstractVector{T})::Float64 where {T<:Real}
    return (quantile(u, 0.25) + 2.0 * quantile(u, 0.50) + quantile(u, 0.75)) / 4.0
end

function m(v::AbstractVector{T}, u::AbstractVector{T})::Float64 where {T<:Real}
    return trimean(u .* v) * length(u)
end

function m(mat::AbstractMatrix{T}, u::AbstractVector{T})::AbstractMatrix where {T<:Real}
    L = length(u)
    y = Array{Float64, 2}(undef, L, 1)
    for i in 1:L
        y[i, 1] = u[i]
    end
    return m(mat, y)
end

function m(m1::AbstractMatrix{T}, m2::AbstractMatrix{T})::AbstractMatrix where {T<:Real}
    n1 = size(m1, 1)
    p2 = size(m2, 2)
    newmat = Array{Float64, 2}(undef, n1, p2)
    @inbounds for i in 1:n1
        for j in 1:p2
            newmat[i, j] = m(m1[i, :], m2[:, j])
        end
    end
    return newmat
end

function hatrob(x::AbstractMatrix{T}) where {T<:Real}
    return x * inv(m(x', x)) * x'
end


"""
    robhatreg(setting::RegressionSetting)

Perform robust regression using the robust hat matrix method.

# Arguments
- `setting::RegressionSetting`: The regression setting.

# Returns

- A dictionary containing the following
- `betas::AbstractVector`: The estimated coefficients.

# References

Satman, Mehmet Hakan. "A Robust Initial Basic Subset Selection Method for 
Outlier Detection Algorithms in Linear Regression." 
Journal of Statistics and Applied Sciences 10 (2024): 76-85.
https://doi.org/10.52693/jsas.1512794
"""
function robhatreg(setting::RegressionSetting)::Dict
    X, y = @extractRegressionSetting setting
    return robhatreg(X, y)
end


"""
    robhatreg(X, y)

Perform robust regression using the robust hat matrix method.

# Arguments

- `X::AbstractMatrix`: The design matrix.
- `y::AbstractVector`: The response vector.

# Returns

- A dictionary containing the following
- `betas::AbstractVector`: The estimated coefficients.

# References

Satman, Mehmet Hakan. "A Robust Initial Basic Subset Selection Method for 
Outlier Detection Algorithms in Linear Regression." 
Journal of Statistics and Applied Sciences 10 (2024): 76-85.
https://doi.org/10.52693/jsas.1512794
"""
function robhatreg(X::AbstractMatrix{T}, y::AbstractVector{T})::Dict where {T<:Real}
    n, p = size(X)
    h = Int(ceil((n + p + 1) / 2))
    myhat = hatrob(X)
    diagonals = diag(myhat)
    prms = sortperm(diagonals)
    bestindices = prms[1:(p+1)]
    _, indices = iterateCSteps(X, y, bestindices, h)
    betas = X[indices, :] \ y[indices]
    return Dict("betas" => betas)
end



# ---------------------------------------------------------------------------
# Affine equivariant version: robust hat matrix in invariant coordinates
# ---------------------------------------------------------------------------

# Robust scale of a column: IQR / 1.349, MAD / 0.6745 if the IQR is zero.
function _ics_robust_scale(z::AbstractVector{<:Real})::Float64
    s = (quantile(z, 0.75) - quantile(z, 0.25)) / 1.349
    s > 0.0 && return s
    m = median(abs.(z .- median(z))) / 0.6744897501960817
    return m > 0.0 ? m : 1.0
end

# Diagonal of the trimean robust hat matrix X M^{-1} X', M_jk = n T(X_j .* X_k).
function _ics_robust_leverage(X::AbstractMatrix{Float64})::Vector{Float64}
    n, p = size(X)
    M = Matrix{Float64}(undef, p, p)
    for j in 1:p, k in j:p
        M[j, k] = M[k, j] = n * trimean(view(X, :, j) .* view(X, :, k))
    end
    return vec(sum((X / M) .* X, dims = 2))
end

# Invariant coordinate selection with the (Cov, Cov4) scatter pair.
# The columns of W are affine invariant up to their signs.
function _ics_coordinates(Z::AbstractMatrix{Float64})
    n, q = size(Z)
    Zc = Z .- mean(Z, dims = 1)
    L = cholesky(Symmetric(transpose(Zc) * Zc / n)).L
    Y = Zc / transpose(L)
    r2 = vec(sum(abs2, Y, dims = 2))
    E = eigen(Symmetric(transpose(Y .* r2) * Y / (n * (q + 2))))
    return Y * E.vectors, E.values
end

# Coordinatewise robust standardization (median and IQR), sign equivariant.
function _ics_standardize(W::AbstractMatrix{Float64})::Matrix{Float64}
    V = similar(W)
    for j in axes(W, 2)
        c = view(W, :, j)
        V[:, j] .= (c .- median(c)) ./ _ics_robust_scale(c)
    end
    return V
end

# Sorted indices of the k smallest entries of d. Entries within a relative
# tolerance of the k-th smallest value count as tied and are taken in index
# order, so rounding errors do not change the selection.
function _ics_smallest(d::AbstractVector{Float64}, k::Int; rtol::Float64 = 1e-10)::Vector{Int}
    o = sortperm(d)
    c = d[o[k]]
    tol = rtol * max(abs(c), floatmin(Float64))
    (k == length(d) || d[o[k+1]] > c + tol) && return sort!(o[1:k])
    sure = [i for i in eachindex(d) if d[i] < c - tol]
    tied = [i for i in eachindex(d) if abs(d[i] - c) <= tol]
    return sort(vcat(sure, tied[1:(k-length(sure))]))
end

# Sorted indices of the shortest half-sample (size m) of w. Equally short
# windows are compared across w and -w, so the choice is sign invariant.
function _ics_shorth(w::AbstractVector{Float64}, m::Int; rtol::Float64 = 1e-10)::Vector{Int}
    n = length(w)
    o = sortperm(w)
    s = w[o]
    len = [s[i+m-1] - s[i] for i in 1:(n-m+1)]
    tol = rtol * max(s[end] - s[1], floatmin(Float64))
    cand = findall(x -> x <= minimum(len) + tol, len)
    length(cand) == 1 && return sort(o[cand[1]:(cand[1]+m-1)])
    o2 = sortperm(-w)
    sets = Vector{Int}[]
    for i in cand
        push!(sets, sort(o[i:(i+m-1)]))
        j = n - m + 2 - i
        push!(sets, sort(o2[j:(j+m-1)]))
    end
    return minimum(sets)
end

# The k smallest entries of d, enlarged until X[S, :] has full column rank.
function _ics_basic_subset(d::AbstractVector{Float64}, X::AbstractMatrix{Float64}, k::Int)::Vector{Int}
    p = size(X, 2)
    for kk in k:length(d)
        S = _ics_smallest(d, kk)
        rank(X[S, :]) == p && return S
    end
    return _ics_smallest(d, k)
end

function _ics_mahalanobis(V::AbstractMatrix{Float64}, S::AbstractVector{Int}, C::AbstractMatrix{Float64})
    D = V .- mean(V[S, :], dims = 1)
    return vec(sum((D / C) .* D, dims = 2))
end

_ics_rcond(C) = (e = eigvals(Symmetric(C)); e[1] / e[end])

# MCD concentration steps in invariant coordinates. They stop at the first
# subset with singular covariance (e.g. more than hx rows on a hyperplane)
# and return the distances of the last regular subset; `nothing` if the
# starting subset itself is singular. Singularity is affine invariant.
function _ics_mcd_csteps(V::AbstractMatrix{Float64}, S::Vector{Int}, hx::Int;
    maxiter::Int = 100, rtol::Float64 = 1e-10)
    S = sort(S)
    C = cov(V[S, :], corrected = false)
    _ics_rcond(C) < rtol && return nothing
    d = _ics_mahalanobis(V, S, C)
    for _ in 1:maxiter
        T = _ics_smallest(d, hx)
        T == S && return d
        C = cov(V[T, :], corrected = false)
        _ics_rcond(C) < rtol && return d
        S = T
        d = _ics_mahalanobis(V, S, C)
    end
    return d
end

# LTS concentration steps; returns (objective, sorted h-subset).
function _ics_lts_csteps(X::AbstractMatrix{Float64}, y::AbstractVector{Float64},
    S::Vector{Int}, h::Int; maxiter::Int = 1000)
    S = sort(S)
    objective = Inf
    for _ in 1:maxiter
        r2 = abs2.(y .- X * (X[S, :] \ y[S]))
        T = _ics_smallest(r2, h)
        objective = sum(view(r2, T))
        T == S && break
        S = T
    end
    return objective, S
end


"""
    robhatregics(setting::RegressionSetting; mcd = false, presteps = 2, nkeep = 10)

Affine equivariant and deterministic robust hat matrix based LTS regression.

# Arguments
- `setting::RegressionSetting`: The regression setting. The model must have an intercept.

# Keyword arguments
- `mcd::Bool`: If `true`, every start is refined by MCD concentration steps in the
  space of the predictors before the LTS stage. Slower, but more reliable when the
  outliers are visible only through the correlation structure of the predictors.
  Default is `false`.
- `presteps::Int`: Number of LTS concentration steps applied to every start before
  the selection. Default is `2`.
- `nkeep::Int`: Number of starts with the smallest objective that are iterated to
  convergence. Default is `10`.
- `h::Int`: Size of the trimmed subset. Default is `ceil(Int, (n + p + 1) / 2)`.

# Returns

- A dictionary containing the following
- `betas::AbstractVector`: The estimated coefficients.
- `hsubset::AbstractVector`: Indices of the final `h`-subset.
- `objective::Float64`: Sum of the `h` smallest squared residuals.

# Description

The predictors are transformed into invariant coordinates by invariant coordinate
selection with the scatter pair of the covariance matrix and the fourth-moment
scatter matrix, and standardized robustly. The trimean based robust hat matrix of
`robhatreg` is computed in these coordinates. Its smallest diagonal elements, the
shortest halves of every invariant coordinate and the `robhatreg` basic subset
give `p + 1` deterministic starts. They are concentrated by LTS concentration
steps, and the converged subset with the smallest LTS objective is returned.
The estimator uses no random numbers and is regression, scale and affine
equivariant.

# Example
```julia-repl
julia> reg = createRegressionSetting(@formula(y ~ x1 + x2 + x3), hbk);

julia> result = robhatregics(reg);

julia> result["betas"]
4-element Vector{Float64}:
 -0.5190342859790286
  0.3319500275119141
  0.04525942487700856
 -0.12779031664967455

julia> setdiff(1:75, result["hsubset"])[1:10]   # the ten bad leverage points
10-element Vector{Int64}:
  1
  2
  3
  4
  5
  6
  7
  8
  9
 10
```

# References

Satman, Mehmet Hakan. "A Robust Initial Basic Subset Selection Method for 
Outlier Detection Algorithms in Linear Regression." 
Journal of Statistics and Applied Sciences 10 (2024): 76-85.
https://doi.org/10.52693/jsas.1512794

Tyler, David E., Frank Critchley, Lutz Dümbgen, and Hannu Oja. "Invariant
Co-ordinate Selection." Journal of the Royal Statistical Society Series B 71.3
(2009): 549-592.
"""
function robhatregics(setting::RegressionSetting; kwargs...)::Dict
    X, y = @extractRegressionSetting setting
    return robhatregics(X, y; kwargs...)
end


"""
    robhatregics(X, y; mcd = false, presteps = 2, nkeep = 10)

Affine equivariant and deterministic robust hat matrix based LTS regression.
The first column of `X` must be the intercept (a column of ones).

See `robhatregics(setting::RegressionSetting)` for the arguments and the description.
"""
function robhatregics(
    X::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    mcd::Bool = false,
    presteps::Int = 2,
    nkeep::Int = 10,
    h::Int = ceil(Int, (size(X, 1) + size(X, 2) + 1) / 2),
)::Dict
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have the same number of rows"))
    p >= 2 || throw(ArgumentError("the model needs an intercept and at least one predictor"))
    n > 2p || throw(ArgumentError("robhatregics needs n > 2p"))
    all(X[:, 1] .== X[1, 1]) || throw(ArgumentError("the first column of X must be the intercept"))
    nkeep >= 1 || throw(ArgumentError("nkeep must be at least 1"))

    q = p - 1
    hx = ceil(Int, (n + q + 1) / 2)
    Xf = Matrix{Float64}(X)
    yf = Vector{Float64}(y)

    W, _ = _ics_coordinates(Xf[:, 2:end])
    V = _ics_standardize(W)
    leverage = _ics_robust_leverage(hcat(ones(n), V))

    starts = Vector{Vector{Int}}()
    push!(starts, _ics_smallest(leverage, hx))
    for j in 1:q
        push!(starts, _ics_shorth(V[:, j], hx))
    end
    if mcd
        starts = map(starts) do s
            d = _ics_mcd_csteps(V, s, hx)
            d === nothing ? s : _ics_basic_subset(d, Xf, p + 1)
        end
    end
    push!(starts, _ics_basic_subset(leverage, Xf, p + 1))

    # Selection rule of FAST-LTS
    if presteps > 0
        pre = [_ics_lts_csteps(Xf, yf, s, h; maxiter = presteps) for s in starts]
        kept = sortperm(first.(pre))[1:min(nkeep, length(starts))]
        final = [_ics_lts_csteps(Xf, yf, pre[k][2], h) for k in kept]
    else
        final = [_ics_lts_csteps(Xf, yf, s, h) for s in starts]
    end
    objective, hsubset = final[argmin(first.(final))]
    betas = Xf[hsubset, :] \ yf[hsubset]

    return Dict("betas" => betas, "hsubset" => hsubset, "objective" => objective)
end



end # end of module RobustHatRegression