module Diagnostics


export dffit,
	dffits,
	dfbeta,
	dfbetas,
	hatmatrix,
	studentizedResiduals,
	adjustedResiduals,
	jacknifedS,
	cooks,
	cooksoutliers,
	mahalanobisSquaredMatrix,
	covratio,
	hadimeasure,
	diagnose

export coordinatwisemedians, mahalanobisBetweenPairs, euclideanDistances

import ..Basis:
	RegressionSetting, @extractRegressionSetting, designMatrix, responseVector, applyColumns
import ..OrdinaryLeastSquares: ols, coef, residuals, predict
import Distributions: mean, std, cov, median, FDist, quantile
import LinearAlgebra: det, inv, rank
import DataFrames: DataFrame


"""

	euclideanDistances(dataMatrix)

Calculate Euclidean distances between pairs. 

# Arguments
- `dataMatrix::AbstractVector{Float64}`: Data matrix with dimensions n x p, where n is the number of observations and p is the number of variables.

# Notes
	This is the helper function for the dataimage() function defined in Marchette & Solka (2003).
	
# References
Marchette, David J., and Jeffrey L. Solka. "Using data images for outlier detection." 
Computational Statistics & Data Analysis 43.4 (2003): 541-552.
"""
function euclideanDistances(dataMatrix::AbstractMatrix{Float64})::AbstractMatrix{Float64}
	n = size(dataMatrix, 1)
	d = Array{Float64, 2}(undef, n, n)
	fill!(d, 0.0)
	for i ∈ 1:n
		for j ∈ i:n
			if i != j
				d[i, j] = sqrt(sum((dataMatrix[i, :] .- dataMatrix[j, :]) .^ 2.0))
				d[j, i] = d[i, j]
			end
		end
	end
	return d
end



function mahalanobisSquaredBetweenPairs(pairs::AbstractMatrix{Float64}; covmatrix = nothing)::Union{Nothing, AbstractMatrix}
	n = size(pairs, 1)
	newmat = zeros(n, n)
	if isnothing(covmatrix)
		covmatrix = cov(pairs)
	end

	if iszero(det(covmatrix)) 
		return nothing
	end

	invm = inv(covmatrix)

	for i ∈ 1:n
		for j ∈ i:n
			newmat[i, j] =
				((pairs[i, :] .- pairs[j, :])' * invm * (pairs[i, :] .- pairs[j, :]))
			newmat[j, i] = newmat[i, j]
		end
	end
	return newmat
end



"""

	mahalanobisBetweenPairs(dataMatrix)

Calculate Mahalanobis distances between pairs. 

# Arguments
- `dataMatrix::AbstractVector{Float64}`: Data matrix with dimensions n x p, where n is the number of observations and p is the number of variables.

# Notes
	Differently from Mahalabonis distances, this function calculates Mahalanobis distances between 
	pairs, rather than the distances to center of the data. This is the helper function for the 
	dataimage() function defined in Marchette & Solka (2003).
	
# References
Marchette, David J., and Jeffrey L. Solka. "Using data images for outlier detection." 
Computational Statistics & Data Analysis 43.4 (2003): 541-552.
"""
function mahalanobisBetweenPairs(dataMatrix::AbstractMatrix{Float64})::Union{Nothing, Matrix}
	
    n = size(dataMatrix, 1)
	
    d = zeros(Float64, n, n)
	
    covmat = cov(dataMatrix)
	
    if iszero(det(covmat))
		return nothing
	end
	
    covinv = inv(covmat)
	
    for i ∈ 1:n
		for j ∈ i:n
			if i != j
				d[i, j] = sqrt((dataMatrix[i, :] .- dataMatrix[j, :]) * covinv * (dataMatrix[i, :] .- dataMatrix[j, :])')
				d[j, i] = d[i, j]
			end
		end
	end

	return d
end



"""

	coordinatwisemedians(datamat)

	Return vector of medians of each column in a matrix.

# Arguments
- `datamat::AbstractMatrix{Float64}`: A matrix.

# Example
```julia-repl
julia> mat = [1.0 2.0; 3.0 4.0; 5.0 6.0]
3×2 Matrix{Float64}:
 1.0  2.0
 3.0  4.0
 5.0  6.0

julia> coordinatwisemedians(mat)
2-element Vector{Float64}:
 3.0
 4.0
```
"""
function coordinatwisemedians(datamat::AbstractMatrix{Float64})::AbstractVector{Float64}
	p = size(datamat, 2)
	meds = map(i -> median(datamat[:, i]), 1:p)
	return meds
end




"""

	dffit(setting, i)

Calculate the effect of the ith observation on the linear regression fit.

# Arguments
- `setting::RegressionSetting`: A regression setting object.
- `i::Int`: Index of the observation.

# Examples
```julia-repl
julia> reg = createRegressionSetting(@formula(calls ~ year), phones);
julia> dffit(reg, 1)
2.3008326745719785

julia> dffit(reg, 15)
2.7880619386124295

julia> dffit(reg, 16)
3.1116532421969794

julia> dffit(reg, 17)
4.367981450347031

julia> dffit(reg, 21)
-5.81610150322166
```

# References
Belsley, David A., Edwin Kuh, and Roy E. Welsch. Regression diagnostics: 
Identifying influential data and sources of collinearity. Vol. 571. John Wiley & Sons, 2005.
"""
function dffit(setting::RegressionSetting, i::Int)::Float64
	X, y = @extractRegressionSetting setting
	return dffit(X, y, i)
end

function dffit(X::AbstractMatrix{Float64}, y::AbstractVector{Float64}, i::Int)::Float64
	n = size(X, 1)
	1 <= i <= n || throw(BoundsError(X, i))
	olsfull = ols(X, y)
	n, p = size(X)
	n > p || throw(ArgumentError("DFFIT requires more observations than coefficients"))
	rank(X) == p || throw(ArgumentError("DFFIT requires a full-column-rank design matrix"))
	res = residuals(olsfull)
	xtxinv = inv(X' * X)
	h = vec(sum((X * xtxinv) .* X, dims = 2))
	return res[i] * h[i] / (1.0 - h[i])
end



"""
	dffits(setting)

Calculate `dffit` for all observations.

DFFITS is the standardized fitted-value change
`(hat y_i - hat y_(i))/(s_(i) * sqrt(h_ii))`, where the subscript `(i)`
denotes deletion of observation `i`.

# Arguments 
- `setting::RegressionSetting`: A regression setting object.

# Examples
```julia-repl
julia> reg = createRegressionSetting(@formula(calls ~ year), phones);

julia> dffits(reg)
24-element Vector{Float64}:
   2.3008326745719785
   1.2189579001467337
   0.35535667547543426
  -0.14458523141740898
  -0.5558346324846752
  -0.8441316814464983
  -1.0329184407957257
  -1.16600692151232
  -1.2005633711667656
  -1.2549187193476428
  -1.3195581500053777
  -1.42383876236147
  -1.5917690629803474
  -1.6582086833534504
   2.7880619386124295
   3.1116532421969794
   4.367981450347031
   5.927603041427858
   8.442860517217582
  12.370243663029527
  -5.81610150322166
 -10.089153963127842
 -12.10803256546825
 -14.67006851119936
```

# References
Belsley, David A., Edwin Kuh, and Roy E. Welsch. Regression diagnostics: 
Identifying influential data and sources of collinearity. Vol. 571. John Wiley & Sons, 2005.
"""
function dffits(setting::RegressionSetting)::AbstractVector{Float64}
	X, y = @extractRegressionSetting setting
	return dffits(X, y)
end

function dffits(X::AbstractMatrix{Float64}, y::AbstractVector{Float64})::AbstractVector{Float64}
	n, p = size(X)
	n > p || throw(ArgumentError("DFFITS requires more observations than coefficients"))
	rank(X) == p || throw(ArgumentError("DFFITS requires a full-column-rank design matrix"))
	n - p > 1 || throw(ArgumentError("DFFITS requires at least 2 residual degrees of freedom"))

	olsfull = ols(X, y)
	res = residuals(olsfull)
	sse = sum(abs2, res)
	xtxinv = inv(X' * X)
	h = vec(sum((X * xtxinv) .* X, dims = 2))

	result = Vector{Float64}(undef, n)
	for i in 1:n
		if h[i] >= 1.0
			throw(ArgumentError("DFFITS is undefined for an observation with leverage 1"))
		end
		deleted_sse = sse - res[i]^2 / (1.0 - h[i])
		sminus = deleted_sse <= eps(Float64) * max(sse, 1.0) ?
			0.0 :
			sqrt(deleted_sse / (n - p - 1))
		result[i] = iszero(sminus) ?
			0.0 :
			res[i] / (sminus * sqrt(1.0 - h[i])) * sqrt(h[i] / (1.0 - h[i]))
	end
	return result
end


"""
	hatmatrix(setting)

Calculate Hat matrix of dimensions n x n for a given regression setting with n observations.

# Arguments
- `setting::RegressionSetting`: A regression setting object.

# Examples

```julia-repl
julia> reg = createRegressionSetting(@formula(calls ~ year), phones);
julia> size(hatmatrix(reg))

(24, 24)
```
"""
function hatmatrix(setting::RegressionSetting)::AbstractMatrix{Float64}
	X = designMatrix(setting)
	return hatmatrix(X)
end

function hatmatrix(X::AbstractMatrix{Float64})::AbstractMatrix{Float64}
	n, p = size(X)
	n > p || throw(ArgumentError("Hat matrix requires more observations than coefficients"))
	rank(X) == p || throw(ArgumentError("Hat matrix requires a full-column-rank design matrix"))
	return X * inv(X'X) * X'
end

"""
	studentizedResiduals(setting)

Calculate Studentized residuals for a given regression setting.

# Arguments:
- `setting::RegressionSetting`: A regression setting object.

# Examples
```julia-repl
julia> reg = createRegressionSetting(@formula(calls ~ year), phones);

julia> studentizedResiduals(reg)
24-element Vector{Float64}:
  0.2398783264505892
  0.1463945666608097
  0.04934549995087145
 -0.023289236798461784
 -0.10408303320973748
 -0.18382934382804111
 -0.2609395640240455
 -0.33934473417314376
 -0.3973205657179429
 -0.46258080183149236
 -0.5261488085924144
 -0.5918396227060093
 -0.6616423337899147
 -0.6611792918262785
  1.0277190922689816
  1.0297863954540103
  1.2712201589839855
  1.4974523565936426
  1.8386296155264197
  2.316394853333409
 -0.9368354141338643
 -1.4009989983319822
 -1.4541520919831887
 -1.529459974327181
```
"""
function studentizedResiduals(setting::RegressionSetting)::AbstractVector{Float64}
	X, y = @extractRegressionSetting setting
	return studentizedResiduals(X, y)
end

function studentizedResiduals(X::AbstractMatrix{Float64}, y::AbstractVector{Float64})::AbstractVector{Float64}
	n, p = size(X)
	n > p || throw(ArgumentError("Studentized residuals require more observations than coefficients"))
	rank(X) == p || throw(ArgumentError("Studentized residuals require a full-column-rank design matrix"))
	olsreg = ols(X, y)
	e = residuals(olsreg)
	s = sqrt(sum(e .^ 2.0) / (n - p))
	h = vec(sum((X * inv(X'X)) .* X, dims = 2))
	stde = [e[i] / (s * sqrt(1.0 - h[i])) for i ∈ 1:n]
	return stde
end



"""
	adjustedResiduals(setting)

Calculate adjusted residuals for a given regression setting.

# Arguments:
- `setting::RegressionSetting`: A regression setting object.

# Examples
```julia-repl
julia> reg = createRegressionSetting(@formula(calls ~ year), phones);
julia> adjustedResiduals(reg)
24-element Vector{Float64}:
  13.486773572526268
   8.2307993473897
   2.774371467851612
  -1.3093999279776498
  -5.851901346871404
 -10.335509559699863
 -14.670907823058053
 -19.07911256736661
 -22.338710565623828
 -26.00786250934617
 -29.58187157605512
 -33.27523207616458
 -37.19977737822219
 -37.173743587631165
  57.781855070799956
  57.898085871534626
  71.47231139524963
  84.19185329435882
 103.37399662263209
 130.23557965295348
 -52.6720662600165
 -78.76891816539992
 -81.75736547266746
 -85.9914301855088
```
"""
function adjustedResiduals(setting::RegressionSetting)::AbstractVector{Float64}
	X, y = @extractRegressionSetting setting
	return adjustedResiduals(X, y)
end


function adjustedResiduals(X::AbstractMatrix{Float64}, y::AbstractVector{Float64})::AbstractVector{Float64}
	n, p = size(X)
	n > p || throw(ArgumentError("Adjusted residuals require more observations than coefficients"))
	rank(X) == p || throw(ArgumentError("Adjusted residuals require a full-column-rank design matrix"))
	olsreg = ols(X, y)
	e = residuals(olsreg)
	h = vec(sum((X * inv(X'X)) .* X, dims = 2))
	stde = [e[i] / (sqrt(1 - h[i])) for i ∈ 1:n]
	return stde
end


"""

	jacknifedS(setting, k)

Estimate standard error of regression with the kth observation is dropped.

# Arguments
- `setting::RegressionSetting`: A regression setting object.
- `k::Int`: Index of the omitted observation. 

# Examples
```julia-repl
julia> reg = createRegressionSetting(@formula(calls ~ year), phones);
julia> jacknifedS(reg, 2)
57.518441664761035

julia> jacknifedS(reg, 15)
56.14810222161477
```
"""
function jacknifedS(setting::RegressionSetting, k::Int)::Float64
	X, y = @extractRegressionSetting setting
	return jacknifedS(X, y, k)
end

function jacknifedS(X::AbstractMatrix{Float64}, y::AbstractVector{Float64}, k::Int)::Float64
	n, p = size(X)
	1 <= k <= n || throw(BoundsError(X, k))
	n - p > 1 || throw(ArgumentError("Jackknife scale requires at least 2 residual degrees of freedom"))
	rank(X) == p || throw(ArgumentError("Jackknife scale requires a full-column-rank design matrix"))
	res = residuals(ols(X, y))
	sse = sum(abs2, res)
	h = vec(sum((X * inv(X'X)) .* X, dims = 2))
	h[k] < 1.0 || throw(ArgumentError("Jackknife scale is undefined for an observation with leverage 1"))
	sseminus = sse - res[k]^2 / (1.0 - h[k])
	s = sqrt(max(0.0, sseminus) / (n - p - 1))
	return s
end


"""

	cooks(setting)

Calculate Cook distances for all observations in a regression setting.

# Arguments 
- `setting::RegressionSetting`: A regression setting object.

# Examples
```julia-repl
julia> reg = createRegressionSetting(@formula(calls ~ year), phones);

julia> cooks(reg)
24-element Vector{Float64}:
 0.005344774190779822
 0.0017088194691033689
 0.00016624914057962608
 3.1644452583114795e-5
 0.0005395058666404081
 0.0014375008774859539
 0.0024828140956511258
 0.0036279720445167277
 0.004357605989540906
 0.005288503758364767
 0.006313578057565415
 0.0076561205696857254
 0.009568574875389256
 0.009970039008782357
 0.02610396373381051
 0.029272523880917646
 0.05091236198400663
 0.08176555044049343
 0.14380266904640235
 0.26721539425047447
 0.051205153558783356
 0.13401084683481085
 0.16860324592350226
 0.2172819114905912
```

# References
Cook, R. Dennis. "Detection of influential observation in linear regression." 
Technometrics 19.1 (1977): 15-18.
"""
function cooks(setting::RegressionSetting)::AbstractVector{Float64}
	X, y = @extractRegressionSetting setting
	return cooks(X, y)
end

function cooks(X::AbstractMatrix{Float64}, y::AbstractVector{Float64})::AbstractVector{Float64}
	n, p = size(X)
	n > p || throw(ArgumentError("Cook's distance requires more observations than coefficients"))
	rank(X) == p || throw(ArgumentError("Cook's distance requires a full-column-rank design matrix"))
	olsreg = ols(X, y)
	res = residuals(olsreg)
	s2 = sum(res .* res) / (n - p)
	h = vec(sum((X * inv(X'X)) .* X, dims = 2))
	d = Array{Float64, 1}(undef, n)
	for i ∈ 1:n
		d[i] = ((res[i]^2.0) / (p * s2)) * (h[i] / (1 - h[i])^2.0)
	end
	return d
end

"""

	cooksoutliers(setting; alpha = 0.5)

Calculates Cooks distance for a given regression setting and reports the potentials outliers


# Arguments
- `setting::RegressionSetting`: RegressionSetting object with a formula and dataset.
- `alpha::Float`: Probability for cutoff value. quantile(Fdist(p, n-p), alpha) is used for cutoff. Default is 0.5.


# Output
- `["distance"]`: Cooks distances.
- `["cutoff"]`: Quantile of the F distribution.
- `["potentials"]`: Vector of indices of potential regression outliers.
"""
function cooksoutliers(setting::RegressionSetting; alpha::Float64 = 0.5)::Dict
	X, y = @extractRegressionSetting setting
	return cooksoutliers(X, y, alpha = alpha)
end

function cooksoutliers(X::AbstractMatrix{Float64}, y::AbstractVector{Float64}; alpha::Float64 = 0.5)::Dict
	n, p = size(X)
	d = cooks(X, y)
	cutoff = cookscritical(n, p, alpha = alpha)
	potentials = filter(i -> d[i] >= cutoff, 1:n)
	return Dict("distance" => d, "cutoff" => cutoff, "potentials" => potentials)
end


"""
	mahalanobisSquaredMatrix(data::DataFrame; meanvector=nothing, covmatrix=nothing)

Calculate Mahalanobis distances.

# Arguments
- `data::DataFrame`: A DataFrame object of the multivariate data.
- `meanvector::AbstractVector{Float64}`: Optional mean vector of variables.
- `covmatrix::AbstractMatrix{Float64}`: Optional covariance matrix of data.

# References

Mahalanobis, Prasanta Chandra. "On the generalized distance in statistics." 
National Institute of Science of India, 1936.
"""
function mahalanobisSquaredMatrix(
	data::DataFrame;
	meanvector = nothing,
	covmatrix = nothing,
)::Union{Nothing, Matrix{Float64}}
	datamat = Matrix(data)
	return mahalanobisSquaredMatrix(datamat, meanvector = meanvector, covmatrix = covmatrix)
end


function mahalanobisSquaredMatrix(
	datamat::Matrix;
	meanvector = nothing,
	covmatrix = nothing,
)::Union{Nothing, Matrix{Float64}}
	if isnothing(meanvector)
		meanvector = applyColumns(mean, datamat)
	end
	if isnothing(covmatrix)
		covmatrix = cov(datamat)
	end

	if iszero(det(covmatrix))
		return nothing
	end

	invm = inv(covmatrix)
	MD2 = (datamat .- meanvector') * invm * (datamat .- meanvector')'
	return MD2

end

"""
	dfbetas(setting)

Apply DFBETA diagnostic of all of the observations for a given regression setting.

DFBETAS standardizes each DFBETA coefficient change by
`s_(i) * sqrt((X'X)^(-1)[j,j])`, where `s_(i)` is the residual standard
error after deleting observation `i`.

# Arguments
- `setting::RegressionSetting`: A regression setting object.

See also: [`dfbeta`](@ref)

"""
function dfbetas(setting)
	y = responseVector(setting)
	X = designMatrix(setting)
	return dfbetas(X, y)
end

function dfbetas(X::AbstractMatrix{Float64}, y::AbstractVector{Float64})
	n, p = size(X)
	n > p || throw(ArgumentError("DFBETAS requires more observations than coefficients"))
	rank(X) == p || throw(ArgumentError("DFBETAS requires a full-column-rank design matrix"))
	n - p > 1 || throw(ArgumentError("DFBETAS requires at least 2 residual degrees of freedom"))

	olsfull = ols(X, y)
	res = residuals(olsfull)
	sse = sum(abs2, res)
	xtxinv = inv(X' * X)
	h = vec(sum((X * xtxinv) .* X, dims = 2))
	results = Matrix{Float64}(undef, n, p)

	for i in 1:n
		if h[i] >= 1.0
			throw(ArgumentError("DFBETAS is undefined for an observation with leverage 1"))
		end
		dfbeta_i = xtxinv * X[i, :] * res[i] / (1.0 - h[i])
		deleted_sse = sse - res[i]^2 / (1.0 - h[i])
		sminus = deleted_sse <= eps(Float64) * max(sse, 1.0) ?
			0.0 :
			sqrt(deleted_sse / (n - p - 1))
		for j in 1:p
			results[i, j] = iszero(sminus) ?
				0.0 :
				dfbeta_i[j] / (sminus * sqrt(xtxinv[j, j]))
		end
	end
	return results
end


"""
	dfbeta(setting, omittedIndex)

Apply DFBETA diagnostic for a given regression setting and observation index.

# Arguments
- `setting::RegressionSetting`: A regression setting object.
- `omittedIndex::Int`: Index of the omitted observation.

# Example
```julia-repl
julia> setting = createRegressionSetting(@formula(calls ~ year), phones);
julia> dfbeta(setting, 1)
2-element Vector{Float64}:
  9.643915678524024
 -0.14686166007904422
```
"""
function dfbeta(setting::RegressionSetting, omittedIndex::Int)::AbstractVector{Float64}
	X, y = @extractRegressionSetting setting
	return dfbeta(X, y, omittedIndex)
end

function dfbeta(
	X::AbstractMatrix{Float64},
	y::AbstractVector{Float64},
	omittedIndex::Int,
)::AbstractVector{Float64}
	n = length(y)
	1 <= omittedIndex <= n || throw(BoundsError(X, omittedIndex))
	n, p = size(X)
	n > p || throw(ArgumentError("DFBETA requires more observations than coefficients"))
	rank(X) == p || throw(ArgumentError("DFBETA requires a full-column-rank design matrix"))

	olsfull = ols(X, y)
	res = residuals(olsfull)
	xtxinv = inv(X' * X)
	h = vec(sum((X * xtxinv) .* X, dims = 2))
	i = omittedIndex
	h[i] < 1.0 || throw(ArgumentError("DFBETA is undefined for an observation with leverage 1"))
	return xtxinv * X[i, :] * res[i] / (1.0 - h[i])
end




"""
	covratio(setting, omittedIndex)

Apply covariance ratio diagnostic for a given regression setting and observation index.

# Arguments
- `setting::RegressionSetting`: A regression setting object.
- `omittedIndex::Int`: Index of the omitted observation.

# Example
```julia-repl
julia> setting = createRegressionSetting(@formula(calls ~ year), phones);
julia> covratio(setting, 1)
1.2945913799871505
```
"""
function covratio(setting::RegressionSetting, omittedIndex::Int)
	X, y = @extractRegressionSetting setting
	return covratio(X, y, omittedIndex)
end

function covratio(X::AbstractMatrix{Float64}, y::AbstractVector{Float64}, omittedIndex::Int)
	n, p = size(X)
	1 <= omittedIndex <= n || throw(BoundsError(X, omittedIndex))
	n > p || throw(ArgumentError("COVRATIO requires more observations than coefficients"))
	n - p > 1 || throw(ArgumentError("COVRATIO requires at least 2 residual degrees of freedom"))
	rank(X) == p || throw(ArgumentError("COVRATIO requires a full-column-rank design matrix"))
	reg = ols(X, y)
	r = residuals(reg)
	s2 = sum(r .^ 2.0) / Float64(n - p)
	h = vec(sum((X * inv(X'X)) .* X, dims = 2))
	h[omittedIndex] < 1.0 || throw(ArgumentError("COVRATIO is undefined for an observation with leverage 1"))
	s2omitted = (sum(r .^ 2.0) - r[omittedIndex]^2 / (1.0 - h[omittedIndex])) /
		Float64(n - p - 1)
	return (s2omitted / s2)^p / (1.0 - h[omittedIndex])
end


"""
	hadimeasure(setting; c = 2.0)

Apply Hadi's regression diagnostic for a given regression setting

# Arguments
- `setting::RegressionSetting`: A regression setting object.
- `c::Float64`: Critical value selected between 2.0 - 3.0. The default is 2.0.

# Example
```julia-repl
julia> setting = createRegressionSetting(@formula(calls ~ year), phones);
julia> hadimeasure(setting)
```

# References
Chatterjee, Samprit and Hadi, Ali. Regression Analysis by Example.
	 5th ed. N.p.: John Wiley & Sons, 2012.
"""
function hadimeasure(setting::RegressionSetting; c::Float64 = 2.0)
	X, y = @extractRegressionSetting setting
	hadimeasure(X, y, c = c)
end

function hadimeasure(X::AbstractMatrix{Float64}, y::AbstractVector{Float64}; c::Float64 = 2.0)
	n, p = size(X)
	n > p || throw(ArgumentError("Hadi measure requires more observations than coefficients"))
	rank(X) == p || throw(ArgumentError("Hadi measure requires a full-column-rank design matrix"))
	reg = ols(X, y)
	res = residuals(reg)
	res2 = res .^ 2.0
	sumres = sum(res2)
	h = vec(sum((X * inv(X'X)) .* X, dims = 2))
	H = Array{Float64, 1}(undef, n)
	for i ∈ 1:n
		h[i] < 1.0 || throw(ArgumentError("Hadi measure is undefined for an observation with leverage 1"))
		H[i] =
			(p * res2[i]) / ((1 - h[i]) * (sumres - res2[i])) +
			(h[i] / (1 - h[i]))
	end
	crit1 = mean(H) + c * std(H)
	potentials = filter(i -> abs(H[i]) > crit1, 1:n)
	return Dict("measure" => H, "crit1" => crit1, "potentials" => potentials)
end


function dffitcritical(n::Int, p::Int)::Float64
	return 2.0 * sqrt(p / n)
end

function dfbetacritical(n::Int)::Float64
	return 2.0 / sqrt(n)
end

function covratiocritical(n::Int, p::Int)::Tuple{Float64, Float64}
	c = 3.0 * p / n
	return (1.0 - c, 1.0 + c)
end

function hatcritical(n::Int, p::Int)::Float64
	return 2.0 * p / n
end

function cookscritical(n::Int, p::Int; alpha = 0.5)::Float64
	return quantile(FDist(p, n - p), alpha)
end



"""
	diagnose(setting; alpha = 0.5)

Diagnose a regression setting and report potential outliers using [`dffits`](@ref), [`dfbetas`](@ref)
[`cooks`](@ref), and [`hatmatrix`](@ref)

# Arguments
- `setting::RegressionSetting`: A regression setting object.
- `alpha`: Alpha value for Cooks distance cutoff. See [`cooksoutliers`](@ref).


"""
function diagnose(setting::RegressionSetting; alpha = 0.5)
	X, y = @extractRegressionSetting setting
	return diagnose(X, y, alpha = alpha)
end


function diagnose(X::AbstractMatrix{Float64}, y::AbstractVector{Float64}; alpha = 0.5)
	n, p = size(X)
	resultdffits = dffits(X, y)
	resultdfbetas = dfbetas(X, y)
	resultcook = cooks(X, y)
	h = vec(sum((X * inv(X'X)) .* X, dims = 2))

	dffitcrit = dffitcritical(n, p)
	dfbetacrit = dfbetacritical(n)
	hatcrit = hatcritical(n, p)
	cookscrit = cookscritical(n, p, alpha = alpha)

	dffitpotential = filter(i -> abs(resultdffits[i]) >= dffitcrit, 1:n)
	dfbetaspotential = filter(
		i -> any(j -> abs(resultdfbetas[i, j]) > dfbetacrit, 1:p),
		1:n,
	)
	hatpotential = filter(i -> h[i] > hatcrit, 1:n)
	cookpotential = filter(i -> abs(resultcook[i]) > cookscrit, 1:n)

	return Dict(
		"dffit_potentials" => dffitpotential,
		"dfbeta_potentials" => dfbetaspotential,
		"hat_potentials" => hatpotential,
		"cooks_potentials" => cookpotential,
	)
end

end # end of module Diagnostics 
