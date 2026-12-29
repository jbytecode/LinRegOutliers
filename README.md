[![Build Status](https://travis-ci.org/jbytecode/LinRegOutliers.svg?branch=master)](https://travis-ci.org/jbytecode/LinRegOutliers) [![DOI](https://joss.theoj.org/papers/10.21105/joss.02892/status.svg)](https://doi.org/10.21105/joss.02892)
[![Doc](https://img.shields.io/badge/docs-dev-blue.svg)](https://jbytecode.github.io/LinRegOutliers/dev/)
[![codecov](https://codecov.io/gh/jbytecode/LinRegOutliers/branch/master/graph/badge.svg?token=DM4XXML78A)](https://codecov.io/gh/jbytecode/LinRegOutliers)

# LinRegOutliers

A Julia package for outlier detection in linear regression.

![](https://raw.githubusercontent.com/jbytecode/LinRegOutliers/master/docs/src/assets/logo.png)

## Implemented Methods

- Atkinson (1994) Forward Search Algorithm
- Atkinson (1994) Stalactite Plot
- BACON Algorithm (Billor & Hadi & Velleman (2000))
- Barratt & Angeris & Boyd (2020) CCF algorithm
- Billor & Chatterjee & Hadi (2006)
- Chatterjee & Mächler (1997)
- Deepest Regression Estimator
- Fischler & Bolles (1981) RANSAC Algorithm
- Forward Search with minimum deletion residual monitoring (Atkinson & Riani)
- Hadi & Simonoff (1993)
- Hadi (1992)
- Hadi (1994) Algorithm
- Huber (1973) M-estimator
- Hubert & Rousseeuw (1998) Catline estimator
- Imon (2005) Algorithm
- Kianifard & Swallow (1989)
- Least Absolute Deviations (LAD)
- Least Median of Squares 
- Least Trimmed Differences
- Least Trimmed Absolute Deviations (LTA)
- Least Trimmed Squares 
- Marchette & Solka (2003) Data Images
- Minimum Covariance Determinant Estimator
- Minimum Volume Ellipsoid (MVE)
- MVE & LTS Plot 
- Ordinary Least Squares and Weighted Least Squares regression 
- Pena & Yohai (1995)
- Pena & Yohai (1999)
- Quantile Regression Parameter Estimation (quantileregression)
- Regression diagnostics (DFBETA, DFFIT, CovRatio, Cook's Distance, Mahalanobis, Hadi's measure, etc.)
- Robust Hat Matrix based Initial Subset Regressor
- Affine Equivariant Robust Hat Matrix based Regressor
- Robust Partial Least Squares Regression
- Robust Principal Component Regression
- Satman (2013)
- Satman (2015)
- Satman's GA based LTS estimation (2012)
- Sebert & Montgomery & Rollier (1998)
- Setan & Halim & Mohd (2000)
- Summary
- Theil-Sen estimator for multiple regression
- Yohai (1987) MM-estimator

## Installation

```LinRegOutliers``` can be installed using the ```Julia``` REPL.  

```julia
julia> ]
(@v1.11) pkg> add LinRegOutliers
```

or

```julia
julia> using Pgk
julia> Pkg.add("LinRegOutliers")
```

then

```julia
julia> using LinRegOutliers
```

to make all the stuff be ready!


## Examples

### Using the built-in `phones` data

```julia
using LinRegOutliers

reg = createRegressionSetting(@formula(calls ~ year), phones)

lts(reg)["outliers"]    # [14, 15, 16, 17, 18, 19, 20, 21]
ltd(reg)["outliers"]    # robust fit based on pairwise differences
hs93(reg)["outliers"]   # [14, 15, 16, 17, 18, 19, 20, 21]
smr98(reg)["outliers"]  # [15, 16, ..., 24]
```

### Using randomly generated data

```julia
using LinRegOutliers, Random

Random.seed!(1234)
n = 50
x = randn(n)
y = 1.0 .+ 2.0 .* x .+ 0.5 .* randn(n)
y[1:3] .+= 15           # contaminate the first three observations

df = DataFrame(x = x, y = y)
reg = createRegressionSetting(@formula(y ~ x), df)

lts(reg)["outliers"]    # [1, 2, 3]
ltd(reg)["outliers"]    # [1, 2, 3]
hs93(reg)["outliers"]   # [1, 2, 3]
smr98(reg)["outliers"]  # [1, 2, 3, 7]
```

More examples are available [here](https://github.com/jbytecode/LinRegOutliers/blob/master/examples.md).
 
## Documentation
Please check out the reference manual [here](https://jbytecode.github.io/LinRegOutliers/).

## News
- We implemented ~25 outlier detection algorithms which covers a high percentage of the literature.
- Visit the [CHANGELOG.md](https://github.com/jbytecode/LinRegOutliers/blob/master/CHANGELOG.md) for the log of latest changes.

## Contributions
You are probably the right contributor

- If you have statistics background
- If you like Julia

However, the second condition is more important because an outlier detection algorithm is just an algorithm. Reading the implemented methods is enough to implement new ones. Please follow the issues. [Here is the a bunch of first shot introductions for new comers](https://github.com/jbytecode/LinRegOutliers/issues/3). Welcome and thank you in advance!


## Citation
Please refer our original paper if you use the package in your research using

```
Satman et al., (2021). LinRegOutliers: A Julia package for detecting outliers in linear regression. Journal of Open Source Software, 6(57), 2892, https://doi.org/10.21105/joss.02892
```

or the bibtex entry

```bibtex
@article{Satman2021,
  doi = {10.21105/joss.02892},
  url = {https://doi.org/10.21105/joss.02892},
  year = {2021},
  publisher = {The Open Journal},
  volume = {6},
  number = {57},
  pages = {2892},
  author = {Mehmet Hakan Satman and Shreesh Adiga and Guillermo Angeris and Emre Akadal},
  title = {LinRegOutliers: A Julia package for detecting outliers in linear regression},
  journal = {Journal of Open Source Software}
}
```


## Contact & Communication
- Please use issues for a new feature request or bug reports.
- We are in #linregoutliers channel on [Julia Slack](http://julialang.slack.com/) for any discussion requires online chatting. 
