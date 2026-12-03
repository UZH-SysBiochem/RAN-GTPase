"""
    estimators.jl — naive, model-free growth-effect estimates (log2 fold-change based).

Simple endpoint-based estimators of the growth effect `e`, plus conversions
between log2 fold-change (LFC) and the growth-effect scale. Used wherever a
quick, non-Bayesian estimate of `e` is needed.
"""

using Statistics: mean

"""
    log2fc(traj::TrajectoryData; pseudocount=0.5) -> Float64

Raw log2 fold-change between the trajectory's first and last timepoint:
averages `log2(count + pseudocount) - kappa` over all observations at
`x == minimum(x)` and at `x == maximum(x)`, then returns the difference.
Subtracting `kappa` removes the sequencing-depth offset; the trajectory's
`o` offset cancels between the two timepoints, so no further centring is
needed. `pseudocount` avoids `-Inf`/`Inf` at zero endpoint counts (which
would otherwise silently drop the most-depleted, most interesting
trajectories downstream). Returns `NaN` if only one distinct `x` value is
present.
"""
function log2fc(traj::TrajectoryData; pseudocount::Real=0.5)::Float64
    x = traj.x
    x_lo, x_hi = extrema(x)
    x_lo == x_hi && return NaN
    y = log2.(traj.counts .+ pseudocount) .- traj.kappa
    return mean(y[x.==x_hi]) - mean(y[x.==x_lo])
end

"""
    lfc_to_effect(lfc, x_lo, x_hi) -> Float64

Convert a log2 fold-change spanning elapsed doublings `[x_lo, x_hi]` to
the growth-effect scale `e` (fold-change per doubling).
"""
lfc_to_effect(lfc::Real, x_lo::Real, x_hi::Real) = lfc / (x_hi - x_lo)

"""
    effect_to_lfc(e, x_lo, x_hi) -> Float64

Convert a growth effect `e` to the log2 fold-change spanning elapsed
doublings `[x_lo, x_hi]`.
"""
effect_to_lfc(e::Real, x_lo::Real, x_hi::Real) = e * (x_hi - x_lo)

"""
    naive_slope(traj::TrajectoryData; pseudocount=0.5) -> Float64

Endpoint-based naive estimate of the growth effect `e`: `log2fc(traj;
pseudocount)` converted to the per-doubling scale via `lfc_to_effect`.
Unbiased only when the escaper fraction `p_esc ≈ 0`. For `p_esc > 0`,
escapers put a floor under depleted counts and bias the estimate towards 0
(the more negative the true `e`, the larger the bias).
"""
function naive_slope(traj::TrajectoryData; pseudocount::Real=0.5)::Float64
    x_lo, x_hi = extrema(traj.x)
    return lfc_to_effect(log2fc(traj; pseudocount), x_lo, x_hi)
end

"`naive_slope` for every trajectory."
naive_slopes(trajectories::AbstractVector{TrajectoryData}; pseudocount::Real=0.5) =
    naive_slope.(trajectories; pseudocount)
