"""
    priors.jl — Beta(a, b) priors on the escaper fraction `p_esc` for the growth fits.

A prior is a function `(mutant, bio_rep) -> (a, b)`. Included by `fit.jl`, `annotate.jl` and the
figure scripts that need the same calibration.
"""

using CSV, DataFrames, Statistics

const DEFAULT_PRIOR = (2.0, 14.0)    # mean p_esc = 0.125
const NO_ESCAPE_PRIOR = (1.0, 1.0e6) # mean p_esc ≈ 1e-6

# Flow groups (mutant, bio_rep, day) left out of the calibration.
const EXCLUDED_FLOW_GROUPS = [("A181G", "b1", "day14"), ("N122A", "b2", "day14")]

"""
    calibrate_beta(p) -> (a, b)

Method-of-moments Beta(a, b) fit to the flow-measured `p_esc` values `p` of one group;
`DEFAULT_PRIOR` if there are fewer than two values or no Beta has their mean and variance.
"""
function calibrate_beta(p::AbstractVector{<:Real})
    length(p) < 2 && return DEFAULT_PRIOR
    m, v = mean(p), var(p)
    (v <= 0 || v >= m * (1 - m)) && return DEFAULT_PRIOR
    scale = m * (1 - m) / v - 1
    return (m * scale, (1 - m) * scale)
end

"""
    flow_calibrated_prior(path) -> Function

Prior per (mutant, bio_rep) calibrated on the flow estimates in `path` (`pesc_estimates.csv`,
without `EXCLUDED_FLOW_GROUPS`); `DEFAULT_PRIOR` for groups without flow data.
"""
function flow_calibrated_prior(path::AbstractString)
    pesc = CSV.read(path, DataFrame)
    filter!(row -> (row.mutant, row.bio_rep, row.day) ∉ EXCLUDED_FLOW_GROUPS, pesc)

    # Flow bio_rep is "b1", "b2", …; the counts use 1, 2, …
    bio_rep_number(s) = parse(Int, replace(String(s), "b" => ""))

    betas = Dict((String(first(g.mutant)), bio_rep_number(first(g.bio_rep))) => calibrate_beta(Float64.(g.p_esc))
                 for g in groupby(pesc, [:mutant, :bio_rep]))
    return (mutant, bio_rep) -> get(betas, (mutant, bio_rep), DEFAULT_PRIOR)
end
