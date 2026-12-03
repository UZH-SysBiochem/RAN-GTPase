"""
    compute.jl — pesc_time data: change of p_esc over time per (mutant, bio_rep, gene).

For every (mutant, bio_rep, gene) the hard-cutoff estimates `p_esc` of
`results/flow/pesc_estimates.csv` (treated as fixed numbers) are regressed on the day
(0, 7, 14) with a separate intercept per guide (ordinary least squares), so only
within-guide changes enter. `slope` is the change in p_esc per day; `ci_lo`/`ci_hi`
is the 95% t-interval of the slope with n - n_guides - 1 degrees of freedom
(missing where there are no residual degrees of freedom).

Writes `plot/effects/supplemental/pesc_time/data.csv` (columns: mutant, bio_rep, gene, n_guides, n_days,
n_obs, slope, ci_lo, ci_hi).
"""

using CSV, DataFrames, Statistics, Distributions

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const IN_PATH = joinpath(ROOT, "results", "flow", "pesc_estimates.csv")
const OUT_PATH = joinpath(ROOT, "plot", "effects", "supplemental", "pesc_time", "data.csv")
const DAYS_PER_UNIT = 1

df = CSV.read(IN_PATH, DataFrame)
df.t = parse.(Float64, replace.(df.day, "day" => "")) ./ DAYS_PER_UNIT

rows = map(collect(groupby(df, [:mutant, :bio_rep, :gene]))) do g
    gc = transform(groupby(g, :guide), :t => (x -> x .- mean(x)) => :tc, :p_esc => (y -> y .- mean(y)) => :yc)
    sxx = sum(abs2, gc.tc)
    slope = sum(gc.tc .* gc.yc) / sxx
    n_guides = length(unique(g.guide))
    dof = nrow(g) - n_guides - 1
    se = dof > 0 ? sqrt(sum(abs2, gc.yc .- slope .* gc.tc) / dof / sxx) : NaN
    half = dof > 0 ? quantile(TDist(dof), 0.975) * se : NaN
    (mutant=g.mutant[1], bio_rep=g.bio_rep[1], gene=g.gene[1], n_guides=n_guides,
     n_days=length(unique(g.day)), n_obs=nrow(g), slope=slope,
     ci_lo=slope - half, ci_hi=slope + half)
end
result = DataFrame(rows)

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
