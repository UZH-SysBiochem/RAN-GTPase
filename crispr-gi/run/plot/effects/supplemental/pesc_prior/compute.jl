"""
    compute.jl — pesc_prior data: flow-calibrated Beta priors on p_esc per (mutant, bio_rep).

Uses the calibration of the growth fits (`run/growth/priors.jl`): the flow estimates `p_esc` of
`results/flow/pesc_estimates.csv` (excluding the flow groups left out of the calibration) are
fitted per (mutant, bio_rep) by the method of moments to a Beta(a, b); `DEFAULT_PRIOR` is used
where that is not possible (`default` = true).

Writes `plot/effects/supplemental/pesc_prior/data.csv`, one row per flow estimate (columns: mutant, gene,
guide, bio_rep, day, p_esc, a, b, default), with the prior parameters of its group repeated.
"""

using CSV, DataFrames, Statistics

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const IN_PATH = joinpath(ROOT, "results", "flow", "pesc_estimates.csv")
const OUT_PATH = joinpath(ROOT, "plot", "effects", "supplemental", "pesc_prior", "data.csv")

include(joinpath(ROOT, "run", "growth", "priors.jl"))

df = select(CSV.read(IN_PATH, DataFrame), :mutant, :gene, :guide, :bio_rep, :day, :p_esc)
filter!(r -> (r.mutant, r.bio_rep, r.day) ∉ EXCLUDED_FLOW_GROUPS, df)

result = transform(groupby(df, [:mutant, :bio_rep]),
    :p_esc => (p -> fill(calibrate_beta(Float64.(p)), length(p))) => :prior)
result.a = first.(result.prior)
result.b = last.(result.prior)
result.default = [(a, b) == DEFAULT_PRIOR for (a, b) in result.prior]
select!(result, Not(:prior))

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
