"""
    pesc_groups.jl — escape-fraction groups of (mutant, bio_rep) cell lines for colouring in plots.

Takes the median flow estimate `p_esc` of `results/flow/pesc_estimates.csv` per (mutant, bio_rep)
(excluding the flow groups left out of the prior calibration, as in `run/plot/effects/supplemental/pesc_prior`)
and splits the cell lines into low / medium / high escape at the two largest natural gaps of the sorted
medians, with cutpoints at the gap midpoints (`CUT_LOW_MED`, `CUT_MED_HIGH`).

Writes `plot/_common/pesc_groups.csv` (columns: mutant, bio_rep, n_flow, pesc_median, pesc_group),
with bio_rep as "b1", "b2", ... as in the flow data and pesc_group in {low, medium, high}.
"""

using CSV, DataFrames, Statistics

const ROOT = joinpath(@__DIR__, "..", "..", "..")
const IN_PATH = joinpath(ROOT, "results", "flow", "pesc_estimates.csv")
const OUT_PATH = joinpath(ROOT, "plot", "_common", "pesc_groups.csv")

const EXCLUDED = [("A181G", "b1", "day14"), ("N122A", "b2", "day14")]
const CUT_LOW_MED = 0.16    # gap between 0.148 and 0.171
const CUT_MED_HIGH = 0.21   # gap between 0.182 and 0.240

df = select(CSV.read(IN_PATH, DataFrame), :mutant, :bio_rep, :day, :p_esc)
filter!(r -> (r.mutant, r.bio_rep, r.day) ∉ EXCLUDED, df)

result = combine(groupby(df, [:mutant, :bio_rep]), nrow => :n_flow, :p_esc => median => :pesc_median)
result.pesc_group = [m < CUT_LOW_MED ? "low" : m < CUT_MED_HIGH ? "medium" : "high" for m in result.pesc_median]
sort!(result, :pesc_median)

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
