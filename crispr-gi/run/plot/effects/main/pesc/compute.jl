"""
    compute.jl — pesc data: hard-cutoff escaper fraction per flow group.

Selects the per-group `p_esc` estimates of `results/flow/pesc_estimates.csv`
(see `run/flow/fit.jl`) and writes them to `plot/effects/main/pesc/data.csv`
(columns: mutant, gene, guide, bio_rep, day, n_guide_pos, p_esc).
"""

using CSV, DataFrames

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const IN_PATH = joinpath(ROOT, "results", "flow", "pesc_estimates.csv")
const OUT_PATH = joinpath(ROOT, "plot", "effects", "main", "pesc", "data.csv")

result = select(CSV.read(IN_PATH, DataFrame), :mutant, :gene, :guide, :bio_rep, :day, :n_guide_pos, :p_esc)

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
