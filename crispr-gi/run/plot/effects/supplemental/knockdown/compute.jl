"""
    compute.jl — knockdown data: per-sample knockdown of the reporter genes.

Reads the raw flow knockdown table `data/flow/KD_values.csv`,
keeps rows with `plot == true` and splits `guide` / `cell_line` into gene, guide, mutant and bio_rep.
Writes `plot/effects/supplemental/knockdown/data.csv`
(columns: mutant, gene, guide, bio_rep, day, knockdown).
"""

using CSV, DataFrames

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const IN_PATH = joinpath(ROOT, "data", "flow", "KD_values.csv")
const OUT_PATH = joinpath(ROOT, "plot", "effects", "supplemental", "knockdown", "data.csv")

raw = filter(:plot => identity, CSV.read(IN_PATH, DataFrame))
gene_guide = split.(raw.guide, "_")
mutant_rep = split.(raw.cell_line, "_")

result = DataFrame(
    mutant = first.(mutant_rep),
    gene = first.(gene_guide),
    guide = last.(gene_guide),
    bio_rep = last.(mutant_rep),
    day = raw.time,
    knockdown = raw.knockdown,
)

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
