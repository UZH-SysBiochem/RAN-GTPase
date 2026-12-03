"""
    compute.jl — precision vs. true positives of GI-profile correlation for recovering annotated gene links.

    Collects the curves written by `run/flex/pair_precision.jl` (`results/flex/<annotation>/curve.csv`): gene pairs
    ranked by the Pearson correlation of their GI score vectors across mutant contexts (WT excluded), precision of the
    ranking at each number of true positives (annotation-linked pairs), and the magnitude-stratified permutation null.
    Rows with more than `MAX_TP` true positives are dropped. Run `run/flex/pair_precision.jl` first.
    Writes `plot/gi/main/flex/data.csv`
    (columns: annotation, tp, precision, null_mean, null_lo, null_hi).
"""

using CSV, DataFrames

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const FLEX_DIR = joinpath(ROOT, "results", "flex")
const OUT_PATH = joinpath(ROOT, "plot", "gi", "main", "flex", "data.csv")

const MAX_TP = 10^4
# result folder in results/flex => annotation label in data.csv
const ANNOTATIONS = ["corum" => "corum", "go_cc_max60" => "go_cc"]

parts = map(ANNOTATIONS) do (dir, label)
    curve = CSV.read(joinpath(FLEX_DIR, dir, "curve.csv"), DataFrame)
    curve = curve[curve.tp .<= MAX_TP, :]
    insertcols!(curve, 1, :annotation => label)
end
result = reduce(vcat, parts)

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
