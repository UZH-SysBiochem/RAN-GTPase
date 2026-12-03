"""
    compute.jl — box statistics of normalised GI residuals per context and effect size bin.

    Reads `guide_residuals.csv.gz` of `results/gi/escape_residual_batchcorr_ctxnull`. For each context
    (mutant, bio_rep; WT excluded) the guides are split by effect size e = Σ / 2 into the bins
    -0.1 < e < 0.1 and -0.5 < e < -0.1. Per bin the normalised residual `delta / null_sd` is summarised by
    box statistics (whiskers: most extreme values within 1.5 × IQR of the box).
    Writes `plot/gi/supplemental/residual_boxplots/data.csv`
    (columns: mutant, bio_rep, bin, n, ymin, lower, middle, upper, ymax).
"""

using CSV, DataFrames, CodecZlib, Statistics

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const RESULTS = joinpath(ROOT, "results", "gi", "escape_residual_batchcorr_ctxnull")
const OUT_PATH = joinpath(ROOT, "plot", "gi", "supplemental", "residual_boxplots", "data.csv")
const BINS = ["-0.1 < e < 0.1", "-0.5 < e < -0.1"]
bin_label(e) = -0.1 < e < 0.1 ? BINS[1] : -0.5 < e < -0.1 ? BINS[2] : missing

read_gz(name; kw...) = CSV.read(GzipDecompressorStream(open(joinpath(RESULTS, name))), DataFrame; kw...)

"Box statistics of `v` (quartiles, whiskers within 1.5 IQR of the box) and the number of values."
function box_stats(v)
    q1, med, q3 = quantile(v, [0.25, 0.5, 0.75])
    iqr = q3 - q1
    (; n = length(v), ymin = minimum(filter(>=(q1 - 1.5iqr), v)), lower = q1, middle = med,
       upper = q3, ymax = maximum(filter(<=(q3 + 1.5iqr), v)))
end

guides = filter(:mutant => !=("WT"), read_gz("guide_residuals.csv.gz"; select=["mutant", "bio_rep", "Σ", "delta", "null_sd"]))
guides.bin = bin_label.(guides.Σ ./ 2)
guides.z = guides.delta ./ guides.null_sd
guides = dropmissing(guides, [:bin, :z])
guides = filter(:z => isfinite, guides)

result = combine(groupby(guides, [:mutant, :bio_rep, :bin]), :z => (v -> box_stats(v)) => AsTable)
result = select(result, :mutant, :bio_rep, :bin, :n, :ymin, :lower, :middle, :upper, :ymax)

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
