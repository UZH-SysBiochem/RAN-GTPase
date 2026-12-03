"""
    compute.jl — MAD of detrended GI residuals along the average effect, in trend-fit bins.

    Reads `guide_residuals.csv.gz` of `results/gi/escape_residual_batchcorr_ctxnull`. For each context
    (mutant, bio_rep; WT excluded) the MAD of the detrended residual `delta` (scaled by 1.4826) is computed in
    overlapping windows of the average effect x = Σ / 2: centres every STEP from X_MIN to X_MAX, half-width
    HALF_WIDTH. Windows with fewer than MIN_N guides are dropped.
    Writes `plot/gi/supplemental/residual_MAD/data.csv`
    (columns: mutant, bio_rep, x, mad, n); x is the window centre.
"""

using CSV, DataFrames, CodecZlib, Statistics

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const RESULTS = joinpath(ROOT, "results", "gi", "escape_residual_batchcorr_ctxnull")
const OUT_PATH = joinpath(ROOT, "plot", "gi", "supplemental", "residual_MAD", "data.csv")
const X_MIN = -0.5
const X_MAX = 0.05
const STEP = 0.01
const HALF_WIDTH = 0.05
const MIN_N = 30

read_gz(name; kw...) = CSV.read(GzipDecompressorStream(open(joinpath(RESULTS, name))), DataFrame; kw...)

mad_sd(v) = 1.4826 * median(abs.(v .- median(v)))

guides = filter(:mutant => !=("WT"), read_gz("guide_residuals.csv.gz"; select=["mutant", "bio_rep", "Σ", "delta"]))
rows = DataFrame[]
for g in groupby(guides, [:mutant, :bio_rep])
    x = g.Σ ./ 2
    for c in X_MIN:STEP:X_MAX
        sel = abs.(x .- c) .<= HALF_WIDTH
        sum(sel) >= MIN_N && push!(rows, DataFrame(mutant=g.mutant[1], bio_rep=g.bio_rep[1], x=c, mad=mad_sd(g.delta[sel]), n=sum(sel)))
    end
end
result = reduce(vcat, rows)
sort!(result, [:mutant, :bio_rep, :x])

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
