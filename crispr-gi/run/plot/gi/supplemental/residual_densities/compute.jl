"""
    compute.jl — shared-bin histograms of normalised GI residuals per context and effect size bin.

    Reads `guide_residuals.csv.gz` of `results/gi/escape_residual_batchcorr_ctxnull`. For each context
    (mutant, bio_rep; WT excluded) the guides are split by effect size e = Σ / 2 into the bins
    -0.1 < e < 0.1 and -0.5 < e < -0.1. Per bin the normalised residual `delta / null_sd` is counted in
    shared bins of width 0.1 on [-6, 6]; guides outside this range are dropped.
    Writes `plot/gi/supplemental/residual_densities/data.csv`
    (columns: mutant, bio_rep, bin, bin_lo, bin_hi, count).
"""

using CSV, DataFrames, CodecZlib, Statistics

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const RESULTS = joinpath(ROOT, "results", "gi", "escape_residual_batchcorr_ctxnull")
const OUT_PATH = joinpath(ROOT, "plot", "gi", "supplemental", "residual_densities", "data.csv")
const BINS = ["-0.1 < e < 0.1", "-0.5 < e < -0.1"]
bin_label(e) = -0.1 < e < 0.1 ? BINS[1] : -0.5 < e < -0.1 ? BINS[2] : missing

read_gz(name; kw...) = CSV.read(GzipDecompressorStream(open(joinpath(RESULTS, name))), DataFrame; kw...)

const EDGES = collect(-6.0:0.1:6.0)

guides = filter(:mutant => !=("WT"), read_gz("guide_residuals.csv.gz"; select=["mutant", "bio_rep", "Σ", "delta", "null_sd"]))
guides.bin = bin_label.(guides.Σ ./ 2)
guides.z = guides.delta ./ guides.null_sd
guides = dropmissing(guides, [:bin, :z])
guides = filter(:z => isfinite, guides)

rows = DataFrame[]
for g in groupby(guides, [:mutant, :bio_rep, :bin])
    counts = zeros(Int, length(EDGES) - 1)
    for z in g.z
        i = searchsortedlast(EDGES, z)
        1 <= i < length(EDGES) && (counts[i] += 1)
    end
    push!(rows, DataFrame(mutant = g.mutant[1], bio_rep = g.bio_rep[1], bin = g.bin[1],
                          bin_lo = EDGES[1:end-1], bin_hi = EDGES[2:end], count = counts))
end
result = reduce(vcat, rows)

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
