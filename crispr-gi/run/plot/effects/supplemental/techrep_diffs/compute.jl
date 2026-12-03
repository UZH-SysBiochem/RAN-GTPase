"""
    compute.jl — technical-replicate agreement of depth-normalised guide counts per (mutant, bio_rep).

    Counts are normalised as in effect inference: divided by the median count of the `silent`
    (non-expressed) guides of their (mutant, bio_rep, replicate, timepoint) sample (`compute_kappa!`),
    then multiplied by the median of these sample medians so values stay on a count-like scale.
    Normalised counts of technical replicates 1 and 2 are paired per (mutant, bio_rep, sequence,
    timepoint) (T0 excluded). Noise grows with count level, so pairs are restricted to windows of the
    normalised mean count (c1 + c2) / 2, one set of boxplot statistics per window in MEAN_WINDOWS
    (whiskers: most extreme values within 1.5 IQR of the box, as in ggplot2).
    Writes `plot/effects/supplemental/techrep_diffs/data.csv`
(columns: window, mutant, bio_rep, n_pairs, ymin, lower, middle, upper, ymax).
"""

include(joinpath(@__DIR__, "..", "..", "..", "..", "..", "src", "CrisprGI.jl"))
using .CrisprGI
using CSV, DataFrames, Statistics
using CodecZlib: GzipDecompressorStream

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const COUNTS_PATH = joinpath(ROOT, "data", "prepared", "counts.csv.gz")
const TYPE_ANNOT_PATH = joinpath(ROOT, "data", "annotation", "essentiality_type_annotation.csv")
const OUT_PATH = joinpath(ROOT, "plot", "effects", "supplemental", "techrep_diffs", "data.csv")
const MEAN_WINDOWS = [(30, 100), (100, 300), (300, 1000)]

counts = CSV.read(GzipDecompressorStream(open(COUNTS_PATH)), DataFrame;
    select=["mutant", "sequence", "bio_rep", "replicate", "timepoint", "count"])
filter!(r -> r.timepoint != 0 && r.replicate in (1, 2), counts)
counts.mutant = String.(counts.mutant)
counts.sequence = String.(counts.sequence)

compute_kappa!(counts, load_control_sequences(TYPE_ANNOT_PATH))
common_kappa = median(unique(counts, [:mutant, :bio_rep, :replicate, :timepoint]).kappa)
counts.norm = counts.count .* exp2.(common_kappa .- counts.kappa)

wide = unstack(counts, [:mutant, :sequence, :bio_rep, :timepoint], :replicate, :norm; renamecols=r -> "r$r")
dropmissing!(wide, [:r1, :r2])
wide.mean_norm = (wide.r1 .+ wide.r2) ./ 2
wide.abs_diff = abs.(wide.r1 .- wide.r2)

"Box statistics of `v` (quartiles, whiskers within 1.5 IQR of the box) and the number of pairs."
function box_stats(v)
    q1, med, q3 = quantile(v, [0.25, 0.5, 0.75])
    iqr = q3 - q1
    (; n_pairs=length(v), ymin=minimum(x for x in v if x >= q1 - 1.5iqr), lower=q1, middle=med,
        upper=q3, ymax=maximum(x for x in v if x <= q3 + 1.5iqr))
end

result = reduce(vcat, map(MEAN_WINDOWS) do (lo, hi)
    sub = filter(:mean_norm => x -> lo <= x < hi, wide)
    out = combine(groupby(sub, [:mutant, :bio_rep]), :abs_diff => (v -> [box_stats(v)]) => AsTable)
    insertcols!(out, 1, :window => "$lo-$hi")
end)
sort!(result, [:window, :mutant, :bio_rep])
mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
