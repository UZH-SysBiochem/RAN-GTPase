"""
    compute.jl — technical-replicate difference of normalised counts vs their mean, hex-binned per context.

    Counts are normalised as in effect inference (divided by the `silent`-guide median count of their
    (mutant, bio_rep, replicate, timepoint) sample, `compute_kappa!`, then multiplied by the median of
    these sample medians to stay on a count-like scale). Normalised counts of technical replicates 1 and 2
    are paired per (mutant, bio_rep, sequence, timepoint) (T0 excluded). For each pair,
    x = log10 of the mean (c1 + c2) / 2 and y = c1 - c2. Pairs inside X_RANGE x Y_RANGE are hex-binned per
    context (mutant, bio_rep) on a lattice shared by all contexts (cell spacing HEX_DX in x, HEX_DY in y).
    Writes `plot/effects/supplemental/techrep_diffs_bands/data.csv`
(columns: mutant, bio_rep, x, y, n); x, y = hex-bin centre, n = pairs in the cell.
"""

include(joinpath(@__DIR__, "..", "..", "..", "..", "..", "src", "CrisprGI.jl"))
using .CrisprGI
using CSV, DataFrames, Statistics
using CodecZlib: GzipDecompressorStream

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const COUNTS_PATH = joinpath(ROOT, "data", "prepared", "counts.csv.gz")
const TYPE_ANNOT_PATH = joinpath(ROOT, "data", "annotation", "essentiality_type_annotation.csv")
const OUT_PATH = joinpath(ROOT, "plot", "effects", "supplemental", "techrep_diffs_bands", "data.csv")
const X_RANGE = (0.5, 3.7)
const Y_RANGE = (-600, 600)
const HEX_DX = 0.04
const HEX_DY = 15.0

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
filter!(r -> r.r1 + r.r2 > 0, wide)
wide.x = log10.((wide.r1 .+ wide.r2) ./ 2)
wide.y = wide.r1 .- wide.r2
n_all = nrow(wide)
filter!(r -> X_RANGE[1] <= r.x <= X_RANGE[2] && Y_RANGE[1] <= r.y <= Y_RANGE[2], wide)
println("kept $(nrow(wide)) of $n_all pairs inside the plotted range")

# Hex binning on a lattice shared by all contexts. u = x / HEX_DX, v = y / HEX_DY; two interleaved
# rectangular lattices (spacing 1 x √3) are offset by (1/2, √3/2) and each pair goes to the nearer centre.
function hex_centre(x, y)
    u, v = x / HEX_DX, y / HEX_DY
    c1 = (round(u), round(v / √3) * √3)
    c2 = (round(u - 0.5) + 0.5, (round(v / √3 - 0.5) + 0.5) * √3)
    d1 = (u - c1[1])^2 + (v - c1[2])^2
    d2 = (u - c2[1])^2 + (v - c2[2])^2
    c = d1 <= d2 ? c1 : c2
    return (c[1] * HEX_DX, c[2] * HEX_DY)
end

parts = DataFrame[]
for g in groupby(wide, [:mutant, :bio_rep])
    cells = hex_centre.(g.x, g.y)
    binned = combine(groupby(DataFrame(x=first.(cells), y=last.(cells)), [:x, :y]), nrow => :n)
    insertcols!(binned, 1, :mutant => g.mutant[1], :bio_rep => g.bio_rep[1])
    push!(parts, binned)
end
result = reduce(vcat, parts)
sort!(result, [:mutant, :bio_rep, :x, :y])

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
