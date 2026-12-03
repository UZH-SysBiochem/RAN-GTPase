"""
    compute.jl — null-trend fits used during GI scoring, in MA space.

    Reads `results/gi/escape_residual_batchcorr_ctxnull`. With Σ = e_m + ē_wt and Δ = e_m - ē_wt,
    the MA coordinates are x = Σ / 2 = (e_m + ē_wt) / 2 and y = Δ = e_m - ē_wt.
    All guides are hex-binned per context (mutant, bio_rep) on a lattice shared by all contexts
    (cell spacing HEX_DX in x, HEX_DY in y); no subsampling, so density is preserved exactly.
    Writes `plot/gi/supplemental/trend_fits/data.csv`
(columns: layer, mutant, bio_rep, x, y, n, sd); layer is `hex` (hex-bin centre; n = guides in cell), `bin` (Σ-bin median
used for the fit; n = guides in bin) or `curve` (fitted spline; sd = context-specific null SD of Δ).
"""

using CSV, DataFrames, CodecZlib

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const RESULTS = joinpath(ROOT, "results", "gi", "escape_residual_batchcorr_ctxnull")
const OUT_PATH = joinpath(ROOT, "plot", "gi", "supplemental", "trend_fits", "data.csv")
const HEX_DX = 0.03
const HEX_DY = 0.05

read_gz(name; kw...) = CSV.read(GzipDecompressorStream(open(joinpath(RESULTS, name))), DataFrame; kw...)

guides = read_gz("guide_residuals.csv.gz"; select=["mutant", "bio_rep", "Σ", "Δ"])
bins = read_gz("trend_bins.csv.gz")
curve = read_gz("trend_curve.csv.gz"; select=["mutant", "bio_rep", "Σ", "Δ", "sd"])

# Hex binning on a lattice shared by all contexts. u = x / HEX_DX, v = y / HEX_DY; two interleaved
# rectangular lattices (spacing 1 x √3) are offset by (1/2, √3/2) and each guide goes to the nearer centre.
function hex_centre(x, y)
    u, v = x / HEX_DX, y / HEX_DY
    c1 = (round(u), round(v / √3) * √3)
    c2 = (round(u - 0.5) + 0.5, (round(v / √3 - 0.5) + 0.5) * √3)
    d1 = (u - c1[1])^2 + (v - c1[2])^2
    d2 = (u - c2[1])^2 + (v - c2[2])^2
    c = d1 <= d2 ? c1 : c2
    return (c[1] * HEX_DX, c[2] * HEX_DY)
end

points = DataFrame[]
for g in groupby(guides, [:mutant, :bio_rep])
    cells = hex_centre.(g.Σ ./ 2, g.Δ)
    counts = combine(groupby(DataFrame(x=first.(cells), y=last.(cells)), [:x, :y]), nrow => :n)
    push!(points, DataFrame(layer="hex", mutant=g.mutant[1], bio_rep=g.bio_rep[1],
        x=counts.x, y=counts.y, n=counts.n, sd=missing))
end

ma(df, layer, n, sd) = DataFrame(layer=layer, mutant=df.mutant, bio_rep=df.bio_rep, x=df.Σ ./ 2, y=df.Δ, n=n, sd=sd)
result = vcat(reduce(vcat, points), ma(bins, "bin", bins.n, missing), ma(curve, "curve", missing, curve.sd))

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
