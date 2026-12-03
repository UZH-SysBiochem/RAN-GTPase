"""
    compute.jl — flow data: GFP vs CD81 scatter for R76K, guide1, bio_rep b3, day7.

Replicates the hard-cutoff escaper classification of `run/flow/fit.jl` for the single
group (mutant, gene, guide, bio_rep, day) = (R76K, CD81, first guide with guide-positive
cells, b3, day7). Cells are asinh-transformed (cofactor 150). Cells are classed as
`guide_neg` (GFP <= θ_gfp), `escaper` or `non_escaper` (GFP > θ_gfp, split by the cutoff).
A seeded subsample of cells is written for plotting; p_esc is computed on all cells.

Writes
  `plot/effects/main/flow/data.csv`        columns: gfp, gexp, population (guide_neg/escaper/non_escaper)
  `plot/effects/main/flow/thresholds.csv`  one row; columns: mutant, gene, guide, bio_rep, day,
      n_guide_neg, n_guide_pos, p_esc, theta_gfp, theta_gfp_low, theta_gfp_ref_high,
      theta_gexp_ref_low, mu_ref, sigma_ref, cutoff
"""

using CSV, DataFrames, Statistics, Random
using CodecZlib: GzipDecompressorStream

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const FLOW_PATH = joinpath(ROOT, "data", "flow", "all_samples_flow_KD.csv.gz")
const OUT_DIR = joinpath(ROOT, "plot", "effects", "main", "flow")
const OUT_PATH = joinpath(OUT_DIR, "data.csv")
const THRESH_PATH = joinpath(OUT_DIR, "thresholds.csv")

const MUTANT, GENE, GUIDE_IDX, BIO_REP, DAY = "R76K", "CD81", 1, "b3", "day7"
const BIEXP_CF = 150.0
const θ_gfp = 4.5
const θ_gfp_low = 0.5
const θ_gfp_ref_high = 2.0
const θ_gexp_ref_low = 3.0
const HARD_CUT_SD = 2.0
const N_PLOT = 4000   # plotted cells per population

biexp(x::Real) = asinh(x / BIEXP_CF)
mad(v) = 1.4826 * median(abs.(v .- median(v)))

df = open(GzipDecompressorStream, FLOW_PATH) do io
    CSV.read(io, DataFrame)
end
filter!(r -> r.mutant == MUTANT && r.gene == GENE && r.bio_rep == BIO_REP && r.day == DAY, df)
df.gfp_t = biexp.(df.GFP_guide)
df.gexp_t = biexp.(df.gene_expression)
df.guide_pos = df.gfp_t .> θ_gfp

# Same quality filters as run/flow/fit.jl
filter!(r -> (r.use_q1 || r.guide_pos) && (r.use_q2 || !r.guide_pos), df)

guide = sort(unique(df.guide[df.guide_pos]))[GUIDE_IDX]
df = df[df.guide .== guide, :]

is_ref = .!df.guide_pos .& (θ_gfp_low .< df.gfp_t .<= θ_gfp_ref_high) .& (df.gexp_t .>= θ_gexp_ref_low)
ref = Float64.(df.gexp_t[is_ref])
μ_ref = median(ref)
σ_ref = max(mad(ref), 0.01)
cutoff = μ_ref - HARD_CUT_SD * σ_ref

df.population = ifelse.(.!df.guide_pos, "guide_neg",
    ifelse.(df.gexp_t .> cutoff, "escaper", "non_escaper"))
n_pos = count(df.guide_pos)
p_esc = count(==("escaper"), df.population) / n_pos

rng = MersenneTwister(42)
sampled = combine(groupby(df, :population)) do g
    g[randperm(rng, nrow(g))[1:min(N_PLOT, nrow(g))], :]
end
result = select(sampled, :gfp_t => :gfp, :gexp_t => :gexp, :population)
thresholds = DataFrame(mutant=MUTANT, gene=GENE, guide=guide, bio_rep=BIO_REP, day=DAY,
    n_guide_neg=length(ref), n_guide_pos=n_pos, p_esc=p_esc,
    theta_gfp=θ_gfp, theta_gfp_low=θ_gfp_low, theta_gfp_ref_high=θ_gfp_ref_high,
    theta_gexp_ref_low=θ_gexp_ref_low, mu_ref=μ_ref, sigma_ref=σ_ref, cutoff=cutoff)

mkpath(OUT_DIR)
CSV.write(OUT_PATH, result)
CSV.write(THRESH_PATH, thresholds)
println("wrote $(nrow(result)) rows to $OUT_PATH (p_esc = $(round(p_esc; digits=3)), guide = $guide)")
