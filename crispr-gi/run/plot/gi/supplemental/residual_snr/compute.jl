"""
    compute.jl — signal-to-noise of escape guide residuals and gene T_adj scores along the average effect.

    Reads `results/gi/escape_residual_batchcorr_ctxnull/{guide_residuals,gene_scores}.csv.gz` and
    `data/annotation/dolcetto_gene_annotation_short.csv`. Per guide, the average effect is `Σ / 2` and the
    residual signal-to-noise is `abs(delta) / (2 * 1.96 * delta_sd)`. Per gene (mutant, bio_rep), the
    average effect is the mean of `Σ / 2` over the gene's guides and the signal-to-noise is
    `abs(T_adj) / (ci_hi - ci_lo)` (T_adj is T shifted by a constant, so the CI width is unchanged).
    For each context (mutant, bio_rep; WT excluded) the median signal-to-noise is computed in overlapping
    windows of the average effect: centres every STEP from X_MIN to X_MAX, half-width HALF_WIDTH.
    Windows with fewer than MIN_N items are dropped.
    Writes `plot/gi/supplemental/residual_snr/data.csv`
    (columns: panel, mutant, bio_rep, x, snr, ci_lo, ci_hi, n); panel is `residual` or `gene`, x is the window centre.
    ci_lo/ci_hi are the percentile bootstrap 95% CI (N_BOOT resamples of the items in the window) of the median.
"""

using CSV, DataFrames, CodecZlib, Statistics, Random

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const RES_DIR = joinpath(ROOT, "results", "gi", "escape_residual_batchcorr_ctxnull")
const ANNOT_PATH = joinpath(ROOT, "data", "annotation", "dolcetto_gene_annotation_short.csv")
const OUT_PATH = joinpath(ROOT, "plot", "gi", "supplemental", "residual_snr", "data.csv")
const X_MIN = -0.5
const X_MAX = 0.05
const STEP = 0.01
const HALF_WIDTH = 0.05
const MIN_N = 30
const N_BOOT = 1000

read_gz(name; kw...) = CSV.read(GzipDecompressorStream(open(joinpath(RES_DIR, name))), DataFrame; kw...)

# percentile bootstrap 95% CI of the median over items
function boot_ci(v, rng)
    meds = [median(rand(rng, v, length(v))) for _ in 1:N_BOOT]
    return quantile(meds, [0.025, 0.975])
end

guides = read_gz("guide_residuals.csv.gz"; select=["sequence", "mutant", "bio_rep", "Σ", "delta", "delta_sd"])
filter!(r -> r.mutant != "WT" && isfinite(r.Σ) && isfinite(r.delta) && isfinite(r.delta_sd) && r.delta_sd > 0, guides)
guides.x = guides.Σ ./ 2
guides.snr = abs.(guides.delta) ./ (2 * 1.96 .* guides.delta_sd)

annot = CSV.read(ANNOT_PATH, DataFrame; select=["sequence", "gene_symbol"])
annot = unique(annot, :sequence)
gx = innerjoin(guides, rename(annot, :gene_symbol => :gene); on=:sequence)
gx = combine(groupby(gx, [:gene, :mutant, :bio_rep]), :x => mean => :x)

genes = read_gz("gene_scores.csv.gz"; select=["gene", "mutant", "bio_rep", "ci_lo", "ci_hi", "T_adj"])
filter!(r -> r.mutant != "WT" && isfinite(r.T_adj) && isfinite(r.ci_lo) && isfinite(r.ci_hi) && r.ci_hi > r.ci_lo, genes)
genes = innerjoin(genes, gx; on=[:gene, :mutant, :bio_rep])
genes.snr = abs.(genes.T_adj) ./ (genes.ci_hi .- genes.ci_lo)

items = vcat(insertcols!(select(guides, :mutant, :bio_rep, :x, :snr), 1, :panel => "residual"),
             insertcols!(select(genes, :mutant, :bio_rep, :x, :snr), 1, :panel => "gene"))

windows = [(g, c) for g in groupby(items, [:panel, :mutant, :bio_rep]) for c in X_MIN:STEP:X_MAX]
rows = Vector{Union{Nothing,DataFrame}}(nothing, length(windows))
Threads.@threads for i in eachindex(windows)
    g, c = windows[i]
    sel = abs.(g.x .- c) .<= HALF_WIDTH
    sum(sel) >= MIN_N || continue
    v = g.snr[sel]
    lo, hi = boot_ci(v, Xoshiro(i))
    rows[i] = DataFrame(panel=g.panel[1], mutant=g.mutant[1], bio_rep=g.bio_rep[1], x=c, snr=median(v), ci_lo=lo, ci_hi=hi, n=length(v))
end
result = reduce(vcat, filter(!isnothing, rows))
sort!(result, [:panel, :mutant, :bio_rep, :x])

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
