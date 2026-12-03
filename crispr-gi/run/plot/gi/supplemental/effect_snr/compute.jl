"""
    compute.jl — signal-to-noise of guide effects along the effect size.

    Reads `results/growth/{escape,noescape}/growth_results.csv.gz`. The 95% CI width of a guide effect is
    approximated as 2 * 1.96 * `e_std`, and the signal-to-noise is `abs(e_mean) / ci_width`. For each context
    (mutant, bio_rep; WT excluded) the median signal-to-noise is computed in overlapping windows of `e_mean`:
    centres every STEP from X_MIN to X_MAX, half-width HALF_WIDTH. Windows with fewer than MIN_N guides are dropped.
    Writes `plot/gi/supplemental/effect_snr/data.csv`
    (columns: model, mutant, bio_rep, x, snr, ci_lo, ci_hi, n); x is the window centre.
    ci_lo/ci_hi are the percentile bootstrap 95% CI (N_BOOT resamples of the guides in the window) of the median.
"""

using CSV, DataFrames, CodecZlib, Statistics, Random

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const MODELS = ["escape", "noescape"]
const OUT_PATH = joinpath(ROOT, "plot", "gi", "supplemental", "effect_snr", "data.csv")
const X_MIN = -0.5
const X_MAX = 0.05
const STEP = 0.01
const HALF_WIDTH = 0.05
const MIN_N = 30
const N_BOOT = 1000

# percentile bootstrap 95% CI of the median over guides
function boot_ci(v, rng)
    meds = [median(rand(rng, v, length(v))) for _ in 1:N_BOOT]
    return quantile(meds, [0.025, 0.975])
end

growth = reduce(vcat, [
    insertcols!(CSV.read(GzipDecompressorStream(open(joinpath(ROOT, "results", "growth", m, "growth_results.csv.gz"))), DataFrame;
                         select=["mutant", "bio_rep", "e_mean", "e_std"]), 1, :model => m)
    for m in MODELS])
filter!(r -> r.mutant != "WT" && isfinite(r.e_mean) && isfinite(r.e_std) && r.e_std > 0, growth)
growth.snr = abs.(growth.e_mean) ./ (2 * 1.96 .* growth.e_std)

windows = [(g, c) for g in groupby(growth, [:model, :mutant, :bio_rep]) for c in X_MIN:STEP:X_MAX]
rows = Vector{Union{Nothing,DataFrame}}(nothing, length(windows))
Threads.@threads for i in eachindex(windows)
    g, c = windows[i]
    sel = abs.(g.e_mean .- c) .<= HALF_WIDTH
    sum(sel) >= MIN_N || continue
    v = g.snr[sel]
    lo, hi = boot_ci(v, Xoshiro(i))
    rows[i] = DataFrame(model=g.model[1], mutant=g.mutant[1], bio_rep=g.bio_rep[1], x=c, snr=median(v), ci_lo=lo, ci_hi=hi, n=length(v))
end
result = reduce(vcat, filter(!isnothing, rows))
sort!(result, [:model, :mutant, :bio_rep, :x])

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
