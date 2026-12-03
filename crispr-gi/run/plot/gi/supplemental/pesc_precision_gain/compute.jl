"""
    compute.jl — median precision gain of the guide escape probabilities along the effect e_mean.

    Reads `results/growth/escape/growth_results.csv.gz`. The precision gain is
    (prior CI width - posterior CI width) / prior CI width, where the posterior 95% CI width is approximated
    as 2 * 1.96 * `p_esc_std` and the prior width is the central 95% interval of the guide's
    Beta(`a_p`, `b_p`) prior on p_esc. 0 means the posterior has the same spread as the prior,
    1 means the interval has fully collapsed. For each context (mutant, bio_rep; WT excluded) the
    median gain is computed in overlapping windows of the effect `e_mean`: centres every STEP from
    X_MIN to X_MAX, half-width HALF_WIDTH. Windows with fewer than MIN_N guides are dropped.
    Writes `plot/gi/supplemental/pesc_precision_gain/data.csv`
    (columns: mutant, bio_rep, x, gain, ci_lo, ci_hi, n); x is the window centre.
    ci_lo/ci_hi are the percentile bootstrap 95% CI (N_BOOT resamples of the guides in the window) of the median.
"""

using CSV, DataFrames, CodecZlib, Statistics, Random
using Distributions: Beta

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const GROWTH = joinpath(ROOT, "results", "growth", "escape", "growth_results.csv.gz")
const OUT_PATH = joinpath(ROOT, "plot", "gi", "supplemental", "pesc_precision_gain", "data.csv")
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

growth = CSV.read(GzipDecompressorStream(open(GROWTH)), DataFrame; select=["mutant", "bio_rep", "e_mean", "p_esc_std", "a_p", "b_p"])
filter!(r -> r.mutant != "WT" && isfinite(r.e_mean) && isfinite(r.p_esc_std) && r.p_esc_std > 0, growth)

# 95% CI width of the Beta(a, b) prior on p_esc, cached per (a, b) pair
const PRIOR_WIDTH = Dict{Tuple{Float64,Float64},Float64}()
prior_width(a, b) = get!(PRIOR_WIDTH, (a, b)) do
    quantile(Beta(a, b), 0.975) - quantile(Beta(a, b), 0.025)
end
growth.gain = 1.0 .- (2 * 1.96 .* growth.p_esc_std) ./ prior_width.(growth.a_p, growth.b_p)

windows = [(g, c) for g in groupby(growth, [:mutant, :bio_rep]) for c in X_MIN:STEP:X_MAX]
rows = Vector{Union{Nothing,DataFrame}}(nothing, length(windows))
Threads.@threads for i in eachindex(windows)
    g, c = windows[i]
    sel = abs.(g.e_mean .- c) .<= HALF_WIDTH
    sum(sel) >= MIN_N || continue
    v = g.gain[sel]
    lo, hi = boot_ci(v, Xoshiro(i))
    rows[i] = DataFrame(mutant=g.mutant[1], bio_rep=g.bio_rep[1], x=c, gain=median(v), ci_lo=lo, ci_hi=hi, n=length(v))
end
result = reduce(vcat, filter(!isnothing, rows))
sort!(result, [:mutant, :bio_rep, :x])

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
