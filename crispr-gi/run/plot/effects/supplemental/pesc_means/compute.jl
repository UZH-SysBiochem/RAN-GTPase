"""
    compute.jl — pesc_means data: posterior means of p_esc of the escape model per (mutant, bio_rep).

Bins the per-trajectory posterior means `p_esc_mean` of `results/growth/escape/growth_results.csv.gz`
(see `run/growth/fit.jl`) into shared bins on [0, 1], separately for trajectories without a clear growth effect
(`population` = "e > -0.1", i.e. `e_mean ≥ E_CUT`) and with one (`population` = "e < -0.1", i.e. `e_mean < E_CUT`).
The R script derives the densities from the counts.

Writes `plot/effects/supplemental/pesc_means/data.csv` (columns: mutant, bio_rep, population, bin_lo, bin_hi, count),
with bio_rep as "b1", "b2", ... as in the flow data.
"""

using CSV, DataFrames

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const IN_PATH = joinpath(ROOT, "results", "growth", "escape", "growth_results.csv.gz")
const OUT_PATH = joinpath(ROOT, "plot", "effects", "supplemental", "pesc_means", "data.csv")
const E_CUT = -0.1
const N_BINS = 1000

df = CSV.read(IN_PATH, DataFrame; select=["mutant", "bio_rep", "e_mean", "p_esc_mean"])
filter!(r -> isfinite(r.p_esc_mean) && isfinite(r.e_mean), df)

edges = range(0, 1; length=N_BINS + 1)
"Counts of the values `p` in each of the `N_BINS` bins of `edges` (out-of-range values clamped to the end bins)."
function bin_counts(p)
    counts = zeros(Int, N_BINS)
    for x in p
        counts[clamp(searchsortedlast(edges, x), 1, N_BINS)] += 1
    end
    return counts
end

populations = ["e > $E_CUT" => (e -> e ≥ E_CUT), "e < $E_CUT" => (e -> e < E_CUT)]
rows = [DataFrame(mutant=first(g.mutant), bio_rep="b$(first(g.bio_rep))", population=name,
        bin_lo=edges[1:end-1], bin_hi=edges[2:end], count=bin_counts(g.p_esc_mean[keep.(g.e_mean)]))
        for g in groupby(df, [:mutant, :bio_rep]) for (name, keep) in populations]
result = reduce(vcat, rows)

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
