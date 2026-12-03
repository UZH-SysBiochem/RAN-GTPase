"""
    compute.jl — effect_means_lfc data: binned histograms of the posterior mean guide effects `e_mean`.

Reads `results/growth/naive_lfc_final1/growth_results.csv.gz` and bins the finite `e_mean` values into shared bins
per (mutant, bio_rep) for three populations: `all`, `non_expressed` (guides of genes with expression tier `silent`) and
`core_essential` (populations as in `run/plot/effects/supplemental/effects_stratified/summarise.jl`).
The R script derives the densities from the counts.

Writes `plot/effects/supplemental/effect_means_lfc/data.csv` (columns: mutant, bio_rep, population, bin_lo, bin_hi, count),
with bio_rep as "b1", "b2", ... as in the flow data.
"""

using CSV, DataFrames

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const GROWTH_DIR = joinpath(ROOT, "results", "growth")
const ANNOT_DIR = joinpath(ROOT, "data", "annotation")
const OUT_PATH = joinpath(ROOT, "plot", "effects", "supplemental", "effect_means_lfc", "data.csv")

const MODEL = "naive_lfc_final1"
const POPULATIONS = ["all", "non_expressed", "core_essential"]
const N_BINS = 150
const TRIM_QUANTILE = 0.001 # bin range covers the central 1 - 2*TRIM_QUANTILE of every ridge and population

type_annot = CSV.read(joinpath(ANNOT_DIR, "essentiality_type_annotation.csv"), DataFrame;
    select=["sequence", "gene_symbol", "type"])
expr_annot = CSV.read(joinpath(ANNOT_DIR, "xp_annot_tpm.csv"), DataFrame; select=["gene_symbol", "tier"])
expr_annot = combine(groupby(expr_annot, :gene_symbol), :tier => first => :tier)
guide_annot = leftjoin(type_annot, expr_annot; on=:gene_symbol)
guide_annot.population = ifelse.(guide_annot.type .== "core_essential", "core_essential",
    ifelse.(coalesce.(guide_annot.tier, "") .== "silent", "non_expressed", "other"))
guide_annot = unique(select(guide_annot, :sequence, :population), :sequence)

df = CSV.read(joinpath(GROWTH_DIR, MODEL, "growth_results.csv.gz"), DataFrame;
    select=["mutant", "bio_rep", "sequence", "e_mean"])
filter!(r -> isfinite(r.e_mean), df)
leftjoin!(df, guide_annot; on=:sequence)
df.population = coalesce.(df.population, "other")
df.mutant = String.(df.mutant)

# populations -> values, per (mutant, bio_rep)
by_line = Dict((g.mutant[1], g.bio_rep[1]) => Dict(
        "all" => Float64.(g.e_mean),
        "non_expressed" => Float64.(g.e_mean[g.population .== "non_expressed"]),
        "core_essential" => Float64.(g.e_mean[g.population .== "core_essential"]))
    for g in groupby(df, [:mutant, :bio_rep]))

quantile_sorted(x, q) = x[clamp(round(Int, q * length(x)), 1, length(x))]

sorted = [sort(v[pop]) for v in values(by_line) for pop in POPULATIONS if !isempty(v[pop])]
lo = minimum(quantile_sorted(x, TRIM_QUANTILE) for x in sorted)
hi = maximum(quantile_sorted(x, 1 - TRIM_QUANTILE) for x in sorted)
edges = range(lo, hi; length=N_BINS + 1)
width = step(edges)

rows = DataFrame(mutant=String[], bio_rep=String[], population=String[], bin_lo=Float64[], bin_hi=Float64[], count=Int[])
for ((m, b), v) in sort!(collect(by_line); by=first), pop in POPULATIONS
    counts = zeros(Int, N_BINS)
    for x in v[pop]
        (x < lo || x > hi) && continue # values beyond the range are dropped
        counts[min(floor(Int, (x - lo) / width) + 1, N_BINS)] += 1
    end
    for i in 1:N_BINS
        push!(rows, (m, "b$b", pop, edges[i], edges[i+1], counts[i]))
    end
end

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, rows)
println("wrote $(nrow(rows)) rows to $OUT_PATH")
