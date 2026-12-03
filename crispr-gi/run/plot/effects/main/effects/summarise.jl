"""
    summarise.jl — effects data: binned histograms of the growth estimates.

Reads `results/growth/<name>/growth_results.csv.gz` for each result set and writes
a shared-bin histogram of `e_mean` (non-finite values dropped) for three guide
populations (`all`, `silent`, `core_essential`; `core_essential`: `type == "core_essential"` in
`essentiality_type_annotation.csv`; `silent`: otherwise, gene `tier == "silent"` in `xp_annot_tpm.csv`)
to `plot/effects/main/effects/data.csv` (columns: group, population, bin_lo, bin_hi, count).
"""

using CSV, DataFrames

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const GROWTH_DIR = joinpath(ROOT, "results", "growth")
const OUT_PATH = joinpath(ROOT, "plot", "effects", "main", "effects", "data.csv")

const GROUPS = ["naive_lfc_final1", "naive_lfc_final2", "naive_lfc_final3", "escape", "noescape"]
const ANNOT_DIR = joinpath(ROOT, "data", "annotation")
const POPULATIONS = ["all", "silent", "core_essential"]
const VALUE = :e_mean
const N_BINS = 200
const TRIM_QUANTILE = 0.001 # bin range covers the central 1 - 2*TRIM_QUANTILE of every group and population

type_annot = CSV.read(joinpath(ANNOT_DIR, "essentiality_type_annotation.csv"), DataFrame;
    select=["sequence", "gene_symbol", "type"])
expr_annot = CSV.read(joinpath(ANNOT_DIR, "xp_annot_tpm.csv"), DataFrame; select=["gene_symbol", "tier"])
expr_annot = combine(groupby(expr_annot, :gene_symbol), :tier => first => :tier)
guide_annot = leftjoin(type_annot, expr_annot; on=:gene_symbol)
guide_annot.population = ifelse.(guide_annot.type .== "core_essential", "core_essential",
    ifelse.(coalesce.(guide_annot.tier, "") .== "silent", "silent", "other"))
guide_annot = unique(select(guide_annot, :sequence, :population), :sequence)

"Finite `VALUE`s of one result set, per population."
function load_values(name)
    df = CSV.read(joinpath(GROWTH_DIR, name, "growth_results.csv.gz"), DataFrame; select=["sequence", string(VALUE)])
    filter!(r -> isfinite(r[VALUE]), df)
    leftjoin!(df, guide_annot; on=:sequence)
    pop = coalesce.(df.population, "other")
    vals = Float64.(df[!, VALUE])
    return Dict("all" => vals, "silent" => vals[pop .== "silent"],
        "core_essential" => vals[pop .== "core_essential"])
end

quantile_sorted(x, q) = x[clamp(round(Int, q * length(x)), 1, length(x))]

values = Dict(g => load_values(g) for g in GROUPS)
sorted = [sort(values[g][pop]) for g in GROUPS for pop in POPULATIONS]
lo = minimum(quantile_sorted(x, TRIM_QUANTILE) for x in sorted)
hi = maximum(quantile_sorted(x, 1 - TRIM_QUANTILE) for x in sorted)
edges = range(lo, hi; length=N_BINS + 1)
width = step(edges)

rows = DataFrame(group=String[], population=String[], bin_lo=Float64[], bin_hi=Float64[], count=Int[])
for g in GROUPS, pop in POPULATIONS
    counts = zeros(Int, N_BINS)
    for v in values[g][pop]
        (v < lo || v > hi) && continue # values beyond the range are dropped
        counts[min(floor(Int, (v - lo) / width) + 1, N_BINS)] += 1
    end
    for i in 1:N_BINS
        push!(rows, (g, pop, edges[i], edges[i+1], counts[i]))
    end
    println(g, " / ", pop, ": n = ", length(values[g][pop]), ", binned = ", sum(counts))
end

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, rows)
println("wrote ", OUT_PATH)
