"""
    summarise.jl — effects_essential_ridge data: binned histograms of effect means of core essential genes.

Reads `results/growth/<name>/growth_results.csv.gz` for the growth model (`escape`) and late lfc (`naive_lfc_final1`)
and bins the finite `e_mean` values of guides targeting core essential genes (annotation `type`) into
shared bins, pooled over the (mutant, bio_rep) lines of each group: `control` (WT, R76R) and the low / medium / high escaper groups
(`pesc_group` of `plot/_common/pesc_groups.csv`, controls excluded from `low`).
Writes `plot/effects/main/effects_essential_ridge/data.csv` (columns: model, pesc_group, bin_lo, bin_hi, count).
"""

using CSV, DataFrames

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const GROWTH_DIR = joinpath(ROOT, "results", "growth")
const OUT_PATH = joinpath(ROOT, "plot", "effects", "main", "effects_essential_ridge", "data.csv")

const MODELS = ["escape", "naive_lfc_final1"]
const PESC_GROUPS = ["control", "low", "medium", "high"]
const CONTROL_MUTANTS = ["WT", "R76R"]
const GENE_TYPES = ["core_essential"]
const N_BINS = 200
const TRIM_QUANTILE = 0.001 # bin range covers the central 1 - 2*TRIM_QUANTILE of every model and group

type_annot = CSV.read(joinpath(ROOT, "data", "annotation", "essentiality_type_annotation.csv"), DataFrame;
    select=["sequence", "type"])
filter!(r -> r.type in GENE_TYPES, type_annot)
essential = Set(type_annot.sequence)

pesc = CSV.read(joinpath(ROOT, "plot", "_common", "pesc_groups.csv"), DataFrame)
group_lines = Dict(g => Set((r.mutant, parse(Int, replace(r.bio_rep, "b" => "")))
                            for r in eachrow(pesc) if r.pesc_group == g && !(r.mutant in CONTROL_MUTANTS))
                   for g in PESC_GROUPS if g != "control")

"Finite `e_mean` values of core essential guides of one model, per escaper group."
function load_values(model)
    df = CSV.read(joinpath(GROWTH_DIR, model, "growth_results.csv.gz"), DataFrame;
        select=["mutant", "bio_rep", "sequence", "e_mean"])
    filter!(r -> isfinite(r.e_mean) && r.sequence in essential, df)
    in_group(r, g) = g == "control" ? r.mutant in CONTROL_MUTANTS : (r.mutant, r.bio_rep) in group_lines[g]
    return Dict(g => Float64.([r.e_mean for r in eachrow(df) if in_group(r, g)]) for g in PESC_GROUPS)
end

quantile_sorted(x, q) = x[clamp(round(Int, q * length(x)), 1, length(x))]

values = Dict(m => load_values(m) for m in MODELS)
sorted = [sort(values[m][g]) for m in MODELS for g in PESC_GROUPS]
lo = minimum(quantile_sorted(x, TRIM_QUANTILE) for x in sorted)
hi = maximum(quantile_sorted(x, 1 - TRIM_QUANTILE) for x in sorted)
edges = range(lo, hi; length=N_BINS + 1)
width = step(edges)

result = DataFrame(model=String[], pesc_group=String[], bin_lo=Float64[], bin_hi=Float64[], count=Int[])
for m in MODELS, g in PESC_GROUPS
    counts = zeros(Int, N_BINS)
    for v in values[m][g]
        (v < lo || v > hi) && continue # values beyond the range are dropped
        counts[min(floor(Int, (v - lo) / width) + 1, N_BINS)] += 1
    end
    for i in 1:N_BINS
        push!(result, (m, g, edges[i], edges[i+1], counts[i]))
    end
    println(m, " / ", g, ": n = ", length(values[m][g]), ", binned = ", sum(counts))
end

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
