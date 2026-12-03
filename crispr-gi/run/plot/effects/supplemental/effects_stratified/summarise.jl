"""
    summarise.jl — effects_stratified data: binned histograms of effect means by gene class.

Reads `results/growth/<name>/growth_results.csv.gz` for the growth model (`escape`), no escape (`noescape`)
and late lfc (`naive_lfc_final1`) and bins the finite `e_mean` values of guides of each gene class —
`all` (every guide), `essential` (annotation `type == core_essential`) and `silent` (target gene
`tier == silent` in `xp_annot_tpm.csv`) — into shared bins, pooled over the (mutant, bio_rep) lines of
each group: `control` (WT, R76R) and the low / medium / high escaper groups
(`pesc_group` of `plot/_common/pesc_groups.csv`, controls excluded from `low`).
Writes `plot/effects/supplemental/effects_stratified/data.csv` (columns: model, gene_class, pesc_group, bin_lo, bin_hi, count).
"""

using CSV, DataFrames

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const GROWTH_DIR = joinpath(ROOT, "results", "growth")
const OUT_PATH = joinpath(ROOT, "plot", "effects", "supplemental", "effects_stratified", "data.csv")

const MODELS = ["escape", "noescape", "naive_lfc_final1"]
const GENE_CLASSES = ["all", "essential", "silent"]
const PESC_GROUPS = ["control", "low", "medium", "high"]
const CONTROL_MUTANTS = ["WT", "R76R"]
const GENE_TYPES = ["core_essential"]
const NON_EXPRESSED_TIERS = ["silent"] # expression tiers of the `silent` gene class
const N_BINS = 200
const TRIM_QUANTILE = 0.001 # bin range covers the central 1 - 2*TRIM_QUANTILE of every model, class and group

type_annot = CSV.read(joinpath(ROOT, "data", "annotation", "essentiality_type_annotation.csv"), DataFrame;
    select=["sequence", "type"])
filter!(r -> r.type in GENE_TYPES, type_annot)
essential = Set(type_annot.sequence)

gene_annot = CSV.read(joinpath(ROOT, "data", "annotation", "dolcetto_gene_annotation_short.csv"), DataFrame;
    select=["sequence", "gene_symbol"])
expr_annot = CSV.read(joinpath(ROOT, "data", "annotation", "xp_annot_tpm.csv"), DataFrame;
    select=["gene_symbol", "tier"])
nx_genes = Set(expr_annot.gene_symbol[in.(expr_annot.tier, Ref(NON_EXPRESSED_TIERS))])
silent = Set(gene_annot.sequence[in.(gene_annot.gene_symbol, Ref(nx_genes))])

pesc = CSV.read(joinpath(ROOT, "plot", "_common", "pesc_groups.csv"), DataFrame)
group_lines = Dict(g => Set((r.mutant, parse(Int, replace(r.bio_rep, "b" => "")))
                            for r in eachrow(pesc) if r.pesc_group == g && !(r.mutant in CONTROL_MUTANTS))
                   for g in PESC_GROUPS if g != "control")

in_class(seq, c) = c == "all" || (c == "essential" ? seq in essential : seq in silent)

"Finite `e_mean` values of one model, per gene class and escaper group."
function load_values(model)
    df = CSV.read(joinpath(GROWTH_DIR, model, "growth_results.csv.gz"), DataFrame;
        select=["mutant", "bio_rep", "sequence", "e_mean"])
    filter!(r -> isfinite(r.e_mean), df)
    in_group(r, g) = g == "control" ? r.mutant in CONTROL_MUTANTS : (r.mutant, r.bio_rep) in group_lines[g]
    return Dict((c, g) => Float64.([r.e_mean for r in eachrow(df) if in_class(r.sequence, c) && in_group(r, g)])
                for c in GENE_CLASSES, g in PESC_GROUPS)
end

quantile_sorted(x, q) = x[clamp(round(Int, q * length(x)), 1, length(x))]

values = Dict(m => load_values(m) for m in MODELS)
sorted = [sort(values[m][(c, g)]) for m in MODELS for c in GENE_CLASSES for g in PESC_GROUPS]
lo = minimum(quantile_sorted(x, TRIM_QUANTILE) for x in sorted)
hi = maximum(quantile_sorted(x, 1 - TRIM_QUANTILE) for x in sorted)
edges = range(lo, hi; length=N_BINS + 1)
width = step(edges)

result = DataFrame(model=String[], gene_class=String[], pesc_group=String[], bin_lo=Float64[], bin_hi=Float64[], count=Int[])
for m in MODELS, c in GENE_CLASSES, g in PESC_GROUPS
    counts = zeros(Int, N_BINS)
    for v in values[m][(c, g)]
        (v < lo || v > hi) && continue # values beyond the range are dropped
        counts[min(floor(Int, (v - lo) / width) + 1, N_BINS)] += 1
    end
    for i in 1:N_BINS
        push!(result, (m, c, g, edges[i], edges[i+1], counts[i]))
    end
    println(m, " / ", c, " / ", g, ": n = ", length(values[m][(c, g)]), ", binned = ", sum(counts))
end

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
