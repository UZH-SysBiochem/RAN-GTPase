"""
    compute.jl — cohen data: Cohen's d per (model, mutant, bio_rep) context.

    d = (mean(silent) - mean(core_essential)) / s_pooled
    s_pooled = sqrt(((n1 - 1) s1² + (n2 - 1) s2²) / (n1 + n2 - 2))

computed on the guide effect `e_mean` (non-finite values dropped). Guide populations
are defined by annotation
(`core_essential`: `type == "core_essential"` in `essentiality_type_annotation.csv`; `silent`: otherwise, gene
`tier == "silent"` in `xp_annot_tpm.csv`). Writes `plot/effects/supplemental/cohen/data.csv`
(columns: model, mutant, bio_rep, n_silent, n_essential, mean_silent, mean_essential,
sd_silent, sd_essential, sd_pooled, cohen_d).
"""

using CSV, DataFrames, Statistics

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const GROWTH_DIR = joinpath(ROOT, "results", "growth")
const ANNOT_DIR = joinpath(ROOT, "data", "annotation")
const OUT_PATH = joinpath(ROOT, "plot", "effects", "supplemental", "cohen", "data.csv")

const MODELS = ["naive_lfc_final1", "naive_lfc_final2", "naive_lfc_final3", "escape", "noescape"]
const VALUE = :e_mean

type_annot = CSV.read(joinpath(ANNOT_DIR, "essentiality_type_annotation.csv"), DataFrame;
    select=["sequence", "gene_symbol", "type"])
expr_annot = CSV.read(joinpath(ANNOT_DIR, "xp_annot_tpm.csv"), DataFrame; select=["gene_symbol", "tier"])
expr_annot = combine(groupby(expr_annot, :gene_symbol), :tier => first => :tier)
guide_annot = leftjoin(type_annot, expr_annot; on=:gene_symbol)
guide_annot.population = ifelse.(guide_annot.type .== "core_essential", "core_essential",
    ifelse.(coalesce.(guide_annot.tier, "") .== "silent", "silent", "other"))
guide_annot = unique(select(guide_annot, :sequence, :population), :sequence)

"Cohen's d summary per (mutant, bio_rep) context for one model."
function cohen_rows(model)
    df = CSV.read(joinpath(GROWTH_DIR, model, "growth_results.csv.gz"), DataFrame;
        select=["mutant", "bio_rep", "sequence", string(VALUE)])
    filter!(r -> isfinite(r[VALUE]), df)
    leftjoin!(df, guide_annot; on=:sequence)
    df = df[.!ismissing.(df.population), :]
    out = combine(groupby(df, [:mutant, :bio_rep])) do g
        s = g[g.population .== "silent", VALUE]
        e = g[g.population .== "core_essential", VALUE]
        (; n_silent=length(s), n_essential=length(e),
            mean_silent=mean(s), mean_essential=mean(e), sd_silent=std(s), sd_essential=std(e))
    end
    out.sd_pooled = @. sqrt(((out.n_silent - 1) * out.sd_silent^2 + (out.n_essential - 1) * out.sd_essential^2) /
                            (out.n_silent + out.n_essential - 2))
    out.cohen_d = (out.mean_silent .- out.mean_essential) ./ out.sd_pooled
    insertcols!(out, 1, :model => model)
    return out
end

result = reduce(vcat, cohen_rows(m) for m in MODELS)
mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
