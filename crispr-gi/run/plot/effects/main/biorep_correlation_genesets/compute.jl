"""
    compute.jl — Pearson correlation of the guide effect `e_mean` between bio_reps,
    over all guides and over guides targeting core-essential or core-fitness genes.

    For every (model, gene_set, mutant) and every pair of bio_reps, guides (matched by
    `sequence`) are paired and the Pearson correlation is computed over finite values.
    `gene_set` is `all` (every guide) or `fitness` (guides whose `type` in
    data/annotation/essentiality_type_annotation.csv is `core_essential` or `core_fitness`).
    Writes `plot/effects/main/biorep_correlation_genesets/data.csv`
(columns: model, gene_set, mutant, bio_rep_a, bio_rep_b, n_guides, pearson_r).
"""

using CSV, DataFrames, Statistics

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const GROWTH_DIR = joinpath(ROOT, "results", "growth")
const ANNOT_PATH = joinpath(ROOT, "data", "annotation", "essentiality_type_annotation.csv")
const OUT_PATH = joinpath(ROOT, "plot", "effects", "main", "biorep_correlation_genesets", "data.csv")

const MODELS = ["noescape", "naive_lfc_final1", "escape"]
const VALUE = :e_mean

annot = CSV.read(ANNOT_PATH, DataFrame; select=["sequence", "type"])
const FITNESS = Set(annot.sequence[in.(annot.type, Ref(("core_essential", "core_fitness")))])
const GENE_SETS = ["all" => nothing, "fitness" => FITNESS]

"Per mutant, Pearson correlation of `e_mean` between every pair of bio_reps for one model, restricted to the guides in `keep` (all guides if `nothing`)."
function correlation_rows(model, gene_set, keep)
    df = CSV.read(joinpath(GROWTH_DIR, model, "growth_results.csv.gz"), DataFrame;
        select=["mutant", "bio_rep", "sequence", string(VALUE)])
    filter!(r -> isfinite(r[VALUE]) && (keep === nothing || r.sequence in keep), df)
    rows = NamedTuple[]
    for g in groupby(df, :mutant)
        reps = sort(unique(g.bio_rep))
        for i in 1:length(reps), j in (i + 1):length(reps)
            a = select(g[g.bio_rep .== reps[i], :], :sequence, VALUE => :a)
            b = select(g[g.bio_rep .== reps[j], :], :sequence, VALUE => :b)
            p = innerjoin(a, b; on=:sequence)
            nrow(p) < 3 && continue
            push!(rows, (; model, gene_set, mutant=g.mutant[1], bio_rep_a=reps[i], bio_rep_b=reps[j],
                n_guides=nrow(p), pearson_r=cor(p.a, p.b)))
        end
    end
    return DataFrame(rows)
end

result = reduce(vcat, correlation_rows(m, name, keep) for m in MODELS for (name, keep) in GENE_SETS)
mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
