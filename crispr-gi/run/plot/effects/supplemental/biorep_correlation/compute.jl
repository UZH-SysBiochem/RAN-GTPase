"""
    compute.jl — Pearson correlation of the guide effect `e_mean` between bio_reps.

    For every (model, mutant) and every pair of bio_reps, guides (matched by `sequence`)
    are paired and the Pearson correlation is computed over finite values.
    Writes `plot/effects/supplemental/biorep_correlation/data.csv`
(columns: model, mutant, bio_rep_a, bio_rep_b, n_guides, pearson_r).
"""

using CSV, DataFrames, Statistics

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const GROWTH_DIR = joinpath(ROOT, "results", "growth")
const OUT_PATH = joinpath(ROOT, "plot", "effects", "supplemental", "biorep_correlation", "data.csv")

const MODELS = ["naive_lfc_final1", "naive_lfc_final2", "naive_lfc_final3", "escape", "noescape"]
const VALUE = :e_mean

"Per mutant, Pearson correlation of `e_mean` between every pair of bio_reps for one model."
function correlation_rows(model)
    df = CSV.read(joinpath(GROWTH_DIR, model, "growth_results.csv.gz"), DataFrame;
        select=["mutant", "bio_rep", "sequence", string(VALUE)])
    filter!(r -> isfinite(r[VALUE]), df)
    rows = NamedTuple[]
    for g in groupby(df, :mutant)
        reps = sort(unique(g.bio_rep))
        for i in 1:length(reps), j in (i + 1):length(reps)
            a = select(g[g.bio_rep .== reps[i], :], :sequence, VALUE => :a)
            b = select(g[g.bio_rep .== reps[j], :], :sequence, VALUE => :b)
            p = innerjoin(a, b; on=:sequence)
            nrow(p) < 3 && continue
            push!(rows, (; model, mutant=g.mutant[1], bio_rep_a=reps[i], bio_rep_b=reps[j],
                n_guides=nrow(p), pearson_r=cor(p.a, p.b)))
        end
    end
    return DataFrame(rows)
end

result = reduce(vcat, correlation_rows(m) for m in MODELS)
mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
