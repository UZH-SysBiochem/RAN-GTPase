"""
    compute.jl — sum of absolute GI T-scores of RAN PPI genes among the hits vs number of hits.

    Reads the copy-number corrected `gene_scores.csv.gz` of `results/gi/escape_residual_batchcorr_ctxnull` (`T_adj` is used as T). For each context (mutant, bio_rep;
    WT excluded) the universe (non-control Dolcetto genes with a non-missing `Ep` in the context) is ranked by `Ep`; the
    hits for n = STEP, 2*STEP, ... up to MAX_FRAC of the universe are the n genes with the smallest `Ep`
    (`threshold` = the largest `Ep` among them). Gene sets are the `shell` groups of
    `data/network/RAN_network_nodes.tsv` plus their union ("all"). `sum_abs_T` = Σ |T| over the hits that belong to the
    set (k of them). `median_abs_T` = median |T| over the whole universe of the context, and `sum_abs_T_norm` =
    `sum_abs_T * ref_median_abs_T / median_abs_T`, which compensates for the overall |T| scale differing between
    contexts while keeping the R76R scale: `ref_median_abs_T` is the mean of `median_abs_T` over the R76R contexts.
    Writes `plot/gi/supplemental/ran_ppi_hits/data.csv`
    (columns: mutant, bio_rep, geneset, threshold, n_hits, k, sum_abs_T, median_abs_T, ref_median_abs_T, sum_abs_T_norm).
"""

using CSV, DataFrames, CodecZlib, Statistics

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const RESULTS = joinpath(ROOT, "results", "gi", "escape_residual_batchcorr_ctxnull")
const OUT_PATH = joinpath(ROOT, "plot", "gi", "supplemental", "ran_ppi_hits", "data.csv")
const STEP = 10
const MAX_FRAC = 1.0

annotation = CSV.read(joinpath(ROOT, "data", "annotation", "dolcetto_gene_annotation_short.csv"), DataFrame)
universe = Set(annotation.gene_symbol[annotation.is_control.==false])
nodes = CSV.read(joinpath(ROOT, "data", "network", "RAN_network_nodes.tsv"), DataFrame)
genesets = Dict("shell1" => Set(nodes.gene[nodes.shell.==1]), "shell2" => Set(nodes.gene[nodes.shell.==2]),
    "all" => Set(nodes.gene[nodes.shell.∈Ref([1, 2])]))

scores = CSV.read(GzipDecompressorStream(open(joinpath(RESULTS, "gene_scores.csv.gz"))), DataFrame;
    select=["gene", "T_adj", "Ep", "mutant", "bio_rep"])
filter!(r -> r.mutant != "WT" && !ismissing(r.Ep) && r.gene in universe, scores)

ref_median_abs_T = mean(median(abs.(g.T_adj)) for g in groupby(filter(r -> r.mutant == "R76R", scores), [:mutant, :bio_rep]))

rows = NamedTuple[]
for g in groupby(scores, [:mutant, :bio_rep]), (name, set) in genesets
    ranked = sort(g, :Ep)
    inset = in(set).(ranked.gene)
    cum_k = cumsum(inset)
    cum_abs_T = cumsum(abs.(ranked.T_adj) .* inset)
    median_abs_T = median(abs.(ranked.T_adj))
    for n in STEP:STEP:floor(Int, MAX_FRAC * nrow(ranked))
        push!(rows, (; mutant=g.mutant[1], bio_rep=g.bio_rep[1], geneset=name, threshold=ranked.Ep[n], n_hits=n,
            k=cum_k[n], sum_abs_T=cum_abs_T[n], median_abs_T, ref_median_abs_T,
            sum_abs_T_norm=cum_abs_T[n] * ref_median_abs_T / median_abs_T))
    end
end
result = DataFrame(rows)

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
