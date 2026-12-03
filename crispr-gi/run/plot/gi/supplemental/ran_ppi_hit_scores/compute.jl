"""
    compute.jl — cumulative absolute GI T-scores versus RAN PPI hit counts.

    For each non-WT context, rank non-control RAN PPI genes (network shells 1 and 2)
    with non-missing Ep by Ep. At each distinct Ep threshold, count all genes at or
    below the threshold and sum their absolute copy-number-corrected T_adj scores.
    Writes `plot/gi/supplemental/ran_ppi_hit_scores/data.csv`
    (columns: mutant, bio_rep, threshold, n_hits, sum_abs_T).
"""

using CSV, DataFrames, CodecZlib

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const RESULTS = joinpath(ROOT, "results", "gi", "escape_residual_batchcorr_ctxnull")
const OUT_PATH = joinpath(ROOT, "plot", "gi", "supplemental", "ran_ppi_hit_scores", "data.csv")

annotation = CSV.read(joinpath(ROOT, "data", "annotation", "dolcetto_gene_annotation_short.csv"), DataFrame)
universe = Set(annotation.gene_symbol[annotation.is_control .== false])
nodes = CSV.read(joinpath(ROOT, "data", "network", "RAN_network_nodes.tsv"), DataFrame)
ran_ppi = Set(nodes.gene[nodes.shell .∈ Ref([1, 2])])

scores = CSV.read(GzipDecompressorStream(open(joinpath(RESULTS, "gene_scores.csv.gz"))), DataFrame;
    select=["gene", "T_adj", "Ep", "mutant", "bio_rep"])
filter!(r -> r.mutant != "WT" && !ismissing(r.Ep) && r.gene in universe && r.gene in ran_ppi, scores)
all(r -> !ismissing(r.T_adj) && isfinite(r.T_adj) && isfinite(r.Ep), eachrow(scores)) ||
    error("RAN PPI scores contain missing or non-finite T_adj or Ep")

thresholds = combine(groupby(scores, [:mutant, :bio_rep, :Ep]),
    :gene => length => :n_at_threshold,
    :T_adj => (x -> sum(abs, x)) => :sum_at_threshold)
sort!(thresholds, [:mutant, :bio_rep, :Ep])
result = transform(groupby(thresholds, [:mutant, :bio_rep]),
    :n_at_threshold => cumsum => :n_hits,
    :sum_at_threshold => cumsum => :sum_abs_T)
select!(result, :mutant, :bio_rep, :Ep => :threshold, :n_hits, :sum_abs_T)

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
