"""
    compute.jl — GI T-scores of all RAN PPI genes, per context.

    Reads the copy-number corrected `gene_scores.csv.gz` of `results/gi/escape_residual_batchcorr_ctxnull` (`T_adj` is used as T)
    and keeps genes in shells 1 and 2 of `data/network/RAN_network_nodes.tsv`
    with a non-missing `Ep` in each context (mutant, bio_rep; WT excluded).
    Writes `plot/gi/supplemental/ran_ppi_scores/data.csv` (columns: mutant, bio_rep, gene, T).
"""

using CSV, DataFrames, CodecZlib

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const RESULTS = joinpath(ROOT, "results", "gi", "escape_residual_batchcorr_ctxnull")
const OUT_PATH = joinpath(ROOT, "plot", "gi", "supplemental", "ran_ppi_scores", "data.csv")

nodes = CSV.read(joinpath(ROOT, "data", "network", "RAN_network_nodes.tsv"), DataFrame)
ran_ppi = Set(nodes.gene[nodes.shell .∈ Ref([1, 2])])
println("RAN PPI genes: $(length(ran_ppi))")

scores = CSV.read(GzipDecompressorStream(open(joinpath(RESULTS, "gene_scores.csv.gz"))), DataFrame;
    select=["gene", "T_adj", "Ep", "mutant", "bio_rep"])
filter!(r -> r.mutant != "WT" && !ismissing(r.Ep) && r.gene in ran_ppi, scores)

result = select(scores, :mutant, :bio_rep, :gene, :T_adj => :T)

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
