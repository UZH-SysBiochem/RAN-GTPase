"""
    compute.jl — GI T-scores of all "informative" genes, per context.

    Reads the copy-number corrected `gene_scores.csv.gz` of `results/gi/escape_residual_batchcorr_ctxnull` (`T_adj` is used as T)
    and keeps genes labelled "informative" in `results/growth/escape/annotation_genes.csv`
    with a non-missing `Ep` in each context (mutant, bio_rep; WT excluded).
    Writes `plot/gi/supplemental/informative_scores/data.csv` (columns: mutant, bio_rep, gene, T).
"""

using CSV, DataFrames, CodecZlib

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const RESULTS = joinpath(ROOT, "results", "gi", "escape_residual_batchcorr_ctxnull")
const OUT_PATH = joinpath(ROOT, "plot", "gi", "supplemental", "informative_scores", "data.csv")

ann = CSV.read(joinpath(ROOT, "results", "growth", "escape", "annotation_genes.csv"), DataFrame)
informative = Set(ann.gene_symbol[ann.label .== "informative"])
println("informative genes: $(length(informative))")

scores = CSV.read(GzipDecompressorStream(open(joinpath(RESULTS, "gene_scores.csv.gz"))), DataFrame;
    select=["gene", "T_adj", "Ep", "mutant", "bio_rep"])
filter!(r -> r.mutant != "WT" && !ismissing(r.Ep) && r.gene in informative, scores)

result = select(scores, :mutant, :bio_rep, :gene, :T_adj => :T)

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
