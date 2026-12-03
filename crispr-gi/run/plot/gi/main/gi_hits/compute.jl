"""
    compute.jl — number of GI hits per context after an effect-based gene filter.

    Hits: genes of `results/gi/escape_residual_batchcorr_ctxnull/gene_scores.csv.gz` with `Ep < EP_MAX` and
    `|T_adj| > T_MIN` (copy-number corrected GI score) in a context (mutant, bio_rep; WT excluded, its GI scores are not meaningful). Only non-control
    Dolcetto genes are considered.
    Effect filter (global, per gene): the guide effect `e_mean` (`results/growth/escape`) is averaged over the guides
    of a gene in each context (mutant, bio_rep). A gene is kept if its mean effect has |e| > E_MIN in (a) WT
    (any bio_rep), or (b) |e| > E_MIN_MUT in at least MIN_MUT non-WT (mutant, bio_rep) contexts, all with the same sign.
    Prints how many genes are kept/excluded, the fraction of silent genes excluded, and how many kept genes are not expressed.
    Writes `plot/gi/main/gi_hits/data.csv` (columns: mutant, bio_rep, n_hits_all, n_hits).
"""

using CSV, DataFrames, CodecZlib, Statistics
include(joinpath(@__DIR__, "..", "..", "..", "..", "..", "src", "CrisprGI.jl"))
using .CrisprGI: informative_genes

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const RESULTS = joinpath(ROOT, "results", "gi", "escape_residual_batchcorr_ctxnull")
const GROWTH = joinpath(ROOT, "results", "growth", "escape", "growth_results.csv.gz")
const ANNOT_DIR = joinpath(ROOT, "data", "annotation")
const OUT_PATH = joinpath(ROOT, "plot", "gi", "main", "gi_hits", "data.csv")

const EP_MAX = 0.1
const T_MIN = 0.03
const E_MIN = 0.03
const E_MIN_MUT = 0.06
const MIN_MUT = 2

annotation = CSV.read(joinpath(ANNOT_DIR, "dolcetto_gene_annotation_short.csv"), DataFrame;
    select=["sequence", "gene_symbol", "is_control"])
filter!(r -> r.is_control == false, annotation)
universe = Set(annotation.gene_symbol)

# gene effect filter
growth = CSV.read(GzipDecompressorStream(open(GROWTH)), DataFrame; select=["mutant", "bio_rep", "sequence", "e_mean"])
keep = informative_genes(growth, annotation; e_min=E_MIN, e_min_mut=E_MIN_MUT, min_mut=MIN_MUT)
wt_genes = informative_genes(growth, annotation; e_min=E_MIN, e_min_mut=Inf)
mut_genes = informative_genes(growth, annotation; e_min=Inf, e_min_mut=E_MIN_MUT, min_mut=MIN_MUT)

expr = CSV.read(joinpath(ANNOT_DIR, "xp_annot_tpm.csv"), DataFrame; select=["gene_symbol", "tier"])
tier = Dict(zip(expr.gene_symbol, expr.tier))
n_kept = length(keep)
println("genes: $(length(universe)); kept $n_kept (WT: $(length(wt_genes)), mutants: $(length(mut_genes)), ",
    "both: $(length(intersect(wt_genes, mut_genes)))); excluded $(length(universe) - n_kept)")
silent = Set(g for g in universe if get(tier, g, "") == "silent")
println("silent genes excluded: $(length(setdiff(silent, keep))) of $(length(silent)) ",
    "($(round(100 * length(setdiff(silent, keep)) / length(silent); digits=1))%)")
noxp = Set(g for g in universe if get(tier, g, "") in ("not_expressed", "silent"))
println("not_expressed + silent genes kept: $(length(intersect(noxp, keep))) of $(length(noxp))")

# hits
scores = CSV.read(GzipDecompressorStream(open(joinpath(RESULTS, "gene_scores.csv.gz"))), DataFrame;
    select=["gene", "T_adj", "Ep", "mutant", "bio_rep"])
filter!(r -> r.mutant != "WT" && !ismissing(r.Ep) && !ismissing(r.T_adj) && r.gene in universe, scores)
hits = filter(r -> r.Ep < EP_MAX && abs(r.T_adj) > T_MIN, scores)
result = combine(groupby(hits, [:mutant, :bio_rep]),
    nrow => :n_hits_all, :gene => (g -> count(in(keep), g)) => :n_hits)

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
