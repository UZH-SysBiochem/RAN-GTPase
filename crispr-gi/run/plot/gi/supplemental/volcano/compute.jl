"""
    compute.jl — gene volcano data for every context (mutant, bio_rep).

    Reads `results/gi/escape_residual_batchcorr_ctxnull/gene_scores.csv.gz` and the essentiality annotation.
    Writes `plot/gi/supplemental/volcano/data.csv`
(columns: mutant, bio_rep, gene, x = GI score T, y = -log10 E[p] capped at Y_MAX, type = essentiality class,
n = number of guides). "other" genes with y < THIN_Y are randomly thinned to a fraction THIN_KEEP (fixed seed).
"""

using CSV, DataFrames, CodecZlib, Random

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const RESULTS = joinpath(ROOT, "results", "gi", "escape_residual_batchcorr_ctxnull")
const OUT_PATH = joinpath(ROOT, "plot", "gi", "supplemental", "volcano", "data.csv")
const Y_MAX = 20.0
const THIN_Y = 1.0     # "other" genes below this -log10 E[p] are thinned (they are hidden in the plot)
const THIN_KEEP = 0.1  # fraction of thinned genes kept

read_gz(name; kw...) = CSV.read(GzipDecompressorStream(open(joinpath(RESULTS, name))), DataFrame; kw...)

annot = CSV.read(joinpath(ROOT, "data", "annotation", "dolcetto_gene_annotation_short.csv"), DataFrame;
    select=["sequence", "gene_symbol", "is_control"])
gene_of = Dict(r.sequence => r.gene_symbol for r in eachrow(annot) if !r.is_control)
type_annot = CSV.read(joinpath(ROOT, "data", "annotation", "essentiality_type_annotation.csv"), DataFrame;
    select=["sequence", "type"])
type_by_seq = Dict(r.sequence => r.type for r in eachrow(type_annot))
gene_type = Dict{String,String}()
let votes = Dict{String,Dict{String,Int}}()
    for (seq, g) in gene_of
        haskey(type_by_seq, seq) || continue
        c = get!(votes, g, Dict{String,Int}())
        c[type_by_seq[seq]] = get(c, type_by_seq[seq], 0) + 1
    end
    for (g, c) in votes
        gene_type[g] = argmax(c)
    end
end

genes = read_gz("gene_scores.csv.gz")
result = DataFrame(mutant=genes.mutant, bio_rep=genes.bio_rep, gene=genes.gene, x=round.(genes.T; digits=4),
    y=round.(min.(-log10.(max.(genes.Ep, 1e-300)), Y_MAX); digits=3), type=get.(Ref(gene_type), genes.gene, "other"),
    n=genes.n_guides)

rng = MersenneTwister(1)
keep = [!(r.type == "other" && r.y < THIN_Y) || rand(rng) < THIN_KEEP for r in eachrow(result)]
result = result[keep, :]

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
