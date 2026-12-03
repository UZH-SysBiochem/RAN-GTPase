"""
    compute.jl — per-bin copy-number fits of the GI score T on arm dosage (copynumber_fits).

Rebuilds the gene × clone table of `run/gi/copynumber.jl` (T from `results/gi/escape_residual_batchcorr_ctxnull`,
arm dosage, expression call, WT growth effect e_WT) and keeps the rows used by `cn_correct`
(expressed, finite T, e_WT and dosage). Per facet, at most N_POINTS rows are drawn uniformly at random
(seed 1) for plotting. The per-bin least-squares line `T = intercept + slope · dosage`
is evaluated at the min and max dosage of the bin.
Writes `plot/gi/supplemental/copynumber_fits/data.csv`
(columns: layer, e_bin, x, y, n, slope); `e_bin` is "all" (pooled, points only) or 1–5 (`e_WT` bin, see `E_EDGES`
in `src/copynumber.jl`); layer is `point` (subsampled gene × clone row: x = dosage, y = T; n = rows in the facet) or `line`
(fit end point; n = rows in the bin).
"""

include(joinpath(@__DIR__, "..", "..", "..", "..", "..", "src", "CrisprGI.jl"))
using .CrisprGI
using CSV, DataFrames, Statistics, CodecZlib, Random

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const SCORES_DIR = joinpath(ROOT, "results", "gi", "escape_residual_batchcorr_ctxnull")
const GROWTH_PATH = joinpath(ROOT, "results", "growth", "escape", "growth_results.csv.gz")
const COPY_NUMBER_PATH = joinpath(ROOT, "data", "copy_number", "gene_copy_number_per_clone.csv.gz")
const EXPRESSION_CALLS_PATH = joinpath(ROOT, "data", "copy_number", "expression_calls_per_clone.csv.gz")
const GENE_ANNOT_PATH = joinpath(ROOT, "data", "annotation", "dolcetto_gene_annotation_short.csv")
const OUT_PATH = joinpath(ROOT, "plot", "gi", "supplemental", "copynumber_fits", "data.csv")
const N_POINTS = 3000
const rng = MersenneTwister(1)

read_gz(path; kw...) = CSV.read(GzipDecompressorStream(open(path)), DataFrame; kw...)

# Same joins as run/gi/copynumber.jl
gene_annot = CSV.read(GENE_ANNOT_PATH, DataFrame; select=["sequence", "gene_symbol"])
offtarget = load_offtarget_sequences()
growth = filter(r -> r.mutant == "WT" && !(r.sequence in offtarget), read_gz(GROWTH_PATH))
e_wt = combine(groupby(innerjoin(growth, gene_annot; on=:sequence), :gene_symbol), :e_mean => mean => :e_WT)
rename!(e_wt, :gene_symbol => :gene)

dosage = unique(read_gz(COPY_NUMBER_PATH; missingstring="NA")[:, [:gene_name, :clone_id, :arm_dosage]], [:gene_name, :clone_id])
rename!(dosage, :gene_name => :gene)
calls = stack(select(read_gz(EXPRESSION_CALLS_PATH), Not(:gene)), Not(:gene_name); variable_name=:clone_id, value_name=:call)
expressed = unique(DataFrame(gene=calls.gene_name, clone_id=String.(calls.clone_id), expressed=calls.call .== "on"), [:gene, :clone_id])

scores = filter(:mutant => !=("WT"), read_gz(joinpath(SCORES_DIR, "gene_scores.csv.gz"); select=["gene", "T", "mutant", "bio_rep"]))
scores.clone_id = ["$(m)_b$(b)" for (m, b) in zip(scores.mutant, scores.bio_rep)]
joined = leftjoin(leftjoin(leftjoin(scores, e_wt; on=:gene), dosage; on=[:gene, :clone_id]), expressed; on=[:gene, :clone_id])
joined.expressed = coalesce.(joined.expressed, false)
used = filter(r -> r.expressed && isfinite(r.T) && !ismissing(r.e_WT) && !ismissing(r.arm_dosage), joined)
used.e_bin = e_bin.(used.e_WT)

# Uniform random subsample (fixed seed) of at most N_POINTS rows per facet; jitter is added in plot.R.
function sample_points(label, df)
    keep = sort(randperm(rng, nrow(df))[1:min(N_POINTS, nrow(df))])
    return DataFrame(layer="point", e_bin=label, x=df.arm_dosage[keep], y=df.T[keep], n=nrow(df), slope=missing)
end

"Least-squares line of T on arm dosage for one bin, evaluated at the bin's minimum and maximum dosage."
function fit_line(label, df)
    x, y = df.arm_dosage, df.T
    slope = sum((x .- mean(x)) .* (y .- mean(y))) / sum(abs2, x .- mean(x))
    intercept = mean(y) - slope * mean(x)
    xs = collect(extrema(x))
    return DataFrame(layer="line", e_bin=label, x=xs, n=nrow(df), y=intercept .+ slope .* xs, slope=slope)
end

parts = [sample_points("all", used)]
for b in 1:length(E_EDGES)+1
    sub = filter(:e_bin => ==(b), used)
    push!(parts, sample_points(string(b), sub), fit_line(string(b), sub))
end
result = reduce(vcat, parts)

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
