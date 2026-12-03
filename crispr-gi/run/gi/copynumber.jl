"""
    copynumber.jl — copy-number (arm dosage) correction of the GI scores.

Reads the GI `gene_scores.csv.gz` of one result directory, joins each gene × clone with its arm
dosage, its expression call and its WT growth effect `e_WT`, and writes `T_adj = T − slope_bin ·
arm_dosage` (see `cn_correct` in `src/copynumber.jl`). Only `T` is adjusted; `Ep` is unchanged.
All rows are kept; rows that are not expressed or lack a dosage or `e_WT` have `T_adj = T`.

Writes to the scores directory (re-runnable; previously appended columns are dropped on read):
- `gene_scores.csv.gz`: overwritten in place with `T_correction` (the amount subtracted from `T`) and `T_adj` appended
- `copynumber_slopes.csv`: slope of `T` on dosage per `e_WT` bin
"""

include(joinpath(@__DIR__, "..", "..", "src", "CrisprGI.jl"))
using .CrisprGI
using DataFrames, CSV, Statistics
using CodecZlib: GzipDecompressorStream, GzipCompressorStream

# ── Paths ─────────────────────────────────────────────────────────────
const SCORES_DIR = joinpath(@__DIR__, "..", "..", "results", "gi", "escape_residual_batchcorr_ctxnull")
const GROWTH_PATH = joinpath(@__DIR__, "..", "..", "results", "growth", "escape", "growth_results.csv.gz")
const COPY_NUMBER_PATH = joinpath(@__DIR__, "..", "..", "data", "copy_number", "gene_copy_number_per_clone.csv.gz")
const EXPRESSION_CALLS_PATH = joinpath(@__DIR__, "..", "..", "data", "copy_number", "expression_calls_per_clone.csv.gz")
const GENE_ANNOT_PATH = joinpath(@__DIR__, "..", "..", "data", "annotation", "dolcetto_gene_annotation_short.csv")

# ── SETTINGS ──────────────────────────────────────────────────────────
# GI hit definition used for the before/after comparison.
const EP_CUT = 0.15
const T_CUT = 0.02

read_gz(path; kwargs...) = CSV.read(GzipDecompressorStream(open(path)), DataFrame; kwargs...)

# ── WT growth effect per gene: mean e over its guides in WT (off-target guides excluded) ──
gene_annot = CSV.read(GENE_ANNOT_PATH, DataFrame; select=["sequence", "gene_symbol"])
offtarget = load_offtarget_sequences()
growth = filter(r -> r.mutant == "WT" && !(r.sequence in offtarget), read_gz(GROWTH_PATH))
e_wt = combine(groupby(innerjoin(growth, gene_annot; on=:sequence), :gene_symbol), :e_mean => mean => :e_WT)
rename!(e_wt, :gene_symbol => :gene)

# ── Arm dosage and expression call per gene × clone (matched on gene symbol) ──
dosage = unique(read_gz(COPY_NUMBER_PATH; missingstring="NA")[:, [:gene_name, :clone_id, :arm_dosage]], [:gene_name, :clone_id])
rename!(dosage, :gene_name => :gene)
calls = stack(select(read_gz(EXPRESSION_CALLS_PATH), Not(:gene)), Not(:gene_name); variable_name=:clone_id, value_name=:call)
expressed = unique(DataFrame(gene=calls.gene_name, clone_id=String.(calls.clone_id), expressed=calls.call .== "on"), [:gene, :clone_id])

# ── Join onto the GI scores and correct ───────────────────────────────
const ADDED_COLS = ["T_correction", "T_adj"]
scores = filter(:mutant => !=("WT"), read_gz(joinpath(SCORES_DIR, "gene_scores.csv.gz")))
select!(scores, Not(intersect(ADDED_COLS, names(scores))))
scores.clone_id = ["$(m)_b$(b)" for (m, b) in zip(scores.mutant, scores.bio_rep)]
joined = leftjoin(leftjoin(leftjoin(scores, e_wt; on=:gene), dosage; on=[:gene, :clone_id]), expressed; on=[:gene, :clone_id])
joined.expressed = coalesce.(joined.expressed, false)
println("gene × clone rows: $(nrow(joined)); with e_WT: $(count(!ismissing, joined.e_WT)); " *
        "with dosage: $(count(!ismissing, joined.arm_dosage)); expressed: $(count(joined.expressed))")

adjusted, slopes = cn_correct(joined)
select!(adjusted, Not([:clone_id, :e_WT, :arm_dosage, :expressed, :e_bin]))
println(slopes)

hit(T, Ep) = Ep < EP_CUT && abs(T) > T_CUT
n_before = count(hit.(adjusted.T, adjusted.Ep))
n_after = count(hit.(adjusted.T_adj, adjusted.Ep))
println("hits (Ep < $EP_CUT & |T| > $T_CUT): $n_before before, $n_after after adjustment")

path = joinpath(SCORES_DIR, "gene_scores.csv.gz")
open(io -> CSV.write(io, adjusted), GzipCompressorStream, path, "w")
CSV.write(joinpath(SCORES_DIR, "copynumber_slopes.csv"), slopes)
println("wrote $path")
