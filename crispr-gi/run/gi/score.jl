"""
    score.jl — score genetic interactions (GIs) from the growth fits.

Every growth variant in `GROWTH_VARIANTS` (written by `run/growth/fit.jl`) is
scored with every method in `SCORE_METHODS`. The scoring itself (trajectory
rebuilding, importance sampling, null-trend detrending, R76R null pool, entity
scoring, batch correction) is done by `prepare_gi` and `score_gi`
(`src/gi_pipeline.jl`); this script loads the inputs and writes the results.

It also writes `fpr.csv`, the false-positive rate of `Ep` among informative
genes in the null mutant (`null_fpr`, `src/fpr.jl`): the fraction of real and
of permuted informative genes below each `Ep` threshold, with columns
`bio_rep, criterion, ep_thresh, fpr_perm_mean, fpr_perm_lo, fpr_perm_hi,
fpr_genes, n_genes`.

New score formulas are added as `GIScoreMethod` subtypes (see `src/gi.jl`)
and listed in `SCORE_METHODS`.

Results go to `results/gi/<variant>_<method>[_batchcorr][_ctxnull]/`.
"""

include(joinpath(@__DIR__, "..", "..", "src", "CrisprGI.jl"))
using .CrisprGI
using DataFrames, CSV, Statistics
using CodecZlib: GzipDecompressorStream, GzipCompressorStream

# ── Paths ─────────────────────────────────────────────────────────────
const COUNTS_PATH = joinpath(@__DIR__, "..", "..", "data", "prepared", "counts.csv.gz")
const REFERENCE_PATH = joinpath(@__DIR__, "..", "..", "data", "prepared", "reference_counts.csv.gz")
const TYPE_ANNOT_PATH = joinpath(@__DIR__, "..", "..", "data", "annotation", "essentiality_type_annotation.csv")
const GENE_ANNOT_PATH = joinpath(@__DIR__, "..", "..", "data", "annotation", "dolcetto_gene_annotation_short.csv")
const WEIGHT_PATH = joinpath(@__DIR__, "..", "..", "data", "weights", "guide_weight_matrix.csv")
const SCREEN_ANNOT_PATH = joinpath(@__DIR__, "..", "..", "data", "screen", "screening_annotation_data.csv")
const GROWTH_DIR = joinpath(@__DIR__, "..", "..", "results", "growth")
const OUT_DIR = joinpath(@__DIR__, "..", "..", "results", "gi")

# ── SETTINGS ──────────────────────────────────────────────────────────
# Growth fits to score: subdirectories of `results/growth/` (e.g. "escape", "noescape").
const GROWTH_VARIANTS = ["escape", "noescape"]

# Score formulas (`GIScoreMethod` instances): `ResidualScore()`, `PolarScore()`, `PCAScore()`.
const SCORE_METHODS = [ResidualScore()]

# Midpoint batch correction of the detrended residuals (see `score_gi`'s `batch_annot`).
# Guides without a shift in every batch context are dropped. Adds suffix `_batchcorr`.
const BATCH_CORRECT = true

# Per-context null from the controls, refitted under each context's own
# p_esc prior (see `score_gi`'s `context_null`). Adds suffix `_ctxnull`.
const CONTEXT_NULL = true

# Growth fits (per guide and context) with ESS below this are excluded before scoring
# (see `score_gi`'s `ess_cutoff`); they are written to `excluded_low_ess_guides.csv.gz`.
const ESS_CUTOFF = 5.0

# Pseudo guide count for the positive Σ bins (Σ > 0) in the null-SD spline fit, so that these sparsely
# populated bins still enforce the SD upturn (see `fit_pair_sd_null`'s `pos_n`). `nothing` = off.
const SD_POS_N = 100_000

# False-positive rate of Ep among informative genes in the null mutant (see `null_fpr`, written to `fpr.csv`):
# informative genes are those passing the effect filter of `informative_genes`; permuted genes are built
# from their guides FPR_N_REPEATS times (reported: mean and 2.5/97.5 percentiles over repeats).
const FPR_NULL_MUTANT = "R76R"
const FPR_N_REPEATS = 50
const FPR_T_MIN = 0.03
const FPR_THRESHOLDS = sort(unique(vcat(10 .^ range(-3, log10(0.5); length=40), 0.1)))
const FPR_SEED = 1

# ── Output naming ─────────────────────────────────────────────────────
# Method name in output dirs; new methods fall back to their lowercased type name.
score_dir_name(::ResidualScore) = "residual"
score_dir_name(::PolarScore) = "polar"
score_dir_name(::PCAScore) = "pca"
score_dir_name(m::GIScoreMethod) = lowercase(string(nameof(typeof(m))))

const SUFFIX = (BATCH_CORRECT ? "_batchcorr" : "") * (CONTEXT_NULL ? "_ctxnull" : "")

# ── Run ───────────────────────────────────────────────────────────────
counts_df = load_counts(COUNTS_PATH)
reference = load_reference_counts(REFERENCE_PATH)
control_sequences = load_control_sequences(TYPE_ANNOT_PATH)

gene_annot = CSV.read(GENE_ANNOT_PATH, DataFrame; select=["sequence", "gene_symbol", "is_control"])
weight_annot = CSV.read(WEIGHT_PATH, DataFrame; select=["sequence", "w_norm"])
weight_lookup = Dict(zip(weight_annot.sequence, weight_annot.w_norm))
batch_annot = BATCH_CORRECT ? unique(CSV.read(SCREEN_ANNOT_PATH, DataFrame; select=["mutant", "bio_rep", "screen_round"])) : nothing

"Write `df` gzip-compressed to `dir/name`."
function write_gz(df::AbstractDataFrame, dir::AbstractString, name::AbstractString)
    path = joinpath(dir, name)
    open(io -> CSV.write(io, df), GzipCompressorStream, path, "w")
    println("  wrote $path")
end

for variant in GROWTH_VARIANTS, score_method in SCORE_METHODS
    out_dir = joinpath(OUT_DIR, "$(variant)_$(score_dir_name(score_method))$SUFFIX")
    println("── $variant, $(score_dir_name(score_method)) ──")

    growth_path = joinpath(GROWTH_DIR, variant, "growth_results.csv.gz")
    growth_results = CSV.read(GzipDecompressorStream(open(growth_path)), DataFrame)
    prep = prepare_gi(counts_df, reference, control_sequences, growth_results;
        weight_lookup, batch_annot, context_null=CONTEXT_NULL, ess_cutoff=ESS_CUTOFF, sd_pos_n=SD_POS_N, verbose=true)
    out = score_gi(prep, gene_annot, score_method)

    println("  informative-gene false-positive rate in $FPR_NULL_MUTANT")
    fpr = null_fpr(prep, gene_annot, score_method; informative=informative_genes(growth_results, gene_annot),
        null_mutant=FPR_NULL_MUTANT, thresholds=FPR_THRESHOLDS, t_min=FPR_T_MIN, n_repeats=FPR_N_REPEATS, seed=FPR_SEED)

    mkpath(out_dir)
    CSV.write(joinpath(out_dir, "fpr.csv"), fpr)
    println("  wrote $(joinpath(out_dir, "fpr.csv"))")
    write_gz(out.gene_scores, out_dir, "gene_scores.csv.gz")
    write_gz(out.guide_residuals, out_dir, "guide_residuals.csv.gz")
    write_gz(out.low_ess, out_dir, "excluded_low_ess_guides.csv.gz")
    write_gz(out.trend_bins, out_dir, "trend_bins.csv.gz")
    write_gz(out.trend_curve, out_dir, "trend_curve.csv.gz")
    write_gz(out.sd_bins, out_dir, "sd_bins.csv.gz")
end
