"""
    fit.jl — fit the growth model to the screen counts.

Choose a variant in the `SETTINGS` block; `MODE` selects the fitting function
(all defined in `src/growth_pipeline.jl`):
  - `:full`          `fit_growth`: all timepoints, with the reference counts
                     informing the prior on `o`.
  - `:two_timepoint` `fit_growth_2tp`: reference + one late timepoint only,
                     with the reference in the likelihood.
  - `:naive_lfc`     `fit_growth_naive`: model-free log2 fold-change slope.

Results go to `results/growth/<name>[_2tp]/growth_results[_final<k>].csv.gz`
(`:naive_lfc`: `results/growth/naive_lfc_final<k>/growth_results.csv.gz`).
"""

include(joinpath(@__DIR__, "..", "..", "src", "CrisprGI.jl"))
using .CrisprGI
using DataFrames, CSV, Printf, Statistics
using CodecZlib: GzipCompressorStream

# ── Paths ─────────────────────────────────────────────────────────────
const DATA_PATH = joinpath(@__DIR__, "..", "..", "data", "prepared", "counts.csv.gz")
const REFERENCE_PATH = joinpath(@__DIR__, "..", "..", "data", "prepared", "reference_counts.csv.gz")
const TYPE_ANNOT_PATH = joinpath(@__DIR__, "..", "..", "data", "annotation", "essentiality_type_annotation.csv")
const PESC_ESTIMATES_PATH = joinpath(@__DIR__, "..", "..", "results", "flow", "pesc_estimates.csv")
const OUT_DIR = joinpath(@__DIR__, "..", "..", "results", "growth")

# ── Priors on the escaper fraction p_esc ──────────────────────────────
include(joinpath(@__DIR__, "priors.jl"))

const ESCAPE = (name="escape", p_esc_prior=flow_calibrated_prior(PESC_ESTIMATES_PATH))
const NOESCAPE = (name="noescape", p_esc_prior=(mutant, bio_rep) -> NO_ESCAPE_PRIOR)

# ── SETTINGS ──────────────────────────────────────────────────────────
const MODE = :full    # :full | :two_timepoint | :naive_lfc
const CONFIGS = [ESCAPE, NOESCAPE] # p_esc prior variants to run; unused for :naive_lfc
const FINAL_RANKS = [1, 2, 3]  # which late timepoint to use (1 = latest); unused for :full
const N_PARTICLES = 500  # importance-sampling particles per trajectory (initial batch size)
const TARGET_ESS = 50.0  # ESS at which a trajectory stops drawing more particles
const MAX_PARTICLES = 1000 * N_PARTICLES  # cap on particles per trajectory when trying to reach TARGET_ESS

# ── Run ───────────────────────────────────────────────────────────────
df = load_counts(DATA_PATH)
reference = load_reference_counts(REFERENCE_PATH)
control_sequences = load_control_sequences(TYPE_ANNOT_PATH)

"Write `results` gzip-compressed to `path`, creating the directory if needed."
function write_results(results::AbstractDataFrame, path::AbstractString)
    mkpath(dirname(path))
    open(io -> CSV.write(io, results), GzipCompressorStream, path, "w")
    println("  wrote $path")
end

"Run `fit()` and print timing, the fitted α and the median effective sample size."
function timed_fit(fit)
    t0 = time()
    results = fit()
    @printf("  done in %.1fs — α̂ = %.2f, median ESS = %.0f\n", time() - t0, results.alpha[1], median(results.ess))
    n_low = count(<(TARGET_ESS), results.ess)
    @printf("  %d / %d trajectories did not reach target ESS %.0f\n", n_low, nrow(results), TARGET_ESS)
    return results
end

if MODE == :full
    for cfg in CONFIGS
        println("── $MODE: $(cfg.name) ──")
        results = timed_fit() do
            fit_growth(df, reference, control_sequences; p_esc_prior=cfg.p_esc_prior, n_particles=N_PARTICLES, target_ess=TARGET_ESS, max_particles=MAX_PARTICLES)
        end
        write_results(results, joinpath(OUT_DIR, cfg.name, "growth_results.csv.gz"))
    end
elseif MODE == :two_timepoint
    for cfg in CONFIGS, final_rank in FINAL_RANKS
        println("── $MODE: $(cfg.name), final_rank=$final_rank ──")
        results = timed_fit() do
            fit_growth_2tp(df, reference, control_sequences; p_esc_prior=cfg.p_esc_prior, final_rank, n_particles=N_PARTICLES, target_ess=TARGET_ESS, max_particles=MAX_PARTICLES)
        end
        write_results(results, joinpath(OUT_DIR, "$(cfg.name)_2tp", "growth_results_final$final_rank.csv.gz"))
    end
elseif MODE == :naive_lfc
    for final_rank in FINAL_RANKS
        println("── $MODE: final_rank=$final_rank ──")
        results = fit_growth_naive(df, reference, control_sequences; final_rank)
        write_results(results, joinpath(OUT_DIR, "naive_lfc_final$final_rank", "growth_results.csv.gz"))
    end
else
    error("unknown MODE = $MODE")
end
