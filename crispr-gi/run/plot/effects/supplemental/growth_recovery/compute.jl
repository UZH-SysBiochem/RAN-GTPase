"""
    compute.jl — growth_recovery data: recovery of simulated guide effects e by the escape growth model and by LFC (late, mid, early).

Simulates WT guides at true effects E_LEVELS (plus controls at e = 0) from the escaper-mixture forward model
(negative-binomial counts, WT bio_rep 1 sequencing depths, nominal 5/10/20 cell doublings, a simulated
reference). Every guide gets its own escaper fraction p_esc, drawn from the pooled `p_esc_mean` of all
trajectories (mutant x bio_rep x guide) with `e_mean < PESC_E_CUTOFF` in `results/growth/escape`.
The growth model (`fit_growth`, default prior Beta(2, 14), mean 0.125) and the LFC at 20, 10 and 5 doublings (late, mid, early)
(`fit_growth_naive`, `final_rank=1/2/3`) are fitted to the simulated counts.
Env: N_GUIDES (guides per effect level and controls), SEED.

Writes `plot/effects/supplemental/growth_recovery/data.csv` (columns: model, e_true, e_hat; model uses the shared
result-set names `escape` = growth model, `naive_lfc_final1/2/3` = LFC late/mid/early).
"""

include(joinpath(@__DIR__, "..", "..", "..", "..", "..", "src", "CrisprGI.jl"))
using .CrisprGI
using DataFrames, CSV, Printf, Statistics
using CodecZlib: GzipDecompressorStream
using Distributions: NegativeBinomial
using Random: MersenneTwister, AbstractRNG

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const DATA_PATH = joinpath(ROOT, "data", "prepared", "counts.csv.gz")
const REFERENCE_PATH = joinpath(ROOT, "data", "prepared", "reference_counts.csv.gz")
const TYPE_ANNOT_PATH = joinpath(ROOT, "data", "annotation", "essentiality_type_annotation.csv")
const ESCAPE_RESULTS_PATH = joinpath(ROOT, "results", "growth", "escape", "growth_results.csv.gz")
const OUT_PATH = joinpath(ROOT, "plot", "effects", "supplemental", "growth_recovery", "data.csv")

const N_GUIDES = parse(Int, get(ENV, "N_GUIDES", "5000"))
const SEED = parse(Int, get(ENV, "SEED", "1"))
const E_LEVELS = [-0.1, -0.2, -0.35, -0.5, -0.65, -0.8] # plus controls at e = 0
const PESC_E_CUTOFF = -0.1
const ALPHA_SIM = 40.0
const DEFAULT_PRIOR = (2.0, 14.0) # mean p_esc = 0.125, as in run/growth/fit.jl
const TP_TO_X = Dict(4 => 5.0, 7 => 10.0, 11 => 20.0) # WT bio_rep 1 timepoints -> nominal cell doublings
const N_REF_REPLICATES = 2

# ── Real-data ingredients of the simulation ───────────────────────────
real = load_counts(DATA_PATH)
reference_real = load_reference_counts(REFERENCE_PATH)
control_real = load_control_sequences(TYPE_ANNOT_PATH)
compute_kappa!(real, control_real)
wt1 = filter(r -> r.mutant == "WT" && r.bio_rep == 1 && haskey(TP_TO_X, r.timepoint), real)
design = sort(unique(select(wt1, [:replicate, :timepoint, :kappa])), [:replicate, :timepoint])
design.x = [TP_TO_X[t] for t in design.timepoint]

# Reference depth and the pool of log2 guide abundances o (reference counts relative to depth)
const KAPPA_REF = log2(median(filter(:sequence => in(control_real), reference_real).count))
ref_mean = combine(groupby(reference_real, :sequence), :count => mean => :count)
const O_POOL = log2.(ref_mean.count .+ 1) .- KAPPA_REF

# Pooled p_esc of the strongly depleted trajectories of the escape fit
escape = CSV.read(GzipDecompressorStream(open(ESCAPE_RESULTS_PATH)), DataFrame; select=[:e_mean, :p_esc_mean])
const PESC_POOL = filter(:e_mean => <(PESC_E_CUTOFF), escape).p_esc_mean
println("p_esc pool: $(length(PESC_POOL)) trajectories with e_mean < $PESC_E_CUTOFF, " *
        @sprintf("mean %.3f, median %.3f", mean(PESC_POOL), median(PESC_POOL)))

"Simulated WT counts and reference counts for guides with true effects `e_true`, each with its own p_esc from the pool."
function simulate(sequences, e_true, rng::AbstractRNG)
    n = length(sequences)
    o = rand(rng, O_POOL, n)
    p_esc = rand(rng, PESC_POOL, n)
    nb(λ) = rand(rng, NegativeBinomial(ALPHA_SIM, ALPHA_SIM / (ALPHA_SIM + λ)))
    rows = NamedTuple[]
    ref_rows = NamedTuple[]
    for i in 1:n
        for r in 1:N_REF_REPLICATES
            push!(ref_rows, (; sequence=sequences[i], replicate=r, count=nb(exp2(o[i] + KAPPA_REF))))
        end
        for d in eachrow(design)
            c = nb(exp2(o[i] + d.kappa) * ((1 - p_esc[i]) * exp2(e_true[i] * d.x) + p_esc[i]))
            push!(rows, (; mutant="WT", sequence=sequences[i], bio_rep=1, replicate=d.replicate,
                timepoint=d.timepoint, count=c, cell_doublings=d.x))
        end
    end
    return DataFrame(rows), DataFrame(ref_rows)
end

"""
    run_simulation() -> DataFrame

Simulate controls and guides at every level of `E_LEVELS`, fit each model and return the finite estimates (model, e_true, e_hat).
"""
function run_simulation()
    rng = MersenneTwister(SEED)
    ctrl = ["CTRL$i" for i in 1:N_GUIDES]
    seqs, e_true = copy(ctrl), zeros(N_GUIDES)
    for (li, e) in enumerate(E_LEVELS), i in 1:N_GUIDES
        push!(seqs, "G$(li)x$i"); push!(e_true, e)
    end
    df, reference = simulate(seqs, e_true, rng)
    truth = Dict(zip(seqs, e_true))
    controls = Set(ctrl)

    est = Dict(
        "escape" => fit_growth(df, reference, controls; p_esc_prior=(m, b) -> DEFAULT_PRIOR, seed=SEED),
        "naive_lfc_final1" => fit_growth_naive(df, reference, controls; final_rank=1),
        "naive_lfc_final2" => fit_growth_naive(df, reference, controls; final_rank=2),
        "naive_lfc_final3" => fit_growth_naive(df, reference, controls; final_rank=3))
    parts = [DataFrame(; model=m, e_true=[truth[s] for s in r.sequence], e_hat=r.e_mean)
             for (m, r) in est]
    return filter(:e_hat => isfinite, reduce(vcat, parts))
end

t = @elapsed (result = run_simulation())
@printf("%.1fs, %d estimates\n", t, nrow(result))

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
