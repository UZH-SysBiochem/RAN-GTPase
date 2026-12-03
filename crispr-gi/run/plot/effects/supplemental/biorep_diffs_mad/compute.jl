"""
    compute.jl — spread of bio_rep differences at strong-effect guides, scaled by the non-expressed (NX) noise.

    Non-expressed (NX) guides target genes whose expression tier (`xp_annot_tpm.csv`) is in `NON_EXPRESSED_TIERS`.
    Per mutant of `results/growth/escape`, guides are paired across bio_reps 1 and 2 (finite `e_mean`).
    The difference b1 - b2 is scaled so that the SD of the NX guides' differences equals the target SD,
    the square root of the mean NX difference variance of the control cell lines (WT, R76R). The MAD of
    the scaled differences is then taken over guides with average effect (b1 + b2) / 2 < AVG_CUTOFF.
    `mad` uses the posterior means `e_mean`. For the uncertainty, the effect posteriors of the strong-effect
    guides (selected on the posterior means) and of the NX guides are re-drawn by importance sampling with the
    stored fit settings (as in `score_gi`). For each of N_DRAWS draws the whole statistic is recomputed: NX SD of
    the differences per cell line, control target SD, scaling, and MAD of the scaled strong-guide differences.
    `mad_median`, `mad_lo`, `mad_hi` are the median and 2.5% / 97.5% quantiles over draws.
    Writes `plot/effects/supplemental/biorep_diffs_mad/data.csv`
(columns: model, mutant, b1, b2, n_nx, sd_nx, target_sd, scale, n_guides, mad, mad_median, mad_lo, mad_hi).

Run with several threads, e.g. `julia -t auto --project=. compute.jl`.
"""

include(joinpath(@__DIR__, "..", "..", "..", "..", "..", "src", "CrisprGI.jl"))
using .CrisprGI
using CSV, DataFrames, Statistics
using CodecZlib: GzipDecompressorStream

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const MODEL = "escape"
const OUT_PATH = joinpath(ROOT, "plot", "effects", "supplemental", "biorep_diffs_mad", "data.csv")
const GENE_ANNOT_PATH = joinpath(ROOT, "data", "annotation", "dolcetto_gene_annotation_short.csv")
const EXPR_ANNOT_PATH = joinpath(ROOT, "data", "annotation", "xp_annot_tpm.csv")
const COUNTS_PATH = joinpath(ROOT, "data", "prepared", "counts.csv.gz")
const REFERENCE_PATH = joinpath(ROOT, "data", "prepared", "reference_counts.csv.gz")
const TYPE_ANNOT_PATH = joinpath(ROOT, "data", "annotation", "essentiality_type_annotation.csv")
const AVG_CUTOFF = -0.1
const CONTROLS = ["WT", "R76R"]
const N_DRAWS = 500
const SEED = 42
const BIO_REPS = (1, 2)

read_gz(path) = CSV.read(GzipDecompressorStream(open(path)), DataFrame)
mad_(x) = median(abs.(x .- median(x)))

gene_annot = CSV.read(GENE_ANNOT_PATH, DataFrame; select=["sequence", "gene_symbol"])
expr_annot = CSV.read(EXPR_ANNOT_PATH, DataFrame; select=["gene_symbol", "tier"])
nx_genes = Set(expr_annot.gene_symbol[coalesce.(in.(expr_annot.tier, Ref(NON_EXPRESSED_TIERS)), false)])
nx_seqs = Set(gene_annot.sequence[[!ismissing(g) && g in nx_genes for g in gene_annot.gene_symbol]])
results = read_gz(joinpath(ROOT, "results", "growth", MODEL, "growth_results.csv.gz"))
filter!(r -> isfinite(r.e_mean) && r.bio_rep in BIO_REPS, results)
results.mutant = String.(results.mutant)
alpha_hat = results.alpha[1]
settings = Dict((r.mutant, r.bio_rep, r.sequence) => r for r in eachrow(results))

# Pairs and scaling on the posterior means
mutants = vcat(CONTROLS, sort!(setdiff(unique(results.mutant), CONTROLS)))
pairs = Dict{String,DataFrame}()
for m in mutants
    r = results[results.mutant .== m, :]
    p = innerjoin(select(r[r.bio_rep .== 1, :], :sequence, :e_mean => :b1), select(r[r.bio_rep .== 2, :], :sequence, :e_mean => :b2); on=:sequence)
    p.is_nx = in.(p.sequence, Ref(nx_seqs))
    pairs[m] = p
end
nx_var = Dict(m => var((p.b1 .- p.b2)[p.is_nx]) for (m, p) in pairs)
target_sd = sqrt(mean(nx_var[c] for c in CONTROLS))
strong_seqs = Dict(m => Set(p.sequence[(p.b1 .+ p.b2) ./ 2 .< AVG_CUTOFF]) for (m, p) in pairs)

control_sequences = load_control_sequences(TYPE_ANNOT_PATH)
counts = filter(r -> r.bio_rep in BIO_REPS, load_counts(COUNTS_PATH))
reference = load_reference_counts(REFERENCE_PATH)
trajs, groups, ref_counts = CrisprGI._reference_trajectories(counts, reference, control_sequences;
    cut_high_all=6000, cut_low_t0=35, polyt_n=4)
groups.mutant = String.(groups.mutant)
key(i) = (groups.mutant[i], groups.bio_rep[i], groups.sequence[i])
keep = [haskey(settings, key(i)) && (groups.sequence[i] in strong_seqs[groups.mutant[i]] || groups.sequence[i] in nx_seqs) for i in 1:nrow(groups)]
trajs, groups = trajs[keep], groups[keep, :]
μ_o, σ_o = CrisprGI._reference_o_prior(groups, ref_counts, alpha_hat, 1.0)

"Posterior draws `(n_guides, N_DRAWS)` of `e` per trajectory of `idx` (importance sampling re-run with the stored fit settings)."
function effect_draws(idx)
    sel = [settings[key(i)] for i in idx]
    res, _ = CrisprGI.importance_sample_all_adaptive(trajs[idx], alpha_hat;
        target_ess=50.0, batch_size=500, max_particles=5000, seed=SEED,
        a_p_vec=Float64[r.a_p for r in sel], b_p_vec=Float64[r.b_p for r in sel],
        μ_o_prior_vec=μ_o[idx], σ_o_prior_vec=σ_o[idx], k_save=N_DRAWS)
    return permutedims(reduce(hcat, [r.e_cloud for r in res]))
end

# Draws of the differences of strong and NX guides, and the per-draw NX variance of each cell line
strong_D = Dict{String,Matrix{Float64}}()
var_draws = Dict{String,Vector{Float64}}()
for m in mutants
    i1 = Dict(groups.sequence[i] => i for i in 1:nrow(groups) if groups.mutant[i] == m && groups.bio_rep[i] == 1)
    i2 = Dict(groups.sequence[i] => i for i in 1:nrow(groups) if groups.mutant[i] == m && groups.bio_rep[i] == 2)
    seqs = sort!(collect(intersect(keys(i1), keys(i2))))
    println("importance sampling $m: $(length(seqs)) guides")
    D = effect_draws([i1[s] for s in seqs]) .- effect_draws([i2[s] for s in seqs])
    is_nx = in.(seqs, Ref(nx_seqs))
    strong_D[m] = D[in.(seqs, Ref(strong_seqs[m])), :]
    var_draws[m] = [var(D[is_nx, s]) for s in 1:N_DRAWS]
end
target_draws = sqrt.(mean(var_draws[c] for c in CONTROLS))

rows = map(mutants) do m
    p = pairs[m]
    sd_nx = sqrt(nx_var[m])
    scale = target_sd / sd_nx
    strong = (p.b1 .+ p.b2) ./ 2 .< AVG_CUTOFF
    mads = [mad_(target_draws[s] / sqrt(var_draws[m][s]) .* strong_D[m][:, s]) for s in 1:N_DRAWS]
    q = quantile(mads, [0.025, 0.5, 0.975])
    (; model=MODEL, mutant=m, b1=1, b2=2, n_nx=count(p.is_nx), sd_nx, target_sd, scale, n_guides=count(strong),
        mad=mad_(scale .* (p.b1 .- p.b2)[strong]), mad_median=q[2], mad_lo=q[1], mad_hi=q[3])
end
result = DataFrame(rows)
mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
println(result)
