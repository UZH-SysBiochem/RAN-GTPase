"""
    guide_trajectory_common.jl — shared helper for the `guide_trajectory_*` panels.

`guide_trajectory_data(; mutant, bio_rep, sequence[, gene])` returns the tidy data of one
(mutant, bio_rep, guide) trajectory on the scale `count / (2^kappa * 2^o)`: the ratio to the median control count
(kappa as in `fit_growth`) divided by `2^o_mean`, the fitted offset `o` of the escape model. The expected escape-model
trajectory is then `(1 - p) * 2^(e x) + p`, which starts at 1 and plateaus at `p_esc` (see the paper's Methods,
"Escaper population"). Normalising by the fitted offset rather than the observed reference count avoids the noise of a single
measurement. Data and both model curves are normalised by the escape-model posterior mean `o_mean`, treated as a constant: the bands
are over `2^(o - o_mean) * ((1 - p) * 2^(e x) + p)` (escape) and `2^(o' - o_mean) * 2^(e' x)` (no escape, o' its own
offset), so they include the posterior uncertainty of the offset.

  - `kind = "observed"`: mean over technical replicates (`y`) with min/max (`lo`/`hi`)
    per timepoint; `x = 0` is the reference (mean over the two reference replicates, each normalised by its own
    median control count, with min/max). Timepoints with a single replicate have `lo == hi`.
  - `kind = "ppc"`, `model = "escape" | "noescape"`: posterior uncertainty of the expected ratio
    `(1 - p) * 2^(e x) + p` (escape) or `2^(e' x)` (no escape; p = logistic(ell)), each times `2^(o - o_mean)` of the escape model: median `y`, 95% band `lo`/`hi` and 50% band
    `lo50`/`hi50` over exact posterior draws `(o, e, ell)` (importance sampling re-run with the settings stored in
    `results/growth/<model>`, weighted particles resampled; no count noise), on a grid over `x`.

Columns: mutant, bio_rep, sequence, gene (target gene, or a label such as "silent" for controls), kind, model, x, y, lo, hi, lo50, hi50 (missing = empty).

`guide_effect_data(; mutant, bio_rep, sequence[, gene])` returns the posterior of the growth effect `e`
(log2 per doubling) of the same guide for the `guide_effect_*` panels:

  - `kind = "density"`, `model = "escape" | "noescape"`: Gaussian KDE (`density`) of `e` draws from the exact
    posterior (as above) on a grid `e` shared by both models.
  - `kind = "lfc"`, `model = "lfc"`: `e` = slope of the naive lfc line, i.e. log2 fold-change from the reference to the
    last timepoint per cell doubling (`density` is empty).

Columns: mutant, bio_rep, sequence, gene, kind, model, e, density.
"""

include(joinpath(@__DIR__, "..", "..", "..", "..", "..", "src", "CrisprGI.jl"))
using .CrisprGI
using CSV, DataFrames, Statistics
using CodecZlib: GzipDecompressorStream
using Random: MersenneTwister

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const COUNTS_PATH = joinpath(ROOT, "data", "prepared", "counts.csv.gz")
const REFERENCE_PATH = joinpath(ROOT, "data", "prepared", "reference_counts.csv.gz")
const TYPE_ANNOT_PATH = joinpath(ROOT, "data", "annotation", "essentiality_type_annotation.csv")
const GROWTH_DIR = joinpath(ROOT, "results", "growth")
const PPC_MODELS = ["escape", "noescape"]
const N_SIM = 4000
const N_PARTICLES = 200_000
const N_GRID = 200
const X_STEP = 0.25
const SEED = 42

load_results(model) = CSV.read(GzipDecompressorStream(open(joinpath(GROWTH_DIR, model, "growth_results.csv.gz"))), DataFrame)

"""
Exact posterior draws `(o, e, p)` (p = logistic(ell)) for one trajectory: importance sampling is re-run with the stored
fit settings (alpha, Beta prior on p_esc, o prior) and `n_sim` draws are resampled from the weighted particles.
"""
function posterior_draws(traj, r; n_sim=N_SIM, rng)
    prop = CrisprGI._fit_is_proposal(traj, r.alpha; inflate=3.0, a_p=r.a_p, b_p=r.b_p,
        μ_o_prior=r.mu_o_prior, σ_o_prior=r.sigma_o_prior)
    ws = CrisprGI.ISWorkspace(N_PARTICLES)
    CrisprGI._draw_particles!(ws, 0, N_PARTICLES, prop, traj, r.alpha, rng;
        a_p=r.a_p, b_p=r.b_p, μ_o_prior=r.mu_o_prior, σ_o_prior=r.sigma_o_prior)
    CrisprGI._finalise_is(ws, N_PARTICLES, rng)
    idx = Int.(CrisprGI.systematic_resample!(Vector{Float64}(undef, n_sim), collect(1.0:N_PARTICLES), ws.w, rng))
    return ws.particles_o[idx], ws.particles_e[idx], 1 ./ (1 .+ exp.(-ws.particles_ℓ[idx]))
end

"""
Quantile bands over posterior draws of the expected count on the scale of `guide_trajectory_data`:
`(1 - p) * 2^(e x) + p` for the escape model, `2^(e x)` otherwise, each times `2^(o - o_ref)` with `o_ref` the
escape-model posterior mean offset (a constant), so the uncertainty of `o` is kept.
"""
function parameter_bands(traj, r, xs, o_ref; escape::Bool, rng)
    o, e, p = posterior_draws(traj, r; rng)
    return map(xs) do x
        expected = exp2.(o .- o_ref) .* (escape ? (1 .- p) .* exp2.(e .* x) .+ p : exp2.(e .* x))
        q = quantile(expected, [0.025, 0.25, 0.5, 0.75, 0.975])
        (; x, lo=q[1], lo50=q[2], y=q[3], hi50=q[4], hi=q[5])
    end
end

"Gaussian KDE of `v` on `grid` (Silverman bandwidth)."
function kde(v, grid)
    h = 1.06 * std(v) * length(v)^(-1 / 5)
    return [mean(exp.(-0.5 .* ((g .- v) ./ h) .^ 2)) / (h * sqrt(2π)) for g in grid]
end

"Target gene of `sequence` from the guide annotation."
function target_gene(sequence)
    annot = CSV.read(TYPE_ANNOT_PATH, DataFrame; select=["sequence", "gene_symbol"])
    return only(annot.gene_symbol[annot.sequence .== sequence])
end

"Loads the trajectory, observed summaries and reference ratio `z0` of one guide."
function load_guide(mutant, bio_rep, sequence)
    control_sequences = load_control_sequences(TYPE_ANNOT_PATH)
    counts = filter(r -> r.mutant == mutant && r.bio_rep == bio_rep, load_counts(COUNTS_PATH))
    reference = load_reference_counts(REFERENCE_PATH)
    trajs, groups, _ = CrisprGI._reference_trajectories(counts, reference, control_sequences;
        cut_high_all=6000, cut_low_t0=35, polyt_n=4)
    traj = trajs[only(findall(==(sequence), groups.sequence))]

    z = traj.counts ./ exp2.(traj.kappa)
    obs = sort!(combine(groupby(DataFrame(x=traj.x, z=z), :x),
        :z => mean => :mean, :z => minimum => :lo, :z => maximum => :hi), :x)
    xs_obs = obs.x
    # Reference replicates, each normalised by the median control count of its own replicate.
    ref = filter(r -> r.sequence == sequence, reference)
    kappa_ref = combine(groupby(filter(:sequence => in(control_sequences), reference), :replicate),
        :count => (c -> log2(median(c))) => :kappa)
    z_ref = [r.count / exp2(only(kappa_ref.kappa[kappa_ref.replicate .== r.replicate])) for r in eachrow(ref)]
    z0 = mean(z_ref)
    return (; traj, obs, xs_obs, z_ref, z0)
end

"Posterior fit row of `model` for the guide."
fit_row(model, mutant, bio_rep, sequence) =
    only(filter(r -> r.mutant == mutant && r.bio_rep == bio_rep && r.sequence == sequence, load_results(model)))

"""
    guide_trajectory_data(; mutant, bio_rep, sequence, gene) -> DataFrame

Tidy observed, LFC and posterior predictive rows for one guide trajectory; see the file header.
"""
function guide_trajectory_data(; mutant::AbstractString, bio_rep::Int, sequence::AbstractString,
    gene::AbstractString=target_gene(sequence))
    (; traj, obs, xs_obs, z_ref, z0) = load_guide(mutant, bio_rep, sequence)

    o_ref = fit_row("escape", mutant, bio_rep, sequence).o_mean
    scale = exp2(-o_ref)
    key = (; mutant, bio_rep, sequence, gene)
    rows = NamedTuple[]
    add(; kind, model="", x, y, lo=missing, hi=missing, lo50=missing, hi50=missing) =
        push!(rows, (; key..., kind, model, x, y, lo, hi, lo50, hi50))

    add(; kind="observed", x=0.0, y=z0 * scale, lo=minimum(z_ref) * scale, hi=maximum(z_ref) * scale)
    for r in eachrow(obs)
        add(; kind="observed", x=r.x, y=r.mean * scale, lo=r.lo * scale, hi=r.hi * scale)
    end

    grid = collect(0.0:X_STEP:xs_obs[end])
    xs_sim = sort(unique(vcat(grid, xs_obs)))

    # Geometric interpolation between the reference and the last timepoint: a straight line in log space.
    for x in xs_sim
        add(; kind="lfc", x, y=z0 * scale * (obs.mean[end] / z0)^(x / xs_obs[end]))
    end

    for model in PPC_MODELS
        r = fit_row(model, mutant, bio_rep, sequence)
        for b in parameter_bands(traj, r, xs_sim, o_ref; escape=model == "escape", rng=MersenneTwister(SEED))
            add(; kind="ppc", model, b.x, b.y, b.lo, b.hi, b.lo50, b.hi50)
        end
    end
    return DataFrame(rows)
end

"""
    guide_effect_data(; mutant, bio_rep, sequence, gene) -> DataFrame

Posterior densities of the growth effect `e` and the naive LFC slope for one guide; see the file header.
"""
function guide_effect_data(; mutant::AbstractString, bio_rep::Int, sequence::AbstractString,
    gene::AbstractString=target_gene(sequence))
    (; traj, obs, xs_obs, z0) = load_guide(mutant, bio_rep, sequence)
    draws = Dict(model => posterior_draws(traj, fit_row(model, mutant, bio_rep, sequence); rng=MersenneTwister(SEED))[2]
                 for model in PPC_MODELS)
    lfc = log2(obs.mean[end] / z0) / xs_obs[end]
    all_e = vcat(values(draws)..., lfc)
    pad = 0.05 * (maximum(all_e) - minimum(all_e))
    grid = collect(range(minimum(all_e) - pad, maximum(all_e) + pad; length=N_GRID))

    key = (; mutant, bio_rep, sequence, gene)
    rows = NamedTuple[]
    for model in PPC_MODELS, (e, density) in zip(grid, kde(draws[model], grid))
        push!(rows, (; key..., kind="density", model, e, density))
    end
    push!(rows, (; key..., kind="lfc", model="lfc", e=lfc, density=missing))
    return DataFrame(rows)
end

"Write `data` to `out_path` and report."
function write_panel(data, out_path)
    mkpath(dirname(out_path))
    CSV.write(out_path, data)
    println("wrote $(nrow(data)) rows to $out_path")
end
