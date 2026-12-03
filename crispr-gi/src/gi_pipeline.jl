"""
    gi_pipeline.jl — GI-scoring pipeline.

Wraps the whole GI-scoring pipeline into one function, [`score_gi`](@ref): rebuilding the
trajectories, re-running importance sampling for non-Gaussian posterior draws, per-`(mutant, bio_rep)`
null-trend detrending, fitting the null model from the control contexts, and entity scoring. Callers
such as `run/gi/score.jl` differ only in the inputs they load and the [`GIScoreMethod`](@ref) they pass.
The scored entities are genes; further entity types can be added through [`EntityType`](@ref)
without changing the callers.
"""

using Random: MersenneTwister

"Fits the null trend of one `(mutant, bio_rep)` group and its detrended-pair posterior draws (see [`_context_inputs`](@ref))."
function _fit_group_pairs(group::AbstractDataFrame, e_cloud::AbstractMatrix{<:Real}, row_index::AbstractDict,
    wt_bio_reps, n_trend_bins::Int, trend_lambda::Real, residual_shift=nothing)

    mutant, bio_rep = first(group.mutant), first(group.bio_rep)
    trend = fit_null_trend_spline(group.Σ, group.Δ; n_bins=n_trend_bins, lambda=trend_lambda)
    delta_shift = residual_shift === nothing ? nothing :
                  [get(residual_shift, (mutant, bio_rep, s), 0.0) for s in group.sequence]
    e_prime_m, e_prime_wt = detrended_pair_draws(trend, e_cloud, row_index, group.sequence, mutant, bio_rep, wt_bio_reps; delta_shift)
    return trend, e_prime_m, e_prime_wt, delta_shift
end

"""
Per-guide residuals `delta` from the uncorrected per-context null trends, turned into batch shifts
(see `src/batch.jl`): returns `(residual_shift, sequences_with_shift)`.
"""
function _batch_shifts(results::AbstractDataFrame, annot::AbstractDataFrame; wt_bio_reps, n_trend_bins::Int, trend_lambda::Real)
    parts = map(collect(groupby(ma_coords(results; wt_bio_reps), [:mutant, :bio_rep]))) do g
        trend = fit_null_trend_spline(g.Σ, g.Δ; n_bins=n_trend_bins, lambda=trend_lambda)
        DataFrame(mutant=g.mutant, bio_rep=g.bio_rep, sequence=g.sequence, delta=normalise_residuals(trend, g.Δ))
    end
    return batch_residual_shifts(vcat(parts...), annot)
end

"""
Per-context `p_esc`-matched null models for `score_gi(...; context_null=true)`: returns `(ctx_prior, models)` with
`ctx_prior[(mutant, bio_rep)] = (a_p, b_p)` and `models[(a_p, b_p)]` an [`SDNullModel`](@ref). For each distinct
prior `P` of a context in `scored` (default: all contexts), every control context (WT `wt_bio_reps` and
`null_mutant`) with a different prior is refit under `P` (growth-model likelihood with the reference-informed
`o` prior and the stored `alpha`) and used as the mutant side of each null pair (see `fit_pair_sd_null`'s
`mutant_e`). The WT side keeps its original fit.
"""
function _context_sd_models(results::AbstractDataFrame, trajectories, traj_groups::AbstractDataFrame,
    μ_o_vec, σ_o_vec, alpha_hat::Real; wt_bio_reps, null_mutant, ess_cutoff,
    n_particles, target_ess, max_particles, seed, sd_kwargs, scored=nothing)

    prior_rows = unique(results[:, [:mutant, :bio_rep, :a_p, :b_p]])
    ctx_prior = Dict((String(r.mutant), r.bio_rep) => (r.a_p, r.b_p) for r in eachrow(prior_rows))
    priors = unique(p for (c, p) in ctx_prior if scored === nothing || c in scored)
    is_ctrl(m, b) = (m == "WT" && b in wt_bio_reps) || m == null_mutant
    ctrl_idx = [i for i in 1:nrow(traj_groups) if is_ctrl(traj_groups.mutant[i], traj_groups.bio_rep[i])]
    own_prior(i) = ctx_prior[(traj_groups.mutant[i], traj_groups.bio_rep[i])]

    models = Dict{Tuple{Float64,Float64},SDNullModel}()
    for P in priors
        idx = filter(i -> own_prior(i) != P, ctrl_idx)
        mutant_e = Dict{Tuple{String,Int},Dict{String,Float64}}()
        if !isempty(idx)
            is_res, _ = importance_sample_all_adaptive(trajectories[idx], Float64(alpha_hat);
                target_ess, batch_size=n_particles, max_particles, seed,
                a_p_vec=fill(P[1], length(idx)), b_p_vec=fill(P[2], length(idx)),
                μ_o_prior_vec=μ_o_vec[idx], σ_o_prior_vec=σ_o_vec[idx])
            for (j, i) in enumerate(idx)
                (isfinite(is_res[j].e_mean) && is_res[j].ess >= ess_cutoff) || continue
                key = (traj_groups.mutant[i], traj_groups.bio_rep[i], traj_groups.sequence[i])
                get!(mutant_e, (key[1], key[2]), Dict{String,Float64}())[key[3]] = is_res[j].e_mean
            end
        end
        models[P] = fit_pair_sd_null(results; wt_bio_reps, null_mutant, mutant_e, sd_kwargs...)
    end
    return ctx_prior, models
end

"""
    prepare_gi(counts_df, reference, control_sequences, raw_results; <score_gi keywords>, mutants=nothing) -> NamedTuple

Everything in [`score_gi`](@ref) that does not depend on the scored entities: filtering, optional batch
correction, trajectory rebuilding, importance sampling, the (per-context) SD null models and the per-context
MA coordinates. See `score_gi` for the keyword meanings. `mutants`, if given, restricts the importance
sampling and the scorable contexts to those mutants (WT and `null_mutant` are always kept, as the nulls need
them); contexts then score exactly as in the full run, up to Monte-Carlo noise of the redraw.

Returns `(; results, low_ess, coords, e_cloud, row_index, sd_model, ctx_prior, ctx_models, context_null,
wt_bio_reps, n_trend_bins, trend_lambda, residual_shift, say)`. [`_context_inputs`](@ref) turns a
`(mutant, bio_rep)` group of `coords` into the inputs of entity scoring.
"""
function prepare_gi(
    counts_df::AbstractDataFrame, reference::AbstractDataFrame, control_sequences::AbstractSet{<:AbstractString},
    raw_results::AbstractDataFrame;
    wt_bio_reps=[1, 2], ess_cutoff::Real=5.0,
    n_particles::Int=500, target_ess::Float64=50.0, max_particles::Int=10 * n_particles,
    n_mc::Int=500,
    n_trend_bins::Int=40, trend_lambda::Real=10.0,
    sd_lambda::Real=1.0, sd_n_bsplines::Int=20, sd_n_bins::Int=20, sd_min_bin_n::Int=30, sd_sigma_min::Real=-2.0,
    sd_pos_n::Union{Nothing,Real}=nothing,
    seed::Int=42, cut_high_all::Real=6000, cut_low_t0::Real=35, polyt_n::Int=4,
    offtarget_sequences::AbstractSet{<:AbstractString}=load_offtarget_sequences(),
    weight_lookup::Union{Nothing,AbstractDict}=nothing,
    null_mutant::AbstractString="R76R",
    residual_shift::Union{Nothing,AbstractDict}=nothing,
    batch_annot::Union{Nothing,AbstractDataFrame}=nothing,
    context_null::Bool=true, pseudocount_psi::Real=1.0,
    mutants::Union{Nothing,AbstractSet{<:AbstractString}}=nothing, verbose::Bool=false,
)
    t_start = time()
    say(msg) = verbose && @printf("[score_gi %6.1fs] %s\n", time() - t_start, msg)
    say("filtering fitted results")
    raw_results = filter(:e_mean => isfinite, raw_results)
    results, low_ess = exclude_low_ess_rows(raw_results; cutoff=ess_cutoff)

    if batch_annot !== nothing
        residual_shift === nothing || error("`batch_annot` cannot be combined with `residual_shift`")
        say("estimating batch shifts")
        residual_shift, shifted = _batch_shifts(results, batch_annot; wt_bio_reps, n_trend_bins, trend_lambda)
        results = filter(:sequence => in(shifted), results)
        say("batch correction kept $(length(unique(results.sequence))) guides with a shift")
    end

    say("building trajectories")
    trajectories, traj_groups, ref_counts = _reference_trajectories(counts_df, reference, control_sequences; cut_high_all, cut_low_t0, polyt_n, offtarget_sequences)

    # Per-trajectory (a_p, b_p) from the fitted results (alpha is one shared scalar). Trajectories
    # missing from `results` (non-finite or low ESS) are dropped, as no row of `coords` refers to them.
    ap_bp = Dict((r.mutant, r.bio_rep, r.sequence) => (r.a_p, r.b_p) for r in eachrow(results))
    alpha_hat = results.alpha[1]

    traj_key(i) = (traj_groups.mutant[i], traj_groups.bio_rep[i], traj_groups.sequence[i])
    traj_mutants = mutants === nothing ? nothing : union(mutants, ["WT", null_mutant])
    keep = [haskey(ap_bp, traj_key(i)) && (traj_mutants === nothing || traj_groups.mutant[i] in traj_mutants)
            for i in 1:nrow(traj_groups)]
    trajectories, traj_groups = trajectories[keep], traj_groups[keep, :]
    a_p_vec = [ap_bp[traj_key(i)][1] for i in 1:nrow(traj_groups)]
    b_p_vec = [ap_bp[traj_key(i)][2] for i in 1:nrow(traj_groups)]
    μ_o_vec, σ_o_vec = _reference_o_prior(traj_groups, ref_counts, alpha_hat, pseudocount_psi)
    say(string("re-drawing effect posteriors for ", length(trajectories), " trajectories"))
    is_results, _ = importance_sample_all_adaptive(trajectories, alpha_hat;
        target_ess, batch_size=n_particles, max_particles, seed, a_p_vec, b_p_vec,
        μ_o_prior_vec=μ_o_vec, σ_o_prior_vec=σ_o_vec, k_save=n_mc,
        progress_every=verbose ? 5000 : 0)

    e_cloud = Matrix{Float64}(undef, length(is_results), n_mc)
    for (i, r) in enumerate(is_results)
        e_cloud[i, :] .= r.e_cloud
    end
    row_index = Dict(traj_key(i) => i for i in 1:nrow(traj_groups))

    # WT is the reference axis of every score, so scoring it would use the same data twice
    coords = filter(:mutant => m -> m != "WT" && (mutants === nothing || m in mutants), ma_coords(results; wt_bio_reps))
    coords.w = weight_lookup === nothing ? fill(1.0, nrow(coords)) :
               [get(weight_lookup, s, 1.0) for s in coords.sequence]
    coords.delta = fill(NaN, nrow(coords))
    coords.delta_sd = fill(NaN, nrow(coords))
    coords.null_sd = fill(NaN, nrow(coords))
    coords.classic_p = fill(NaN, nrow(coords))
    coords.Ep = fill(NaN, nrow(coords))
    coords.residual_shift = zeros(nrow(coords))

    say("fitting null model")
    sd_kwargs = (; n_trend_bins, trend_lambda,
        n_bins=sd_n_bins, min_bin_n=sd_min_bin_n, lambda=sd_lambda, n_bsplines=sd_n_bsplines, sigma_min=sd_sigma_min,
        pos_n=sd_pos_n)
    sd_model = fit_pair_sd_null(results; wt_bio_reps, null_mutant, sd_kwargs...)
    context_null && say("refitting control contexts for per-context nulls")
    ctx_prior, ctx_models = if context_null
        scored = Set((String(m), b) for (m, b) in zip(coords.mutant, coords.bio_rep))
        _context_sd_models(results, trajectories, traj_groups, μ_o_vec, σ_o_vec, alpha_hat;
            wt_bio_reps, null_mutant, ess_cutoff, n_particles, target_ess, max_particles, seed, sd_kwargs, scored)
    else
        (nothing, nothing)
    end

    return (; results, low_ess, coords, e_cloud, row_index, sd_model, ctx_prior, ctx_models, context_null,
        wt_bio_reps, n_trend_bins, trend_lambda, residual_shift, say)
end

"""
    _context_inputs(prep, group) -> (group_sd, trend, e_prime_m, e_prime_wt, dshift)

Per-context inputs of entity scoring for one `(mutant, bio_rep)` `group` of `prep.coords` (see [`prepare_gi`](@ref)):
the SD null model of the context, its fitted null trend, the detrended-pair draws and the applied batch shift
(`nothing` without batch correction).
"""
function _context_inputs(prep, group::AbstractDataFrame)
    mutant, bio_rep = first(group.mutant), first(group.bio_rep)
    group_sd = prep.context_null ? prep.ctx_models[prep.ctx_prior[(String(mutant), bio_rep)]] : prep.sd_model
    trend, e_prime_m, e_prime_wt, dshift = _fit_group_pairs(group, prep.e_cloud, prep.row_index,
        prep.wt_bio_reps, prep.n_trend_bins, prep.trend_lambda, prep.residual_shift)
    return group_sd, trend, e_prime_m, e_prime_wt, dshift
end

"""
    score_gi(counts_df, reference, control_sequences, raw_results, gene_annot, method;
             wt_bio_reps=[1, 2], ess_cutoff=5.0, n_particles=500, target_ess=50.0,
             max_particles=10*n_particles, n_mc=500,
             n_null=2000, n_trend_bins=40, trend_lambda=10.0,
             sd_lambda=1.0, sd_n_bsplines=20, sd_n_bins=20, sd_min_bin_n=30, sd_sigma_min=-2.0, sd_pos_n=nothing,
             seed=42, cut_high_all=6000, cut_low_t0=35, polyt_n=4,
             offtarget_sequences=load_offtarget_sequences(),
             weight_lookup=nothing, null_mutant="R76R", residual_shift=nothing,
             batch_annot=nothing,
             context_null=true, pseudocount_psi=1.0, verbose=false) -> NamedTuple

GI scoring from the screen counts and the fitted growth results `raw_results` (in the format of
`growth_results.csv.gz`, one row per `(mutant, bio_rep, sequence)`) to gene-level scores under `method`
(see [`GIScoreMethod`](@ref); a new score formula is a new subtype). `gene_annot` (columns `sequence`,
`gene_symbol`) assigns guides to genes.

Pipeline:
1. Drop rows with a non-finite effect or `ess < ess_cutoff` (per row, not per guide; see
   [`exclude_low_ess_rows`](@ref)).
2. Rebuild the trajectories from `counts_df` with the same cutoffs as the growth fit and re-run importance
   sampling for non-Gaussian posterior draws (`k_save=n_mc`). The fitted `alpha` and `(a_p, b_p)` of
   `raw_results` are reused, and particles are added adaptively as in [`fit_growth`](@ref):
   `n_particles`-sized batches up to `max_particles`, until `target_ess` is reached.
3. Per `(mutant, bio_rep)` group, fit a continuous null trend ([`fit_null_trend_spline`](@ref)) and
   draw the detrended pairs ([`detrended_pair_draws`](@ref)).
4. Fit the Gaussian null `δ ~ Normal(0, σ̂(Σ)²)` from all ordered pairs of single WT/`null_mutant`
   contexts ([`fit_pair_sd_null`](@ref); per scored context with `context_null=true`, see below) and
   score every group, including `null_mutant`, against it ([`GaussianSDNull`](@ref)).
5. Score genes with [`score_entity_types`](@ref), with guide weights from `weight_lookup`
   (`sequence => weight`, uniform if `nothing`).

`residual_shift`, if given, is a `(mutant, bio_rep, sequence) => shift` dict (0 if absent)
added to the detrended residual `delta` (point estimates and draws; trend not refit); the applied
shift is recorded in the `residual_shift` column of `guide_residuals`.
`batch_annot`, if given (a table with `mutant, bio_rep, screen_round`), applies the midpoint batch
correction of `src/batch.jl` to `delta`: the per-context trends are fit once on the uncorrected data to
get `delta`, per-guide shifts are estimated from it ([`batch_residual_shifts`](@ref)), guides without a
shift are dropped, and everything downstream runs once on the remaining guides with the shifts applied
as `residual_shift` (so the trends themselves are refit on those guides). Cannot be combined with `residual_shift`.

As in `fit_growth`, the `reference` counts are not in the likelihood of the importance-sampling re-run; a
reference-informed `Normal(μ_o, σ_o)` prior on `o` is used instead (`pseudocount_psi` as in `fit_growth`).

With `context_null=true` (the default), each scored context gets its own null: the control contexts are
refit under that context's `(a_p, b_p)` prior on `p_esc` (reusing the stored `alpha`, see
[`_context_sd_models`](@ref)), so that guides are compared against a null with the same shrinkage from the
escape prior. This costs about one extra importance-sampling pass over the control contexts per distinct
context prior, and `sd_bins` gains `mutant`/`bio_rep` columns (the scored context). With
`context_null=false`, a single null σ̂(Σ) is fit from the control contexts' own fits.

Returns `(gene_scores, guide_residuals, low_ess, trend_bins, trend_curve, sd_bins)`:
- `gene_scores`: one row per `(gene, mutant, bio_rep)`, columns `gene, T, T_sd, ci_lo, ci_hi, Ep,
  n_guides, mutant, bio_rep`.
- `guide_residuals`: per-guide point estimates `Σ, delta, delta_sd, null_sd, classic_p, Ep,
  residual_shift, w`. `null_sd = σ̂(Σ)`; `residual_shift` is the batch shift included in `delta`;
  `classic_p` is the two-sided Gaussian p-value `2(1 - Φ(|delta|/null_sd))` at the point estimate, and
  `Ep` the same averaged over the posterior draws of `delta`.
- `low_ess`: the excluded rows.
- `trend_bins`, `trend_curve`: per group, the Σ-bin medians the null trend was fit to and the fitted
  curve on a fine Σ grid.
- `sd_bins`: the binned log-SDs of the null model(s).
"""
function score_gi(counts_df::AbstractDataFrame, reference::AbstractDataFrame, control_sequences::AbstractSet{<:AbstractString},
    raw_results::AbstractDataFrame, gene_annot::AbstractDataFrame, method::GIScoreMethod;
    n_null::Int=2000, n_curve_points::Int=200, curve_pad_frac::Real=0.05, seed::Int=42, kwargs...)

    prep = prepare_gi(counts_df, reference, control_sequences, raw_results; seed, kwargs...)
    return score_gi(prep, gene_annot, method; n_null, n_curve_points, curve_pad_frac, seed)
end

"""
    score_gi(prep, gene_annot, method; n_null=2000, n_curve_points=200, curve_pad_frac=0.05, seed=42)

Scoring half of [`score_gi`](@ref) on the output `prep` of [`prepare_gi`](@ref), so the same posterior draws and
null models can also feed other analyses (e.g. [`null_fpr`](@ref)). `seed` should be the one given to `prepare_gi`.
"""
function score_gi(prep::NamedTuple, gene_annot::AbstractDataFrame, method::GIScoreMethod;
    n_null::Int=2000, n_curve_points::Int=200, curve_pad_frac::Real=0.05, seed::Int=42)

    (; low_ess, coords, sd_model, context_null, say) = prep

    gene_guides = guide_membership(gene_annot)
    groups = collect(groupby(coords, [:mutant, :bio_rep]))
    rng = MersenneTwister(seed)

    gene_parts = DataFrame[]
    bin_parts = DataFrame[]
    curve_parts = DataFrame[]
    sd_bin_parts = DataFrame[]
    for (gi, group) in enumerate(groups)
        mutant, bio_rep = first(group.mutant), first(group.bio_rep)
        say(string("scoring context ", gi, "/", length(groups), ": ", mutant, " bio_rep ", bio_rep))
        group_sd, trend, e_prime_m, e_prime_wt, dshift = _context_inputs(prep, group)
        if context_null
            ctx_bins = copy(group_sd.bins)
            ctx_bins.mutant .= mutant
            ctx_bins.bio_rep .= bio_rep
            push!(sd_bin_parts, ctx_bins)
        end

        group.delta .= normalise_residuals(trend, group.Δ)
        dshift === nothing || (group.delta .+= dshift; group.residual_shift .= dshift)
        group.delta_sd .= vec(std(e_prime_m .- e_prime_wt; dims=2))
        group.null_sd .= group_sd(group.Σ)
        group.classic_p .= erfc.(abs.(group.delta) ./ (group.null_sd .* sqrt(2)))
        group.Ep .= vec(mean(erfc.(abs.(e_prime_m .- e_prime_wt) ./ (group.null_sd .* sqrt(2))); dims=2))

        push!(bin_parts, DataFrame(mutant=mutant, bio_rep=bio_rep, Σ=trend.x, Δ=trend.y, n=Int.(trend.w)))
        Σ_lo, Σ_hi = extrema(group.Σ)
        pad = curve_pad_frac * (Σ_hi - Σ_lo) # stays within the B-spline's own extrapolation support
        curve_Σ = collect(range(Σ_lo - pad, Σ_hi + pad; length=n_curve_points))
        push!(curve_parts, DataFrame(mutant=mutant, bio_rep=bio_rep, Σ=curve_Σ, Δ=trend.(curve_Σ), sd=group_sd(curve_Σ)))

        gene_rows = membership_rows(group.sequence, gene_guides)
        null = GaussianSDNull(group_sd, group.Σ)
        entity_types = [EntityType(:gene, gene_rows, null)]
        scores = score_entity_types(method, e_prime_m, e_prime_wt, entity_types; weights=group.w, n_null, rng)

        genes = scores[:gene]
        genes.mutant .= mutant
        genes.bio_rep .= bio_rep
        push!(gene_parts, genes)
    end

    gene_scores = rename!(vcat(gene_parts...), :entity => :gene)
    guide_residuals = coords[:, [:sequence, :mutant, :bio_rep, :Σ, :Δ, :delta, :delta_sd, :null_sd, :classic_p, :Ep, :residual_shift, :w]]
    trend_bins = vcat(bin_parts...)
    trend_curve = vcat(curve_parts...)
    return (gene_scores=gene_scores, guide_residuals=guide_residuals, low_ess=low_ess,
        trend_bins=trend_bins, trend_curve=trend_curve,
        sd_bins=context_null ? vcat(sd_bin_parts...) : sd_model.bins)
end
