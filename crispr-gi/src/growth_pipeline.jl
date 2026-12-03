"""
    growth_pipeline.jl — growth-effect fitting pipelines.

Wraps the escaper-mixture growth model (`growth.jl`) into three functions:
[`fit_growth`](@ref) (full trajectory, reference-informed prior on `o`),
[`fit_growth_2tp`](@ref) (2-timepoint ablation) and
[`fit_growth_naive`](@ref) (naive log2 fold-change baseline). The variants
run by `run/growth/fit.jl` share the same filtering and output format and
differ only in the function called and its settings.
"""

using Statistics: median

"Per-trajectory `(a_p, b_p)` from `p_esc_prior(mutant, bio_rep)`, one row per entry of `groups`."
function _beta_vectors(groups::AbstractDataFrame, p_esc_prior::Function)
    n = nrow(groups)
    a_p_vec = Vector{Float64}(undef, n)
    b_p_vec = Vector{Float64}(undef, n)
    for i in 1:n
        a_p_vec[i], b_p_vec[i] = p_esc_prior(groups.mutant[i], groups.bio_rep[i])
    end
    return a_p_vec, b_p_vec
end

"""
    _is_results_to_df(groups, is_results, n_particles, n_used=nothing) -> DataFrame

Combine `groups` with the moments of `is_results` in the growth-results
column format. The callers add `alpha`, `a_p`, `b_p`, `mu_o_prior` and
`sigma_o_prior`. `n_particles_used` is `n_used` if given, else `n_particles`.
"""
function _is_results_to_df(groups::AbstractDataFrame, is_results::Vector{ISResult}, n_particles::Int, n_used::Union{Nothing,Vector{Int}}=nothing)
    return hcat(groups, DataFrame(
        o_mean=[r.o_mean for r in is_results],
        e_mean=[r.e_mean for r in is_results],
        ell_mean=[r.ℓ_mean for r in is_results],
        o_std=[r.o_std for r in is_results],
        e_std=[r.e_std for r in is_results],
        ell_std=[r.ℓ_std for r in is_results],
        o_e_cov=[r.o_e_cov for r in is_results],
        o_ell_cov=[r.o_ℓ_cov for r in is_results],
        e_ell_cov=[r.e_ℓ_cov for r in is_results],
        p_esc_mean=[r.p_esc_mean for r in is_results],
        p_esc_std=[r.p_esc_std for r in is_results],
        ess=[r.ess for r in is_results],
        n_particles_used=isnothing(n_used) ? fill(n_particles, length(is_results)) : n_used,
    ))
end

"""
    _reference_trajectories(df, reference, control_sequences; cut_high_all, cut_low_t0, polyt_n,
                            offtarget_sequences) -> (trajectories, groups, ref_counts)

Filtered trajectories from the screen counts `df`, plus a lookup
`(mutant, bio_rep, sequence) => (count_t0, κ_0)` from the `reference` table.
The reference is used only for the prior on `o`, never in the likelihood.
Shared by [`fit_growth`](@ref) and [`score_gi`](@ref).
"""
function _reference_trajectories(df::AbstractDataFrame, reference::AbstractDataFrame, control_sequences::AbstractSet{<:AbstractString};
    cut_high_all::Real, cut_low_t0::Real, polyt_n::Int, offtarget_sequences::AbstractSet{<:AbstractString}=load_offtarget_sequences())
    any(==(REFERENCE_TIMEPOINT), df.timepoint) && throw(ArgumentError(
        "counts contain reference rows (timepoint $REFERENCE_TIMEPOINT); pass the reference as its own table"))
    df = copy(df)
    compute_kappa!(df, control_sequences)
    kept, _ = apply_count_cutoffs(df, reference; cut_high_all, cut_low_t0, offtarget_sequences)
    kept, _ = exclude_polyt_guides(kept; n=polyt_n)

    # κ_0 pooled over reference replicates; count_t0 is the per-guide median over them.
    ref = reference_per_screen(reference, kept)
    kappa_ref = combine(groupby(filter(:sequence => in(control_sequences), ref), [:mutant, :bio_rep]),
        :count => (c -> log2(median(c))) => :kappa_0)
    count_ref = combine(groupby(semijoin(ref, kept; on=[:mutant, :bio_rep, :sequence]), [:mutant, :bio_rep, :sequence]),
        :count => median => :count_t0)
    leftjoin!(count_ref, kappa_ref; on=[:mutant, :bio_rep])

    ref_counts = Dict{Tuple{String,Int,String},NTuple{2,Float64}}(
        (String(r.mutant), r.bio_rep, String(r.sequence)) => (r.count_t0, r.kappa_0) for r in eachrow(count_ref))

    trajectories, groups = build_trajectories(kept)
    return trajectories, groups, ref_counts
end

"Per-trajectory reference-informed `Normal(μ_o, σ_o)` prior on `o` from `ref_counts` (see [`_reference_trajectories`](@ref))."
function _reference_o_prior(groups::AbstractDataFrame, ref_counts::AbstractDict, α_hat::Real, pseudocount_psi::Real)
    n = nrow(groups)
    μ_o_vec = Vector{Float64}(undef, n)
    σ_o_vec = Vector{Float64}(undef, n)
    for i in 1:n
        count_t0, κ_0 = ref_counts[(groups.mutant[i], groups.bio_rep[i], groups.sequence[i])]
        μ_o_vec[i] = log2(count_t0 + pseudocount_psi) - κ_0
        σ_o_vec[i] = sqrt(1.0 / count_t0 + 1.0 / α_hat) / log(2)
    end
    return μ_o_vec, σ_o_vec
end

"""
    fit_growth(df, reference, control_sequences; p_esc_prior, cut_high_all=6000, cut_low_t0=35,
               polyt_n=4, offtarget_sequences=load_offtarget_sequences(), seed=42, n_particles=500, target_ess=50.0,
               max_particles=10*n_particles, alpha_bounds=(0.1, 1000.0),
               pseudocount_psi=1.0, on_particles=nothing) -> DataFrame

Fit the escaper-mixture growth model to the screen counts `df` (from
[`load_counts`](@ref)) and the reference counts `reference`
([`load_reference_counts`](@ref)):

1. Compute `kappa` and apply the count and polyT cutoffs. Guides in
   `offtarget_sequences` are excluded as in [`apply_count_cutoffs`](@ref).
2. Fit the NB2 concentration `α` on the control trajectories only (`e = 0`,
   `o ~ Normal(0, σ_o)`; see [`optimise_alpha_controls`](@ref)).
3. Build a reference-informed prior on `o` from the reference counts, which
   are not part of the likelihood.
4. Run importance sampling with this prior on `o` and the
   `Beta(a, b)` prior on `p_esc` given by `p_esc_prior(mutant, bio_rep)`.

Importance sampling is adaptive (`importance_sample_all_adaptive`): each
trajectory starts with `n_particles` particles, and further batches of the
same size are added until the ESS reaches `target_ess` or `max_particles`
is reached. The number of particles used is reported in the
`n_particles_used` column. `on_particles(i, e, w)` (optional) is forwarded
to `importance_sample_all_adaptive`; `i` indexes the rows of the result.

Returns one row per `(mutant, bio_rep, sequence)` trajectory: `mutant,
bio_rep, sequence, o_mean, e_mean, ell_mean, o_std, e_std, ell_std, o_e_cov,
o_ell_cov, e_ell_cov, p_esc_mean, p_esc_std, ess, n_particles_used, alpha,
a_p, b_p, mu_o_prior, sigma_o_prior`.
"""
function fit_growth(df::AbstractDataFrame, reference::AbstractDataFrame, control_sequences::AbstractSet{<:AbstractString};
    p_esc_prior::Function,
    cut_high_all::Real=6000, cut_low_t0::Real=35, polyt_n::Int=4, offtarget_sequences::AbstractSet{<:AbstractString}=load_offtarget_sequences(),
    seed::Int=42, n_particles::Int=500, target_ess::Float64=50.0, max_particles::Int=10 * n_particles,
    alpha_bounds::Tuple{Float64,Float64}=(0.1, 1000.0),
    pseudocount_psi::Float64=1.0,
    on_particles::Union{Function,Nothing}=nothing,
)::DataFrame
    trajectories, groups, ref_counts = _reference_trajectories(df, reference, control_sequences; cut_high_all, cut_low_t0, polyt_n, offtarget_sequences)

    a_p_vec, b_p_vec = _beta_vectors(groups, p_esc_prior)
    is_control = [s in control_sequences for s in groups.sequence]
    α_hat = optimise_alpha_controls(trajectories[is_control]; α_bounds=alpha_bounds)
    μ_o_vec, σ_o_vec = _reference_o_prior(groups, ref_counts, α_hat, pseudocount_psi)

    is_results, n_used = importance_sample_all_adaptive(trajectories, α_hat;
        target_ess, batch_size=n_particles, max_particles,
        seed, a_p_vec, b_p_vec, μ_o_prior_vec=μ_o_vec, σ_o_prior_vec=σ_o_vec, on_particles)

    results = _is_results_to_df(groups, is_results, n_particles, n_used)
    results.alpha .= α_hat
    results.a_p = a_p_vec
    results.b_p = b_p_vec
    results.mu_o_prior = μ_o_vec
    results.sigma_o_prior = σ_o_vec
    return results
end

"""
    fit_growth_2tp(df, reference, control_sequences; p_esc_prior, final_rank=1, n_particles=500,
                   target_ess=50.0, max_particles=10*n_particles,
                   cut_high_all=6000, cut_low_t0=35, polyt_n=4,
                   offtarget_sequences=load_offtarget_sequences(), seed=42,
                   alpha_bounds=(0.1, 1000.0)) -> DataFrame

Ablation of [`fit_growth`](@ref): the reference counts are added as a
timepoint at 0 doublings ([`append_reference_timepoint`](@ref)), then each
trajectory is restricted to only its earliest and `final_rank`-th-latest
distinct `cell_doublings` value (see [`restrict_to_endpoints`](@ref)). The
reference is thus part of the likelihood, and `o` has the default
`Normal(0, σ_o)` prior. `α` is fitted on the control trajectories restricted
to the same two timepoints ([`optimise_alpha_controls`](@ref)), and
importance sampling is adaptive as in `fit_growth`. Returns the same columns
as `fit_growth`, with `mu_o_prior` and `sigma_o_prior` set to `NaN`.
"""
function fit_growth_2tp(df::AbstractDataFrame, reference::AbstractDataFrame, control_sequences::AbstractSet{<:AbstractString};
    p_esc_prior::Function, final_rank::Int=1, n_particles::Int=500,
    target_ess::Float64=50.0, max_particles::Int=10 * n_particles,
    cut_high_all::Real=6000, cut_low_t0::Real=35, polyt_n::Int=4, offtarget_sequences::AbstractSet{<:AbstractString}=load_offtarget_sequences(),
    seed::Int=42, alpha_bounds::Tuple{Float64,Float64}=(0.1, 1000.0),
)::DataFrame
    df = append_reference_timepoint(df, reference)
    compute_kappa!(df, control_sequences)
    kept, _ = apply_count_cutoffs(df, reference; cut_high_all, cut_low_t0, offtarget_sequences)
    kept, _ = exclude_polyt_guides(kept; n=polyt_n)
    restricted = restrict_to_endpoints(kept; final_rank)
    trajectories, groups = build_trajectories(restricted)

    a_p_vec, b_p_vec = _beta_vectors(groups, p_esc_prior)
    is_control = [s in control_sequences for s in groups.sequence]
    α_hat = optimise_alpha_controls(trajectories[is_control]; α_bounds=alpha_bounds)
    is_results, n_used = importance_sample_all_adaptive(trajectories, α_hat;
        target_ess, batch_size=n_particles, max_particles, seed, a_p_vec, b_p_vec)

    results = _is_results_to_df(groups, is_results, n_particles, n_used)
    results.alpha .= α_hat
    results.a_p = a_p_vec
    results.b_p = b_p_vec
    results.mu_o_prior .= NaN
    results.sigma_o_prior .= NaN
    return results
end

"""
    fit_growth_naive(df, reference, control_sequences; final_rank=1, cut_high_all=6000,
                     cut_low_t0=35, polyt_n=4, offtarget_sequences=load_offtarget_sequences()) -> DataFrame

Model-free baseline: the reference counts are added as a timepoint at 0
doublings ([`append_reference_timepoint`](@ref)), and the growth effect `e`
is the log2 fold-change between the earliest and the `final_rank`-th latest
distinct `cell_doublings` value, divided by the cell doublings between them
([`naive_slope`](@ref), [`restrict_to_endpoints`](@ref)). Returns the same
columns as `fit_growth`; as `e_mean` is a point estimate, `e_std` is 0 and
the other model columns are `NaN`.
"""
function fit_growth_naive(df::AbstractDataFrame, reference::AbstractDataFrame, control_sequences::AbstractSet{<:AbstractString};
    final_rank::Int=1, cut_high_all::Real=6000, cut_low_t0::Real=35, polyt_n::Int=4,
    offtarget_sequences::AbstractSet{<:AbstractString}=load_offtarget_sequences(),
)::DataFrame
    df = append_reference_timepoint(df, reference)
    compute_kappa!(df, control_sequences)
    kept, _ = apply_count_cutoffs(df, reference; cut_high_all, cut_low_t0, offtarget_sequences)
    kept, _ = exclude_polyt_guides(kept; n=polyt_n)
    restricted = restrict_to_endpoints(kept; final_rank)
    trajectories, groups = build_trajectories(restricted)
    n = nrow(groups)

    results = hcat(groups, DataFrame(
        o_mean=fill(NaN, n), e_mean=naive_slopes(trajectories), ell_mean=fill(NaN, n),
        o_std=fill(NaN, n), e_std=fill(0.0, n), ell_std=fill(NaN, n),
        o_e_cov=fill(NaN, n), o_ell_cov=fill(NaN, n), e_ell_cov=fill(NaN, n),
        p_esc_mean=fill(NaN, n), p_esc_std=fill(NaN, n), ess=fill(NaN, n),
        n_particles_used=fill(0, n),
    ))
    results.alpha .= NaN
    results.a_p .= NaN
    results.b_p .= NaN
    results.mu_o_prior .= NaN
    results.sigma_o_prior .= NaN
    return results
end
