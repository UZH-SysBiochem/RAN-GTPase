"""
    CrisprGI

Growth-effect and genetic-interaction (GI) scoring of CRISPRi screens: data loading and
filtering (`data.jl`), the escaper-mixture growth model and its fitting pipelines (`growth.jl`,
`growth_pipeline.jl`, `fraction_growth.jl`), GI scoring (`gi.jl`, `gi_pipeline.jl`), batch and
copy-number correction (`batch.jl`, `copynumber.jl`) and false-positive rates (`fpr.jl`).
"""
module CrisprGI

export REQUIRED_COLUMNS, validate_schema, load_counts,
    REFERENCE_COLUMNS, REFERENCE_TIMEPOINT, load_reference_counts,
    reference_per_screen, append_reference_timepoint, split_reference_timepoint,
    NON_EXPRESSED_TIERS, load_control_sequences,
    compute_kappa!, apply_count_cutoffs, load_offtarget_sequences, exclude_polyt_guides, restrict_to_endpoints,
    TrajectoryData, build_trajectories

export σ_o, σ_e, μ_ℓ, σ_ℓ, E_TRUE_PRIOR, A_PESC, B_PESC,
    nb2_logpdf, nb2_score_and_curvature, growth_log_joint, growth_log_target,
    p_esc_prior_density, beta_working_logit_params, beta_pesc_logprior_ℓ,
    LaplaceResult, fit_laplace, laplace_marginal_loglik, optimise_alpha,
    control_marginal_loglik, optimise_alpha_controls,
    ISResult, ISWorkspace, importance_sample!, importance_sample, importance_sample_all,
    importance_sample_adaptive!, importance_sample_adaptive, importance_sample_all_adaptive,
    aggregate_observed, posterior_predictive_bands

export log2fc, lfc_to_effect, effect_to_lfc, naive_slope, naive_slopes

export fit_growth, fit_growth_2tp, fit_growth_naive

export FractionGrid, fraction_noise_sd, fraction_logprior, fraction_loglik_grid,
    fraction_posterior_summary, fraction_e_marginal

export ma_coords, exclude_low_ess_guides, exclude_low_ess_rows, sigma_bin_edges, normalise_residuals,
    SplineNullTrend, fit_null_trend_spline,
    bayes_pvalue, score_entities,
    membership_rows, guide_membership

export detrended_pair_draws, GIScoreMethod, score, ResidualScore, PolarScore, PCAScore, RPCAScore, SDNullModel, fit_pair_sd_null, GaussianSDNull,
    EntityType, score_entity_types, null_pvalue

export score_gi, prepare_gi, informative_genes, null_fpr

export BATCH1, BATCH2, midpoint_shifts, batch_residual_shifts

export E_EDGES, e_bin, cn_correct

include("data.jl")
include("estimators.jl")
include("growth.jl")
include("growth_pipeline.jl")
include("fraction_growth.jl")
include("gi.jl")
include("batch.jl")
include("copynumber.jl")
include("gi_pipeline.jl")
include("fpr.jl")

end # module
