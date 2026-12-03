"""
    growth.jl — escaper-mixture growth model and per-trajectory inference.

The code is organised in four sections:
  1. Model — log-joint density, NB2 log-pmf, and analytic score/curvature
     of the escaper-mixture growth model.
  2. Inference — Newton-Raphson MAP solver, Laplace approximation,
     marginal likelihood, and optimisation of the global α.
  3. Importance sampling — Laplace-initialised importance sampling for
     per-trajectory posterior summaries of (o, e, ℓ).
  4. Posterior predictive — Gaussian-moment-matched predictive count bands
     from an `ISResult`, for posterior predictive checks.

Notation: `o` (log₂ count offset), `e` (growth effect), `ℓ = logit(p_esc)`,
`α` (NB2 concentration; dispersion = 1/α).
"""

using Distributions: Normal, Cauchy, Beta, MvNormal, NegativeBinomial, truncated, logpdf, pdf
using Printf: @printf
using SpecialFunctions: loggamma, logbeta, digamma, trigamma
using Optim: optimize, Brent
using Random: AbstractRNG, MersenneTwister
using LinearAlgebra: Symmetric
using Statistics: mean, quantile
using DataFrames: DataFrame, combine, groupby, sort!

# ═════════════════════════════════════════════════════════════════════
# 1. MODEL
#
# Escaper-mixture growth model for a single guide trajectory:
#
#   o  ~ Normal(0, σ_o)                        [log₂ count offset]
#   e  ~ Normal(0, σ_e)                        [growth effect, working prior]
#   ℓ  ~ Normal(μ_ℓ, σ_ℓ)                       [logit p_esc]
#   p  = σ(ℓ)                                   [escaper fraction]
#   Aⱼ = 2^(e·xⱼ)                               [repressed sub-population factor]
#   gⱼ = (1-p)·Aⱼ + p                           [mixture]
#   λⱼ = 2^(o + κⱼ) · gⱼ
#   Cⱼ ~ NegativeBinomial2(mean = λⱼ, conc = α)
#
# The prior on e is a truncated Cauchy on [-1, ∞): heavier-tailed than a
# Normal, and with no mass below -1 (complete growth arrest). Normal(0, σ_e)
# serves as a working prior: it gives an analytic Newton-Raphson step and a
# Gaussian proposal for importance sampling. The actual prior enters only the
# importance weights (`growth_log_target`), not the MAP fit or the marginal
# likelihood of the global α.
#
# The escaper fraction p_esc is treated the same way: the working prior is
# Normal(μ_ℓ, σ_ℓ) on ℓ = logit(p_esc), while the actual prior is Beta(a, b) on
# p_esc ∈ [0, 1], applied only in the importance weights (transformed to the
# ℓ coordinate with the Jacobian p(1-p)). Beta coefficients can be given per
# (mutant, bio_rep).
# ═════════════════════════════════════════════════════════════════════

const σ_o = 1.0
const σ_e = 0.5
const μ_ℓ = -2.0
const σ_ℓ = 1.0

"Prior on the growth effect: truncated Cauchy(0, 0.1) on [-1, ∞)."
const E_TRUE_PRIOR = truncated(Cauchy(0.0, 0.1), -1.0, Inf)

# Default prior on p_esc: Beta(A_PESC, B_PESC), with mean A_PESC/(A_PESC+B_PESC).
# Used only in the importance weights; the working Normal-logit proposal is
# moment-matched to it per trajectory (see `beta_working_logit_params`).
# Per-(mutant, bio_rep) coefficients are passed as `a_p_vec`/`b_p_vec`.
const A_PESC = 2.0
const B_PESC = 14.0

# ── Stable logistic (avoids overflow for large negative ℓ) ─────────

@inline function _logistic(x::Float64)
    if x ≥ 0.0
        e = exp(-x)
        return 1.0 / (1.0 + e)
    else
        e = exp(x)
        return e / (1.0 + e)
    end
end

"""
    p_esc_prior_density(p, μ_ℓ_prior=μ_ℓ, σ_ℓ_prior=σ_ℓ)

Pushforward density of `p_esc = logistic(ℓ)` under `ℓ ~ Normal(μ_ℓ_prior,
σ_ℓ_prior)`, via the change-of-variables factor `1 / (p·(1-p))`.
"""
function p_esc_prior_density(p::Real, μ_ℓ_prior::Float64=μ_ℓ, σ_ℓ_prior::Float64=σ_ℓ)
    ℓ = log(p / (1.0 - p))
    return pdf(Normal(μ_ℓ_prior, σ_ℓ_prior), ℓ) / (p * (1.0 - p))
end

"""
    beta_working_logit_params(a, b) -> (μ_ℓ, σ_ℓ)

Parameters of the Normal-logit proposal whose mean and variance equal those
of `ℓ = logit(p)` for `p ~ Beta(a, b)`: `E[ℓ] = ψ(a) - ψ(b)` and
`Var[ℓ] = ψ′(a) + ψ′(b)`. Centres the working Laplace proposal on the Beta
prior, which keeps the importance weights well behaved.
"""
@inline function beta_working_logit_params(a::Float64, b::Float64)
    return digamma(a) - digamma(b), sqrt(trigamma(a) + trigamma(b))
end

"""
    beta_pesc_logprior_ℓ(ℓ, a, b) -> Float64

Log density at `ℓ` of the `Beta(a, b)` prior on `p = logistic(ℓ)`, pushed
forward to the ℓ (logit) coordinate via the Jacobian `dp/dℓ = p(1-p)`:
`log Beta(p; a, b) + log p + log(1-p) = a·log p + b·log(1-p) - logB(a, b)`.
"""
@inline function beta_pesc_logprior_ℓ(ℓ::Real, a::Float64, b::Float64)
    p = _logistic(Float64(ℓ))
    return a * log(p) + b * log1p(-p) - logbeta(a, b)
end

"""
    nb2_logpdf(k, λ, α)

Log-probability of `k` counts under the NB2 parameterisation:
mean = λ, variance = λ + λ²/α.

    log p(k | λ, α) = logΓ(k+α) - logΓ(k+1) - logΓ(α)
                    + α·log(α/(α+λ)) + k·log(λ/(α+λ))

When k = 0 and λ = 0 the last term is extended by continuity to 0.
"""
function nb2_logpdf(k::Integer, λ::Real, α::Real)
    norm = loggamma(k + α) - loggamma(k + 1) - loggamma(α)
    disp = α * log(α / (α + λ))
    count = k == 0 ? zero(λ) : k * log(λ / (α + λ))
    return norm + disp + count
end

"""
    nb2_score_and_curvature(y, λ, α) -> (score, curvature)

Per-observation score ∂ℓ/∂μ and curvature ∂²ℓ/∂μ² of the NB2 log-likelihood
with respect to the log₂-mean μ = log₂(λ). The ln(2) factors from the
base-2 link are absorbed here.

- score: `ln(2) · [y - (y + α) · p]` where `p = λ / (α + λ)`
- curvature: `-ln²(2) · (y + α) · p · (1 - p)` (always ≤ 0)
"""
@inline function nb2_score_and_curvature(y::Int, λ::Float64, α::Float64)
    ln2 = 0.6931471805599453
    p = λ / (α + λ)
    q = α / (α + λ)
    score = ln2 * (y - (y + α) * p)
    curvature = -(ln2 * ln2) * (y + α) * p * q
    return score, curvature
end

"Escaper-mixture log-joint using the given log-prior functions `e_logprior(e)` and `ℓ_logprior(ℓ)`."
@inline function _growth_log_joint(
    e_logprior::F, ℓ_logprior::G, traj::TrajectoryData, o::Real, e::Real, ℓ::Real, α::Real;
    μ_o_prior::Float64=0.0, σ_o_prior::Float64=σ_o,
) where {F,G}
    lj = logpdf(Normal(μ_o_prior, σ_o_prior), o) + e_logprior(e) + ℓ_logprior(ℓ)
    p = _logistic(Float64(ℓ))
    for i in eachindex(traj.counts)
        A = exp2(e * traj.x[i])
        g = (1.0 - p) * A + p
        λ = exp2(o + traj.kappa[i]) * g
        lj += nb2_logpdf(traj.counts[i], λ, α)
    end
    return lj
end

"""
    growth_log_joint(traj, o, e, ℓ, α) -> Float64

Log-joint density under the working priors `Normal(0, σ_e)` on `e` and
`Normal(μ_ℓ_prior, σ_ℓ_prior)` on `ℓ`. Used for the Newton-Raphson MAP fit
and the global-α marginal likelihood.
"""
growth_log_joint(traj::TrajectoryData, o::Real, e::Real, ℓ::Real, α::Real;
    μ_ℓ_prior::Float64=μ_ℓ, σ_ℓ_prior::Float64=σ_ℓ, μ_o_prior::Float64=0.0, σ_o_prior::Float64=σ_o) =
    _growth_log_joint(
        e -> logpdf(Normal(0, σ_e), e),
        ℓ -> logpdf(Normal(μ_ℓ_prior, σ_ℓ_prior), ℓ),
        traj, o, e, ℓ, α; μ_o_prior, σ_o_prior)

"""
    growth_log_target(traj, o, e, ℓ, α; a_p, b_p) -> Float64

Log-joint density under the actual priors: `E_TRUE_PRIOR` (truncated Cauchy)
on `e`, and `Beta(a_p, b_p)` on `p_esc = logistic(ℓ)` (transformed to the ℓ
coordinate). Used only for the importance weights; `-Inf` for `e < -1`.
"""
growth_log_target(traj::TrajectoryData, o::Real, e::Real, ℓ::Real, α::Real;
    a_p::Float64=A_PESC, b_p::Float64=B_PESC, μ_o_prior::Float64=0.0, σ_o_prior::Float64=σ_o) =
    _growth_log_joint(
        e -> logpdf(E_TRUE_PRIOR, e),
        ℓ -> beta_pesc_logprior_ℓ(ℓ, a_p, b_p),
        traj, o, e, ℓ, α; μ_o_prior, σ_o_prior)

# ═════════════════════════════════════════════════════════════════════
# 2. INFERENCE
#
# Laplace approximation for (o, e, ℓ) per trajectory under the working
# prior, and the resulting marginal likelihood, which is maximised over the
# global α.
# ═════════════════════════════════════════════════════════════════════

"""
    LaplaceResult

MAP estimate and 3×3 precision (upper triangle) under the working prior.

Fields:
- `o_map`, `e_map`, `ℓ_map`: MAP estimates.
- `P11..P33`: upper triangle of the observed precision matrix
  (negative Hessian at the MAP). Order: (o, e, ℓ).
- `converged`: whether Newton-Raphson met the tolerance.
"""
struct LaplaceResult
    o_map::Float64
    e_map::Float64
    ℓ_map::Float64
    P11::Float64
    P12::Float64
    P13::Float64
    P22::Float64
    P23::Float64
    P33::Float64
    converged::Bool
end

"""
    solve_3x3_spd(P11,P12,P13,P22,P23,P33, g1,g2,g3; max_step=2.0, ridge0=0.0)

Solve a 3×3 symmetric positive-definite system `P δ = g` via Cholesky.
If the matrix is not PD, a small ridge is added to the diagonal and the
factorisation is retried. Returns `(δ1, δ2, δ3)` after uniform trust-region
scaling so that `max(|δ_i|) ≤ max_step`.
"""
@inline function solve_3x3_spd(
    P11::Float64, P12::Float64, P13::Float64,
    P22::Float64, P23::Float64,
    P33::Float64,
    g1::Float64, g2::Float64, g3::Float64;
    max_step::Float64=2.0, ridge0::Float64=0.0,
)
    ridge = ridge0
    L11 = L21 = L22 = L31 = L32 = L33 = 0.0
    while true
        a11 = P11 + ridge
        a22 = P22 + ridge
        a33 = P33 + ridge
        d11 = a11
        if d11 ≤ 0.0
            ridge = ridge == 0.0 ? 1e-6 : ridge * 10.0
            continue
        end
        L11 = sqrt(d11)
        L21 = P12 / L11
        L31 = P13 / L11
        d22 = a22 - L21 * L21
        if d22 ≤ 0.0
            ridge = ridge == 0.0 ? 1e-6 : ridge * 10.0
            continue
        end
        L22 = sqrt(d22)
        L32 = (P23 - L31 * L21) / L22
        d33 = a33 - L31 * L31 - L32 * L32
        if d33 ≤ 0.0
            ridge = ridge == 0.0 ? 1e-6 : ridge * 10.0
            continue
        end
        L33 = sqrt(d33)
        break
    end

    y1 = g1 / L11
    y2 = (g2 - L21 * y1) / L22
    y3 = (g3 - L31 * y1 - L32 * y2) / L33
    δ3 = y3 / L33
    δ2 = (y2 - L32 * δ3) / L22
    δ1 = (y1 - L21 * δ2 - L31 * δ3) / L11

    s = max(abs(δ1), abs(δ2), abs(δ3))
    if s > max_step
        sc = max_step / s
        δ1 *= sc
        δ2 *= sc
        δ3 *= sc
    end
    return δ1, δ2, δ3
end

const _LN2 = 0.6931471805599453

"""
    fit_laplace(traj, α; max_iter=40, tol=1e-5)

MAP estimate of (o, e, ℓ) under the working prior, with the 3×3 precision
matrix at the mode, using Newton-Raphson with analytic gradient and Hessian
(including the nonlinear s·∂²μ contribution). Trust-region damping caps
the step size; a backtracking line search on the log-joint guards against
overshoot; non-PD precisions are stabilised with a ridge in `solve_3x3_spd`.
"""
function fit_laplace(traj::TrajectoryData, α::Float64;
    max_iter::Int=40, tol::Float64=1e-5,
    μ_ℓ_prior::Float64=μ_ℓ, σ_ℓ_prior::Float64=σ_ℓ, μ_o_prior::Float64=0.0, σ_o_prior::Float64=σ_o,
)
    o = μ_o_prior
    e = 0.0
    ℓ = μ_ℓ_prior
    P11 = P12 = P13 = P22 = P23 = P33 = 0.0
    converged = false

    inv_σo² = 1.0 / (σ_o_prior * σ_o_prior)
    inv_σe² = 1.0 / (σ_e * σ_e)
    inv_σℓ² = 1.0 / (σ_ℓ_prior * σ_ℓ_prior)

    STEP_CAP = 1.0

    f_cur = growth_log_joint(traj, o, e, ℓ, α; μ_ℓ_prior, σ_ℓ_prior, μ_o_prior, σ_o_prior)

    for _ in 1:max_iter
        p = _logistic(ℓ)
        omp = 1.0 - p
        pq = p * omp

        go = -(o - μ_o_prior) * inv_σo²
        ge = -e * inv_σe²
        gℓ = -(ℓ - μ_ℓ_prior) * inv_σℓ²
        P11 = inv_σo²
        P12 = 0.0
        P13 = 0.0
        P22 = inv_σe²
        P23 = 0.0
        P33 = inv_σℓ²

        for j in eachindex(traj.counts)
            xj = traj.x[j]
            A = exp2(e * xj)
            g = omp * A + p
            invg = 1.0 / g
            invg2 = invg * invg
            λ = exp2(o + traj.kappa[j]) * g

            s, c = nb2_score_and_curvature(traj.counts[j], λ, α)

            μ_o = 1.0
            μ_e = omp * A * xj * invg
            μ_ℓv = pq * (1.0 - A) * invg / _LN2

            μ_ee = _LN2 * xj * xj * omp * A * p * invg2
            μ_eℓ = -pq * A * xj * invg2
            μ_ℓℓ = pq * (1.0 - A) * (A * omp * omp - p * p) * invg2 / _LN2

            go += s * μ_o
            ge += s * μ_e
            gℓ += s * μ_ℓv

            P11 -= c * μ_o * μ_o
            P12 -= c * μ_o * μ_e
            P13 -= c * μ_o * μ_ℓv
            P22 -= c * μ_e * μ_e + s * μ_ee
            P23 -= c * μ_e * μ_ℓv + s * μ_eℓ
            P33 -= c * μ_ℓv * μ_ℓv + s * μ_ℓℓ
        end

        δo, δe, δℓ = solve_3x3_spd(P11, P12, P13, P22, P23, P33, go, ge, gℓ; max_step=STEP_CAP)

        step = 1.0
        f_new = -Inf
        o_new = e_new = ℓ_new = 0.0
        for _ls in 1:20
            o_new = o + step * δo
            e_new = e + step * δe
            ℓ_new = ℓ + step * δℓ
            f_new = growth_log_joint(traj, o_new, e_new, ℓ_new, α; μ_ℓ_prior, σ_ℓ_prior, μ_o_prior, σ_o_prior)
            isfinite(f_new) && f_new ≥ f_cur && break
            step *= 0.5
        end
        o, e, ℓ = o_new, e_new, ℓ_new
        f_cur = f_new

        if abs(step * δo) < tol && abs(step * δe) < tol && abs(step * δℓ) < tol
            converged = true
            break
        end
    end

    return LaplaceResult(o, e, ℓ, P11, P12, P13, P22, P23, P33, converged)
end

@inline function _det_sym3(P11, P12, P13, P22, P23, P33)
    return P11 * (P22 * P33 - P23 * P23) -
           P12 * (P12 * P33 - P23 * P13) +
           P13 * (P12 * P23 - P22 * P13)
end

"""
    laplace_marginal_loglik(traj, α)

Laplace-approximated log marginal likelihood under the working prior:

    log p(data | α) ≈ log p(data, ô, ê, ℓ̂ | α) + (3/2)·log(2π) - ½·log det(P)
"""
function laplace_marginal_loglik(traj::TrajectoryData, α::Float64;
    μ_ℓ_prior::Float64=μ_ℓ, σ_ℓ_prior::Float64=σ_ℓ, μ_o_prior::Float64=0.0, σ_o_prior::Float64=σ_o,
)
    lap = fit_laplace(traj, α; μ_ℓ_prior, σ_ℓ_prior, μ_o_prior, σ_o_prior)
    lj = growth_log_joint(traj, lap.o_map, lap.e_map, lap.ℓ_map, α; μ_ℓ_prior, σ_ℓ_prior, μ_o_prior, σ_o_prior)
    detP = max(_det_sym3(lap.P11, lap.P12, lap.P13, lap.P22, lap.P23, lap.P33), 1e-12)
    return lj + 1.5 * log(2π) - 0.5 * log(detP)
end

"""
    optimise_alpha(trajectories; α_bounds=(0.1, 1000.0))

Fit the global NB2 concentration α by maximising the Laplace-approximated
marginal likelihood (under the working prior) summed over all
trajectories. Multi-threaded over trajectories; Brent's method (univariate
bounded optimisation) over α.
"""
function optimise_alpha(
    trajectories::Vector{TrajectoryData};
    α_bounds::Tuple{Float64,Float64}=(0.1, 1000.0),
    a_p_vec::Union{Vector{Float64},Nothing}=nothing,
    b_p_vec::Union{Vector{Float64},Nothing}=nothing,
)
    function neg_marginal_loglik(α)
        mll_parts = zeros(Threads.maxthreadid())
        Threads.@threads :static for i in eachindex(trajectories)
            a_p = isnothing(a_p_vec) ? A_PESC : a_p_vec[i]
            b_p = isnothing(b_p_vec) ? B_PESC : b_p_vec[i]
            μ_ℓ_prior, σ_ℓ_prior = beta_working_logit_params(a_p, b_p)
            mll_parts[Threads.threadid()] += laplace_marginal_loglik(trajectories[i], α; μ_ℓ_prior, σ_ℓ_prior)
        end
        return -sum(mll_parts)
    end
    return optimize(neg_marginal_loglik, α_bounds[1], α_bounds[2], Brent())
end

"""
    control_marginal_loglik(traj, α; n_grid=161, span=16.0)

Log marginal likelihood (up to an α-independent constant) of a control
trajectory (`e = 0`, so `o ~ Normal(0, σ_o)` is the only latent variable):
trapezoidal integral over `o` on a grid of ±`span` posterior SDs around the
Newton mode.
"""
function control_marginal_loglik(traj::TrajectoryData, α::Float64; n_grid::Int=161, span::Float64=16.0)
    T = length(traj.counts)
    inv_σ2 = 1.0 / σ_o^2
    o = mean(log2.(traj.counts .+ 0.5) .- traj.kappa)
    P = inv_σ2
    for _ in 1:30
        g = -o * inv_σ2
        P = inv_σ2
        for j in 1:T
            s, c = nb2_score_and_curvature(traj.counts[j], exp2(o + traj.kappa[j]), α)
            g += s
            P -= c
        end
        δ = clamp(g / P, -1.0, 1.0)
        o += δ
        abs(δ) < 1e-8 && break
    end
    grid = range(o - span / sqrt(P), o + span / sqrt(P); length=n_grid)
    lw = Vector{Float64}(undef, n_grid)
    for (k, og) in enumerate(grid)
        acc = -0.5 * og * og * inv_σ2
        for j in 1:T
            logλ = _LN2 * (og + traj.kappa[j])
            acc += traj.counts[j] * logλ - (α + traj.counts[j]) * log(α + exp(logλ))
        end
        lw[k] = acc
    end
    m = maximum(lw)
    const_part = T * α * log(α) - T * loggamma(α) + sum(loggamma(y + α) for y in traj.counts)
    return const_part + m + log(sum(w -> exp(w - m), lw) * step(grid)) - log(σ_o * sqrt(2π))
end

"""
    optimise_alpha_controls(control_trajectories; α_bounds=(0.1, 1000.0)) -> Float64

Global NB2 concentration α as the maximum of the summed control-trajectory
marginal likelihoods ([`control_marginal_loglik`](@ref)); Brent over `log α`.
Multi-threaded over trajectories.
"""
function optimise_alpha_controls(
    control_trajectories::Vector{TrajectoryData};
    α_bounds::Tuple{Float64,Float64}=(0.1, 1000.0),
)
    function neg_loglik(logα)
        α = exp(logα)
        parts = zeros(Threads.maxthreadid())
        Threads.@threads :static for i in eachindex(control_trajectories)
            parts[Threads.threadid()] += control_marginal_loglik(control_trajectories[i], α)
        end
        return -sum(parts)
    end
    res = optimize(neg_loglik, log(α_bounds[1]), log(α_bounds[2]), Brent(); rel_tol=1e-4, abs_tol=1e-4)
    return exp(res.minimizer)
end


# ═════════════════════════════════════════════════════════════════════
# 3. IMPORTANCE SAMPLING
#
# Proposal precision P_q = P/inflate is Cholesky-factored as L Lᵀ
# (lower-triangular). Sampling and density evaluation use the z-trick:
#
#   draw z ~ N(0, I_3); back-solve L' w = z; θ = mode + w
#   log q(θ) = log|L| - (3/2) log(2π) - ½ ‖z‖²
#
# Importance weights use the log-joint under the actual priors
# (`growth_log_target`: truncated Cauchy on e, Beta on p_esc) minus log q,
# so the weighted particles target the posterior under the actual priors
# although the proposal is built under the working (Normal) priors.
# ═════════════════════════════════════════════════════════════════════

"""
    ISResult

Weighted posterior summary from importance sampling for a single trajectory.
`e_cloud` optionally holds `k_save` equal-weight posterior draws of `e`
(systematic resampling of the particles; empty if `k_save=0`, the default),
for downstream steps that need non-Gaussian posterior draws of `e` rather
than its weighted mean and SD (e.g. GI scoring, see [`score_gi`](@ref)).
"""
struct ISResult
    o_mean::Float64
    e_mean::Float64
    ℓ_mean::Float64
    o_std::Float64
    e_std::Float64
    ℓ_std::Float64
    o_e_cov::Float64
    o_ℓ_cov::Float64
    e_ℓ_cov::Float64
    p_esc_mean::Float64    # mean of σ(ℓ) under the weighted particles
    p_esc_std::Float64     # std of σ(ℓ) under the weighted particles
    ess::Float64
    e_cloud::Vector{Float64}
end

"""
    ISWorkspace

Pre-allocated buffers for importance sampling, reused across trajectories.
Create once per thread; pass to `importance_sample!`.
"""
struct ISWorkspace
    particles_o::Vector{Float64}
    particles_e::Vector{Float64}
    particles_ℓ::Vector{Float64}
    log_w::Vector{Float64}
    w::Vector{Float64}
    n_particles::Int
end

ISWorkspace(n_particles::Int) = ISWorkspace(
    Vector{Float64}(undef, n_particles),
    Vector{Float64}(undef, n_particles),
    Vector{Float64}(undef, n_particles),
    Vector{Float64}(undef, n_particles),
    Vector{Float64}(undef, n_particles),
    n_particles,
)

"""
    cholesky_3x3(A11, A12, A13, A22, A23, A33) -> (L11, L21, L31, L22, L32, L33)

Lower-triangular Cholesky factor of a 3×3 SPD matrix. A small ridge is
added if a negative pivot is encountered.
"""
@inline function cholesky_3x3(
    A11::Float64, A12::Float64, A13::Float64,
    A22::Float64, A23::Float64,
    A33::Float64,
)
    ridge = 0.0
    while true
        d11 = A11 + ridge
        d11 > 0.0 || (ridge = ridge == 0.0 ? 1e-8 : ridge * 10.0; continue)
        L11 = sqrt(d11)
        L21 = A12 / L11
        L31 = A13 / L11
        d22 = A22 + ridge - L21 * L21
        d22 > 0.0 || (ridge = ridge == 0.0 ? 1e-8 : ridge * 10.0; continue)
        L22 = sqrt(d22)
        L32 = (A23 - L31 * L21) / L22
        d33 = A33 + ridge - L31 * L31 - L32 * L32
        d33 > 0.0 || (ridge = ridge == 0.0 ? 1e-8 : ridge * 10.0; continue)
        L33 = sqrt(d33)
        return L11, L21, L31, L22, L32, L33
    end
end

"""
    systematic_resample!(dst, vals, w, rng)

Systematic (low-variance) resampling of `vals` into `dst` according to
normalised weights `w` (summing to 1). Draws one uniform offset and places
`length(dst)` equally-spaced pointers, walking the CDF once.
"""
function systematic_resample!(
    dst::AbstractVector{Float64}, vals::AbstractVector{Float64},
    w::AbstractVector{Float64}, rng::AbstractRNG,
)
    K = length(dst)
    n = length(w)
    invK = 1.0 / K
    u = rand(rng) * invK
    c = w[1]
    j = 1
    @inbounds for i in 1:K
        target = u + (i - 1) * invK
        while target > c && j < n
            j += 1
            c += w[j]
        end
        dst[i] = vals[j]
    end
    return dst
end

"""
    ISProposal

Cholesky-factored Gaussian proposal `N(mode, inflate·P⁻¹)`, built once per
trajectory from a Laplace fit, so that `importance_sample_adaptive!` can draw
all its batches from the same proposal.
"""
struct ISProposal
    lap::LaplaceResult
    L11::Float64
    L21::Float64
    L31::Float64
    L22::Float64
    L32::Float64
    L33::Float64
    log_norm_q::Float64
end

"Fits the Laplace mode/precision under the working prior and Cholesky-factors the inflated proposal precision."
function _fit_is_proposal(
    traj::TrajectoryData, α::Float64;
    inflate::Float64, a_p::Float64, b_p::Float64, μ_o_prior::Float64, σ_o_prior::Float64,
)
    μ_ℓ_prior, σ_ℓ_prior = beta_working_logit_params(a_p, b_p)
    lap = fit_laplace(traj, α; μ_ℓ_prior, σ_ℓ_prior, μ_o_prior, σ_o_prior)
    L11, L21, L31, L22, L32, L33 = cholesky_3x3(
        lap.P11 / inflate, lap.P12 / inflate, lap.P13 / inflate,
        lap.P22 / inflate, lap.P23 / inflate,
        lap.P33 / inflate,
    )
    log_norm_q = log(L11) + log(L22) + log(L33) - 1.5 * log(2π)
    return ISProposal(lap, L11, L21, L31, L22, L32, L33, log_norm_q)
end

"Draws `n` particles from `prop` into `ws` slots `offset+1:offset+n`, filling `ws.particles_*`/`ws.log_w` (importance weight = `growth_log_target` − log q)."
function _draw_particles!(
    ws::ISWorkspace, offset::Int, n::Int, prop::ISProposal,
    traj::TrajectoryData, α::Float64, rng::AbstractRNG;
    a_p::Float64, b_p::Float64, μ_o_prior::Float64, σ_o_prior::Float64,
)
    lap = prop.lap
    @inbounds for k in (offset+1):(offset+n)
        z1 = randn(rng)
        z2 = randn(rng)
        z3 = randn(rng)
        w3 = z3 / prop.L33
        w2 = (z2 - prop.L32 * w3) / prop.L22
        w1 = (z1 - prop.L21 * w2 - prop.L31 * w3) / prop.L11
        o = lap.o_map + w1
        e = lap.e_map + w2
        ℓ = lap.ℓ_map + w3
        ws.particles_o[k] = o
        ws.particles_e[k] = e
        ws.particles_ℓ[k] = ℓ

        log_q = prop.log_norm_q - 0.5 * (z1 * z1 + z2 * z2 + z3 * z3)
        ws.log_w[k] = growth_log_target(traj, o, e, ℓ, α; a_p, b_p, μ_o_prior, σ_o_prior) - log_q
    end
    return nothing
end

"Self-normalised importance weights, moments and ESS over the first `n` slots of `ws`, plus `k_save` resampled draws of `e` (`e_cloud`)."
function _finalise_is(ws::ISWorkspace, n::Int, rng::AbstractRNG; k_save::Int=0)
    max_w = -Inf
    @inbounds for k in 1:n
        max_w = max(max_w, ws.log_w[k])
    end
    s = 0.0
    @inbounds for k in 1:n
        ws.w[k] = exp(ws.log_w[k] - max_w)
        s += ws.w[k]
    end
    inv_s = 1.0 / s
    ess_denom = 0.0
    @inbounds for k in 1:n
        ws.w[k] *= inv_s
        ess_denom += ws.w[k] * ws.w[k]
    end
    ess = 1.0 / ess_denom

    o_m = 0.0
    e_m = 0.0
    ℓ_m = 0.0
    p_m = 0.0
    @inbounds for k in 1:n
        wk = ws.w[k]
        o_m += wk * ws.particles_o[k]
        e_m += wk * ws.particles_e[k]
        ℓ_m += wk * ws.particles_ℓ[k]
        p_m += wk * _logistic(ws.particles_ℓ[k])
    end

    o_v = 0.0
    e_v = 0.0
    ℓ_v = 0.0
    p_v = 0.0
    oe_c = 0.0
    oℓ_c = 0.0
    eℓ_c = 0.0
    @inbounds for k in 1:n
        δo = ws.particles_o[k] - o_m
        δe = ws.particles_e[k] - e_m
        δℓ = ws.particles_ℓ[k] - ℓ_m
        δp = _logistic(ws.particles_ℓ[k]) - p_m
        wk = ws.w[k]
        o_v += wk * δo * δo
        e_v += wk * δe * δe
        ℓ_v += wk * δℓ * δℓ
        p_v += wk * δp * δp
        oe_c += wk * δo * δe
        oℓ_c += wk * δo * δℓ
        eℓ_c += wk * δe * δℓ
    end

    e_cloud = Vector{Float64}(undef, k_save)
    if k_save > 0
        systematic_resample!(e_cloud, view(ws.particles_e, 1:n), view(ws.w, 1:n), rng)
    end

    return ISResult(
        o_m, e_m, ℓ_m,
        sqrt(o_v), sqrt(e_v), sqrt(ℓ_v),
        oe_c, oℓ_c, eℓ_c,
        p_m, sqrt(p_v), ess, e_cloud,
    )
end

"""
    importance_sample!(ws, traj, α, rng; inflate=3.0, k_save=0) -> ISResult

In-place importance sampling using pre-allocated `ws::ISWorkspace`.

The proposal `q = N(mode, inflate · P⁻¹)` is built from the Laplace fit
under the working prior. The importance weight is the log-joint under the
actual priors (`growth_log_target`) minus log q, so particles with `e < -1`
get weight 0. `inflate > 1` widens the proposal for better coverage of the
tails. If `k_save > 0`, `ISResult.e_cloud` holds `k_save` equal-weight draws
of `e`, obtained by systematic resampling (`systematic_resample!`); this
changes the format of the weighted particles, not their information content.
"""
function importance_sample!(
    ws::ISWorkspace, traj::TrajectoryData, α::Float64, rng::AbstractRNG;
    inflate::Float64=3.0, k_save::Int=0,
    a_p::Float64=A_PESC, b_p::Float64=B_PESC, μ_o_prior::Float64=0.0, σ_o_prior::Float64=σ_o,
)
    n = ws.n_particles
    prop = _fit_is_proposal(traj, α; inflate, a_p, b_p, μ_o_prior, σ_o_prior)
    _draw_particles!(ws, 0, n, prop, traj, α, rng; a_p, b_p, μ_o_prior, σ_o_prior)
    return _finalise_is(ws, n, rng; k_save)
end

"""
    importance_sample(traj, α, n_particles, rng; inflate=3.0, k_save=0) -> ISResult

Convenience wrapper that allocates a fresh workspace.
For batch use, prefer `importance_sample!` with a reusable `ISWorkspace`.
"""
function importance_sample(
    traj::TrajectoryData, α::Float64, n_particles::Int, rng::AbstractRNG;
    inflate::Float64=3.0, k_save::Int=0,
    a_p::Float64=A_PESC, b_p::Float64=B_PESC, μ_o_prior::Float64=0.0, σ_o_prior::Float64=σ_o,
)
    ws = ISWorkspace(n_particles)
    return importance_sample!(ws, traj, α, rng; inflate, k_save, a_p, b_p, μ_o_prior, σ_o_prior)
end

"""
    importance_sample_adaptive!(ws, traj, α, rng; target_ess=50.0, batch_size=ws.n_particles,
                                 inflate=3.0, k_save=0) -> (ISResult, n_used)

Like [`importance_sample!`](@ref), but adds particles in batches of
`batch_size`, all drawn from the same Laplace proposal and pooled, until the
`ess` reaches `target_ess` or the workspace capacity `ws.n_particles` is
reached. Trajectories with a well-matched proposal thus stop after the first
batch, while the others get more particles.

`ws` must be sized to the maximum number of particles (`ws.n_particles` is
the cap). Returns `(ISResult, n_used)`, where `n_used ≤ ws.n_particles` is
the number of particles drawn.
"""
function importance_sample_adaptive!(
    ws::ISWorkspace, traj::TrajectoryData, α::Float64, rng::AbstractRNG;
    target_ess::Float64=50.0, batch_size::Int=ws.n_particles,
    inflate::Float64=3.0, k_save::Int=0,
    a_p::Float64=A_PESC, b_p::Float64=B_PESC, μ_o_prior::Float64=0.0, σ_o_prior::Float64=σ_o,
)
    max_particles = ws.n_particles
    prop = _fit_is_proposal(traj, α; inflate, a_p, b_p, μ_o_prior, σ_o_prior)

    n_used = 0
    result = nothing
    while true
        this_batch = min(batch_size, max_particles - n_used)
        _draw_particles!(ws, n_used, this_batch, prop, traj, α, rng; a_p, b_p, μ_o_prior, σ_o_prior)
        n_used += this_batch
        result = _finalise_is(ws, n_used, rng; k_save)
        (result.ess ≥ target_ess || n_used ≥ max_particles) && break
    end
    return result, n_used
end

"""
    importance_sample_adaptive(traj, α, rng; target_ess=50.0, batch_size=500,
                                max_particles=10*batch_size, inflate=3.0, k_save=0) -> (ISResult, n_used)

Convenience wrapper that allocates a fresh `ISWorkspace(max_particles)`.
For batch use, prefer `importance_sample_adaptive!` with a reusable
workspace sized to `max_particles`.
"""
function importance_sample_adaptive(
    traj::TrajectoryData, α::Float64, rng::AbstractRNG;
    target_ess::Float64=50.0, batch_size::Int=500, max_particles::Int=10 * batch_size,
    inflate::Float64=3.0, k_save::Int=0,
    a_p::Float64=A_PESC, b_p::Float64=B_PESC, μ_o_prior::Float64=0.0, σ_o_prior::Float64=σ_o,
)
    ws = ISWorkspace(max_particles)
    return importance_sample_adaptive!(ws, traj, α, rng; target_ess, batch_size, inflate, k_save, a_p, b_p, μ_o_prior, σ_o_prior)
end

"""
    importance_sample_all(trajectories, α, n_particles;
                          inflate=3.0, seed=0, progress_every=0, k_save=0)

Multi-threaded batch driver: each thread gets its own pre-allocated
workspace and seeded RNG. If `progress_every > 0`, prints a progress line
every `progress_every` trajectories. `k_save` is forwarded to
[`importance_sample!`](@ref) (each trajectory gets its own `e_cloud`, empty
if `k_save=0`). As importance sampling is fast, posterior draws are not
stored on disk; callers that need them re-run it with `k_save > 0`.
"""
function importance_sample_all(
    trajectories::Vector{TrajectoryData}, α::Float64, n_particles::Int;
    inflate::Float64=3.0, seed::Int=0, progress_every::Int=0, k_save::Int=0,
    a_p_vec::Union{Vector{Float64},Nothing}=nothing,
    b_p_vec::Union{Vector{Float64},Nothing}=nothing,
    μ_o_prior_vec::Union{Vector{Float64},Nothing}=nothing,
    σ_o_prior_vec::Union{Vector{Float64},Nothing}=nothing,
    σ_o_prior::Float64=σ_o,
)
    n = length(trajectories)
    results = Vector{ISResult}(undef, n)

    nt = Threads.maxthreadid()
    workspaces = [ISWorkspace(n_particles) for _ in 1:nt]
    rngs = [MersenneTwister(seed + t) for t in 1:nt]

    done = Threads.Atomic{Int}(0)
    t0 = time()

    Threads.@threads :static for i in eachindex(trajectories)
        tid = Threads.threadid()
        a_p = isnothing(a_p_vec) ? A_PESC : a_p_vec[i]
        b_p = isnothing(b_p_vec) ? B_PESC : b_p_vec[i]
        μ_o_prior = isnothing(μ_o_prior_vec) ? 0.0 : μ_o_prior_vec[i]
        σ_o_prior_i = isnothing(σ_o_prior_vec) ? σ_o_prior : σ_o_prior_vec[i]
        results[i] = importance_sample!(workspaces[tid], trajectories[i], α, rngs[tid]; inflate, k_save, a_p, b_p, μ_o_prior, σ_o_prior=σ_o_prior_i)

        if progress_every > 0
            d = Threads.atomic_add!(done, 1) + 1
            if d % progress_every == 0 || d == n
                @printf("  %d / %d  (%.1fs)\r", d, n, time() - t0)
            end
        end
    end

    if progress_every > 0
        println()
    end

    return results
end

"""
    importance_sample_all_adaptive(trajectories, α; target_ess=50.0, batch_size=500,
                                    max_particles=10*batch_size, inflate=3.0, seed=0,
                                    progress_every=0, k_save=0) -> (results, n_used)

Multi-threaded batch driver for [`importance_sample_adaptive!`](@ref):
each thread gets its own pre-allocated `ISWorkspace(max_particles)` and
seeded RNG. Returns `(results::Vector{ISResult}, n_used::Vector{Int})`, where
`n_used[i] ≤ max_particles` is the number of particles used for trajectory
`i`. Keywords are forwarded as in `importance_sample_all` (`a_p_vec`,
`b_p_vec`, `μ_o_prior_vec`, `σ_o_prior_vec`/`σ_o_prior`). If given,
`on_particles(i, e, w)` is called from the worker thread when trajectory `i`
is finished, with views of its `e` particles and normalised weights. The
views are valid only during the call, and the function must be thread-safe
(e.g. write to row `i` of a preallocated array). This gives exact weighted
posterior probabilities without storing the particles.
"""
function importance_sample_all_adaptive(
    trajectories::Vector{TrajectoryData}, α::Float64;
    target_ess::Float64=50.0, batch_size::Int=500, max_particles::Int=10 * batch_size,
    inflate::Float64=3.0, seed::Int=0, progress_every::Int=0, k_save::Int=0,
    a_p_vec::Union{Vector{Float64},Nothing}=nothing,
    b_p_vec::Union{Vector{Float64},Nothing}=nothing,
    μ_o_prior_vec::Union{Vector{Float64},Nothing}=nothing,
    σ_o_prior_vec::Union{Vector{Float64},Nothing}=nothing,
    σ_o_prior::Float64=σ_o,
    on_particles::Union{Function,Nothing}=nothing,
)
    n = length(trajectories)
    results = Vector{ISResult}(undef, n)
    n_used = Vector{Int}(undef, n)

    nt = Threads.maxthreadid()
    workspaces = [ISWorkspace(max_particles) for _ in 1:nt]
    rngs = [MersenneTwister(seed + t) for t in 1:nt]

    done = Threads.Atomic{Int}(0)
    t0 = time()

    Threads.@threads :static for i in eachindex(trajectories)
        tid = Threads.threadid()
        a_p = isnothing(a_p_vec) ? A_PESC : a_p_vec[i]
        b_p = isnothing(b_p_vec) ? B_PESC : b_p_vec[i]
        μ_o_prior = isnothing(μ_o_prior_vec) ? 0.0 : μ_o_prior_vec[i]
        σ_o_prior_i = isnothing(σ_o_prior_vec) ? σ_o_prior : σ_o_prior_vec[i]
        results[i], n_used[i] = importance_sample_adaptive!(
            workspaces[tid], trajectories[i], α, rngs[tid];
            target_ess, batch_size, inflate, k_save, a_p, b_p, μ_o_prior, σ_o_prior=σ_o_prior_i)
        if !isnothing(on_particles)
            nu = n_used[i]
            on_particles(i, view(workspaces[tid].particles_e, 1:nu), view(workspaces[tid].w, 1:nu))
        end

        if progress_every > 0
            d = Threads.atomic_add!(done, 1) + 1
            if d % progress_every == 0 || d == n
                @printf("  %d / %d  (%.1fs)\r", d, n, time() - t0)
            end
        end
    end

    if progress_every > 0
        println()
    end

    return results, n_used
end

# ═════════════════════════════════════════════════════════════════════
# 4. POSTERIOR PREDICTIVE
#
# `ISResult` stores the weighted Gaussian moments of (o, e, ℓ), not the
# particles, so the predictive draws below approximate the posterior by
# N(mean, cov).
# ═════════════════════════════════════════════════════════════════════

"""
    aggregate_observed(traj::TrajectoryData; normalise=false) -> DataFrame

Observed counts aggregated over replicates sharing the same `x` (elapsed
doublings): mean/min/max per distinct `x`, sorted by `x`. For overlaying
observed data on predictive bands from `posterior_predictive_bands`. If
`normalise=true`, aggregates `log2(count+1) - kappa` (kappa-normalised,
control-guide-median-relative log2 abundance) instead of raw counts.
"""
function aggregate_observed(traj::TrajectoryData; normalise::Bool=false)::DataFrame
    values = normalise ? log2.(traj.counts .+ 1) .- traj.kappa : Float64.(traj.counts)
    agg = combine(
        groupby(DataFrame(x=traj.x, count=values), :x),
        :count => mean => :count_mean,
        :count => minimum => :count_lo,
        :count => maximum => :count_hi,
    )
    sort!(agg, :x)
    return agg
end

"""
    posterior_predictive_bands(traj, is, α; n_sim=500, rng=MersenneTwister(0), normalise=false, xs=nothing, kappa_at=nothing) -> DataFrame

Approximate posterior predictive count quantile bands for `traj`, treating
`is::ISResult` as a `MvNormal(mean, cov)` posterior over `(o, e, ℓ)` (see
note above). Draws `n_sim` parameter samples, simulates NB2 counts at each
distinct `x` in `traj` (using that group's first `kappa`), and returns a
`DataFrame` with columns `x, lo95, lo50, med, hi50, hi95`. If `normalise=true`,
quantiles are computed on `log2(count+1) - kappa` (kappa-normalised) instead
of raw simulated counts.

`xs`, if given, replaces the `x` values of `traj` as the simulated points
(e.g. to predict at the reference point `x = 0`, which is not part of the
fitted trajectory). The `kappa` of any `x` in `xs` that is not in `traj` must
be given in `kappa_at` (a lookup from `x` to `kappa`).
"""
function posterior_predictive_bands(
    traj::TrajectoryData, is::ISResult, α::Real;
    n_sim::Int=500, rng::AbstractRNG=MersenneTwister(0), normalise::Bool=false,
    xs::Union{Nothing,AbstractVector{<:Real}}=nothing,
    kappa_at::Union{Nothing,AbstractDict}=nothing,
)::DataFrame
    μ = [is.o_mean, is.e_mean, is.ℓ_mean]
    Σ = Symmetric([
        is.o_std^2 is.o_e_cov is.o_ℓ_cov
        is.o_e_cov is.e_std^2 is.e_ℓ_cov
        is.o_ℓ_cov is.e_ℓ_cov is.ℓ_std^2
    ])
    proposal = MvNormal(μ, Σ)

    κ_by_x = Dict(x => traj.kappa[findfirst(==(x), traj.x)] for x in unique(traj.x))
    xs_use = xs === nothing ? sort(unique(traj.x)) : sort(unique(xs))
    for x in xs_use
        haskey(κ_by_x, x) && continue
        kappa_at !== nothing && haskey(kappa_at, x) || error("posterior_predictive_bands: no kappa available for x=$x; supply it via `kappa_at`")
        κ_by_x[x] = kappa_at[x]
    end

    sims = Matrix{Int}(undef, n_sim, length(xs_use))
    for i in 1:n_sim
        o, e, ℓ = rand(rng, proposal)
        p = _logistic(ℓ)
        for (j, x) in enumerate(xs_use)
            λ = exp2(o + κ_by_x[x]) * ((1 - p) * exp2(e * x) + p)
            sims[i, j] = rand(rng, NegativeBinomial(α, α / (α + λ)))
        end
    end

    vals = normalise ? log2.(sims .+ 1) .- reshape([κ_by_x[x] for x in xs_use], 1, :) : Float64.(sims)

    return DataFrame(
        x=xs_use,
        lo95=[quantile(view(vals, :, j), 0.025) for j in eachindex(xs_use)],
        lo50=[quantile(view(vals, :, j), 0.25) for j in eachindex(xs_use)],
        med=[quantile(view(vals, :, j), 0.5) for j in eachindex(xs_use)],
        hi50=[quantile(view(vals, :, j), 0.75) for j in eachindex(xs_use)],
        hi95=[quantile(view(vals, :, j), 0.975) for j in eachindex(xs_use)],
    )
end

