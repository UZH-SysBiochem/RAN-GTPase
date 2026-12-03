"""
    gi.jl — genetic-interaction (GI) scoring from fitted growth effects.

Pipeline:

1. [`ma_coords`](@ref) — MA (sum/difference) coordinates `Σ = e + ē_wt`,
   `Δ = e - ē_wt` of each guide against its own wild-type reference effect.
2. [`fit_null_trend_spline`](@ref) — per `(mutant, bio_rep)` continuous
   estimate of the null trend `Δ̂(Σ)` (a P-spline through Σ-binned medians).
3. [`normalise_residuals`](@ref) — detrended residuals `δ = Δ - Δ̂(Σ)`,
   comparable across mutants and bio_reps.
4. [`detrended_pair_draws`](@ref) — posterior draws of the detrended pair
   `(e'_m, ē'_wt)` per guide, the input to a [`GIScoreMethod`](@ref)/[`score`](@ref)
   formula, aggregated to entity-level scores by
   [`score_entities`](@ref)/[`score_entity_types`](@ref).
5. [`null_pvalue`](@ref) — Bayesian p-value of the entity score against a
   [`GaussianSDNull`](@ref) (`δ ~ Normal(0, σ̂(Σ)²)`, see [`fit_pair_sd_null`](@ref)).

A new GI score formula is added by defining a [`GIScoreMethod`](@ref)
subtype and a [`score`](@ref) method for it; the null model, p-values and
aggregation (steps 4–5) are generic.
"""

using DataFrames
using Statistics: mean, median, quantile, std
using Random: AbstractRNG, MersenneTwister
using LinearAlgebra: Diagonal, I
using SpecialFunctions: erfc

# ── Step 1: MA coordinates ──────────────────────────────────────────

"""
    ma_coords(results; wt_bio_reps) -> DataFrame

Join `results` against each guide's wild-type reference effect `ē_wt` (mean
of `e_mean` over `mutant == "WT"`, `bio_rep in wt_bio_reps`, grouped by
`sequence`), adding columns `e_wt_bar`, `e_wt_std_bar` (the propagated SD of
that mean, assuming independent per-replicate errors: `sqrt(Σ e_std²) / n`),
and the MA coordinates `Σ = e_mean + e_wt_bar`, `Δ = e_mean - e_wt_bar`.
"""
function ma_coords(results::AbstractDataFrame; wt_bio_reps)
    wt = filter(:bio_rep => in(wt_bio_reps), filter(:mutant => ==("WT"), results))
    ebar_wt = combine(groupby(wt, :sequence),
        :e_mean => mean => :e_wt_bar,
        :e_std => (s -> sqrt(sum(abs2, s)) / length(s)) => :e_wt_std_bar)

    coords = innerjoin(results, ebar_wt; on=:sequence)
    coords.Σ = coords.e_mean .+ coords.e_wt_bar
    coords.Δ = coords.e_mean .- coords.e_wt_bar
    return coords
end

"""
    exclude_low_ess_guides(results; cutoff=20.0) -> (kept, excluded)

Exclude a guide (`sequence`) from every `(mutant, bio_rep)` row in `results`
if its importance-sampling `ess` falls below `cutoff` in any of its
contexts (including `WT`), so that every downstream `(mutant, bio_rep)` group
scores the same set of guides. `excluded` lists the excluded sequences with
their minimum `ess` across contexts.
"""
function exclude_low_ess_guides(results::AbstractDataFrame; cutoff::Real=20.0)::Tuple{DataFrame,DataFrame}
    min_ess = combine(groupby(results, :sequence), :ess => minimum => :min_ess)
    excluded = filter(:min_ess => <(cutoff), min_ess)
    kept = antijoin(results, excluded; on=:sequence)
    return kept, excluded
end

"""
    exclude_low_ess_rows(results; cutoff=50.0) -> (kept, excluded)

Drop the individual `(mutant, bio_rep, sequence)` rows of `results` whose
`ess` falls below `cutoff`. Unlike [`exclude_low_ess_guides`](@ref), a guide
with a low-`ess` fit in one context is kept in its other contexts, so
different `(mutant, bio_rep)` groups may score slightly different guide sets.
"""
function exclude_low_ess_rows(results::AbstractDataFrame; cutoff::Real=50.0)::Tuple{DataFrame,DataFrame}
    kept = filter(:ess => >=(cutoff), results)
    excluded = filter(:ess => <(cutoff), results)
    return kept, excluded
end

# ── Steps 2+3: null trend and normalised residuals ──────────────────

"Common interface for fitted null trends `Δ̂(Σ)`, implemented by [`SplineNullTrend`](@ref) and consumed by [`normalise_residuals`](@ref) and [`detrended_pair_draws`](@ref)."
abstract type AbstractNullTrend end

"""
    SplineNullTrend(x, y, w, xl, xr, ndx, bdeg, g, alpha, level)

Null trend `Δ̂(Σ)` for one `(mutant, bio_rep)` group: a P-spline (Eilers &
Marx) fit through Σ-bin medians (`x` bin centres, `y` bin medians, `w` bin
guide counts, used as fit weights). `xl, xr, ndx, bdeg` are the domain,
number of segments and degree of the B-spline basis (see [`_bspline_basis`](@ref)).
The domain `[xl, xr]` spans the full observed `Σ` range rather than only the
bin centres, so every guide lies inside it. `alpha` holds the fitted basis
coefficients (see [`_fit_pspline`](@ref)), `g` the fitted values at the nodes
`x`, and `level` the trend at every guide of the group it was fit on. Callable
as `trend(Σ)` at arbitrary points (e.g. to trace the fitted curve).
Produced by [`fit_null_trend_spline`](@ref).
"""
struct SplineNullTrend <: AbstractNullTrend
    x::Vector{Float64}
    y::Vector{Float64}
    w::Vector{Float64}
    xl::Float64
    xr::Float64
    ndx::Int
    bdeg::Int
    g::Vector{Float64}
    alpha::Vector{Float64}
    level::Vector{Float64}
end

(trend::SplineNullTrend)(Σ) = _bspline_basis(Σ, trend.xl, trend.xr, trend.ndx, trend.bdeg) * trend.alpha
(trend::SplineNullTrend)(Σ::Real) = only(_bspline_basis([Σ], trend.xl, trend.xr, trend.ndx, trend.bdeg) * trend.alpha)

_trend_level(trend::SplineNullTrend) = trend.level
_n_fit(trend::SplineNullTrend) = length(trend.level)

"""
    fit_null_trend_spline(Σ, Δ; n_bins=40, low_cutoff=-0.75, lambda=1.0, min_n=2,
                          n_bsplines=20, bdeg=3) -> SplineNullTrend

Estimate the null trend of `Δ` against `Σ`. `Σ` is binned (see [`_sigma_bins`](@ref)),
and every bin with at least `min_n` guides contributes one point: its mean `Σ` and
median `Δ`, weighted by its guide count. As bins only need `min_n` guides to
contribute a point, `n_bins` can be fairly large. A P-spline (Eilers & Marx) is
then fit through these points: a weighted regression onto a B-spline basis of
degree `bdeg` with `n_bsplines` evenly spaced functions over the observed `Σ`
range (see [`_bspline_basis`](@ref)), penalised by `lambda` times the sum of
squared first differences of neighbouring coefficients, `lambda·Σⱼ(αⱼ - αⱼ₋₁)²`
(see [`_fit_pspline`](@ref)). `lambda=0` interpolates the bin medians in the
least-squares sense of the basis; larger `lambda` damps the noise of small bins.
`n_bsplines` is capped at the number of bin points, so the fit stays well posed
when few bins have `min_n` guides. The trend is evaluated at every guide's `Σ`
to fill `level`; since the basis spans all of `Σ`, no guide is dropped for
falling into a sparse bin.
"""
function fit_null_trend_spline(Σ::AbstractVector{<:Real}, Δ::AbstractVector{<:Real};
    n_bins::Int=40, low_cutoff::Real=-0.75, lambda::Real=1.0, min_n::Int=2,
    n_bsplines::Int=20, bdeg::Int=3)

    bin_idx, edges = _sigma_bins(Σ; n_bins=n_bins, low_cutoff=low_cutoff)
    nb = length(edges) - 1
    xs, ys, ws = Float64[], Float64[], Float64[]
    for i in 1:nb
        sel = findall(==(i), bin_idx)
        length(sel) >= min_n || continue
        push!(xs, mean(Σ[sel]))
        push!(ys, median(Δ[sel]))
        push!(ws, length(sel))
    end
    length(xs) >= 2 || error("fit_null_trend_spline: fewer than 2 bins with >= $min_n guides (got $(length(xs)))")

    order = sortperm(xs)
    xs, ys, ws = xs[order], ys[order], ws[order]
    xl, xr = extrema(Σ)
    n_bsplines = min(n_bsplines, max(bdeg + 1, length(xs)))
    alpha = _fit_pspline(xs, ys, ws, lambda; xl=xl, xr=xr, n_bsplines=n_bsplines, bdeg=bdeg)
    ndx = n_bsplines - bdeg
    g = _bspline_basis(xs, xl, xr, ndx, bdeg) * alpha
    level = _bspline_basis(Σ, xl, xr, ndx, bdeg) * alpha
    return SplineNullTrend(xs, ys, ws, xl, xr, ndx, bdeg, g, alpha, level)
end

"""
    _bspline_basis(x, xl, xr, ndx, bdeg) -> Matrix{Float64}

B-spline basis matrix of degree `bdeg` evaluated at `x` (one row per entry
of `x`, one column per basis function, `ndx + bdeg` columns total), over
`ndx` evenly spaced segments of `[xl, xr]` (Eilers & Marx's `bbase`), built
from divided differences of the truncated power basis. Values of `x` outside
`[xl, xr]` are extrapolated by the same polynomials.
"""
function _bspline_basis(x::AbstractVector{<:Real}, xl::Real, xr::Real, ndx::Int, bdeg::Int)
    dx = (xr - xl) / ndx
    knots = collect((xl - bdeg * dx):dx:(xr + bdeg * dx))
    P = [(xi - t > 0 ? (xi - t)^bdeg : 0.0) for xi in x, t in knots]
    Dm = _diff_matrix(length(knots), bdeg + 1)
    return ((-1.0)^(bdeg + 1) / (factorial(bdeg) * dx^bdeg)) .* (P * Dm')
end

"`d`-th order finite-difference operator: applies row-wise `diff` `d` times to the `n × n` identity, returning an `(n - d) × n` matrix."
function _diff_matrix(n::Int, d::Int)
    M = Matrix{Float64}(1.0 * I, n, n)
    for _ in 1:d
        M = diff(M, dims=1)
    end
    return M
end

"""
    _fit_pspline(x, y, w, lambda; xl, xr, n_bsplines=20, bdeg=3) -> Vector{Float64}

Fit a P-spline (Eilers & Marx): weighted least squares of `y` on `w` onto a
degree-`bdeg` B-spline basis (see [`_bspline_basis`](@ref)) of `n_bsplines`
evenly spaced basis functions over `[xl, xr]`, penalised by `lambda` times
the sum of squared first differences of neighbouring coefficients `α`,
`λ Σⱼ(αⱼ - αⱼ₋₁)²` (Eilers & Marx, 2021). This minimises
`‖√w ⊙ (y - Bα)‖² + λ‖Dα‖²`, with `D` the first-difference matrix, and is
solved by `α̂ = (B'WB + λD'D)⁻¹B'Wy`.
"""
function _fit_pspline(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}, w::AbstractVector{<:Real},
    lambda::Real; xl::Real, xr::Real, n_bsplines::Int=20, bdeg::Int=3)
    ndx = n_bsplines - bdeg
    ndx >= 1 || error("_fit_pspline: n_bsplines ($n_bsplines) must exceed bdeg ($bdeg)")
    B = _bspline_basis(x, xl, xr, ndx, bdeg)
    n_coef = size(B, 2)
    D = _diff_matrix(n_coef, 1)
    W = Diagonal(float.(w))
    A = B' * W * B + lambda .* (D' * D)
    return A \ (B' * (W * float.(y)))
end

"""
    normalise_residuals(trend, Δ) -> Vector or Matrix

Detrended GI residuals `δ = Δ - Δ̂(Σ)` under a fitted [`SplineNullTrend`](@ref).
`Δ` is a vector of point estimates or an `n_guides × n_draws` matrix of
posterior draws, with rows aligned with the guides the trend was fit on. For
draws, the same per-guide level is subtracted from every column: the trend is
treated as fixed and only the effect estimates as random.
"""
function normalise_residuals(trend::AbstractNullTrend, Δ::AbstractVecOrMat{<:Real})
    n = _n_fit(trend)
    size(Δ, 1) == n ||
        throw(DimensionMismatch("Δ has $(size(Δ, 1)) rows, trend was fit on $n guides"))
    return Δ .- _trend_level(trend)
end

# ── Step 4: posterior draws and GI score formulas ───────────────────

"Row indices into `e_cloud` of the WT trajectories (bio_reps `wt_bio_reps_i`) of sequence `s`. As in [`ma_coords`](@ref), missing WT bio_reps are skipped; throws a `KeyError` if none is present."
function _is_wt_rows(row_index::AbstractDict, s::AbstractString, wt_bio_reps_i)
    wt_rows = [row_index[("WT", b, s)] for b in wt_bio_reps_i if haskey(row_index, ("WT", b, s))]
    isempty(wt_rows) && throw(KeyError(("WT", wt_bio_reps_i, s)))
    return wt_rows
end

"Draw matrices `(e_draws, wt_draws)` of a group's guides from the importance-sampling draws `e_cloud`; `wt_draws` averages over the WT bio_reps. Used by [`detrended_pair_draws`](@ref)."
function _e_wt_draws(e_cloud::AbstractMatrix{<:Real}, row_index::AbstractDict,
    sequences::AbstractVector{<:AbstractString}, mutant::AbstractString, bio_rep::Integer, wt_bio_reps)

    n = length(sequences)
    K = size(e_cloud, 2)
    wt_bio_reps_i = Int.(wt_bio_reps)
    e_draws = Matrix{Float64}(undef, n, K)
    wt_draws = Matrix{Float64}(undef, n, K)
    @inbounds for (i, s) in enumerate(sequences)
        m_row = row_index[(mutant, Int(bio_rep), s)]
        wt_rows = _is_wt_rows(row_index, s, wt_bio_reps_i)
        n_wt = length(wt_rows)
        for k in 1:K
            e_draws[i, k] = e_cloud[m_row, k]
            wm = 0.0
            for r in wt_rows
                wm += e_cloud[r, k]
            end
            wt_draws[i, k] = wm / n_wt
        end
    end
    return e_draws, wt_draws
end

"""
    detrended_pair_draws(trend, e_cloud, row_index, sequences, mutant, bio_rep, wt_bio_reps) -> (e_prime_m, e_prime_wt)

Detrended-pair posterior draws of a group's guides, the input of every
[`GIScoreMethod`](@ref)/[`score`](@ref) formula: one pair `(e'_m, ē'_wt)` per
guide and posterior draw. The group's null `trend` is removed from their
difference only (`δ`, the detrended residual, see [`normalise_residuals`](@ref)),
while their sum `Σ` is unchanged:

    e'_m,s   = (Σ_s + δ_s) / 2
    ē'_wt,s  = (Σ_s - δ_s) / 2

`e_cloud` has one row per `(mutant, bio_rep, sequence)` trajectory, with `K`
equal-weight resampled posterior draws of `e` as columns (see the `k_save`
option of [`importance_sample_all`](@ref)); `row_index` maps
`(mutant, bio_rep, sequence)` to rows of `e_cloud`. A guide missing one of
`wt_bio_reps` uses the remaining ones (see [`_is_wt_rows`](@ref)). Returns two
`n_guides × K` matrices aligned with `sequences`. An optional `delta_shift`
vector (one entry per guide, e.g. a batch correction) is added to every `δ` draw.
"""
function detrended_pair_draws(trend::AbstractNullTrend, e_cloud::AbstractMatrix{<:Real},
    row_index::AbstractDict, sequences::AbstractVector{<:AbstractString},
    mutant::AbstractString, bio_rep::Integer, wt_bio_reps; delta_shift::Union{Nothing,AbstractVector{<:Real}}=nothing)

    n = _n_fit(trend)
    n == length(sequences) ||
        throw(DimensionMismatch("trend was fit on $n guides, got $(length(sequences))"))
    e_draws, wt_draws = _e_wt_draws(e_cloud, row_index, sequences, mutant, bio_rep, wt_bio_reps)
    Σ_draws = e_draws .+ wt_draws
    δ_draws = normalise_residuals(trend, e_draws .- wt_draws)
    delta_shift === nothing || (δ_draws .+= delta_shift)
    e_prime_m = (Σ_draws .+ δ_draws) ./ 2
    e_prime_wt = (Σ_draws .- δ_draws) ./ 2
    return e_prime_m, e_prime_wt
end

"""
    GIScoreMethod

Common interface for GI score formulas. A concrete `M <: GIScoreMethod` implements

    score(method::M, e_prime_m::AbstractVector{<:Real}, e_prime_wt::AbstractVector{<:Real},
          weights::Union{Nothing,AbstractVector{<:Real}}=nothing) -> Float64

which takes the detrended pairs of one posterior draw (see
[`detrended_pair_draws`](@ref)) for the guides of one entity and returns the
entity's score for that draw. `weights` (aligned with the guides, e.g. guide
efficiencies) is optional, and methods that do not use guide weights ignore it.
Score methods are used by [`score_entities`](@ref) without changes to the
aggregation, null model or p-values.
"""
abstract type GIScoreMethod end

"""
    ResidualScore <: GIScoreMethod

`T = Σ_s w_s (e'_m,s - ē'_wt,s) / Σ_s w_s`, the (optionally guide-weighted)
mean of the detrended residual `δ = e'_m - ē'_wt`. Uniform weights if
`weights === nothing`.
"""
struct ResidualScore <: GIScoreMethod end

function score(::ResidualScore, e_prime_m::AbstractVector{<:Real}, e_prime_wt::AbstractVector{<:Real},
    weights::Union{Nothing,AbstractVector{<:Real}}=nothing)
    δ = e_prime_m .- e_prime_wt
    w = weights === nothing ? ones(length(δ)) : weights
    return sum(w .* δ) / sum(w)
end

"""
    PolarScore <: GIScoreMethod

`T = -Σ_s r_s² θ_s`, with `r_s² = Σ_s² + δ_s²` and `θ_s = atan2(-δ_s, -Σ_s)`.
The angle is rotated by 180° relative to `atan2(δ, Σ)`, so that `θ = 0` lies on
the negative `e_m = ē_wt` diagonal, and the sum is negated to match the sign
convention of [`ResidualScore`](@ref). The score is not normalised, so entities
with more guides or larger effects score higher in magnitude. Ignores `weights`.
"""
struct PolarScore <: GIScoreMethod end

function score(::PolarScore, e_prime_m::AbstractVector{<:Real}, e_prime_wt::AbstractVector{<:Real},
    weights::Union{Nothing,AbstractVector{<:Real}}=nothing)
    Σ = e_prime_m .+ e_prime_wt
    δ = e_prime_m .- e_prime_wt
    r2 = Σ .^ 2 .+ δ .^ 2
    θ = atan.(.-δ, .-Σ)
    return -sum(r2 .* θ)
end

"""
    PCAScore <: GIScoreMethod

Total-least-squares ("PCA") angle fit through an entity's `(Σ_s, δ_s)`
points: `T = θ`, the angle of the ray through the origin that minimises the
summed squared orthogonal distances of the guides' points to it (one fit per
entity, unlike the per-guide angles of [`PolarScore`](@ref)). Since `δ = 0` is
the `e_m = ē_wt` diagonal, `θ` is measured relative to that diagonal. The raw
ray angle is transformed to `π - θ` (wrapped to `(-π, π]`) to match the
conventions of `PolarScore`: angles run clockwise and `θ = 0` lies on the
negative diagonal (`Σ < 0`). As guide effects are almost always ≤ 0, this keeps
the no-interaction case away from the `±π` wrap-around. Ignores `weights`.
"""
struct PCAScore <: GIScoreMethod end

"Fits a ray through the origin to the points `(Σ, δ)`; returns its angle `θ` and the [`PCAScore`](@ref) angle `θ̂ = atan(sin(π-θ), cos(π-θ))`."
function _pca_fit_angle(Σ::AbstractVector{<:Real}, δ::AbstractVector{<:Real})
    Sxx = sum(abs2, Σ)
    Syy = sum(abs2, δ)
    Sxy = sum(Σ .* δ)
    θ_line = atan(2Sxy, Sxx - Syy) / 2
    sx, sy = sum(Σ), sum(δ)
    θ = sx * cos(θ_line) + sy * sin(θ_line) < 0 ? θ_line + π : θ_line
    θ̂ = atan(sin(π - θ), cos(π - θ)) # clockwise, zero on the negative diagonal
    return θ, θ̂
end

function score(::PCAScore, e_prime_m::AbstractVector{<:Real}, e_prime_wt::AbstractVector{<:Real},
    weights::Union{Nothing,AbstractVector{<:Real}}=nothing)
    Σ = e_prime_m .+ e_prime_wt
    δ = e_prime_m .- e_prime_wt
    _, θ̂ = _pca_fit_angle(Σ, δ)
    return θ̂
end

"""
    RPCAScore <: GIScoreMethod

Variant of [`PCAScore`](@ref). After fitting the same ray through the origin
(angle `θ̂`), each guide's point is projected onto it, giving the signed radius
`r_i = Σ_i cos(θ) + δ_i sin(θ)` (`θ` being the untransformed ray angle), and
`r_max` is the radius of largest magnitude. `T = θ̂ * |r_max|`: the angle
scaled by the distance of the furthest guide along the ray, so entities with
larger effects along the ray score higher in magnitude. Ignores `weights`.
"""
struct RPCAScore <: GIScoreMethod end

function score(::RPCAScore, e_prime_m::AbstractVector{<:Real}, e_prime_wt::AbstractVector{<:Real},
    weights::Union{Nothing,AbstractVector{<:Real}}=nothing)
    Σ = e_prime_m .+ e_prime_wt
    δ = e_prime_m .- e_prime_wt
    θ, θ̂ = _pca_fit_angle(Σ, δ)
    r = Σ .* cos(θ) .+ δ .* sin(θ)
    r_max = r[argmax(abs.(r))]
    return θ̂ * abs(r_max)
end

# ── Step 5: parametric Σ-dependent Gaussian null, entity scoring, p-values ──

"""
    SDNullModel(xl, xr, n_bsplines, alpha, bins)

Σ-dependent null SD `σ̂(Σ)` of the detrended residual δ: `exp` of a P-spline
through per-Σ-bin log-SDs (`bins`, kept for diagnostics). Callable on Σ values,
which are clamped to `[xl, xr]` so the spline is not extrapolated. Produced by
[`fit_pair_sd_null`](@ref).
"""
struct SDNullModel
    xl::Float64
    xr::Float64
    n_bsplines::Int
    alpha::Vector{Float64}
    bins::DataFrame
end

(m::SDNullModel)(Σ::AbstractVector{<:Real}) =
    exp.(_bspline_basis(clamp.(Σ, m.xl, m.xr), m.xl, m.xr, m.n_bsplines - 3, 3) * m.alpha)
(m::SDNullModel)(Σ::Real) = only(m([Σ]))

"""
    fit_pair_sd_null(results; wt_bio_reps, null_mutant="R76R", n_trend_bins=40, trend_lambda=10.0,
                     n_bins=20, min_bin_n=30, lambda=1.0, n_bsplines=20, sigma_min=-2.0, pos_n=nothing,
                     mutant_e=nothing) -> SDNullModel

Fit `σ̂(Σ)` from every ordered pair `(A, B)` of the single contexts {WT
`wt_bio_reps`, `null_mutant` bio_reps} (all assumed null): per pair, `Σ = e_A + e_B`,
`Δ = e_B - e_A`, detrended by its own [`fit_null_trend_spline`](@ref). Residual SDs are
taken per Σ bin (shared edges, bins with `< min_bin_n` guides dropped) and pooled over
pairs; the spline is fit to log-SD with `√n` weights normalised to mean 1, first-difference
penalty `lambda`, over `[min(sigma_min, min Σ), max Σ]`. If `pos_n` is set, bins with
positive effects (`Σ > 0`, sparsely populated and thus barely weighted) are weighted as if they
held `pos_n` guides (before the normalisation), so the spline follows the SD upturn there.

`mutant_e`, if given, maps `(mutant, bio_rep) => (sequence => e)` and replaces the effects of
that context in the mutant role `B` of each pair only (the WT role `A` keeps the `e_mean` of
`results`), e.g. for controls refit under a different `p_esc` prior (see `context_null` of
[`score_gi`](@ref)).
"""
function fit_pair_sd_null(results::AbstractDataFrame; wt_bio_reps, null_mutant::AbstractString="R76R",
    n_trend_bins::Int=40, trend_lambda::Real=10.0, n_bins::Int=20, min_bin_n::Int=30,
    lambda::Real=1.0, n_bsplines::Int=20, sigma_min::Real=-2.0,
    pos_n::Union{Nothing,Real}=nothing,
    mutant_e::Union{Nothing,AbstractDict}=nothing)

    rows = filter(r -> (r.mutant == "WT" && r.bio_rep in wt_bio_reps) || r.mutant == null_mutant, results)
    ctxs = sort!(unique([(r.mutant, r.bio_rep) for r in eachrow(rows)]))
    e_by_ctx = Dict(c => Dict(r.sequence => r.e_mean for r in eachrow(rows) if (r.mutant, r.bio_rep) == c) for c in ctxs)

    comps = Pair{String,DataFrame}[]
    for A in ctxs, B in ctxs
        A == B && continue
        eB_map = mutant_e === nothing ? e_by_ctx[B] : get(mutant_e, B, e_by_ctx[B])
        seqs = collect(intersect(keys(e_by_ctx[A]), keys(eB_map)))
        eA = [e_by_ctx[A][s] for s in seqs]
        eB = [eB_map[s] for s in seqs]
        Σ, Δ = eA .+ eB, eB .- eA
        trend = fit_null_trend_spline(Σ, Δ; n_bins=n_trend_bins, lambda=trend_lambda)
        push!(comps, "$(A[1]) b$(A[2]) → $(B[1]) b$(B[2])" => DataFrame(Σ=Σ, δ=normalise_residuals(trend, Δ)))
    end

    all_Σ = vcat((df.Σ for (_, df) in comps)...)
    edges = sigma_bin_edges(all_Σ; n_bins)
    nb = length(edges) - 1
    bins = DataFrame(comp=String[], Σ=Float64[], sd=Float64[], n=Int[])
    for (name, df) in comps
        idx = [clamp(searchsortedlast(edges, x), 1, nb) for x in df.Σ]
        for b in 1:nb
            sel = findall(==(b), idx)
            length(sel) >= min_bin_n && push!(bins, (name, mean(df.Σ[sel]), std(df.δ[sel]), length(sel)))
        end
    end
    sort!(bins, :Σ)

    xl, xr = min(minimum(all_Σ), sigma_min), maximum(all_Σ)
    nbs = max(4, min(n_bsplines, nrow(bins)))
    n_eff = float.(bins.n)
    pos_n === nothing || (n_eff[bins.Σ .> 0] .= pos_n)
    w = sqrt.(n_eff) ./ mean(sqrt.(n_eff))
    alpha = _fit_pspline(bins.Σ, log.(bins.sd), w, lambda; xl, xr, n_bsplines=nbs)
    return SDNullModel(xl, xr, nbs, alpha, bins)
end

"""
    GaussianSDNull(model, Σ)

Null for one scored group with guide sums `Σ`: per-guide residual SD `σ[i] = σ̂(Σ_i)` (see
[`SDNullModel`](@ref)), i.e. `δ_i ~ Normal(0, σ[i]²)` independently under the null.
"""
struct GaussianSDNull
    Σ::Vector{Float64}
    σ::Vector{Float64}
end

GaussianSDNull(model::SDNullModel, Σ::AbstractVector{<:Real}) = GaussianSDNull(float.(Σ), model(Σ))

"""
    null_pvalue(method, null::GaussianSDNull, idx, weights, T_draws, rng; n_null=2000) -> Float64

Bayesian p-value `E_T[P(|T_null| ≥ |T|)]` of an entity against the Gaussian null.
For [`ResidualScore`](@ref) `T_null ~ Normal(0, Σ w²σ² / (Σ w)²)` exactly, so
`p = mean_k 2(1 - Φ(|T_k|/s))` over the posterior draws `T_k`. Other methods
are nonlinear in `δ`: `n_null` null scores are simulated (`δ ~ Normal(0, σ̂²)`,
`e'_m,wt = (Σ ± δ)/2` at the guides' own Σ) and [`bayes_pvalue`](@ref) is used.
"""
function null_pvalue(::ResidualScore, null::GaussianSDNull, idx::AbstractVector{Int},
    weights::Union{Nothing,AbstractVector{<:Real}},
    T_draws::AbstractVector{<:Real}, rng::AbstractRNG; n_null::Int=2000)

    w = weights === nothing ? ones(length(idx)) : weights
    s = sqrt(sum(abs2, w .* null.σ[idx])) / sum(w)
    any(!isfinite, T_draws) && return NaN
    return mean(erfc.(abs.(T_draws) ./ (s * sqrt(2))))
end

function null_pvalue(method::GIScoreMethod, null::GaussianSDNull, idx::AbstractVector{Int},
    weights::Union{Nothing,AbstractVector{<:Real}},
    T_draws::AbstractVector{<:Real}, rng::AbstractRNG; n_null::Int=2000)

    σ = null.σ[idx]
    Σi = null.Σ[idx]
    em = similar(Σi)
    ewt = similar(Σi)
    out = Vector{Float64}(undef, n_null)
    for j in 1:n_null
        δ = σ .* randn(rng, length(σ))
        em .= (Σi .+ δ) ./ 2
        ewt .= (Σi .- δ) ./ 2
        out[j] = score(method, em, ewt, weights)
    end
    return bayes_pvalue(T_draws, out)
end

"""
    bayes_pvalue(T_draws, null_pool) -> Float64

Bayesian p-value `p = E_T[ P(|T_null| ≥ |T|) ]` for one entity, estimated by
**crossing** the `K` posterior draws `T_draws` against the whole pool of `M`
null scores `null_pool`, rather than pairing them one-to-one:

    p̂ = (1/K) Σ_k F̄(|T_k|),    F̄(t) = (1/M) #{ j : |T_null_j| ≥ t }.

Crossing is the Rao-Blackwellised form of the pairing estimator
`(1/K) Σ_k 1[|T_null_k| ≥ |T_k|]`: both are unbiased for the same double
expectation, but crossing replaces each draw's Bernoulli outcome by its
conditional probability given the pool, so its variance is lower. It also
resolves the tail better: pairing quantises `p̂` to multiples of `1/K`, so with
`K = 500` all strong hits get `p̂ = 0` and cannot be ranked, whereas crossing
resolves down to `1/(K·M)`.

The pool is sorted once and each `|T_k|` located by binary search, so the cost
is `O(M log M + K log M)` rather than `O(K·M)`. The pool must be built per
entity, as the null variance depends on the entity's guides and their Σ.

The result is not floored: `p̂ = 0` means that no null score reached any
posterior draw, so callers should clamp only for plotting.
"""
function bayes_pvalue(T_draws::AbstractVector{<:Real}, null_pool::AbstractVector{<:Real})
    pool = sort!(abs.(collect(float.(null_pool))))
    M = length(pool)
    M == 0 && return NaN
    acc = 0.0
    for t in T_draws
        isfinite(t) || return NaN
        k = searchsortedfirst(pool, abs(t))
        acc += (M - k + 1) / M
    end
    return acc / length(T_draws)
end

"""
    _entity_seeds(rng, n) -> Vector{UInt64}

Draw one seed per entity from `rng` before the threaded loop of
[`score_entities`](@ref), so that each entity uses its own `MersenneTwister`.
This makes the results reproducible for a given `rng` independently of
`Threads.nthreads()` and avoids sharing RNG state between threads.
"""
_entity_seeds(rng::AbstractRNG, n::Int) = rand(rng, UInt64, n)

"""
    score_entities(method::GIScoreMethod, e_prime_m, e_prime_wt, entity_rows, null::GaussianSDNull;
                   weights=nothing, n_null=2000, ci_level=0.95, rng) -> DataFrame

Score every entity of `entity_rows` (`entity => row indices`, see
[`membership_rows`](@ref)) from a group's `n_guides × n_draws` detrended-pair
draws (`e_prime_m`, `e_prime_wt`, see [`detrended_pair_draws`](@ref)) by
applying the [`score`](@ref) formula of `method` per entity and posterior draw.
`weights` (e.g. guide efficiencies; `nothing` if unused) are passed to `score`,
restricted to each entity's guides. Bayesian p-values are computed against
`null` (see [`GaussianSDNull`](@ref)) with the same `method` and `weights`, so
that null and observed scores are comparable. Entities are scored in parallel
(`Threads.@threads`, see [`_entity_seeds`](@ref)); results are reproducible for
a given `rng` independently of `Threads.nthreads()`. Returns one row per
entity, sorted by name, with columns `entity, T, T_sd, ci_lo, ci_hi, Ep, n_guides`.
"""
function score_entities(method::GIScoreMethod, e_prime_m::AbstractMatrix{<:Real}, e_prime_wt::AbstractMatrix{<:Real},
    entity_rows::AbstractDict, null::GaussianSDNull;
    weights::Union{Nothing,AbstractVector{<:Real}}=nothing,
    n_null::Int=2000, ci_level::Real=0.95, rng::AbstractRNG)

    q_lo, q_hi = (1 - ci_level) / 2, 1 - (1 - ci_level) / 2
    entities = sort!(collect(keys(entity_rows)))
    seeds = _entity_seeds(rng, length(entities))
    rows = Vector{Union{Nothing,NTuple{7,Any}}}(undef, length(entities))

    Threads.@threads :static for j in eachindex(entities)
        entity = entities[j]
        idx = filter(i -> isfinite(e_prime_m[i, 1]) && isfinite(e_prime_wt[i, 1]), entity_rows[entity])
        if isempty(idx)
            rows[j] = nothing
            continue
        end
        local_rng = MersenneTwister(seeds[j])
        w = weights === nothing ? nothing : Float64[weights[i] for i in idx]
        # Contiguous copy, so the per-draw score calls below do not work on non-contiguous views.
        em_ent, ewt_ent = e_prime_m[idx, :], e_prime_wt[idx, :]
        T_draws = score.(Ref(method), eachcol(em_ent), eachcol(ewt_ent), Ref(w))
        p = null_pvalue(method, null, idx, w, T_draws, local_rng; n_null)
        rows[j] = (entity, mean(T_draws), std(T_draws),
            quantile(T_draws, q_lo), quantile(T_draws, q_hi),
            p, length(idx))
    end

    out = DataFrame(entity=String[], T=Float64[], T_sd=Float64[],
        ci_lo=Float64[], ci_hi=Float64[], Ep=Float64[], n_guides=Int[])
    for r in rows
        r === nothing || push!(out, r)
    end
    return out
end

"""
    EntityType(name, rows, null)

One aggregation level of GI scoring, such as genes. `name` labels the entity
type (e.g. `:gene`), `rows` maps `entity => guide row indices` (see
[`membership_rows`](@ref)), and `null` is the null model of this entity type
(a [`GaussianSDNull`](@ref) for genes). Further entity types, such as protein
complexes with their own null model, are scored by adding them to the vector
passed to [`score_entity_types`](@ref).
"""
struct EntityType
    name::Symbol
    rows::Dict{String,Vector{Int}}
    null::Any
end

"""
    score_entity_types(method, e_prime_m, e_prime_wt, entity_types;
                        weights=nothing, n_null=2000, ci_level=0.95, rng) -> Dict{Symbol,DataFrame}

Score every [`EntityType`](@ref) in `entity_types` against the same group's
detrended-pair draws (`e_prime_m`, `e_prime_wt`, see
[`detrended_pair_draws`](@ref)) with the same `method`/`weights`
(see [`score_entities`](@ref)), returning one `DataFrame` per entity type
name.
"""
function score_entity_types(method::GIScoreMethod, e_prime_m::AbstractMatrix{<:Real}, e_prime_wt::AbstractMatrix{<:Real},
    entity_types::AbstractVector{EntityType};
    weights::Union{Nothing,AbstractVector{<:Real}}=nothing,
    n_null::Int=2000, ci_level::Real=0.95, rng::AbstractRNG)

    out = Dict{Symbol,DataFrame}()
    for et in entity_types
        out[et.name] = score_entities(method, e_prime_m, e_prime_wt, et.rows, et.null;
            weights, n_null, ci_level, rng)
    end
    return out
end

# ── Binning helpers ─────────────────────────────────────────────────

"""
    _sigma_bins(Σ; n_bins=20, low_cutoff=-0.75) -> (bin_idx, edges)

Assign each value of `Σ` to a bin: all values `< low_cutoff` fall into one
leftmost bin, and `[low_cutoff, max(Σ)]` is split into `n_bins - 1` bins of
equal width. Equal-width bins (rather than equal-count bins) preserve trends
in the residual variance along `Σ`. `edges` are the bin edges, with duplicates
removed.
"""
function _sigma_bins(Σ::AbstractVector{<:Real}; n_bins::Int=20, low_cutoff::Real=-0.75)
    edges = sigma_bin_edges(Σ; n_bins=n_bins, low_cutoff=low_cutoff)
    nb = length(edges) - 1
    bin_idx = [clamp(searchsortedlast(edges, x), 1, nb) for x in Σ]
    return bin_idx, edges
end

"""
    sigma_bin_edges(Σ; n_bins=20, low_cutoff=-0.75) -> Vector{Float64}

Bin edges of [`_sigma_bins`](@ref), e.g. to use one binning across several groups.
"""
function sigma_bin_edges(Σ::AbstractVector{<:Real}; n_bins::Int=20, low_cutoff::Real=-0.75)
    lo, hi = min(minimum(Σ), low_cutoff), maximum(Σ)
    return hi <= low_cutoff ? [float(lo), float(hi)] : unique(float.(vcat(lo, range(low_cutoff, hi; length=n_bins))))
end

# ── Annotation helpers ──────────────────────────────────────────────

"""
    membership_rows(sequences, membership) -> Dict{String,Vector{Int}}

Convert an `entity => guide sequences` map into row indices of `sequences`
(the guide order of a draw matrix), skipping sequences that are not in
`sequences`. Used by [`score_entities`](@ref).
"""
function membership_rows(sequences::AbstractVector, membership::AbstractDict)
    row_by_seq = Dict(s => i for (i, s) in enumerate(sequences))
    return Dict(entity => Int[row_by_seq[s] for s in seqs if haskey(row_by_seq, s)]
                for (entity, seqs) in membership)
end

"""
    guide_membership(gene_annot) -> Dict{String,Vector{String}}

Map each (non-control) gene symbol in `gene_annot` (columns
`sequence, gene_symbol, is_control`) to the sequences of its guides.
"""
function guide_membership(gene_annot::AbstractDataFrame)
    out = Dict{String,Vector{String}}()
    for row in eachrow(gene_annot)
        row.is_control && continue
        push!(get!(out, row.gene_symbol, String[]), row.sequence)
    end
    return out
end

"""
    _gene_essentiality_map(gene_annot, type_annot) -> Dict{String,String}

Map each non-control gene symbol in `gene_annot` (columns
`sequence, gene_symbol, is_control`) to its essentiality `type` (from
`type_annot`, columns `sequence, type`) by majority vote over its guides.
The guide-level `type` should be the same for all guides of a gene; the vote
guards against occasional inconsistencies.
"""
function _gene_essentiality_map(gene_annot::AbstractDataFrame, type_annot::AbstractDataFrame)
    type_by_seq = Dict(row.sequence => row.type for row in eachrow(type_annot))
    votes = Dict{String,Dict{String,Int}}()
    for row in eachrow(gene_annot)
        row.is_control && continue
        t = get(type_by_seq, row.sequence, missing)
        ismissing(t) && continue
        counts = get!(votes, row.gene_symbol, Dict{String,Int}())
        counts[t] = get(counts, t, 0) + 1
    end
    return Dict(gene => argmax(counts) for (gene, counts) in votes)
end
