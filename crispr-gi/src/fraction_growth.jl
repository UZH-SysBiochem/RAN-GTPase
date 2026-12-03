"""
    fraction_growth.jl — escaper-mixture growth model for flow competition assays.

Data: the guide+ fraction `f_t` of a population competing against guide−
cells of the same line, at `x_t` cell doublings of that line. With
`p = logistic(ℓ)` the escaper fraction,

    logit f_t = o + log[(1-p) 2^{e x_t} + p] + ε_t,   ε_t ~ N(0, σ_t²)

The additive offset `o` has a Gaussian prior and is integrated out in closed
form; `(e, ℓ)` are evaluated on a grid, which gives the full non-Gaussian
posterior. Priors: `E_TRUE_PRIOR` on `e` and `Beta(a_p, b_p)` on `p`, as in
the screen.
"""

using Distributions: Beta, logpdf
using Statistics: mean

"""
    FractionGrid(; e_range=(-1.0, 0.5), de=0.005, ℓ_range=(-9.0, 5.0), dℓ=0.1)

Uniform grid over `(e, ℓ)` with spacings `de` and `dℓ`.
"""
struct FractionGrid
    e::Vector{Float64}
    ℓ::Vector{Float64}
end

function FractionGrid(; e_range=(-1.0, 0.5), de=0.005, ℓ_range=(-9.0, 5.0), dℓ=0.1)
    return FractionGrid(collect(e_range[1]:de:e_range[2]), collect(ℓ_range[1]:dℓ:ℓ_range[2]))
end

_logit(f) = log(f / (1 - f))
_logistic(ℓ) = 1 / (1 + exp(-ℓ))

"""
    fraction_noise_sd(f; σ0, N=Inf)

Std of `logit f`: binomial shot noise with `N` events plus a constant floor `σ0`.
Evaluated at the observed fraction so the weights don't depend on the parameters.
"""
function fraction_noise_sd(f::AbstractVector{<:Real}; σ0::Real, N::Real=Inf)
    return [sqrt(1 / (N * fi * (1 - fi)) + σ0^2) for fi in f]
end

"Log prior density on the `(e, ℓ)` grid, as a density in `ℓ` (not `p`)."
function fraction_logprior(g::FractionGrid, a_p::Real, b_p::Real)
    lpe = [logpdf(E_TRUE_PRIOR, e) for e in g.e]
    lpℓ = map(g.ℓ) do ℓ
        p = _logistic(ℓ)
        logpdf(Beta(a_p, b_p), p) + log(p) + log1p(-p)
    end
    return lpe .+ lpℓ'
end

"""
    fraction_loglik_grid(g, x, y, σ; m0=y[1], s0=3.0) -> Matrix

Log of `∫ p(y | o, e, ℓ) N(o; m0, s0²) do` on the grid (rows = `g.e`, cols = `g.ℓ`),
with `y = logit f` and per-point noise sd `σ`.
"""
function fraction_loglik_grid(g::FractionGrid, x::AbstractVector, y::AbstractVector,
    σ::AbstractVector; m0::Real=y[1], s0::Real=3.0)
    w = 1 ./ σ .^ 2
    W = sum(w) + 1 / s0^2
    const_term = sum(0.5 .* log.(w ./ (2π))) - 0.5 * log(2π * s0^2) + 0.5 * log(2π / W)
    ps = _logistic.(g.ℓ)
    L = Matrix{Float64}(undef, length(g.e), length(g.ℓ))
    for (j, p) in enumerate(ps), (i, e) in enumerate(g.e)
        S1 = m0 / s0^2
        S2 = m0^2 / s0^2
        for t in eachindex(x)
            z = y[t] - log((1 - p) * exp2(e * x[t]) + p)
            S1 += w[t] * z
            S2 += w[t] * z^2
        end
        L[i, j] = const_term - 0.5 * (S2 - S1^2 / W)
    end
    return L
end

"Marginal posterior pmf of `e` on `g.e` from an unnormalised log posterior on the grid."
function fraction_e_marginal(g::FractionGrid, logpost::AbstractMatrix)
    pe = vec(sum(exp.(logpost .- maximum(logpost)); dims=2))
    return pe ./ sum(pe)
end

"""
    fraction_posterior_summary(g, logpost) -> NamedTuple

Posterior summaries of `e` and `p` from an unnormalised log posterior on the grid,
plus the log evidence (normalised over the grid area).
"""
function fraction_posterior_summary(g::FractionGrid, logpost::AbstractMatrix)
    m = maximum(logpost)
    post = exp.(logpost .- m)
    Z = sum(post)
    post ./= Z
    de, dℓ = g.e[2] - g.e[1], length(g.ℓ) > 1 ? g.ℓ[2] - g.ℓ[1] : 1.0
    pe = vec(sum(post; dims=2))
    pℓ = vec(sum(post; dims=1))
    e_mean = sum(pe .* g.e)
    e_std = sqrt(sum(pe .* (g.e .- e_mean) .^ 2))
    ps = _logistic.(g.ℓ)
    p_mean = sum(pℓ .* ps)
    p_std = sqrt(sum(pℓ .* (ps .- p_mean) .^ 2))
    cdf = cumsum(pe)
    e_lo = g.e[something(findfirst(>=(0.025), cdf), length(cdf))]
    e_hi = g.e[something(findfirst(>=(0.975), cdf), length(cdf))]
    imax = argmax(logpost)
    return (; e_mean, e_std, e_lo, e_hi, e_map=g.e[imax[1]], p_mean, p_std,
        p_map=ps[imax[2]], log_evidence=m + log(Z) + log(de * dℓ))
end
