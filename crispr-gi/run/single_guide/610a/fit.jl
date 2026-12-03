#!/usr/bin/env julia
"""
    fit.jl — grid-posterior fit of the escaper-mixture growth model to 610a
    (guide+ fraction vs guide- cells of the same line).

    logit f_t = o + log[(1-p) 2^{e x_t} + p] + ε_t,   ε_t ~ N(0, σ0² + 1/(N f(1-f)))

`o` is integrated out analytically, (e, ℓ=logit p) on a grid (`FractionGrid`).
Priors on e and p are the screen's (`E_TRUE_PRIOR`, flow-calibrated Beta(a_p, b_p)
read back from the screen's `growth_results.csv.gz`; WT lines use the screen's WT
bio_rep 1 prior). Noise parameters (σ0, N) are chosen by maximising the summed
per-series evidence. rep1/rep2 are fitted separately and jointly (shared e, p;
separate o).

Also fits a no-escape model (`p ≈ 0`, prior on `e` only). Writes
`results/single_guide/610a/fit_results.csv`, `fit_results_noescape.csv` and `noise_search.csv`.
"""

include(joinpath(@__DIR__, "..", "..", "..", "src", "CrisprGI.jl"))
using .CrisprGI
using DataFrames, CSV, Printf, Statistics
using Distributions: logpdf
using CodecZlib: GzipDecompressorStream

const DATA_PATH = joinpath(@__DIR__, "..", "..", "..", "data", "single_guide", "610a_data.csv")
const SCREEN_NAME = "escape"  # source of the per-(mutant, bio_rep) Beta(a_p, b_p) priors
const SCREEN_PATH = joinpath(@__DIR__, "..", "..", "..", "results", "growth", SCREEN_NAME, "growth_results.csv.gz")
const OUT_DIR = joinpath(@__DIR__, "..", "..", "..", "results", "single_guide", "610a")

const COARSE_GRID = FractionGrid(de=0.02, dℓ=0.25)  # noise search only
const FINE_GRID = FractionGrid()
const NOESCAPE_GRID = FractionGrid(FINE_GRID.e, [-30.0])  # p = logistic(-30) ≈ 0
const SIGMA0_GRID = exp.(range(log(0.02), log(0.5); length=15))
const N_GRID = [1e3, 3e3, 1e4, 3e4, 1e5, Inf]
const DEFAULT_PRIOR = (2.0, 14.0)  # same default as run/growth/fit.jl

"""
    load_priors() -> (mutant, bio_rep) -> (a_p, b_p)

Lookup of the screen's Beta prior on p_esc for the mutant's bio_rep 1 line, falling back to `DEFAULT_PRIOR`.
"""
function load_priors()
    screen = open(GzipDecompressorStream, SCREEN_PATH) do io
        CSV.read(io, DataFrame; select=[:mutant, :bio_rep, :a_p, :b_p])
    end
    lookup = Dict((String(r.mutant), r.bio_rep) => (r.a_p, r.b_p) for r in eachrow(unique(screen, [:mutant, :bio_rep])))
    return (mutant, _) -> get(lookup, (mutant, 1), DEFAULT_PRIOR)
end

"Flow data with the guide+ fraction `f` and its logit `y` added."
function load_series()
    df = CSV.read(DATA_PATH, DataFrame; types=Dict(:sequence => String, :mutant => String))
    df.f = df.frac_guide ./ 100
    df.y = log.(df.f ./ (1 .- df.f))
    return df
end

evidence(g, x, y, σ, prior) = fraction_posterior_summary(g, fraction_loglik_grid(g, x, y, σ) .+ prior).log_evidence

"Summed log evidence over all series on the coarse grid for every (σ0, N) in `SIGMA0_GRID` × `N_GRID`."
function search_noise(series, priors)
    prior = fraction_logprior.(Ref(COARSE_GRID), first.(priors), last.(priors))
    rows = NamedTuple[]
    for σ0 in SIGMA0_GRID, N in N_GRID
        tot = sum(evidence(COARSE_GRID, s.x, s.y, fraction_noise_sd(s.f; σ0, N), prior[i]) for (i, s) in enumerate(series))
        push!(rows, (; σ0, N, total_log_evidence=tot))
    end
    return DataFrame(rows)
end

"Search the noise parameters, then fit every series per replicate and jointly under both models and write the results."
function main()
    df = load_series()
    prior_of = load_priors()

    keys_ = unique(df[:, [:gene, :mut_biorep, :mutant, :bio_rep, :sequence, :type, :doubling_time]])
    series, meta = NamedTuple[], NamedTuple[]
    for k in eachrow(keys_), rep in ("rep1", "rep2")
        s = sort(df[(df.gene.==k.gene).&(df.mut_biorep.==k.mut_biorep).&(df.replicate.==rep), :], :cell_doublings)
        isempty(s) && continue
        push!(series, (; x=Float64.(s.cell_doublings), y=s.y, f=s.f))
        push!(meta, (; k.gene, k.mut_biorep, k.mutant, k.bio_rep, k.sequence, k.type, k.doubling_time, rep, ab=prior_of(k.mutant, k.bio_rep)))
    end

    println("── noise search over $(length(series)) series ──")
    ns = search_noise(series, [m.ab for m in meta])
    CSV.write(joinpath(mkpath(OUT_DIR), "noise_search.csv"), ns)
    best = ns[argmax(ns.total_log_evidence), :]
    @printf("  best σ0 = %.3f, N = %g\n", best.σ0, best.N)
    println(first(sort(ns, :total_log_evidence; rev=true), 5))

    # No-escape model: p fixed at ~0 (single ℓ column), prior on e only.
    for (g, file, prior_fn) in ((FINE_GRID, "fit_results.csv", ab -> fraction_logprior(FINE_GRID, ab...)),
        (NOESCAPE_GRID, "fit_results_noescape.csv", _ -> reshape([logpdf(CrisprGI.E_TRUE_PRIOR, e) for e in NOESCAPE_GRID.e], :, 1)))
        L = [fraction_loglik_grid(g, s.x, s.y, fraction_noise_sd(s.f; σ0=best.σ0, N=best.N)) for s in series]
        logprior = Dict{Tuple{Float64,Float64},Matrix{Float64}}()
        prior_grid(ab) = get!(() -> prior_fn(ab), logprior, ab)

        out = DataFrame()
        summarise(post, m, rep) = merge(
            (; m.gene, m.mut_biorep, m.mutant, m.bio_rep, m.sequence, m.type, m.doubling_time, rep),
            fraction_posterior_summary(g, post), (; σ0=best.σ0, N=best.N))
        for (i, m) in enumerate(meta)
            push!(out, summarise(L[i] .+ prior_grid(m.ab), m, m.rep); cols=:union)
        end
        for (gene, line) in unique((m.gene, m.mut_biorep) for m in meta)
            idx = findall(m -> m.gene == gene && m.mut_biorep == line, meta)
            m = meta[first(idx)]
            push!(out, summarise(sum(L[idx]) .+ prior_grid(m.ab), m, "joint"); cols=:union)
        end
        CSV.write(joinpath(OUT_DIR, file), out)
        println("  wrote $(joinpath(OUT_DIR, file)) ($(nrow(out)) rows)")
    end
end

main()
