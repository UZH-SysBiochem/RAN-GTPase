#!/usr/bin/env julia
"""
    fit.jl — grid-posterior fit of the escaper-mixture model to 610b (line + guide
    mixed back with the WT background; f = fraction of the line).

All series share the unknown background trajectory B(t), which cancels when each
series is referenced to its own line's pooled non-targeting-control curve c(t)
(per time point, anchored at T0). For the double perturbation the escapers are
line + control cells, so

    logit f_t - c(t) = o + log[(1-p) 2^{e x_t} + p] + ε_t,   x = hours / T_REF

holds exactly: `e` is the guide effect relative to the same line with a control
guide, per T_REF (mean WT doubling time). Replicates are biologically distinct: control
curves, slopes and fits are all per (line, replicate). Noise search as in 610a. The prior on p
is a per-line Beta centred on the mean 610a escaper fraction of that line's strong-effect guides.

Writes to `results/single_guide/610b/`: fit_results.csv, fit_results_noescape.csv,
noise_search.csv, control_curve.csv, control_slope.csv, e_marginal_escape.csv.
"""

include(joinpath(@__DIR__, "..", "..", "..", "src", "CrisprGI.jl"))
using .CrisprGI
using DataFrames, CSV, Printf, Statistics
using Distributions: logpdf

const ROOT = joinpath(@__DIR__, "..", "..", "..")
const DATA_PATH = joinpath(ROOT, "data", "single_guide", "610b_data.csv")
const OUT_DIR = joinpath(ROOT, "results", "single_guide", "610b")

const COARSE_GRID = FractionGrid(de=0.02, dℓ=0.25)  # noise search only
const FINE_GRID = FractionGrid()
const NOESCAPE_GRID = FractionGrid(FINE_GRID.e, [-30.0])  # p = logistic(-30) ≈ 0
const SIGMA0_GRID = exp.(range(log(0.02), log(0.5); length=15))
const N_GRID = [1e3, 3e3, 1e4, 3e4, 1e5, Inf]
const FIT_610A = joinpath(ROOT, "results", "single_guide", "610a", "fit_results.csv")
const STRONG_E = -0.2  # 610a joint e_mean below this counts as a strong-effect guide
const P_PRIOR_KAPPA = 20.0  # Beta concentration a + b

# Per-line Beta(a, b) for p with mean = mean 610a p_mean over strong-effect guides of that line
function load_p_priors()
    f = CSV.read(FIT_610A, DataFrame; types=Dict(:sequence => String))
    f = f[(f.rep.=="joint").&(f.e_mean.<STRONG_E), :]
    m = combine(groupby(f, :mut_biorep), :p_mean => mean => :p)
    return Dict(r.mut_biorep => (r.p * P_PRIOR_KAPPA, (1 - r.p) * P_PRIOR_KAPPA) for r in eachrow(m))
end

"Flow data without the no-infection control, with the clamped line fraction `f` and its logit `y` added."
function load_data()
    df = CSV.read(DATA_PATH, DataFrame; types=Dict(:sequence => String, :mutant => String))
    df = df[df.gene.!="NIC", :]  # no-infection control, not a guide
    df.f = clamp.(df.frac_guide ./ 100, 1e-4, 1 - 1e-4)
    df.y = log.(df.f ./ (1 .- df.f))
    return df
end

# Mean over the non-targeting series (CONTROL, BMP15) of a (line, replicate) of logit f(t) - logit f(0)
function control_curve(df)
    ctrl = df[df.guide_category.=="non-targeting", :]
    parts = map(collect(groupby(ctrl, [:mut_biorep, :gene, :replicate]))) do s
        DataFrame(mut_biorep=s.mut_biorep, replicate=s.replicate, hours=s.hours, yrel=s.y .- s.y[findfirst(==(0), s.hours)])
    end
    return combine(groupby(reduce(vcat, parts), [:mut_biorep, :replicate, :hours]), :yrel => mean => :c, nrow => :n)
end

# Average control slope in e units (per T_REF); curvature from the background mixture is ignored here
function control_slope(cc, t_ref)
    return combine(groupby(cc, [:mut_biorep, :replicate])) do d
        x = d.hours ./ t_ref
        (; c_slope=sum((x .- mean(x)) .* (d.c .- mean(d.c))) / sum((x .- mean(x)) .^ 2) / log(2))
    end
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

"Build the control curves and slopes, search the noise parameters, then fit every (line, replicate) series under both models and write the results."
function main()
    df = load_data()
    t_ref = mean(unique(df[df.mutant.=="WT", [:mut_biorep, :doubling_time]]).doubling_time)
    cc = control_curve(df)
    cs = control_slope(cc, t_ref)
    mkpath(OUT_DIR)
    CSV.write(joinpath(OUT_DIR, "control_curve.csv"), cc)
    CSV.write(joinpath(OUT_DIR, "control_slope.csv"), cs)
    @printf("T_REF = %.3f h\n", t_ref)
    show(stdout, MIME("text/plain"), cs); println()

    df = leftjoin(df, cc[:, [:mut_biorep, :replicate, :hours, :c]]; on=[:mut_biorep, :replicate, :hours])
    any(ismissing, df.c) && error("control curve missing at some time points")
    df.yadj = df.y .- df.c

    p_priors = load_p_priors()
    keys_ = unique(df[:, [:gene, :mut_biorep, :mutant, :bio_rep, :sequence, :guide_category, :doubling_time]])
    series, meta = NamedTuple[], NamedTuple[]
    for k in eachrow(keys_), rep in ("rep1", "rep2")
        s = sort(df[(df.gene.==k.gene).&(df.mut_biorep.==k.mut_biorep).&(df.replicate.==rep), :], :hours)
        isempty(s) && continue
        push!(series, (; x=Float64.(s.hours) ./ t_ref, y=s.yadj, f=s.f))
        push!(meta, (; k.gene, k.mut_biorep, k.mutant, k.bio_rep, k.sequence, k.guide_category, k.doubling_time, rep, ab=p_priors[k.mut_biorep]))
    end

    println("── noise search over $(length(series)) series ──")
    ns = search_noise(series, [m.ab for m in meta])
    CSV.write(joinpath(OUT_DIR, "noise_search.csv"), ns)
    best = ns[argmax(ns.total_log_evidence), :]
    @printf("  best σ0 = %.3f, N = %g\n", best.σ0, best.N)
    println(first(sort(ns, :total_log_evidence; rev=true), 5))

    summarise(g, post, m, rep) = merge(
        (; m.gene, m.mut_biorep, m.mutant, m.bio_rep, m.sequence, m.guide_category, m.doubling_time, rep),
        fraction_posterior_summary(g, post), (; t_ref, σ0=best.σ0, N=best.N))

    # No-escape model: p fixed at ~0 (single ℓ column), prior on e only.
    for (g, file, prior_fn) in ((FINE_GRID, "fit_results.csv", ab -> fraction_logprior(FINE_GRID, ab...)),
        (NOESCAPE_GRID, "fit_results_noescape.csv", _ -> reshape([logpdf(CrisprGI.E_TRUE_PRIOR, e) for e in NOESCAPE_GRID.e], :, 1)))
        L = [fraction_loglik_grid(g, s.x, s.y, fraction_noise_sd(s.f; σ0=best.σ0, N=best.N)) for s in series]
        logprior = Dict{Tuple{Float64,Float64},Matrix{Float64}}()
        prior_grid(ab) = get!(() -> prior_fn(ab), logprior, ab)

        out, marg = DataFrame(), DataFrame()
        for (i, m) in enumerate(meta)
            post = L[i] .+ prior_grid(m.ab)
            push!(out, summarise(g, post, m, m.rep); cols=:union)
            g === FINE_GRID && append!(marg, DataFrame(mut_biorep=m.mut_biorep, rep=m.rep, gene=m.gene, sequence=m.sequence, e=g.e, pe=fraction_e_marginal(g, post)))
        end
        CSV.write(joinpath(OUT_DIR, file), out)
        isempty(marg) || CSV.write(joinpath(OUT_DIR, "e_marginal_escape.csv"), marg)
        println("  wrote ", joinpath(OUT_DIR, file), " ($(nrow(out)) rows)")
    end
end

main()
