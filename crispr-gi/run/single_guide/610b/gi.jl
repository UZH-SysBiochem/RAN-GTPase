#!/usr/bin/env julia
"""
    gi.jl — genetic interactions from the 610b fits.

With δ = guide effect relative to the same line's control (per T_REF, from fit.jl), the
GI of mutant M and guide g against a WT reference line W is

    π = (g_Mg - g_M) - (g_Wg - g_W) = δ_{M,g} - δ_{W,g}

The background growth rate and B(t) cancel. Reference W is WT_b3, WT_b4, or their mean
(posterior of δ_W = (δ_b3 + δ_b4)/2). Posteriors are independent (different series), so the
GI posterior is a discrete convolution of the per-series marginals on the e grid.

Raw effects against the WT background are δ plus the (line, replicate) control slope:
s_M = slope_M, s_g = slope_W + δ_W, s_Mg = slope_M + δ_Mg, expected s_M + s_g - slope_W = slope_M + δ_W.
Replicates are biologically distinct: everything is computed per replicate (rep1 mutant vs rep1 WT, ...).

Adds a least-squares estimate (columns ls_*) from straight-line fits of logit f - c(t) per series.
Also adds the screen's GI (e_M - e_WT in per-hour units, escape model) as `gi_screen`.
Writes results/single_guide/610b/gi_results.csv.
"""

using DataFrames, CSV, Statistics, Printf
using CodecZlib: GzipDecompressorStream

const ROOT = joinpath(@__DIR__, "..", "..", "..")
const OUT_DIR = joinpath(ROOT, "results", "single_guide", "610b")
const MUTANT_LINES = ["D77S_b1", "R76K_b1", "N122A_b1", "V188M_b1"]

rd(f) = CSV.read(joinpath(OUT_DIR, f), DataFrame; types=Dict(:sequence => String))
fit = rd("fit_results.csv")
marg = rd("e_marginal_escape.csv")
cs = CSV.read(joinpath(OUT_DIR, "control_slope.csv"), DataFrame)
t_ref = fit.t_ref[1]
slope = Dict((r.mut_biorep, r.replicate) => r.c_slope for r in eachrow(cs))

# Simple estimate: OLS line through the origin of logit f - logit f(0) - c(t) vs hours / T_REF per series; e = slope / log 2.
# SEs are independent across series, so the GI SE adds in quadrature; intervals are ±1.96 SE.
function ls_effects()
    d = CSV.read(joinpath(ROOT, "data", "single_guide", "610b_data.csv"), DataFrame; types=Dict(:sequence => String))
    d = d[d.gene.!="NIC", :]
    f = clamp.(d.frac_guide ./ 100, 1e-4, 1 - 1e-4)
    d.y = log.(f ./ (1 .- f))
    cc = CSV.read(joinpath(OUT_DIR, "control_curve.csv"), DataFrame)
    d = innerjoin(d, cc[:, [:mut_biorep, :replicate, :hours, :c]]; on=[:mut_biorep, :replicate, :hours])
    out = Dict{Tuple{String,String,String},NamedTuple}()
    for ((line, rep, gene), s) in pairs(groupby(d, [:mut_biorep, :replicate, :gene]))
        x, z = s.hours ./ t_ref, s.y .- s.c .- s.y[findfirst(==(0), s.hours)]
        k = x .> 0
        x, z = x[k], z[k]
        b = sum(x .* z) / sum(x .^ 2)
        res = z .- b .* x
        out[(line, rep, gene)] = (; e=b / log(2), se=sqrt(sum(res .^ 2) / (length(x) - 1) / sum(x .^ 2)) / log(2))
    end
    return out
end
ls = ls_effects()

pmfs = Dict((k.mut_biorep, k.rep, k.gene) => g.pe for (k, g) in pairs(groupby(marg, [:mut_biorep, :rep, :gene])))
egrid = sort(unique(marg.e))
n, de = length(egrid), egrid[2] - egrid[1]

"Discrete (full) convolution of the vectors `a` and `b`."
function conv(a, b)
    out = zeros(length(a) + length(b) - 1)
    for i in eachindex(a), j in eachindex(b)
        out[i+j-1] += a[i] * b[j]
    end
    return out
end

"Mean, sd, 95% interval (`lo`, `hi`) and p(value < 0) of the discrete distribution `p` on the values `v` (normalised first)."
function summ(v, p)
    p = p ./ sum(p)
    m = sum(p .* v)
    cdf = cumsum(p)
    q(x) = v[something(findfirst(>=(x), cdf), length(v))]
    return (; mean=m, sd=sqrt(sum(p .* (v .- m) .^ 2)), lo=q(0.025), hi=q(0.975), p_lt0=sum(p[v.<0]))
end

"Screen GI per mutant and guide (escape model, mutant bio_rep 1 against mean WT bio_reps 1 and 2) in e units per `T_REF`, as `gi_screen`."
function gi_screen_table()
    sc = open(GzipDecompressorStream, joinpath(ROOT, "results", "growth", "escape", "growth_results.csv.gz")) do io
        CSV.read(io, DataFrame; select=[:mutant, :bio_rep, :sequence, :e_mean], types=Dict(:sequence => String))
    end
    ann = CSV.read(joinpath(ROOT, "data", "screen", "screening_annotation_data.csv"), DataFrame; select=[:mutant, :bio_rep, :doubling_time])
    T = combine(groupby(ann, [:mutant, :bio_rep]), :doubling_time => mean => :T)
    sc = innerjoin(sc, T; on=[:mutant, :bio_rep])
    sc.dh = sc.e_mean .* log(2) ./ sc.T
    wt = combine(groupby(sc[(sc.mutant.=="WT").&&(sc.bio_rep .∈ Ref([1, 2])), :], :sequence), :dh => mean => :dh_wt)
    mt = sc[(sc.mutant.!="WT").&&(sc.bio_rep.==1), [:mutant, :sequence, :dh]]
    out = innerjoin(mt, wt; on=:sequence)
    out.gi_screen = (out.dh .- out.dh_wt) .* t_ref ./ log(2)  # e units per T_REF
    return out[:, [:mutant, :sequence, :gi_screen]]
end

rows = NamedTuple[]
for line in MUTANT_LINES, r in eachrow(fit[fit.mut_biorep.==line, :])
    gene, rep = r.gene, r.rep  # a replicate is only paired with the same replicate of the WT lines
    pM, p3, p4 = pmfs[(line, rep, gene)], pmfs[("WT_b3", rep, gene)], pmfs[("WT_b4", rep, gene)]
    c3, c4, cM = slope[("WT_b3", rep)], slope[("WT_b4", rep)], slope[(line, rep)]
    pS = conv(p3, p4)
    refs = (
        "b3" => (; dW=summ(egrid, p3), gi=summ((-(n - 1):(n-1)) .* de, conv(pM, reverse(p3))), c=c3),
        "b4" => (; dW=summ(egrid, p4), gi=summ((-(n - 1):(n-1)) .* de, conv(pM, reverse(p4))), c=c4),
        "avg" => (;
            dW=summ(egrid[1] .+ (0:(2n-2)) .* de ./ 2, pS),
            gi=summ((-(2n - 2):(2n-2)) .* de ./ 2, conv(vcat([[x, 0.0] for x in pM[1:end-1]]..., pM[end]), reverse(pS))),
            c=(c3 + c4) / 2),
    )
    eMg = (; mean=r.e_mean, lo=r.e_lo, hi=r.e_hi)
    lM, l3, l4 = ls[(line, rep, gene)], ls[("WT_b3", rep, gene)], ls[("WT_b4", rep, gene)]
    ls_refs = Dict("b3" => (; e=l3.e, se=l3.se), "b4" => (; e=l4.e, se=l4.se),
        "avg" => (; e=(l3.e + l4.e) / 2, se=sqrt(l3.se^2 + l4.se^2) / 2))
    for (ref, d) in refs
        lw = ls_refs[ref]
        lgi, lse = lM.e - lw.e, sqrt(lM.se^2 + lw.se^2)
        push!(rows, (; mutant=r.mutant, mut_biorep=line, rep, gene, sequence=r.sequence, guide_category=r.guide_category, ref,
            gi_mean=d.gi.mean, gi_sd=d.gi.sd, gi_lo=d.gi.lo, gi_hi=d.gi.hi, p_lt0=d.gi.p_lt0, gi_mean_per_h=d.gi.mean * log(2) / t_ref,
            eMg_mean=eMg.mean, eMg_lo=eMg.lo, eMg_hi=eMg.hi, dW_mean=d.dW.mean, dW_lo=d.dW.lo, dW_hi=d.dW.hi,
            s_M=cM, sMg_mean=cM + eMg.mean, sMg_lo=cM + eMg.lo, sMg_hi=cM + eMg.hi,
            sg_mean=d.c + d.dW.mean, sg_lo=d.c + d.dW.lo, sg_hi=d.c + d.dW.hi,
            exp_mean=cM + d.dW.mean, exp_lo=cM + d.dW.lo, exp_hi=cM + d.dW.hi, t_ref,
            ls_gi_mean=lgi, ls_gi_lo=lgi - 1.96lse, ls_gi_hi=lgi + 1.96lse,
            ls_eMg_mean=lM.e, ls_eMg_lo=lM.e - 1.96lM.se, ls_eMg_hi=lM.e + 1.96lM.se,
            ls_dW_mean=lw.e, ls_dW_lo=lw.e - 1.96lw.se, ls_dW_hi=lw.e + 1.96lw.se))
    end
end
res = leftjoin(DataFrame(rows), gi_screen_table(); on=[:mutant, :sequence])
CSV.write(joinpath(OUT_DIR, "gi_results.csv"), res)

avg = res[res.ref.=="avg", :]
println("GI (avg WT reference): per mutant, #guides with 95% interval excluding 0, and r with screen GI")
show(stdout, MIME("text/plain"), combine(groupby(avg, [:mutant, :rep]),
        [:gi_lo, :gi_hi] => ((l, h) -> count((l .> 0) .| (h .< 0))) => :n_nonzero,
        [:gi_mean, :gi_screen] => ((a, b) -> cor(a, coalesce.(b, 0.0))) => :r_screen,
        :gi_mean => (x -> sqrt(mean(x .^ 2))) => :rms_gi); allrows=true)
println()
