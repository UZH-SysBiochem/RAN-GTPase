#!/usr/bin/env julia
"""
    compare.jl — compare 610b flow growth effects (per replicate, relative to the
    line's own control guide) with the screen's inferred growth effects, per line.

Mutant lines (b1) are matched to the screen (mutant, bio_rep=1); WT_b3/WT_b4 to the
mean screen WT e_mean over bio_reps 1,2. Each flow model is compared with the same
screen model (escape with escape, noescape with noescape). Controls have no screen match.

Writes `results/single_guide/610b/compare_summary.csv` (columns: variant, line, rep, n,
pearson, slope_origin, rmse, t_ref).
"""

using DataFrames, CSV, Statistics
using CodecZlib: GzipDecompressorStream

const ROOT = joinpath(@__DIR__, "..", "..", "..")
const OUT_DIR = joinpath(ROOT, "results", "single_guide", "610b")

"Per-replicate flow fit results for the `escape` or `noescape` variant."
function load_flow(variant)
    file = variant == "escape" ? "fit_results.csv" : "fit_results_noescape.csv"
    return CSV.read(joinpath(OUT_DIR, file), DataFrame; types=Dict(:sequence => String))
end

"""
    screen_ref(variant, t_ref) -> (wt, mt)

Screen `e_mean` rescaled from per screen doubling to per `t_ref` hours, as `e_screen`: `wt` is the mean over
WT bio_reps 1 and 2 per guide, `mt` the mutant bio_rep 1 values.
"""
function screen_ref(variant, t_ref)
    s = open(GzipDecompressorStream, joinpath(ROOT, "results", "growth", variant, "growth_results.csv.gz")) do io
        CSV.read(io, DataFrame; select=[:mutant, :bio_rep, :sequence, :e_mean], types=Dict(:sequence => String))
    end
    ann = CSV.read(joinpath(ROOT, "data", "screen", "screening_annotation_data.csv"), DataFrame; select=[:mutant, :bio_rep, :doubling_time])
    s = innerjoin(s, combine(groupby(ann, [:mutant, :bio_rep]), :doubling_time => mean => :T); on=[:mutant, :bio_rep])
    s.e_mean = s.e_mean .* t_ref ./ s.T  # same growth-rate effect expressed per T_REF of flow time
    wt = combine(groupby(s[(s.mutant.=="WT").&&(s.bio_rep .∈ Ref([1, 2])), :], :sequence), :e_mean => mean => :e_screen)
    mt = rename(s[(s.mutant.!="WT").&&(s.bio_rep.==1), [:mutant, :sequence, :e_mean]], :e_mean => :e_screen)
    return wt, mt
end

"Flow results joined to the matching screen effects for one variant."
function joined(variant)
    flow = load_flow(variant)
    wt, mt = screen_ref(variant, flow.t_ref[1])
    a = innerjoin(flow[flow.mutant.=="WT", :], wt; on=:sequence)
    b = innerjoin(flow[flow.mutant.!="WT", :], mt; on=[:sequence, :mutant])
    out = vcat(a, b; cols=:union)
    out.variant .= variant
    return out
end

all_ = vcat(joined("escape"), joined("noescape"))
all_.line = all_.mut_biorep

stats = combine(groupby(all_, [:variant, :line, :rep]),
    nrow => :n,
    [:e_mean, :e_screen] => ((a, b) -> cor(a, b)) => :pearson,
    [:e_mean, :e_screen] => ((a, b) -> sum(a .* b) / sum(b .^ 2)) => :slope_origin,
    [:e_mean, :e_screen] => ((a, b) -> sqrt(mean((a .- b) .^ 2))) => :rmse,
    :t_ref => first => :t_ref)
CSV.write(joinpath(OUT_DIR, "compare_summary.csv"), stats)
show(stdout, MIME("text/plain"), stats; allrows=true); println()
