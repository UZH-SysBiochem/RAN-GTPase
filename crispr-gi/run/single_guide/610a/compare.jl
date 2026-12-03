#!/usr/bin/env julia
"""
    compare.jl — compare 610a flow-competition growth effects (joint fit) with
    the screen's inferred growth effects, per line.

Mutant lines (b1) are matched to the screen (mutant, bio_rep=1); WT_b3/WT_b4 are
matched to the mean screen WT e_mean over bio_reps 1,2. Reports Pearson r and the
through-origin slope (flow ≈ slope · screen) per line, for both screen variants.

Writes `results/single_guide/610a/compare_summary.csv` (columns: variant, line, n,
pearson, slope_origin, rmse, doubling_time).
"""

using DataFrames, CSV, Statistics
using CodecZlib: GzipDecompressorStream

const ROOT = joinpath(@__DIR__, "..", "..", "..")
const OUT_DIR = joinpath(ROOT, "results", "single_guide", "610a")

"Joint-fit (`rep == \"joint\"`) flow results for the `escape` or `noescape` variant."
function load_flow(variant)
    file = variant == "escape" ? "fit_results.csv" : "fit_results_noescape.csv"
    f = CSV.read(joinpath(OUT_DIR, file), DataFrame; types=Dict(:sequence => String))
    return f[f.rep.=="joint", :]
end

"""
    screen_ref(variant) -> (wt, mt)

Screen `e_mean` as `e_screen`: `wt` is the mean over WT bio_reps 1 and 2 per guide, `mt` the mutant bio_rep 1 values.
"""
function screen_ref(variant)
    s = open(GzipDecompressorStream, joinpath(ROOT, "results", "growth", variant, "growth_results.csv.gz")) do io
        CSV.read(io, DataFrame; select=[:mutant, :bio_rep, :sequence, :e_mean], types=Dict(:sequence => String))
    end
    wt = combine(groupby(s[(s.mutant.=="WT").&&(s.bio_rep .∈ Ref([1, 2])), :], :sequence), :e_mean => mean => :e_screen)
    mt = rename(s[(s.mutant.!="WT").&&(s.bio_rep.==1), [:mutant, :sequence, :e_mean]], :e_mean => :e_screen)
    return wt, mt
end

"Flow results joined to the matching screen effects for one variant."
function joined(variant)
    wt, mt = screen_ref(variant)
    flow = load_flow(variant)
    a = innerjoin(flow[flow.mutant.=="WT", :], wt; on=:sequence)
    b = innerjoin(flow[flow.mutant.!="WT", :], mt; on=[:sequence, :mutant])
    out = vcat(a, b; cols=:union)
    out.variant .= variant
    return out
end

all_ = vcat(joined("escape"), joined("noescape"))
all_.line = all_.mut_biorep

stats = combine(groupby(all_, [:variant, :line]),
    nrow => :n,
    [:e_mean, :e_screen] => ((a, b) -> cor(a, b)) => :pearson,
    [:e_mean, :e_screen] => ((a, b) -> sum(a .* b) / sum(b .^ 2)) => :slope_origin,
    [:e_mean, :e_screen] => ((a, b) -> sqrt(mean((a .- b) .^ 2))) => :rmse,
    :doubling_time => first => :doubling_time)
CSV.write(joinpath(OUT_DIR, "compare_summary.csv"), stats)
show(stdout, MIME("text/plain"), stats; allrows=true); println()
