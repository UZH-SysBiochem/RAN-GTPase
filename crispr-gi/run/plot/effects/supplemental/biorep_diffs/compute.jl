"""
    compute.jl — per-guide difference between bio_rep 1 and 2 effects (`e_mean`) vs their average.

    For every mutant of `results/growth/escape`, guides (matched by `sequence`) are paired across
    bio_reps 1 and 2 (finite values only). To keep the data small, guides are subsampled per
    mutant: the average effect is cut into regularly spaced bins of width BIN_WIDTH (shared
    across mutants) and each bin keeps at most N_PER_BIN randomly chosen guides (fixed seed).
    Sparsely populated bins (high effects) are therefore kept in full.
    Writes `plot/effects/supplemental/biorep_diffs/data.csv`
(columns: model, mutant, sequence, b1, b2, avg, diff, bin_n_guides).
"""

using CSV, DataFrames, Random, Statistics

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..", "..")
const MODEL = "escape"
const OUT_PATH = joinpath(ROOT, "plot", "effects", "supplemental", "biorep_diffs", "data.csv")
const VALUE = :e_mean
const BIN_WIDTH = 0.01
const N_PER_BIN = 30

df = CSV.read(joinpath(ROOT, "results", "growth", MODEL, "growth_results.csv.gz"), DataFrame;
    select=["mutant", "bio_rep", "sequence", string(VALUE)])
filter!(r -> isfinite(r[VALUE]) && r.bio_rep in (1, 2), df)

rng = MersenneTwister(1)
parts = DataFrame[]
for g in groupby(df, :mutant)
    a = select(g[g.bio_rep .== 1, :], :sequence, VALUE => :b1)
    b = select(g[g.bio_rep .== 2, :], :sequence, VALUE => :b2)
    p = innerjoin(a, b; on=:sequence)
    p.model .= MODEL
    p.mutant .= g.mutant[1]
    p.avg = (p.b1 .+ p.b2) ./ 2
    p.diff = p.b1 .- p.b2
    p.bin = floor.(Int, p.avg ./ BIN_WIDTH)
    keep = Int[]
    for idx in values(Dict(k => findall(==(k), p.bin) for k in unique(p.bin)))
        append!(keep, idx[randperm(rng, length(idx))[1:min(N_PER_BIN, length(idx))]])
    end
    p.bin_n_guides = [count(==(b), p.bin) for b in p.bin]
    push!(parts, p[sort(keep), [:model, :mutant, :sequence, :b1, :b2, :avg, :diff, :bin_n_guides]])
end

result = reduce(vcat, parts)
mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
