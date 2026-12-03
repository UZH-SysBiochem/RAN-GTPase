"""
    batch.jl — midpoint batch correction of the detrended residuals `delta`.

Screen rounds fall into two batches. For every guide, `d` is the batch-2 minus batch-1 mean of
`delta` over contexts (each `(mutant, bio_rep)` context weighted equally, WT excluded). Batch-1
contexts are shifted by `+d/2` and batch-2 contexts by `-d/2`, so both end up at the midpoint.
Used by [`score_gi`](@ref) via its `batch_annot` argument.
"""

using DataFrames, Statistics

# Screen rounds of the two batches used for the midpoint batch correction.
const BATCH1 = [6.17, 6.18]
const BATCH2 = [6.19, 6.21, 6.24, 6.26]

"""
    midpoint_shifts(residuals, annot; col=:delta) -> Dict(sequence => d/2)

`residuals` has columns `mutant, bio_rep, sequence` and `col`; `annot` maps `(mutant, bio_rep)` to
`screen_round`. Only guides with a finite `col` in every batch context get a shift.
"""
function midpoint_shifts(residuals::AbstractDataFrame, annot::AbstractDataFrame; col::Symbol=:delta)
    joined = innerjoin(filter(:mutant => !=("WT"), residuals), annot; on=[:mutant, :bio_rep])
    ctx = filter(r -> isfinite(r[col]) && (r.screen_round in BATCH1 || r.screen_round in BATCH2), joined)
    ctx.context = ["$(m)_b$(b)" for (m, b) in zip(ctx.mutant, ctx.bio_rep)]
    wide = dropmissing(unstack(ctx, :sequence, :context, col))
    info = unique(ctx[:, [:context, :screen_round]])
    cols_of(rounds) = info.context[in.(info.screen_round, Ref(rounds))]
    d = vec(mean(Matrix(wide[:, cols_of(BATCH2)]); dims=2)) .- vec(mean(Matrix(wide[:, cols_of(BATCH1)]); dims=2))
    return Dict(zip(wide.sequence, d ./ 2))
end

"""
    batch_residual_shifts(residuals, annot; col=:delta) -> (shifts, sequences)

`shifts` is a `(mutant, bio_rep, sequence) => shift` dict (suitable as `residual_shift` of
[`score_gi`](@ref); absent keys mean 0) and `sequences` the set of guides that received a shift.
"""
function batch_residual_shifts(residuals::AbstractDataFrame, annot::AbstractDataFrame; col::Symbol=:delta)
    per_guide = midpoint_shifts(residuals, annot; col)
    round_of = Dict((r.mutant, r.bio_rep) => r.screen_round for r in eachrow(annot))
    shifts = Dict{Tuple{String,Int,String},Float64}()
    for (mutant, bio_rep, sequence) in unique(zip(residuals.mutant, residuals.bio_rep, residuals.sequence))
        mutant == "WT" && continue
        haskey(per_guide, sequence) || continue
        round = get(round_of, (mutant, bio_rep), nothing)
        sign = round in BATCH1 ? 1.0 : round in BATCH2 ? -1.0 : 0.0
        sign == 0.0 || (shifts[(String(mutant), Int(bio_rep), String(sequence))] = sign * per_guide[sequence])
    end
    return shifts, Set(keys(per_guide))
end
