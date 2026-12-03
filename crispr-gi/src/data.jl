"""
    data.jl — canonical count-data schema, loading, normalisation, filtering, grouping.

Works with screen counts (`mutant, sequence, bio_rep, replicate, timepoint,
count, cell_doublings`) and a separate reference-count table
(`REFERENCE_COLUMNS`: the guide library sequenced before the screen). The
only other input is the guide annotation read by `load_control_sequences`,
which defines the control guides used by `compute_kappa!`.
"""

using CSV, DataFrames
using CodecZlib: GzipDecompressorStream
using Statistics: median

const REQUIRED_COLUMNS = [
    :mutant,          # String  – genetic background
    :sequence,        # String  – guide sequence (unique identifier)
    :bio_rep,         # Int     – biological replicate
    :replicate,       # Int     – technical replicate
    :timepoint,       # Int     – timepoint level
    :count,           # Int     – read count
    :cell_doublings,  # Float64 – cell doublings since screen start
]

# Optional `mutant, bio_rep` columns make the reference screen-specific; without them it is shared by all screens.
const REFERENCE_COLUMNS = [
    :sequence,        # String  – guide sequence
    :replicate,       # Int     – reference replicate
    :count,           # Int     – read count
]

"`timepoint` label given to reference rows by [`append_reference_timepoint`](@ref) (at `cell_doublings = 0`)."
const REFERENCE_TIMEPOINT = -1

"Check that `df` has all `REQUIRED_COLUMNS`; throws `ArgumentError` listing what's missing."
function validate_schema(df::DataFrame)
    missing_cols = setdiff(REQUIRED_COLUMNS, propertynames(df))
    isempty(missing_cols) ||
        throw(ArgumentError("Missing required columns: $(join(missing_cols, ", "))"))
    return nothing
end

"Load a unified counts file (see data_prep/build_counts.jl) and validate its schema."
function load_counts(path::AbstractString)::DataFrame
    df = CSV.read(GzipDecompressorStream(open(path)), DataFrame)
    validate_schema(df)
    return df
end

"Load a reference-counts file (see data_prep/build_counts.jl) and check it has all `REFERENCE_COLUMNS`."
function load_reference_counts(path::AbstractString)::DataFrame
    ref = CSV.read(GzipDecompressorStream(open(path)), DataFrame)
    missing_cols = setdiff(REFERENCE_COLUMNS, propertynames(ref))
    isempty(missing_cols) ||
        throw(ArgumentError("Missing required reference columns: $(join(missing_cols, ", "))"))
    return ref
end

"""
    reference_per_screen(reference, df) -> DataFrame

`reference` as one block per `(mutant, bio_rep)` screen present in `df`
(columns `mutant, bio_rep, sequence, replicate, count`): a shared reference
(no `mutant` column) is copied to every screen, a screen-specific one is
restricted to the screens in `df`.
"""
function reference_per_screen(reference::AbstractDataFrame, df::AbstractDataFrame)::DataFrame
    screens = unique(select(df, [:mutant, :bio_rep]))
    cols = [:mutant; :bio_rep; REFERENCE_COLUMNS]
    hasproperty(reference, :mutant) &&
        return select(semijoin(reference, screens; on=[:mutant, :bio_rep]), cols)
    return select(crossjoin(screens, select(reference, REFERENCE_COLUMNS)), cols)
end

"""
    append_reference_timepoint(df, reference) -> DataFrame

Copy of `df` with `reference` added to every screen as an extra timepoint
(`timepoint = REFERENCE_TIMEPOINT`, `cell_doublings = 0`). Only for analyses
that treat the reference as an observation at the start of the screen (the
2-timepoint and naive ablations); [`fit_growth`](@ref) uses the reference
only as a prior on `o`.
"""
function append_reference_timepoint(df::AbstractDataFrame, reference::AbstractDataFrame)::DataFrame
    rows = reference_per_screen(reference, df)
    rows.timepoint = fill(REFERENCE_TIMEPOINT, nrow(rows))
    rows.cell_doublings = fill(0.0, nrow(rows))
    return vcat(select(df, REQUIRED_COLUMNS), select(rows, REQUIRED_COLUMNS))
end

"Inverse of [`append_reference_timepoint`](@ref): `(counts, reference)`, with a screen-specific `reference` (`mutant, bio_rep, sequence, replicate, count`)."
function split_reference_timepoint(df::AbstractDataFrame)
    is_ref = df.timepoint .== REFERENCE_TIMEPOINT
    return df[.!is_ref, :], select(df[is_ref, :], [:mutant; :bio_rep; REFERENCE_COLUMNS])
end

const NON_EXPRESSED_TIERS = ["silent"]

"""
    load_control_sequences(path; expression_path=<dir of path>/xp_annot_tpm.csv) -> Set{String}

Load a guide annotation file (e.g.
`data/annotation/essentiality_type_annotation.csv`, columns `sequence`,
`gene_symbol`) and return the `Set` of `sequence`s whose target gene is
non-expressed (`tier ∈ NON_EXPRESSED_TIERS` in `expression_path`). These are
the control guides used by `compute_kappa!`: they are assumed to have no
growth effect, so their median count reflects sequencing depth only.
"""
function load_control_sequences(path::AbstractString;
    expression_path::AbstractString=joinpath(dirname(path), "xp_annot_tpm.csv"),
)::Set{String}
    annot = CSV.read(path, DataFrame; select=["sequence", "gene_symbol"])
    expr = CSV.read(expression_path, DataFrame; select=["gene_symbol", "tier"])
    nx_genes = Set(String.(expr.gene_symbol[in.(expr.tier, Ref(NON_EXPRESSED_TIERS))]))
    return Set(String.(annot.sequence[in.(annot.gene_symbol, Ref(nx_genes))]))
end

"""
    compute_kappa!(df, control_sequences) -> DataFrame

Add column `kappa`: per-(mutant, bio_rep, replicate, timepoint)
log2(median(count)), computed only over rows whose `sequence` is in
`control_sequences` (e.g. non-expressed guides, see
`load_control_sequences`). These guides are assumed to have no growth
effect, so their median count reflects sequencing depth only. Used as the
sequencing-depth offset κ in the growth model.
"""
function compute_kappa!(df::DataFrame, control_sequences::AbstractSet{<:AbstractString})::DataFrame
    control_df = filter(:sequence => in(control_sequences), df)
    isempty(control_df) && throw(ArgumentError("no rows in df match control_sequences"))
    med = combine(
        groupby(control_df, [:mutant, :bio_rep, :replicate, :timepoint]),
        :count => (c -> log2(median(c))) => :kappa,
    )
    leftjoin!(df, med; on=[:mutant, :bio_rep, :replicate, :timepoint])
    return df
end

const OFFTARGET_DROPGUIDE_PATH = joinpath(@__DIR__, "..", "data", "annotation", "offtarget_dropguide.csv")

"Guide sequences with known off-target effects, read from `path` (column `sequence`)."
load_offtarget_sequences(path::AbstractString=OFFTARGET_DROPGUIDE_PATH)::Set{String} =
    Set{String}(CSV.read(path, DataFrame; select=["sequence"]).sequence)

"""
    apply_count_cutoffs(df, reference; cut_high_all=6000, cut_low_t0=35) -> (kept, excluded)

Per (mutant, bio_rep, sequence) trajectory: exclude only that trajectory
(not the sequence globally) if any of its counts, or its reference counts,
exceed `cut_high_all`, if any of its reference counts is below
`cut_low_t0`, or if it has no reference counts at all. Guides listed in
`OFFTARGET_DROPGUIDE_PATH` (known off-target effects; override with
`offtarget_sequences`) are excluded from every trajectory. `excluded` lists the
unique (sequence, reason) pairs removed.
"""
function apply_count_cutoffs(
    df::DataFrame, reference::AbstractDataFrame; cut_high_all::Real=6000, cut_low_t0::Real=35,
    offtarget_sequences::AbstractSet{<:AbstractString}=load_offtarget_sequences(),
)::Tuple{DataFrame,DataFrame}
    key = [:mutant, :bio_rep, :sequence]
    traj_keys = unique(select(df, key))
    ref = semijoin(reference_per_screen(reference, df), traj_keys; on=key)

    max_counts = combine(groupby(vcat(select(df, key, :count), select(ref, key, :count)), key),
        :count => maximum => :max_count)
    high = select(filter(:max_count => >(cut_high_all), max_counts), key)
    high[!, :reason] .= "high_count"

    low = unique(select(filter(:count => <(cut_low_t0), ref), key))
    low[!, :reason] .= "low_t0"

    no_ref = antijoin(traj_keys, ref; on=key)
    no_ref[!, :reason] .= "no_reference"

    offtarget = unique(select(filter(:sequence => in(offtarget_sequences), df), key))
    offtarget[!, :reason] .= "offtarget"

    excluded_keys = unique(vcat(high, low, no_ref, offtarget))
    kept = antijoin(df, excluded_keys; on=key)
    excluded = unique(select(excluded_keys, [:sequence, :reason]))
    return kept, excluded
end

"""
    restrict_to_endpoints(df; final_rank=1) -> DataFrame

Restrict `df` to a 2-timepoint dataset per (mutant, bio_rep): the earliest
`cell_doublings` value and the `final_rank`-th latest distinct
`cell_doublings` value (`final_rank=1` is the latest timepoint, `2` the
second-latest, and so on). Endpoints are chosen by `cell_doublings` rather
than by the `timepoint` label, as the labels are not consistent across
mutants (e.g. the first timepoint is `"0"` for some mutants and `"3"` or
`"4"` for others). Groups with fewer than `final_rank + 1` distinct
`cell_doublings` values are dropped with a warning.
"""
function restrict_to_endpoints(df::DataFrame; final_rank::Int=1)::DataFrame
    final_rank >= 1 || throw(ArgumentError("final_rank must be >= 1"))
    parts = DataFrame[]
    for g in groupby(df, [:mutant, :bio_rep])
        xs = sort(unique(g.cell_doublings); rev=true)
        if length(xs) < final_rank + 1
            @warn "skipping group: fewer than final_rank+1 distinct cell_doublings values" mutant = first(g.mutant) bio_rep = first(g.bio_rep) n_distinct = length(xs) final_rank
            continue
        end
        lo, hi = xs[end], xs[final_rank]
        push!(parts, filter(:cell_doublings => x -> x == lo || x == hi, g))
    end
    return vcat(parts...)
end

"""
    exclude_polyt_guides(df; n=5) -> (kept, excluded)

Exclude every (mutant, bio_rep, sequence) trajectory whose guide sequence
contains a run of `n` or more consecutive T's (poly-T stretches can
terminate Pol III transcription of the guide). `excluded` lists the unique
(sequence, reason) pairs removed.
"""
function exclude_polyt_guides(df::DataFrame; n::Int=5)::Tuple{DataFrame,DataFrame}
    is_bad = occursin.(Regex("T{$n,}"), df.sequence)
    excluded = unique(select(df[is_bad, :], [:sequence]))
    excluded[!, :reason] .= "poly_t"
    kept = df[.!is_bad, :]
    return kept, excluded
end

"""
    TrajectoryData

Observed data for one (mutant, bio_rep, sequence) trajectory, pooling
technical replicates. Fields: `counts`, `x` (cell doublings), `kappa`
(sequencing-depth offset).
"""
struct TrajectoryData
    counts::Vector{Int}
    x::Vector{Float64}
    kappa::Vector{Float64}
end

Base.length(td::TrajectoryData) = length(td.counts)

"""
    build_trajectories(df) -> (trajectories, groups)

Group `df` by (mutant, bio_rep, sequence), pooling technical replicates
and timepoints into one `TrajectoryData` each. `groups` gives the
(mutant, bio_rep, sequence) key for each trajectory, in matching order.
"""
function build_trajectories(df::DataFrame)
    gdf = groupby(df, [:mutant, :bio_rep, :sequence])
    n = length(gdf)

    trajectories = Vector{TrajectoryData}(undef, n)
    mutants = Vector{String}(undef, n)
    bio_reps = Vector{Int}(undef, n)
    sequences = Vector{String}(undef, n)

    for (i, g) in enumerate(gdf)
        trajectories[i] = TrajectoryData(Int.(g.count), Float64.(g.cell_doublings), Float64.(g.kappa))
        mutants[i] = first(g.mutant)
        bio_reps[i] = first(g.bio_rep)
        sequences[i] = first(g.sequence)
    end

    groups = DataFrame(mutant=mutants, bio_rep=bio_reps, sequence=sequences)
    return trajectories, groups
end
