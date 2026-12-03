#!/usr/bin/env julia
"""
    build_counts.jl — merge raw sequencing counts with timing annotation.

Inputs (`data/screen/`):
  • `raw_count_all.csv.gz`: one row per (mutant, sequence, bio_rep, replicate,
    timepoint). bio_rep/replicate/timepoint are letter-prefixed levels
    (e.g. "b1", "r1", "T4").
  • `screening_annotation_data.csv`: cell doublings per (mutant, timepoint,
    bio_rep). Must be unique on that key and cover every screen combo.

`WT-dummy` is a cell line without Cas9 that serves as a proxy for the true t0.
Its counts form a reference library shared by every screen; its two bio_reps
(b1, b2) are treated as two technical replicates.

Outputs (`data/prepared/`):
  • `counts.csv.gz`: screen counts with columns
    `mutant, sequence, bio_rep, replicate, timepoint, count, cell_doublings`.
  • `reference_counts.csv.gz`: WT-dummy counts with columns
    `sequence, replicate, count`.

Gene/control/essentiality annotations are joined downstream, not here.
No mutant/bio_rep/replicate/timepoint set is assumed to be shared across mutants.
All assumptions above are checked; violations raise an error.
"""

using CSV, DataFrames
using CodecZlib: GzipDecompressorStream, GzipCompressorStream

const DATA_DIR = joinpath(@__DIR__, "..", "data")
const RAW_COUNTS_PATH = joinpath(DATA_DIR, "screen", "raw_count_all.csv.gz")
const ANNOT_PATH = joinpath(DATA_DIR, "screen", "screening_annotation_data.csv")
const OUT_DIR = joinpath(DATA_DIR, "prepared")
const COUNTS_PATH = joinpath(OUT_DIR, "counts.csv.gz")
const REFERENCE_PATH = joinpath(OUT_DIR, "reference_counts.csv.gz")

const DUMMY_MUTANT = "WT-dummy"
const COMBO_COLS = [:mutant, :bio_rep, :replicate, :timepoint]

# "T4" -> 4, "b1" -> 1, ...
strip_prefix(s::AbstractString) = parse(Int, match(r"\d+$", s).match)

"Error if `df` has more than one row for any combination of `cols`."
function check_unique(df::DataFrame, cols, name::AbstractString)
    n_dup = nrow(df) - nrow(unique(df, cols))
    n_dup == 0 || error("$name: $n_dup duplicate rows on ($(join(cols, ", ")))")
    return nothing
end

# ── Loading ─────────────────────────────────────────────────────────

function load_raw_counts(path::AbstractString)::DataFrame
    df = CSV.read(
        GzipDecompressorStream(open(path)), DataFrame;
        select=["Sequence", "mutant", "replicate", "bio_rep", "timepoint", "Count"],
    )
    rename!(df, :Sequence => :sequence, :Count => :count)
    df.bio_rep = strip_prefix.(df.bio_rep)
    df.replicate = strip_prefix.(df.replicate)
    df.timepoint = strip_prefix.(df.timepoint)
    return df
end

function load_annotation(path::AbstractString)::DataFrame
    df = CSV.read(
        path, DataFrame;
        select=["mutant", "timepoint", "bio_rep", "cell_doublings_since_start"],
    )
    rename!(df, :cell_doublings_since_start => :cell_doublings)
    check_unique(df, [:mutant, :timepoint, :bio_rep], "annotation")
    return df
end

# ── Building the outputs ────────────────────────────────────────────

"WT-dummy reference counts: its bio_rep (1 or 2) becomes the replicate."
function build_reference_counts(dummy::DataFrame)::DataFrame
    all(==(0), dummy.timepoint) ||
        error("$DUMMY_MUTANT has rows outside timepoint 0")
    Set(dummy.replicate) == Set([1]) ||
        error("$DUMMY_MUTANT is expected to have a single replicate (r1) per bio_rep")
    Set(dummy.bio_rep) == Set([1, 2]) ||
        error("$DUMMY_MUTANT is expected to have exactly two bio_reps (b1, b2)")
    ref = select(dummy, :sequence, :bio_rep => :replicate, :count)
    check_unique(ref, [:sequence, :replicate], "$DUMMY_MUTANT reference")
    return ref
end

"Add `cell_doublings` to the screen counts. Errors if any combo has no annotation."
function build_screen_counts(screen::DataFrame, annot::DataFrame)::DataFrame
    # `annot` is unique on the join key, so this does not add rows.
    df = leftjoin(screen, annot; on=[:mutant, :timepoint, :bio_rep])
    any(ismissing, df.cell_doublings) &&
        error("some (mutant, timepoint, bio_rep) combos in the counts have no annotation")
    disallowmissing!(df, :cell_doublings)
    return select(df, :mutant, :sequence, :bio_rep, :replicate, :timepoint, :count, :cell_doublings)
end

# ── Validation ──────────────────────────────────────────────────────

"Warn if the screen and the reference contain different sequences."
function check_reference_sequences(counts::DataFrame, reference::DataFrame)
    screen_seqs = Set(counts.sequence)
    ref_seqs = Set(reference.sequence)
    if screen_seqs != ref_seqs
        @warn "reference and screen sequence sets differ" n_only_in_screen = length(setdiff(screen_seqs, ref_seqs)) n_only_in_reference = length(setdiff(ref_seqs, screen_seqs))
    end
    return nothing
end

"Warn for every combo whose sequence set differs from that of the first combo."
function check_sequence_sets(counts::DataFrame)
    groups = groupby(counts, COMBO_COLS)
    expected = Set(groups[1].sequence)
    n_mismatch = 0
    for g in groups
        seqs = Set(g.sequence)
        seqs == expected && continue
        n_mismatch += 1
        key = NamedTuple(c => first(g[!, c]) for c in COMBO_COLS)
        @warn "combo has a different sequence set than the first combo" key n_missing = length(setdiff(expected, seqs)) n_extra = length(setdiff(seqs, expected))
    end
    n_mismatch == 0 ||
        @warn "$n_mismatch / $(length(groups)) combos have a different sequence set"
    return nothing
end

"Print which timepoints each (mutant, bio_rep, replicate) has."
function print_structure(counts::DataFrame)
    summary = combine(
        groupby(counts, [:mutant, :bio_rep, :replicate]),
        :timepoint => (t -> length(unique(t))) => :n_timepoints,
        :timepoint => (t -> join(sort(unique(t)), ",")) => :timepoints,
    )
    sort!(summary, [:mutant, :bio_rep, :replicate])
    println("$(nrow(summary)) (mutant, bio_rep, replicate) triples:")
    show(summary; allrows=true, allcols=true, truncate=0)
    println()
    return nothing
end

# ── Main ────────────────────────────────────────────────────────────

function write_gzip_csv(path::AbstractString, df::DataFrame)
    open(GzipCompressorStream, path, "w") do io
        CSV.write(io, df)
    end
    println("Wrote $path")
end

function main()
    println("Loading raw counts from $RAW_COUNTS_PATH …")
    raw = load_raw_counts(RAW_COUNTS_PATH)
    println("  $(nrow(raw)) rows, $(length(unique(raw.sequence))) sequences")

    println("Loading annotation from $ANNOT_PATH …")
    annot = load_annotation(ANNOT_PATH)
    println("  $(nrow(annot)) (mutant, timepoint, bio_rep) rows")

    is_dummy = raw.mutant .== DUMMY_MUTANT

    println("Building screen counts …")
    counts = build_screen_counts(raw[.!is_dummy, :], annot)
    println("  $(nrow(counts)) rows")

    println("Building $DUMMY_MUTANT reference counts …")
    reference = build_reference_counts(raw[is_dummy, :])
    println("  $(nrow(reference)) rows")

    println("Validating …")
    check_unique(counts, [COMBO_COLS; :sequence], "screen counts")
    check_reference_sequences(counts, reference)
    check_sequence_sets(counts)
    print_structure(counts)

    mkpath(OUT_DIR)
    write_gzip_csv(COUNTS_PATH, counts)
    write_gzip_csv(REFERENCE_PATH, reference)
end

main()
