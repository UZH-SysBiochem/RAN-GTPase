#!/usr/bin/env julia
"""
    fit.jl — estimate per-group escaper fractions via a hard cutoff.

A cell is classified as an escaper iff its gene expression exceeds
`μ_ref - HARD_CUT_SD * σ_ref` (a hard cut at 2 reference SDs below the
reference mean).

Pipeline
--------
1. Load `data/flow/all_samples_flow_KD.csv.gz`; drop isotype controls and
   quality-flagged cells (`use_q1`, `use_q2`).
2. Apply asinh biexponential transform (cofactor 150) to fluorescence channels.
3. Apply a fixed GFP threshold (θ = 4.5 asinh units) to classify cells as
   guide-negative or guide-positive. The reference pool additionally requires
   0.5 < GFP ≤ 2.0 and gene expression ≥ 3.0, excluding spurious near-zero-GFP
   and low-expression tails.
4. For each (mutant, gene, guide, bio_rep, day) group: estimate a robust
   reference centre/spread (median, MAD) from that group's own guide-negative
   cells; groups with too few reference cells are dropped.
5. Classify guide-positive cells as escaper iff gexp_t > μ_ref - 2σ_ref;
   p_esc is the escaper fraction.
6. Save per-group estimates to `results/flow/pesc_estimates.csv`.
"""

using Statistics, DataFrames, Printf, CSV
using CodecZlib: GzipDecompressorStream

const DATA_DIR = joinpath(@__DIR__, "..", "..", "data", "flow")
const FLOW_PATH = joinpath(DATA_DIR, "all_samples_flow_KD.csv.gz")
const OUT_DIR = joinpath(@__DIR__, "..", "..", "results", "flow")
const OUT_CSV = joinpath(OUT_DIR, "pesc_estimates.csv")

const BIEXP_CF = 150.0     # asinh cofactor (standard for typical cytometers)
const MIN_REF_CELLS = 10        # min guide-neg cells before dropping a group
const θ_gfp = 4.5       # fixed manual GFP threshold (asinh units)
const θ_gfp_low = 0.5       # lower GFP threshold excluding the near-zero-GFP tail from the reference pool
const θ_gfp_ref_high = 2.0       # upper GFP threshold for the reference pool
const θ_gexp_ref_low = 3.0       # lower gene-expression threshold for the reference pool
const HARD_CUT_SD = 2.0       # escaper iff gexp_t > μ_ref - HARD_CUT_SD * σ_ref

mkpath(OUT_DIR)

biexp(x::Real) = asinh(x / BIEXP_CF)

# ── Data loading ─────────────────────────────────────────────────────────────

function load_flow_data(path::AbstractString)::DataFrame
    io = GzipDecompressorStream(open(path))
    df = CSV.read(io, DataFrame)
    close(io)
    @printf "Loaded %d cells from %s\n" nrow(df) basename(path)
    df[!, :gfp_t] = biexp.(df.GFP_guide)
    df[!, :gexp_t] = biexp.(df.gene_expression)
    df[!, :bfp_t] = biexp.(df.dCas9_expression)
    return df
end

# 95% Wilson confidence interval for a binomial proportion
function wilson_ci(k::Int, n::Int)
    n == 0 && return (lo=0.0, hi=1.0)
    z = 1.96
    p̂ = k / n
    den = 1 + z^2 / n
    c = (p̂ + z^2 / (2n)) / den
    h = z * sqrt(p̂ * (1 - p̂) / n + z^2 / (4n^2)) / den
    (lo=max(c - h, 0.0), hi=min(c + h, 1.0))
end

struct RefNormal
    μ::Float64
    σ::Float64
end

# Median + MAD: robust to a residual tail of spurious low-expression cells.
mad(vals::AbstractVector{Float64}) = 1.4826 * median(abs.(vals .- median(vals)))
ref_normal(vals::AbstractVector{Float64}) = RefNormal(median(vals), max(mad(vals), 0.01))

# ── Load & filter ────────────────────────────────────────────────────────────

df = load_flow_data(FLOW_PATH)

# Isotype controls have no knockdown target: meaningless for p_esc estimation.
filter!(row -> row.gene != "isotype", df)
@printf "After removing isotype controls: %d cells remain\n" nrow(df)

@printf "\nGFP threshold: θ = %.4f (asinh units, manual)\n" θ_gfp
df[!, :guide_pos] = df.gfp_t .> θ_gfp

# Drop quality-flagged cells:
#   use_q1==false → guide-negative population contaminated (CD55/CD151 day 7)
#   use_q2==false → guide-positive non-KD fraction unreliable (CD151 guide2)
n_before = nrow(df)
filter!(row -> (row.use_q1 || row.guide_pos) && (row.use_q2 || !row.guide_pos), df)
@printf "  Removed %d quality-flagged cells; %d remain\n" (n_before-nrow(df)) nrow(df)

is_ref_pool(guide_pos, gfp_t, gexp_t) = !guide_pos && θ_gfp_low < gfp_t <= θ_gfp_ref_high && gexp_t >= θ_gexp_ref_low

genes = sort(unique(df.gene))

# ── Classify per (mutant × gene × guide × bio_rep × day) group ──────────────
# Groups with too few guide-negative cells for a reliable reference are
# dropped entirely (no fallback) rather than estimated.
@printf "\nClassifying escapers via hard cutoff per group (mutant × gene × guide × bio_rep × day)...\n"

esc_all = zeros(nrow(df))   # per-cell hard escaper indicator (0 for guide-neg / excluded)
result_rows = []
ref_lookup = Dict{NTuple{5,Any},RefNormal}()   # (mutant,gene,guide,bio_rep,day) → ref used
cutoff_lookup = Dict{NTuple{5,Any},Float64}()  # (mutant,gene,guide,bio_rep,day) → hard cutoff used
pesc_lookup = Dict{NTuple{5,Any},Float64}()    # (mutant,gene,guide,bio_rep,day) → p_esc estimate

for gdf in groupby(df, [:mutant, :gene, :guide, :bio_rep, :day])
    mut, gen, gui, brep, dy = gdf.mutant[1], gdf.gene[1], gdf.guide[1], gdf.bio_rep[1], gdf.day[1]
    key = (mut, gen, gui, brep, dy)

    neg_vals = Float64.(gdf.gexp_t[is_ref_pool.(gdf.guide_pos, gdf.gfp_t, gdf.gexp_t)])
    if length(neg_vals) < MIN_REF_CELLS
        @printf "  %-8s  %-5s  %-7s  rep %-3s  day %-2s  SKIPPED (only %d ref cells)\n" mut gen gui string(brep) string(dy) length(neg_vals)
        continue
    end
    ref = ref_normal(neg_vals)
    ref_lookup[key] = ref
    cutoff = ref.μ - HARD_CUT_SD * ref.σ
    cutoff_lookup[key] = cutoff

    pos_idx = findall(gdf.guide_pos)
    isempty(pos_idx) && continue
    is_esc = gdf.gexp_t[pos_idx] .> cutoff

    orig_idx = parentindices(gdf)[1]
    for (i, ri) in enumerate(orig_idx[pos_idx])
        esc_all[ri] = is_esc[i] ? 1.0 : 0.0
    end

    n_pos = length(pos_idx)
    n_esc = count(is_esc)
    p_esc = n_esc / n_pos
    pesc_lookup[key] = p_esc
    ci = wilson_ci(n_esc, n_pos)
    push!(result_rows, (
        mutant=mut, gene=gen, guide=gui, bio_rep=brep, day=dy,
        n_guide_neg=length(neg_vals), n_guide_pos=n_pos,
        p_esc=p_esc, ci_lo=ci.lo, ci_hi=ci.hi,
        μ_ref=ref.μ, σ_ref=ref.σ, cutoff=cutoff,
    ))
    @printf "  %-8s  %-5s  %-7s  rep %-3s  day %-2s  p_esc = %.3f  [%.3f, %.3f]  n = %d\n" mut gen gui string(brep) string(dy) p_esc ci.lo ci.hi n_pos
end

df[!, :esc] = esc_all

results = DataFrame(result_rows)
sort!(results, [:gene, :guide, :mutant, :bio_rep, :day])
CSV.write(OUT_CSV, results)
@printf "\nSaved p_esc estimates → %s\n" OUT_CSV
