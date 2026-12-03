"""
    annotate.jl — label guides and genes as "informative" or "no_effect" from the
growth-effect posteriors.

Usage: `julia -t auto --project=. run/growth/annotate.jl [escape|noescape] [key=value ...]`

The importance-sampling (IS) growth fit is re-run (same seed and settings as
`fit.jl`), and for every trajectory the weighted particles of `e` give exact
probabilities; the particles themselves are not stored. A cell line is a (mutant, bio_rep)
pair, WT included.

Guide level (`n_cell_lines` = cell lines in which the guide was fitted):
  - informative: `p(e < -delta) > tau_inf` in at least `n` cell lines.
  - no_effect:   `p(|e| < epsilon) > tau_null` in all its cell lines, and it was
                 fitted in at least `min_lines` cell lines.
Gene level:
  - informative: in at least `n` cell lines, at least `m` of the gene's guides
                 have `p(e < -delta) > tau_inf` (the guides may differ per line).
  - no_effect:   every guide of the gene is no_effect.
A guide/gene meeting both criteria is labelled informative. Everything else is
"unlabelled".

Parameters (defaults): delta=0.01 tau_inf=0.99 n=3 m=2 epsilon=0.05
tau_null=0.90 min_lines=8.

Outputs, in `results/growth/<model>/`:
  - `annotation_guides.csv`: sequence, gene_symbol, n_cell_lines,
    n_informative_lines, n_null_lines, label
  - `annotation_genes.csv`: gene_symbol, n_guides, n_cell_lines,
    n_lines_m_guides, n_noeffect_guides, label
"""

include(joinpath(@__DIR__, "..", "..", "src", "CrisprGI.jl"))
using .CrisprGI
using DataFrames, CSV, Statistics, Printf

const ROOT = joinpath(@__DIR__, "..", "..")
const DATA_PATH = joinpath(ROOT, "data", "prepared", "counts.csv.gz")
const REFERENCE_PATH = joinpath(ROOT, "data", "prepared", "reference_counts.csv.gz")
const TYPE_ANNOT_PATH = joinpath(ROOT, "data", "annotation", "essentiality_type_annotation.csv")
const PESC_ESTIMATES_PATH = joinpath(ROOT, "results", "flow", "pesc_estimates.csv")
const OUT_ROOT = joinpath(ROOT, "results", "growth")

# ── Options ───────────────────────────────────────────────────────────
const MODEL = isempty(ARGS) || contains(first(ARGS), "=") ? "escape" : first(ARGS)
MODEL in ("escape", "noescape") || error("model must be escape or noescape, got $MODEL")
const OPTS = Dict(first(kv) => last(kv) for kv in (split(a, "="; limit=2) for a in ARGS if contains(a, "=")))
opt(name, default) = haskey(OPTS, name) ? parse(typeof(default), OPTS[name]) : default
const DELTA = opt("delta", 0.01)
const TAU_INF = opt("tau_inf", 0.99)
const N_LINES = opt("n", 3)
const M_GUIDES = opt("m", 2)
const EPSILON = opt("epsilon", 0.05)
const TAU_NULL = opt("tau_null", 0.90)
const MIN_LINES = opt("min_lines", 8)
unknown = setdiff(keys(OPTS), ("delta", "tau_inf", "n", "m", "epsilon", "tau_null", "min_lines"))
isempty(unknown) || error("unknown options: $(join(unknown, ", "))")

# ── p_esc priors (as in fit.jl) ───────────────────────────────────────
include(joinpath(@__DIR__, "priors.jl"))

const P_ESC_PRIOR = MODEL == "escape" ? flow_calibrated_prior(PESC_ESTIMATES_PATH) : (mutant, bio_rep) -> NO_ESCAPE_PRIOR

# ── Exact probabilities from re-drawn IS particles ────────────────────
df = load_counts(DATA_PATH)
reference = load_reference_counts(REFERENCE_PATH)
control_sequences = load_control_sequences(TYPE_ANNOT_PATH)

# There are fewer trajectories than count rows, so this is a safe upper bound.
const P_NEG = fill(NaN32, nrow(df))   # p(e < -delta)
const P_NULL = fill(NaN32, nrow(df))  # p(|e| < epsilon)

"IS callback: store p(e < -delta) and p(|e| < epsilon) of trajectory `i` from its weighted particles."
function on_particles(i, e, w)
    neg = 0.0
    nul = 0.0
    @inbounds for k in eachindex(e)
        neg += w[k] * (e[k] < -DELTA)
        nul += w[k] * (abs(e[k]) < EPSILON)
    end
    P_NEG[i] = neg
    P_NULL[i] = nul
end

println("── re-drawing IS particles: $MODEL ──")
fit = fit_growth(df, reference, control_sequences; p_esc_prior=P_ESC_PRIOR,
    n_particles=500, target_ess=50.0, max_particles=1000 * 500, on_particles)
traj = select(fit, :mutant, :bio_rep, :sequence)
traj.cell_line = string.(traj.mutant, "_", traj.bio_rep)
traj.p_neg = P_NEG[1:nrow(traj)]
traj.p_null = P_NULL[1:nrow(traj)]
any(isnan, traj.p_neg) && error("missing probabilities for some trajectories")
traj.informative = traj.p_neg .> TAU_INF
traj.null = traj.p_null .> TAU_NULL

# ── Guide level ───────────────────────────────────────────────────────
gene_of = let a = CSV.read(TYPE_ANNOT_PATH, DataFrame)
    Dict(zip(a.sequence, a.gene_symbol))
end

guides = combine(groupby(traj, :sequence),
    :cell_line => length => :n_cell_lines,
    :informative => sum => :n_informative_lines,
    :null => sum => :n_null_lines)
guides.gene_symbol = [get(gene_of, s, missing) for s in guides.sequence]
guide_informative = guides.n_informative_lines .>= N_LINES
guide_no_effect = (guides.n_cell_lines .>= MIN_LINES) .& (guides.n_null_lines .== guides.n_cell_lines)
guides.label = ifelse.(guide_informative, "informative", ifelse.(guide_no_effect, "no_effect", "unlabelled"))
select!(guides, :sequence, :gene_symbol, :n_cell_lines, :n_informative_lines, :n_null_lines, :label)

# ── Gene level ────────────────────────────────────────────────────────
traj.gene_symbol = [get(gene_of, s, missing) for s in traj.sequence]
tg = dropmissing(traj, :gene_symbol)

# per (gene, cell line): number of informative guides
per_line = combine(groupby(tg, [:gene_symbol, :cell_line]), :informative => sum => :n_informative_guides)
lines = combine(groupby(per_line, :gene_symbol),
    :cell_line => length => :n_cell_lines,
    :n_informative_guides => (x -> count(>=(M_GUIDES), x)) => :n_lines_m_guides)

gene_guides = combine(groupby(dropmissing(guides, :gene_symbol), :gene_symbol),
    :sequence => length => :n_guides,
    :label => (l -> count(==("no_effect"), l)) => :n_noeffect_guides)

genes = innerjoin(gene_guides, lines; on=:gene_symbol)
gene_informative = genes.n_lines_m_guides .>= N_LINES
gene_no_effect = genes.n_noeffect_guides .== genes.n_guides
genes.label = ifelse.(gene_informative, "informative", ifelse.(gene_no_effect, "no_effect", "unlabelled"))
select!(genes, :gene_symbol, :n_guides, :n_cell_lines, :n_lines_m_guides, :n_noeffect_guides, :label)
sort!(genes, :gene_symbol)

# ── Write ─────────────────────────────────────────────────────────────
out_dir = joinpath(OUT_ROOT, MODEL)
mkpath(out_dir)
CSV.write(joinpath(out_dir, "annotation_guides.csv"), guides)
CSV.write(joinpath(out_dir, "annotation_genes.csv"), genes)

@printf("parameters: delta=%g tau_inf=%g n=%d m=%d epsilon=%g tau_null=%g min_lines=%d\n",
    DELTA, TAU_INF, N_LINES, M_GUIDES, EPSILON, TAU_NULL, MIN_LINES)
for (name, d) in ("guides" => guides, "genes" => genes)
    println("$name: ", join(["$k=$(count(==(k), d.label))" for k in ("informative", "no_effect", "unlabelled")], " "))
end
println("genes meeting both criteria (labelled informative): ", count(gene_informative .& gene_no_effect))
println("wrote annotations to $out_dir")
