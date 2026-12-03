"""
    pair_precision.jl — Do genes with correlated GI profiles share annotations?

1. Reads gene-level GI scores (copy-number corrected `gene_scores.csv.gz`) and builds a gene × context
   matrix of `T_adj` (context = mutant × bio_rep, WT excluded). Errors on missing
   or non-finite scores.
2. Reads an annotation (gene → set); a gene pair is linked (1) if the genes
   share at least one set, else 0. The universe is the genes that are in the
   GI data and in at least one (size-filtered) set.
3. Computes the Pearson correlation of every unordered universe gene pair (no
   self-pairs) across contexts and ranks pairs by correlation (descending).
   For the k-th linked pair in rank order, TP = k and precision = k / rank.
4. Null (`N_PERM` permutations): gene labels of the annotation are permuted only
   within `N_BINS` quantile bins of gene magnitude (root mean square of the score
   vector across contexts).
   Set sizes and overlaps are preserved; only the link between gene identity and
   profile is broken.

Outputs per annotation to `results/flex/<name>/`:
  curve.csv  — tp, precision, null_mean, null_lo, null_hi (log-spaced subset of TP)
`RESULTS` maps each annotation name to `(curve, info)`, with `info = (; n_linked, n_genes, baseline)`.

All annotations in `ANNOTATIONS` are run by default; the environment variable `ONLY` restricts the
run to a comma-separated list of annotation names (e.g. `ONLY=corum`).
"""

using CSV, DataFrames, Statistics, Random, LinearAlgebra
using CodecZlib: GzipDecompressorStream

const ROOT = joinpath(@__DIR__, "..", "..")
const GI_PATH = joinpath(ROOT, "results", "gi", "escape_residual_batchcorr_ctxnull", "gene_scores.csv.gz")
const OUT_DIR = joinpath(ROOT, "results", "flex")

# ── SETTINGS ──────────────────────────────────────────────────────────
const N_PERM = 100
const N_BINS = 20
const SEED = 1
const N_CURVE_POINTS = 2000
const EXCLUDE_MUTANTS = ["WT"]

"""
Annotation source: `loader()` returns a DataFrame with columns `gene`, `set`.
Sets with more than `max_set_size` genes in the GI data are dropped.
"""
struct Annotation
    name::String
    loader::Function
    max_set_size::Int
end

"Complex annotation (`gene`, `set`) from `complex_sets_use.csv`, restricted to one `source`."
function load_complexes(; source="CORUM")
    a = CSV.read(joinpath(ROOT, "data", "annotation", "complex_sets_use.csv"), DataFrame)
    a = a[a.source .== source, :]
    return DataFrame(gene=a.gene_symbol, set=a.uid)
end

"Unique GO annotation (`gene`, `set`) for the given GO term `types`."
function load_go(types)
    g = CSV.read(joinpath(ROOT, "data", "go", "guide_go_terms.csv"), DataFrame;
                 select = [:gene_symbol, :GO_ID, :GO_type])
    g = g[in.(g.GO_type, Ref(types)), :]
    return unique(DataFrame(gene=g.gene_symbol, set=g.GO_ID))
end

const ANNOTATIONS = [
    Annotation("corum", () -> load_complexes(), typemax(Int)),
    Annotation("go_cc_max60", () -> load_go(["cellular_component"]), 60),
]

# ── Core ──────────────────────────────────────────────────────────────
read_gz(path) = CSV.read(GzipDecompressorStream(open(path)), DataFrame)

"Gene × context score matrix (WT excluded)."
function score_matrix(scores::DataFrame)
    s = scores[.!in.(scores.mutant, Ref(EXCLUDE_MUTANTS)), :]
    s.context = string.(s.mutant, "_", s.bio_rep)
    wide = unstack(s, :gene, :context, :T_adj)
    X = Matrix{Float64}(select(wide, Not(:gene)))
    all(isfinite, X) || error("missing or non-finite GI scores")
    return String.(wide.gene), X
end

"Index of pair (i<j) in the packed upper triangle."
tri(i, j) = (j - 1) * (j - 2) ÷ 2 + i
pairidx(i, j) = i < j ? tri(i, j) : tri(j, i)

"Rank (1 = highest correlation) of every pair, as a packed upper-triangle vector."
function pair_ranks(X::Matrix{Float64})
    n = size(X, 1)
    Z = X .- mean(X; dims=2)
    Z ./= sqrt.(sum(abs2, Z; dims=2))
    C = Float32.(Z * Z')
    cors = Vector{Float32}(undef, n * (n - 1) ÷ 2)
    for j in 2:n, i in 1:j-1
        cors[tri(i, j)] = C[i, j]
    end
    order = sortperm(cors; rev=true)
    ranks = Vector{Int32}(undef, length(cors))
    ranks[order] = 1:length(cors)
    return ranks
end

"Gene-index sets (size-filtered) from a gene → set table, restricted to `gene_index`."
function gene_sets(annot::DataFrame, gene_index::Dict{String,Int}, max_set_size::Int)
    sets = Dict{String,Vector{Int}}()
    for (g, s) in zip(String.(annot.gene), String.(annot.set))
        haskey(gene_index, g) && push!(get!(sets, s, Int[]), gene_index[g])
    end
    return [unique(v) for v in values(sets) if 2 <= length(unique(v)) <= max_set_size]
end

"Unique linked pairs (i<j) as index vectors."
function linked_pairs(sets)
    seen = Set{Int}()
    I = Int32[]; J = Int32[]
    for idxs in sets, b in 2:length(idxs), a in 1:b-1
        i, j = minmax(idxs[a], idxs[b])
        t = tri(i, j)
        t in seen && continue
        push!(seen, t); push!(I, i); push!(J, j)
    end
    return I, J
end

"Precision at the k-th linked pair, k = 1..length(I), with gene labels relabelled by `perm`."
function precision_curve(ranks, I, J, perm)
    r = Vector{Int32}(undef, length(I))
    for k in eachindex(I)
        r[k] = ranks[pairidx(perm[I[k]], perm[J[k]])]
    end
    sort!(r)
    return Float32.(1:length(r)) ./ r
end

"Quantile bin (1..N_BINS) of each gene's magnitude, the RMS score across contexts."
function magnitude_bins(X::Matrix{Float64})
    eff = vec(sqrt.(mean(abs2, X; dims=2)))
    r = invperm(sortperm(eff))
    return min.(N_BINS, 1 .+ (r .- 1) .* N_BINS .÷ length(eff))
end

"Permutation of 1:n that only moves genes within their bin."
function shuffle_within(rng, bins)
    perm = collect(eachindex(bins))
    for b in unique(bins)
        idx = findall(==(b), bins)
        perm[idx] = shuffle(rng, idx)
    end
    return perm
end

"""
    run_annotation(ann, genes, X) -> (curve, info)

Observed and permutation-null precision curves for one annotation; `info` holds
`n_linked`, `n_genes` and the random `baseline` precision.
"""
function run_annotation(ann::Annotation, genes, X)
    sets = gene_sets(ann.loader(), Dict(g => i for (i, g) in enumerate(genes)), ann.max_set_size)
    used = sort!(unique(reduce(vcat, sets)))
    remap = Dict(g => i for (i, g) in enumerate(used))
    I, J = linked_pairs([[remap[g] for g in s] for s in sets])
    n = length(used)
    n_pairs = n * (n - 1) ÷ 2
    K = length(I)
    @info "$(ann.name): $n genes, $K linked of $n_pairs pairs"

    ranks = pair_ranks(X[used, :])
    obs = precision_curve(ranks, I, J, 1:n)
    rng = MersenneTwister(SEED)
    bins = magnitude_bins(X[used, :])
    null = Matrix{Float32}(undef, K, N_PERM)
    for p in 1:N_PERM
        null[:, p] = precision_curve(ranks, I, J, shuffle_within(rng, bins))
    end

    ks = unique(round.(Int, exp10.(range(0, log10(K); length=N_CURVE_POINTS))))
    curve = DataFrame(
        tp = ks,
        precision = obs[ks],
        null_mean = [mean(@view null[k, :]) for k in ks],
        null_lo = [quantile(@view(null[k, :]), 0.025) for k in ks],
        null_hi = [quantile(@view(null[k, :]), 0.975) for k in ks],
    )
    return curve, (; n_linked=K, n_genes=n, baseline=K / n_pairs)
end

"Run every selected annotation, write each `curve.csv` and return the results by name."
function main()
    genes, X = score_matrix(read_gz(GI_PATH))
    @info "$(length(genes)) genes × $(size(X, 2)) contexts"
    results = Dict{String,Any}()
    for ann in ANNOTATIONS
        only = get(ENV, "ONLY", "")
        isempty(only) || ann.name in split(only, ',') || continue
        curve, info = run_annotation(ann, genes, X)
        dir = joinpath(OUT_DIR, ann.name)
        mkpath(dir)
        CSV.write(joinpath(dir, "curve.csv"), curve)
        println("wrote $(nrow(curve)) rows to $dir")
        results[ann.name] = (curve, info)
    end
    return results
end

const RESULTS = main()
