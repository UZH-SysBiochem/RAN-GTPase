"""
    fpr.jl — false-positive rate of the GI score among informative genes, from a permutation null in a control context.

[`informative_genes`](@ref) selects the genes with a detectable growth effect; [`null_fpr`](@ref) scores them in a
control context (where no gene interacts) as real genes and as permuted genes, giving the fraction of genes
below each Ep threshold. Both reuse the draws, trends and null models of [`prepare_gi`](@ref).
"""

using Random: MersenneTwister, randperm

"""
    informative_genes(growth, gene_annot; e_min=0.03, e_min_mut=0.06, min_mut=2) -> Set

Genes (non-control, per `gene_annot` with columns `sequence, gene_symbol, is_control`) with a detectable effect on
growth. The guide effects `e_mean` of `growth` (columns `mutant, bio_rep, sequence, e_mean`) are averaged over the guides
of a gene in each context (mutant, bio_rep); a gene is kept if its mean effect has `|e| > e_min` in WT (any bio_rep), or
`|e| > e_min_mut` in at least `min_mut` non-WT contexts, all with the same sign.
"""
function informative_genes(growth::AbstractDataFrame, gene_annot::AbstractDataFrame;
    e_min::Real=0.03, e_min_mut::Real=0.06, min_mut::Int=2)

    guide_gene = Dict(r.sequence => r.gene_symbol for r in eachrow(gene_annot) if !r.is_control)
    g = select(growth, :mutant, :bio_rep, :sequence, :e_mean)
    g.gene = [get(guide_gene, s, missing) for s in g.sequence]
    filter!(r -> !ismissing(r.gene) && isfinite(r.e_mean), g)
    g = combine(groupby(g, [:mutant, :bio_rep, :gene]), :e_mean => mean => :e_mean)
    wt_genes = Set(r.gene for r in eachrow(g) if r.mutant == "WT" && abs(r.e_mean) > e_min)
    mut = filter(r -> r.mutant != "WT" && abs(r.e_mean) > e_min_mut, g)
    mut.sign = sign.(mut.e_mean)
    n_ctx = combine(groupby(mut, [:gene, :sign]), nrow => :n)
    return union(wt_genes, Set(n_ctx.gene[n_ctx.n.>=min_mut]))
end

"""
    null_fpr(prep, gene_annot, method; informative, null_mutant="R76R", thresholds, t_min=0.03, n_repeats=50,
             n_null=2000, seed=1) -> DataFrame

False-positive rate of Ep among the `informative` genes in each bio_rep of the control context `null_mutant` of
`prep` (see [`prepare_gi`](@ref)), under the fitted null trend and sd envelope, without copy-number correction.
`fpr(t)` is the fraction of genes with `Ep < t` ("Ep") or `Ep < t` and `|T| > t_min` ("Ep & |T| > t_min").
Two gene sets are scored with `method`:
- the real informative genes (`fpr_genes`), and
- permuted genes (`fpr_perm_*`): `n_repeats` times, the guides of all informative genes in the context are shuffled
  and cut into genes of the real guide counts, so every guide is used once and gene-level structure is destroyed.
  `fpr_perm_mean` and `fpr_perm_lo`/`fpr_perm_hi` (2.5/97.5 percentiles) summarise the repeats.
Columns: `bio_rep, criterion, ep_thresh, fpr_perm_mean, fpr_perm_lo, fpr_perm_hi, fpr_genes, n_genes`.
"""
function null_fpr(prep::NamedTuple, gene_annot::AbstractDataFrame, method::GIScoreMethod; informative,
    null_mutant::AbstractString="R76R", thresholds::AbstractVector{<:Real}=10 .^ range(-3, log10(0.5); length=40),
    t_min::Real=0.03, n_repeats::Int=50, n_null::Int=2000, seed::Int=1)

    rng = MersenneTwister(seed)
    gene_guides = guide_membership(gene_annot)
    criteria = ["Ep", "Ep & |T| > $t_min"]
    fpr(ep, T, t, use_T) = mean(@. ep < t && (!use_T || abs(T) > t_min))

    parts = DataFrame[]
    for group in groupby(filter(:mutant => ==(null_mutant), prep.coords), :bio_rep)
        group_sd, _, e_prime_m, e_prime_wt, _ = _context_inputs(prep, group)
        null = GaussianSDNull(group_sd, group.Σ)
        score_rows(rows) = score_entities(method, e_prime_m, e_prime_wt, rows, null; weights=group.w, n_null, rng)

        real_rows = membership_rows(group.sequence, Dict(g => gene_guides[g] for g in informative if haskey(gene_guides, g)))
        filter!(p -> !isempty(last(p)), real_rows)
        real = score_rows(real_rows)

        genes = sort!(collect(keys(real_rows)))
        sizes = [length(real_rows[g]) for g in genes]
        pool = reduce(vcat, (real_rows[g] for g in genes))
        ends = cumsum(sizes)
        perm_rows = Dict{String,Vector{Int}}()
        for r in 1:n_repeats
            perm = randperm(rng, length(pool))
            for k in eachindex(sizes)
                perm_rows["r$(r)_g$(k)"] = pool[perm[(ends[k]-sizes[k]+1):ends[k]]]
            end
        end
        perm_scores = score_rows(perm_rows)
        perm_scores.repeat = [parse(Int, match(r"^r(\d+)_", e).captures[1]) for e in perm_scores.entity]

        for (criterion, use_T) in zip(criteria, (false, true))
            fpr_perm = [[fpr(g.Ep, g.T, t, use_T) for g in groupby(perm_scores, :repeat)] for t in thresholds]
            push!(parts, DataFrame(bio_rep=first(group.bio_rep), criterion=criterion, ep_thresh=thresholds,
                fpr_perm_mean=mean.(fpr_perm), fpr_perm_lo=quantile.(fpr_perm, 0.025), fpr_perm_hi=quantile.(fpr_perm, 0.975),
                fpr_genes=[fpr(real.Ep, real.T, t, use_T) for t in thresholds], n_genes=length(sizes)))
        end
    end
    return vcat(parts...)
end
