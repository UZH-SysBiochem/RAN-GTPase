using Test, DataFrames, Random, Statistics
using Distributions: NegativeBinomial
using CrisprGI

@testset "gi scoring" begin

rng = MersenneTwister(1)

# Synthetic screen: 200 genes x 3 guides + 60 control guides, 2 mutants x 1 biorep.
n_genes, n_per = 200, 3
seqs = String[]
gene_of = Dict{String,String}()
for g in 1:n_genes, k in 1:n_per
    s = "g$(g)_$(k)"
    push!(seqs, s)
    gene_of[s] = "GENE$g"
end
ctrls = ["c$i" for i in 1:60]
append!(seqs, ctrls)

rows = DataFrame(sequence=String[], mutant=String[], bio_rep=Int[], e_mean=Float64[], e_std=Float64[])
base = Dict(s => -abs(randn(rng)) * 0.3 for s in seqs)
for s in seqs, m in ["WT", "MUT"], b in 1:2
    m == "MUT" && b == 2 && continue
    # GENE1..GENE5 interact in MUT
    hit = m == "MUT" && haskey(gene_of, s) && gene_of[s] in ["GENE$i" for i in 1:5]
    e = base[s] + 0.05 * randn(rng) + (hit ? 0.5 : 0.0)
    push!(rows, (s, m, b, e, 0.03))
end

coords = ma_coords(rows; wt_bio_reps=[1, 2])
@test all(isfinite, coords.Σ)
@test nrow(coords) == length(seqs) * 3

# exclude_low_ess_guides: a guide must be dropped from every context if its
# ESS is low in any one context, even if it is fine everywhere else.
ess_rows = copy(rows)
ess_rows.ess = fill(200.0, nrow(ess_rows))
low_seq, ok_seq = seqs[1], seqs[2]
ess_rows.ess[(ess_rows.sequence.==low_seq).&(ess_rows.mutant.=="MUT")] .= 5.0
kept, excluded = exclude_low_ess_guides(ess_rows; cutoff=20.0)
@test excluded.sequence == [low_seq]
@test low_seq ∉ kept.sequence
@test ok_seq in kept.sequence
@test nrow(kept) == nrow(ess_rows) - count(==(low_seq), ess_rows.sequence)

# exclude_low_ess_rows: only the individual low-ess row(s) are dropped, the
# same guide's other (fine) contexts are kept.
row_kept, row_excluded = exclude_low_ess_rows(ess_rows; cutoff=20.0)
@test nrow(row_excluded) == count((ess_rows.sequence.==low_seq) .& (ess_rows.mutant.=="MUT"))
@test low_seq in row_kept.sequence
@test all(>=(20.0), row_kept.ess)
@test all(<(20.0), row_excluded.ess)

group = filter([:mutant, :bio_rep] => (m, b) -> m == "MUT" && b == 1, coords)

gene_guides = Dict{String,Vector{String}}()
for (s, g) in gene_of
    push!(get!(gene_guides, g, String[]), s)
end
control_rows = [i for (i, s) in enumerate(group.sequence) if startswith(s, "c")]
gene_rows = membership_rows(group.sequence, gene_guides)

# bayes_pvalue: crossing estimator sanity
@test bayes_pvalue([0.0], [-1.0, 1.0, 2.0]) == 1.0
@test bayes_pvalue([10.0], [-1.0, 1.0, 2.0]) == 0.0
@test bayes_pvalue([1.5], [-1.0, 1.0, 2.0]) ≈ 1 / 3

# ── Continuous spline null trend + normalised residuals ─────────────

# lambda=0 must exactly interpolate the bin medians at their own nodes.
strend = fit_null_trend_spline(group.Σ, group.Δ; n_bins=8, lambda=0.0)
@test strend.g ≈ strend(strend.x) atol = 1e-8
@test all(isfinite, strend.level)
# basis domain spans all of Σ, so every guide's own Σ is evaluated in-domain.
@test isfinite(strend(minimum(group.Σ)))
@test isfinite(strend(maximum(group.Σ)))

strend = fit_null_trend_spline(group.Σ, group.Δ; n_bins=8, lambda=1.0)
sd = normalise_residuals(strend, group.Δ)
@test length(sd) == nrow(group)
@test abs(median(filter(isfinite, sd))) < 0.5

# SDNullModel: recovers a known Σ-dependent SD from synthetic pairs.
let rng_sd = MersenneTwister(5), n = 6000
    seqs = ["g$i" for i in 1:n]
    e0 = -rand(rng_sd, n)
    true_sd(Σ) = 0.02 + 0.1 * abs(Σ)
    rows_sd = DataFrame(sequence=String[], mutant=String[], bio_rep=Int[], e_mean=Float64[])
    for (m, b) in ("WT" => 1, "WT" => 2, "R76R" => 1)
        for i in 1:n
            push!(rows_sd, (seqs[i], m, b, e0[i] + 0.05 * randn(rng_sd)))
        end
    end
    model = fit_pair_sd_null(rows_sd; wt_bio_reps=[1, 2], n_bins=10, min_bin_n=30, n_bsplines=8)
    @test model isa SDNullModel
    @test all(model([-0.8, -0.4, -0.1]) .> 0)
    @test model(-100.0) == model(model.xl) # clamped, no extrapolation
end

# null_pvalue(ResidualScore): analytic Gaussian p-value matches a Monte-Carlo null.
let rng_p = MersenneTwister(7)
    gn = GaussianSDNull(fill(-0.5, 4), fill(0.1, 4))
    s = 0.1 / 2 # weights uniform: sqrt(4 * 0.1^2) / 4
    @test null_pvalue(ResidualScore(), gn, 1:4, nothing, [s], rng_p) ≈ CrisprGI.erfc(1 / sqrt(2)) atol = 1e-12
    p_mc = null_pvalue(PolarScore(), gn, collect(1:4), nothing, [0.0], rng_p; n_null=200)
    @test 0.0 <= p_mc <= 1.0

    # Analytic vs Monte-Carlo (simulated δ → score → bayes_pvalue) with unequal σ and weights.
    σv, wv = [0.05, 0.1, 0.2, 0.08], [1.0, 2.0, 0.5, 1.5]
    gn2 = GaussianSDNull(fill(-0.5, 4), σv)
    T_draws = 0.08 .+ 0.03 .* randn(rng_p, 50)
    p_analytic = null_pvalue(ResidualScore(), gn2, 1:4, wv, T_draws, rng_p)
    null_scores = map(1:200_000) do _
        δ = σv .* randn(rng_p, 4)
        score(ResidualScore(), (gn2.Σ .+ δ) ./ 2, (gn2.Σ .- δ) ./ 2, wv)
    end
    @test p_analytic ≈ bayes_pvalue(T_draws, null_scores) atol = 5e-3
end

# ── Generic GIScoreMethod interface (pluggable GI score formulas) ───

# Small hand-built particle cloud/row_index so the expected column-mean is
# known analytically: mean(WT) = mean(0.5, -0.5) = 0.0, trend level = 0.0,
# so e_m ≈ 2.0, ē_wt ≈ 0.0, Σ ≈ 2.0, δ ≈ 2.0.
n_small = 20
seqs_small = ["s$i" for i in 1:n_small]
K = 300
mut_rows = 1:n_small
wt1_rows = (n_small+1):(2n_small)
wt2_rows = (2n_small+1):(3n_small)
e_cloud_test = Matrix{Float64}(undef, 3n_small, K)
e_cloud_test[collect(mut_rows), :] .= 2.0 .+ 0.01 .* randn(rng, n_small, K)
e_cloud_test[collect(wt1_rows), :] .= 0.5 .+ 0.01 .* randn(rng, n_small, K)
e_cloud_test[collect(wt2_rows), :] .= -0.5 .+ 0.01 .* randn(rng, n_small, K)
row_index_full = Dict{Tuple{String,Int,String},Int}()
for (i, s) in enumerate(seqs_small)
    row_index_full[("MUT", 1, s)] = mut_rows[i]
    row_index_full[("WT", 1, s)] = wt1_rows[i]
    row_index_full[("WT", 2, s)] = wt2_rows[i]
end
trend0 = fit_null_trend_spline(collect(range(0.0, 4.0; length=n_small)), zeros(n_small); n_bins=8, lambda=0.0, min_n=1)

em_pair, ewt_pair = detrended_pair_draws(trend0, e_cloud_test, row_index_full, seqs_small, "MUT", 1, [1, 2])
@test size(em_pair) == (n_small, K)
@test size(ewt_pair) == (n_small, K)
@test std(em_pair[1, :] .- ewt_pair[1, :]) > 0 # draws differ column to column (broadcast-fusion trap)
@test isapprox(mean(em_pair[1, :]), 2.0; atol=0.05)
@test isapprox(mean(ewt_pair[1, :]), 0.0; atol=0.05)
# sum/difference identity, checked directly against the formula's definition
# (Σ untouched, only the difference is detrended):
e_draws_check, wt_draws_check = CrisprGI._e_wt_draws(e_cloud_test, row_index_full, seqs_small, "MUT", 1, [1, 2])
@test (em_pair .+ ewt_pair) ≈ e_draws_check .+ wt_draws_check
@test (em_pair .- ewt_pair) ≈ normalise_residuals(trend0, e_draws_check .- wt_draws_check)
Σ_pair = em_pair .+ ewt_pair
δ_pair = em_pair .- ewt_pair
r2_expected, θ_expected = Σ_pair .^ 2 .+ δ_pair .^ 2, atan.(.-δ_pair, .-Σ_pair)
@test isapprox(mean(r2_expected[1, :]), 8.0; atol=0.1)
@test isapprox(mean(θ_expected[1, :]), -3π / 4; atol=0.05)

# regression: a guide missing one wt_bio_rep (e.g. that WT trajectory's own
# fit was filtered out upstream) must still work, averaging over whichever
# bio_reps are present — mirrors ma_coords's tolerance for a missing rep.
delete!(row_index_full, ("WT", 2, seqs_small[1]))
em_missing, ewt_missing = detrended_pair_draws(trend0, e_cloud_test, row_index_full, seqs_small, "MUT", 1, [1, 2])
@test size(em_missing) == (n_small, K)
# guide 1 now only has wt1 (mean 0.5) as its reference, so E[δ] ≈ 2.0 - 0.5 = 1.5
@test isapprox(mean(em_missing[1, :] .- ewt_missing[1, :]), 1.5; atol=0.05)
# every other guide still averages both wt reps as before (≈2.0)
@test isapprox(mean(em_missing[2, :] .- ewt_missing[2, :]), 2.0; atol=0.05)
# a guide missing every wt_bio_rep must raise an error rather than return wrong values
delete!(row_index_full, ("WT", 1, seqs_small[1]))
@test_throws KeyError detrended_pair_draws(trend0, e_cloud_test, row_index_full, seqs_small, "MUT", 1, [1, 2])

# score(): concrete methods reproduce their hand-written formulas exactly.
@test score(ResidualScore(), [1.0, 2.0, 3.0], [0.0, 0.0, 0.0]) ≈ 2.0
@test score(ResidualScore(), [1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [1.0, 1.0, 2.0]) ≈ (1 * 1 + 1 * 2 + 2 * 3) / 4
em1, ewt1 = [1.0, -0.5], [0.0, 0.5]
Σ1, δ1 = em1 .+ ewt1, em1 .- ewt1
@test score(PolarScore(), em1, ewt1) ≈ -sum((Σ1 .^ 2 .+ δ1 .^ 2) .* atan.(.-δ1, .-Σ1))

# PCAScore: points exactly on the (negative) diagonal (δ=0, Σ<0, the
# typical real-data regime) fit θ=0.
@test score(PCAScore(), [-1.0, -2.0, -3.0], [-1.0, -2.0, -3.0]) ≈ 0.0 atol = 1e-12
# a single point (Σ,δ)=(-1,1) and its mirror (Σ,δ)=(-1,-1) sit 45° to
# either side of the negative diagonal, with opposite-signed scores.
@test score(PCAScore(), [0.0], [-1.0]) ≈ π / 4
@test score(PCAScore(), [-1.0], [0.0]) ≈ -π / 4

# score_entities(method::GIScoreMethod, ...): end-to-end on the 200-gene
# screen, for each score method.
K3 = 400
e_cloud_group = Matrix{Float64}(undef, nrow(rows), K3)
row_index_group = Dict{Tuple{String,Int,String},Int}()
for (i, r) in enumerate(eachrow(rows))
    e_cloud_group[i, :] .= r.e_mean .+ r.e_std .* randn(rng, K3)
    row_index_group[(r.mutant, r.bio_rep, r.sequence)] = i
end
em_g, ewt_g = detrended_pair_draws(strend, e_cloud_group, row_index_group, group.sequence, "MUT", 1, [1, 2])
pair_null = GaussianSDNull(float.(group.Σ), fill(std(sd[control_rows]), nrow(group)))

for method in (ResidualScore(), PolarScore(), PCAScore())
    pscores = score_entities(method, em_g, ewt_g, gene_rows, pair_null; n_null=500, rng=rng)
    @test nrow(pscores) == n_genes
    @test all(0 .<= pscores.Ep .<= 1)
    phits = filter(:entity => in(["GENE$i" for i in 1:5]), pscores)
    @test mean(phits.Ep .< 0.05) >= 0.6 # most planted hits recovered as significant
end

# EntityType/score_entity_types: thin wrapper looping score_entities over a
# list of entity types must reproduce the direct call exactly (same rng
# state consumed identically), and be keyed by entity type name.
gene_type = EntityType(:gene, gene_rows, pair_null)
rng_direct = MersenneTwister(99)
rng_wrapped = MersenneTwister(99)
direct = score_entities(ResidualScore(), em_g, ewt_g, gene_rows, pair_null; n_null=500, rng=rng_direct)
wrapped = score_entity_types(ResidualScore(), em_g, ewt_g, [gene_type]; n_null=500, rng=rng_wrapped)
@test Set(keys(wrapped)) == Set([:gene])
@test wrapped[:gene] == direct

# ── score_gi: full pipeline from raw counts through fit_growth to GI
#    gene scores, as called by run/gi/score.jl. ──

@testset "score_gi (synthetic end-to-end)" begin
    # 15 genes x 3 guides (first 5 = "hit" genes with an extra depletion
    # effect specific to MUT) + 2 control guides; WT and R76R share the
    # same per-guide baseline effect (both null-like references), MUT adds
    # the hit effect on top for hit genes only.
    n_hit_genes, n_other_genes, n_per_gene = 5, 10, 3
    gene_ids = 1:(n_hit_genes+n_other_genes)
    kappa0, α_true, p_esc = log2(400.0), 65.0, 0.05
    xs = [0.0, 5.0, 10.0, 15.0]
    HIT_EFFECT = -0.4

    sim_rng = MersenneTwister(5)
    base_effect = Dict(g => -0.15 - 0.1 * rand(sim_rng) for g in gene_ids)

    rows = NamedTuple[]
    draw(λ) = rand(sim_rng, NegativeBinomial(α_true, α_true / (α_true + λ)))
    for seq in ("CONTROL1", "CONTROL2"), mutant in ("WT", "R76R", "MUT"), (tp, x) in enumerate(xs), rep in 1:2
        push!(rows, (; mutant, sequence=seq, bio_rep=1, replicate=rep,
            timepoint=(x == 0.0 ? -1 : tp), cell_doublings=x, count=draw(exp2(kappa0))))
    end
    for g in gene_ids, k in 1:n_per_gene, mutant in ("WT", "R76R", "MUT"), (tp, x) in enumerate(xs), rep in 1:2
        e = base_effect[g] + (mutant == "MUT" && g <= n_hit_genes ? HIT_EFFECT : 0.0)
        gfrac = (1 - p_esc) * exp2(e * x) + p_esc
        push!(rows, (; mutant, sequence="G$(g)_$(k)", bio_rep=1, replicate=rep,
            timepoint=(x == 0.0 ? -1 : tp), cell_doublings=x, count=draw(exp2(kappa0) * gfrac)))
    end
    df, reference = split_reference_timepoint(DataFrame(rows))
    control_sequences = Set(["CONTROL1", "CONTROL2"])

    raw_results = fit_growth(df, reference, control_sequences;
        p_esc_prior=(mutant, bio_rep) -> (2.0, 14.0), n_particles=200,
        cut_low_t0=10.0, cut_high_all=1.0e6, offtarget_sequences=Set{String}())
    raw_results.ess .= max.(raw_results.ess, 100.0) # ensure nothing trips ess_cutoff in this small fixture

    gene_annot = DataFrame(
        sequence=vcat(["G$(g)_$(k)" for g in gene_ids for k in 1:n_per_gene]),
        gene_symbol=vcat(["GENE$g" for g in gene_ids for _ in 1:n_per_gene]),
        is_control=false,
    )

    for method in (ResidualScore(), PolarScore(), PCAScore())
        out = score_gi(df, reference, control_sequences, raw_results, gene_annot, method;
            n_particles=200, n_mc=200, n_null=300, n_trend_bins=4, sd_n_bins=4, sd_min_bin_n=3,
            cut_low_t0=10.0, cut_high_all=1.0e6, offtarget_sequences=Set{String}(), ess_cutoff=0.0, null_mutant="R76R")

        @test Set(out.gene_scores.mutant) == Set(["R76R", "MUT"])
        @test nrow(out.gene_scores) == 2 * (n_hit_genes + n_other_genes)
        @test all(0 .<= out.gene_scores.Ep .<= 1)

        mut_scores = filter(:mutant => ==("MUT"), out.gene_scores)
        hits = filter(:gene => in(["GENE$g" for g in 1:n_hit_genes]), mut_scores)
        rest = filter(:gene => !in(["GENE$g" for g in 1:n_hit_genes]), mut_scores)
        @test mean(hits.Ep .< 0.05) > 0.6 # planted hit genes recovered as significant
        @test median(rest.Ep) > median(hits.Ep) # 1/3 of guides are hits here and bias the MUT trend, so only a ranking check

        @test nrow(out.guide_residuals) == nrow(unique(filter(:mutant => !=("WT"), df)[:, [:mutant, :sequence]]))
        @test isempty(out.low_ess) # ess_cutoff=0.0 above
        @test Set(out.trend_bins.mutant) == Set(["R76R", "MUT"])
        @test all(>(0), out.trend_bins.n)
        @test Set(out.trend_curve.mutant) == Set(["R76R", "MUT"])
        @test all(isfinite, out.trend_curve.Δ)
    end

    # context_null: with identical priors everywhere nothing is refit, so the result equals the global null;
    # a different MUT prior changes only MUT's null (R76R keeps the original-prior null).
    kw = (; n_particles=200, n_mc=200, n_null=300, n_trend_bins=4, sd_n_bins=4, sd_min_bin_n=3,
        cut_low_t0=10.0, cut_high_all=1.0e6, offtarget_sequences=Set{String}(), ess_cutoff=0.0, null_mutant="R76R")
    base = score_gi(df, reference, control_sequences, raw_results, gene_annot, ResidualScore(); kw..., context_null=false)
    same = score_gi(df, reference, control_sequences, raw_results, gene_annot, ResidualScore(); kw..., context_null=true)
    @test same.gene_scores == base.gene_scores
    @test same.guide_residuals.null_sd == base.guide_residuals.null_sd

    raw_mixed = copy(raw_results)
    is_mut = raw_mixed.mutant .== "MUT"
    raw_mixed.a_p[is_mut] .= 2.0
    raw_mixed.b_p[is_mut] .= 2.0
    base_m = score_gi(df, reference, control_sequences, raw_mixed, gene_annot, ResidualScore(); kw..., context_null=false)
    ctx_m = score_gi(df, reference, control_sequences, raw_mixed, gene_annot, ResidualScore(); kw..., context_null=true)
    sd_of(out, m) = sort(filter(:mutant => ==(m), out.guide_residuals), :sequence).null_sd
    @test sd_of(ctx_m, "R76R") == sd_of(base_m, "R76R")
    @test sd_of(ctx_m, "MUT") != sd_of(base_m, "MUT")
    @test all(isfinite, ctx_m.guide_residuals.null_sd)
    @test Set(ctx_m.sd_bins.mutant) == Set(["R76R", "MUT"])
end


end
