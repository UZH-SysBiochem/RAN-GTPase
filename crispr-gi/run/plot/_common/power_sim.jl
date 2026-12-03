"""
    power_sim.jl — shared simulation of the power to detect guide-level effect differences Δ = e_mut − e_wt.

Included by the `power_gain` (gi/main) and `power` (gi/supplemental) panels. Guide level only, with:
- p_esc of every simulated trajectory (WT and mutant separately) is drawn from the pooled `p_esc_mean` of all
  trajectories with `e_mean < PESC_E_CUTOFF` in `results/growth/escape` (as in `effects/main/growth_recovery`);
- one absolute Δ grid (`DELTAS`, signed, same for all mean effects ē) instead of ē-specific Δmax levels.

Per repeat, each ē in `E_BARS` gets N_NULL guides with Δ = 0 and N_PER_LEVEL guides at each other allowed `DELTAS` level,
e_m = ē + Δ/2, e_wt = ē − Δ/2; Δ levels for which e_m or e_wt would leave [E_MIN_BOUND, 0] are omitted at that ē
(e.g. |Δ| ≤ 0.2 at ē = −0.1, |Δ| ≤ 0.4 at ē = −0.8). All ē strata and the controls are simulated and fitted together (one shared α).
Counts are negative-binomial with 2 technical replicates at 0 (reference, T0), 5, 10 and 20 doublings.
Methods: `escape` = `fit_growth` (default Beta(2, 14) prior), `naive_lfc_final1/2/3` = `fit_growth_naive` at
20/10/5 doublings. Per method and ē: τ = 95th percentile of |Δ̂| over Δ = 0 guides, power(Δ) = P(|Δ̂| > τ | Δ).

`simulate_power(methods)` returns a DataFrame (method, ebar, delta, power, power_se, n_repeats, tau, n_guides)
averaged over repeats. Env: N_PER_LEVEL, N_NULL, N_REPEATS, SEED.
"""

include(joinpath(@__DIR__, "..", "..", "..", "src", "CrisprGI.jl"))
using .CrisprGI
using DataFrames, CSV, Printf, Statistics
using CodecZlib: GzipDecompressorStream
using Distributions: NegativeBinomial
using Random: MersenneTwister, AbstractRNG

const POWER_ROOT = joinpath(@__DIR__, "..", "..", "..")
const DATA_PATH = joinpath(POWER_ROOT, "data", "prepared", "counts.csv.gz")
const REFERENCE_PATH = joinpath(POWER_ROOT, "data", "prepared", "reference_counts.csv.gz")
const TYPE_ANNOT_PATH = joinpath(POWER_ROOT, "data", "annotation", "essentiality_type_annotation.csv")
const ESCAPE_RESULTS_PATH = joinpath(POWER_ROOT, "results", "growth", "escape", "growth_results.csv.gz")

const N_PER_LEVEL = parse(Int, get(ENV, "N_PER_LEVEL", "100")) # guides per ē and non-null Δ level
const N_NULL = parse(Int, get(ENV, "N_NULL", "1000"))          # Δ = 0 guides per ē
const N_REPEATS = parse(Int, get(ENV, "N_REPEATS", "20"))
const SEED = parse(Int, get(ENV, "SEED", "1"))
const N_CONTROLS = 1000
const E_BARS = [-0.1, -0.2, -0.5, -0.8]
const E_MIN_BOUND = -1.0
const DELTAS = round.(collect(-0.5:0.1:0.5); digits=2) # includes the null Δ = 0
const PESC_E_CUTOFF = -0.1
const ALPHA_SIM = 40.0
const PRIOR = (2.0, 14.0)
const TP_TO_X = Dict(-1 => 0.0, 4 => 5.0, 7 => 10.0, 11 => 20.0)
const LFC_RANK = Dict("naive_lfc_final1" => 1, "naive_lfc_final2" => 2, "naive_lfc_final3" => 3)

# Reference added as the x = 0 timepoint (-1): it provides the `o` pool and the simulated T0 design.
real = append_reference_timepoint(load_counts(DATA_PATH), load_reference_counts(REFERENCE_PATH))
control_real = load_control_sequences(TYPE_ANNOT_PATH)
compute_kappa!(real, control_real)
wt1 = filter(r -> r.mutant == "WT" && r.bio_rep == 1 && haskey(TP_TO_X, r.timepoint), real)
design = sort(unique(select(wt1, [:replicate, :timepoint, :kappa])), [:replicate, :timepoint])
design.x = [TP_TO_X[t] for t in design.timepoint]

t0 = filter(:cell_doublings => ==(0.0), wt1)
t0.z = log2.(t0.count .+ 1) .- t0.kappa
const O_POOL = combine(groupby(t0, :sequence), :z => mean => :z).z

escape_res = CSV.read(GzipDecompressorStream(open(ESCAPE_RESULTS_PATH)), DataFrame; select=[:e_mean, :p_esc_mean])
const PESC_POOL = filter(:e_mean => <(PESC_E_CUTOFF), escape_res).p_esc_mean
println("p_esc pool: $(length(PESC_POOL)) trajectories with e_mean < $PESC_E_CUTOFF, ",
        @sprintf("mean %.3f, median %.3f", mean(PESC_POOL), median(PESC_POOL)))

"Simulated counts (contexts WT and MUT, bio_rep 1); the T0 counts are shared by a guide's two contexts."
function simulate_df(sequences, e_wt, e_m, rng::AbstractRNG)
    n = length(sequences)
    o = rand(rng, O_POOL, n)
    nb(λ) = rand(rng, NegativeBinomial(ALPHA_SIM, ALPHA_SIM / (ALPHA_SIM + λ)))
    rows = NamedTuple[]
    for i in 1:n
        t0_counts = Dict{Int,Int}()
        for d in eachrow(design)
            d.x == 0.0 && (t0_counts[d.replicate] = nb(exp2(o[i] + d.kappa)))
        end
        for (ctx, e) in (("WT", e_wt[i]), ("MUT", e_m[i]))
            p = rand(rng, PESC_POOL)
            for d in eachrow(design)
                c = d.x == 0.0 ? t0_counts[d.replicate] :
                    nb(exp2(o[i] + d.kappa) * ((1 - p) * exp2(e * d.x) + p))
                push!(rows, (; mutant=ctx, sequence=sequences[i], bio_rep=1, replicate=d.replicate,
                    timepoint=d.timepoint, count=c, cell_doublings=d.x))
            end
        end
    end
    return DataFrame(rows)
end

"Signed Δ̂ per guide: ê_m − ê_wt."
function delta_hat(results::AbstractDataFrame)
    wt = select(filter(:mutant => ==("WT"), results), :sequence, :e_mean => :e_wt)
    m = select(filter(:mutant => ==("MUT"), results), :sequence, :e_mean => :e_m)
    d = innerjoin(wt, m; on=:sequence)
    return DataFrame(sequence=d.sequence, delta_hat=d.e_m .- d.e_wt)
end

"Δ levels for which both e_m and e_wt stay within [E_MIN_BOUND, 0] at mean effect ebar."
valid_deltas(ebar) = filter(d -> E_MIN_BOUND - 1e-9 <= ebar - abs(d) / 2 && ebar + abs(d) / 2 <= 1e-9, DELTAS)

draw_deltas(ebar) = vcat(zeros(N_NULL), repeat(filter(!=(0.0), valid_deltas(ebar)), inner=N_PER_LEVEL))

"""
    run_round(rep, methods) -> DataFrame

Simulate and fit one repeat; per method, ē and Δ level, return the power at the
Δ = 0 95th-percentile threshold τ (columns repeat, method, ebar, delta, power, tau, n).
"""
function run_round(rep::Int, methods)
    rng = MersenneTwister(SEED * 1_000_003 + rep * 101)
    strata = map(enumerate(E_BARS)) do (ei, ebar)
        delta = draw_deltas(ebar)
        (; ebar, delta, seqs=["G$(rep)x$(ei)x$i" for i in eachindex(delta)])
    end
    ctrl = ["CTRL$i" for i in 1:N_CONTROLS]
    all_seqs = vcat([s.seqs for s in strata]..., ctrl)
    e_wt = vcat([s.ebar .- s.delta ./ 2 for s in strata]..., zeros(N_CONTROLS))
    e_m = vcat([s.ebar .+ s.delta ./ 2 for s in strata]..., zeros(N_CONTROLS))
    df, reference = split_reference_timepoint(simulate_df(all_seqs, e_wt, e_m, rng))
    cs = Set(ctrl)

    est = Dict{String,DataFrame}()
    for m in methods
        est[m] = m == "escape" ?
            delta_hat(fit_growth(df, reference, cs; p_esc_prior=(mm, b) -> PRIOR, seed=SEED + rep)) :
            delta_hat(fit_growth_naive(df, reference, cs; final_rank=LFC_RANK[m]))
    end

    rows = NamedTuple[]
    for s in strata
        joined = DataFrame(sequence=s.seqs, delta=s.delta)
        for m in methods
            joined = innerjoin(joined, rename(est[m], :delta_hat => Symbol(m)); on=:sequence)
        end
        for m in methods
            filter!(r -> isfinite(r[Symbol(m)]), joined)
        end
        for m in methods
            score = abs.(joined[!, Symbol(m)])
            τ = quantile(score[joined.delta .== 0.0], 0.95)
            for d in valid_deltas(s.ebar)
                sel = joined.delta .== d
                push!(rows, (; repeat=rep, method=m, ebar=s.ebar, delta=d, power=mean(score[sel] .> τ),
                    tau=τ, n=count(sel)))
            end
        end
    end
    return DataFrame(rows)
end

"Run `N_REPEATS` rounds and average power over repeats (see the file header)."
function simulate_power(methods)
    parts = DataFrame[]
    for rep in 1:N_REPEATS
        t = @elapsed push!(parts, run_round(rep, methods))
        @printf("repeat %d/%d: %.1fs\n", rep, N_REPEATS, t)
    end
    return combine(groupby(reduce(vcat, parts), [:method, :ebar, :delta]),
        :power => mean => :power, :power => (p -> std(p) / sqrt(length(p))) => :power_se,
        :power => length => :n_repeats, :tau => mean => :tau, :n => mean => :n_guides)
end
