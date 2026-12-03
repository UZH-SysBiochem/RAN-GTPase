"""
    compute.jl — varying_pesc_trajectories data: ~25 Y155A (bio_rep 1) guides with large growth effects
under the escape model (e < E_MAX) whose posterior-mean `p_esc` spans the observed range as evenly as possible
(one guide per target `p_esc` on an evenly spaced grid; among well-determined fits, `p_esc_std < STD_MAX`, the
closest-in-`p_esc` guide with the strongest effect), plus `N_HIGH` guides with `p_esc > P_HIGH` chosen the same way
under the looser cap `STD_MAX_HIGH`. Used to pick guides for an overlaid plateau-height panel.

Counts are normalised as count / (median control count * 2^o_mean), with o the fitted escape-model offset, so the
escape curve `(1 - p) * 2^(e x) + p` starts at 1 and plateaus at `p_esc`. Observed values (`kind = "observed"`, as in
`../trajectories/guide_trajectory_common.jl`) are divided by `2^o_mean`; `kind = "ppc"` (`model = "escape"`) holds the median `y`,
95% band `lo`/`hi` and 50% band `lo50`/`hi50` of `2^(o - o_mean) * ((1 - p) * 2^(e x) + p)` over the posterior draws
(`o_mean` a constant, so the uncertainty of `o` is kept).

Writes `plot/effects/main/varying_pesc_trajectories/data.csv` with columns mutant, bio_rep, sequence, gene,
kind, model, x, y, lo, hi, lo50, hi50, `p_esc` and `e_mean` (escape-model posterior means), `o_mean` and `rank`
(guides ordered by increasing `p_esc`).
"""

include(joinpath(@__DIR__, "..", "trajectories", "guide_trajectory_common.jl"))

const OUT_PATH = joinpath(ROOT, "plot", "effects", "main", "varying_pesc_trajectories", "data.csv")
const MUTANT = "Y155A"
const BIO_REP = 1
const E_MAX = -0.4
const STD_MAX = 0.03
const N_GUIDES = 20
# Extra guides above the range reachable with STD_MAX: looser cap, since high-p_esc fits are less sharply determined.
const P_HIGH = 0.19
const STD_MAX_HIGH = 0.05
const N_HIGH = 5

all_res = filter(r -> r.mutant == MUTANT && r.bio_rep == BIO_REP && r.e_mean < E_MAX, load_results("escape"))

"Rows of `pool` closest to `n` evenly spaced `p_esc` targets between `lo` and `hi` (stronger effects preferred)."
function pick_by_pesc(pool, lo, hi, n)
    chosen = Int[]
    for t in range(lo, hi; length=n)
        cost = [i in chosen ? Inf : abs(pool.p_esc_mean[i] - t) + 0.02 * pool.e_mean[i] for i in 1:nrow(pool)]
        push!(chosen, argmin(cost))
    end
    return pool[chosen, :]
end

base = filter(:p_esc_std => <(STD_MAX), all_res)
high = filter(r -> r.p_esc_std < STD_MAX_HIGH && r.p_esc_mean > P_HIGH, all_res)
sel = vcat(pick_by_pesc(base, minimum(base.p_esc_mean), maximum(base.p_esc_mean), N_GUIDES),
    pick_by_pesc(high, P_HIGH + 0.02, maximum(high.p_esc_mean), N_HIGH))
sel = unique(sel, :sequence)
sort!(sel, :p_esc_mean)

"Observed and escape-model posterior predictive rows for the selected guide `r`, normalised by `2^o_mean` (see the file header)."
function normalised_trajectory(r)
    (; traj, obs, xs_obs, z_ref, z0) = load_guide(MUTANT, BIO_REP, r.sequence)
    scale = exp2(-r.o_mean)
    key = (; mutant=MUTANT, bio_rep=BIO_REP, sequence=r.sequence, gene=target_gene(r.sequence))
    rows = NamedTuple[]
    add(; kind, model="", x, y, lo=missing, hi=missing, lo50=missing, hi50=missing) =
        push!(rows, (; key..., kind, model, x, y, lo, hi, lo50, hi50, p_esc=r.p_esc_mean, e_mean=r.e_mean, o_mean=r.o_mean))
    add(; kind="observed", x=0.0, y=z0 * scale, lo=minimum(z_ref) * scale, hi=maximum(z_ref) * scale)
    for o in eachrow(obs)
        add(; kind="observed", x=o.x, y=o.mean * scale, lo=o.lo * scale, hi=o.hi * scale)
    end
    o, e, p = posterior_draws(traj, r; rng=MersenneTwister(SEED))
    for x in sort(unique(vcat(collect(0.0:X_STEP:xs_obs[end]), xs_obs)))
        q = quantile(exp2.(o .- r.o_mean) .* ((1 .- p) .* exp2.(e .* x) .+ p), [0.025, 0.25, 0.5, 0.75, 0.975])
        add(; kind="ppc", model="escape", x, y=q[3], lo=q[1], hi=q[5], lo50=q[2], hi50=q[4])
    end
    return DataFrame(rows)
end

parts = DataFrame[]
for (rank, r) in enumerate(eachrow(sel))
    d = normalised_trajectory(r)
    d.rank .= rank
    push!(parts, d)
    println("$rank $(r.sequence) p_esc=$(round(r.p_esc_mean; digits=3)) e=$(round(r.e_mean; digits=2)) o=$(round(r.o_mean; digits=2))")
end
write_panel(reduce(vcat, parts), OUT_PATH)
