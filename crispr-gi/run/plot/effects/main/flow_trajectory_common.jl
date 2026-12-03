"""
    flow_trajectory_common.jl — shared helper for the `flow_trajectories` and `single_guide_trajectories` panels.

`flow_trajectory_data(; mutant, bio_rep, gene)` returns the tidy data of one 610a single-guide
flow competition (guide+ fraction vs guide- cells, `data/single_guide/610a_data.csv`);
the method is described in the paper's Methods (*Single-guide flow competition*).

The odds of the guide+ fraction m, m / (1 - m) = N+ / N-, relative to their initial value follow the normalised
abundance γ̃(x) = (1-p) 2^{e x} + p of the growth model (guide- cells play the role of the non-expressed guides).
The control drift is the mean log2 odds κ(x) of all CONTROL and BMP15 measurements of the cell line at each
timepoint (`add_control_corrected_log_odds!`), so that

    z = log2 odds - κ(x) = o + log2 γ̃(x),    no escape: p = 0.

Escape and no-escape models are fitted by least squares on z (`fit_log_odds`), with a single curve for both
replicates. The offset o is profiled out as the mean residual; only e and p are searched, within `E_BOUNDS` and `P_BOUNDS`.

Columns: mutant, bio_rep, gene, kind, model, x, y, lo, hi (missing = empty).
  - `kind = "observed"`: mean normalised odds 2^{z - o} over replicates at `x` cell doublings, with min/max `lo`/`hi`;
    o is the offset of the escape model.
  - `kind = "fit"`, `model = "escape" | "noescape"`: fitted curve 2^{o_model - o} γ̃(x) on an `x` grid, with o_model the
    offset of the model (so the no-escape curve is shifted relative to the observed points by its own offset).
  - `kind = "effect"`, `model = ...`: fitted growth effect e (log2 per doubling) in `y`;
    `kind = "p_esc"`, `model = "escape"`: fitted escape fraction p in `y`. `x` is NaN.
  - `kind = "lfc"`, `model = "lfc"`: naive log2 fold-change per doubling from the first to the last timepoint of the
    mean normalised odds, in `y`. `x` is NaN.
Only timepoints up to the first one above `X_MAX` cell doublings are used for fitting and plotting.
"""

using CSV, DataFrames, Optim, Statistics

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..")
const DATA_PATH = joinpath(ROOT, "data", "single_guide", "610a_data.csv")
const X_STEP = 0.25
const X_MAX = 20.0  # timepoints up to and including the first one above X_MAX cell doublings are used
const CONTROL_GENES = ["CONTROL", "BMP15"]
# Bounds on (e, p). Only (1-p)(2^{ex}-1) is identified for flat trajectories, so without bounds p -> 1 with
# arbitrary e (even > 0) fits them equally well.
const E_BOUNDS = (-1.0, 0.1)
const P_BOUNDS = (0.0, 0.5)
const P_STARTS = [0.01, 0.05, 0.2, 0.5]  # starting values of p

"Normalised abundance γ̃(x) of the growth model."
growth(e, p, x) = (1 - p) * exp2(e * x) + p

"""
Adds the log2 odds `log_odds` of the guide+ fraction (`frac_guide`, in percent) and the control-corrected log2 odds
`z = log_odds - κ` to `df`, where κ(x) is, per cell line (`mut_biorep`), the mean `log_odds` over all CONTROL and BMP15
measurements (guides and replicates) at the timepoint `x = cell_doublings`; analogous to the median normalisation of the screen.
"""
function add_control_corrected_log_odds!(df)
    df.log_odds = log2.(df.frac_guide ./ (100 .- df.frac_guide))
    df.z = similar(df.log_odds)
    for line in groupby(df, :mut_biorep)
        ctrl = line[in.(line.gene, Ref(CONTROL_GENES)), :]
        κ = Dict(g.cell_doublings[1] => mean(g.log_odds) for g in groupby(ctrl, :cell_doublings))
        line.z = line.log_odds .- [κ[x] for x in line.cell_doublings]
    end
    return df
end

"Offset o minimising the squared error of `z - o - log2 γ̃`: the mean residual."
profile_offset(z, e, p, x) = mean(z .- log2.(growth.(e, p, x)))

"""
Least-squares fit of the control-corrected log2 odds `z` at `x` cell doublings (pooled replicates), with o profiled out.
Returns `(e, p, o, sse)`; the no-escape model has `p = 0`.
"""
function fit_log_odds(x, z; escape::Bool)
    unpack(θ) = (clamp(θ[1], E_BOUNDS...), escape ? clamp(θ[2], P_BOUNDS...) : 0.0)
    function sse(θ)
        e, p = unpack(θ)
        return sum(abs2, z .- log2.(growth.(e, p, x)) .- profile_offset(z, e, p, x))
    end
    best = nothing
    for p0 in (escape ? P_STARTS : [0.0]), e0 in (-0.5, -0.1)
        res = optimize(sse, [e0, p0], NelderMead(), Optim.Options(iterations=20_000, g_tol=1e-12))
        (best === nothing || Optim.minimum(res) < Optim.minimum(best)) && (best = res)
    end
    e, p = unpack(Optim.minimizer(best))
    return (; e, p, o=profile_offset(z, e, p, x), sse=Optim.minimum(best))
end

"""
    flow_trajectory_data(; mutant, bio_rep, gene) -> DataFrame

Tidy observed, fitted and effect rows for one flow competition; see the file header.
"""
function flow_trajectory_data(; mutant::AbstractString, bio_rep::AbstractString, gene::AbstractString)
    df = add_control_corrected_log_odds!(CSV.read(DATA_PATH, DataFrame; types=Dict(:sequence => String)))
    df = df[(df.mutant.==mutant).&(df.bio_rep.==bio_rep).&(df.gene.==gene), :]
    df = df[df.cell_doublings.<=minimum(filter(>(X_MAX), df.cell_doublings)), :]
    x = Float64.(df.cell_doublings)
    xs = collect(0.0:X_STEP:maximum(x))
    fits = Dict(model => fit_log_odds(x, df.z; escape=model == "escape") for model in ("noescape", "escape"))
    o_ref = fits["escape"].o
    norm_odds = exp2.(df.z .- o_ref)

    rows = NamedTuple[]
    add(; kind, model="", x, y, lo=missing, hi=missing) = push!(rows, (; mutant, bio_rep, gene, kind, model, x, y, lo, hi))
    for xv in sort(unique(x))
        v = norm_odds[x.==xv]
        add(; kind="observed", x=xv, y=mean(v), lo=minimum(v), hi=maximum(v))
    end
    for model in ("noescape", "escape")
        fit = fits[model]
        for xv in xs
            add(; kind="fit", model, x=xv, y=exp2(fit.o - o_ref) * growth(fit.e, fit.p, xv))
        end
        add(; kind="effect", model, x=NaN, y=fit.e)
        model == "escape" && add(; kind="p_esc", model, x=NaN, y=fit.p)
    end
    obs_mean = [mean(norm_odds[x.==xv]) for xv in sort(unique(x))]
    xs_obs = sort(unique(x))
    add(; kind="lfc", model="lfc", x=NaN, y=log2(obs_mean[end] / obs_mean[1]) / (xs_obs[end] - xs_obs[1]))
    return DataFrame(rows)
end

"Write `data` to `out_path` and report."
function write_panel(data, out_path)
    mkpath(dirname(out_path))
    CSV.write(out_path, data)
    println("wrote $(nrow(data)) rows to $out_path")
end
