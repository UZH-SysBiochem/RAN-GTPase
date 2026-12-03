"""
    flow_screen_common.jl — shared helper for the `flow_screen_effects_*` panels.

`flow_screen_data(; model)` compares the growth effect e (log2 per doubling) of each single-guide
610a flow competition, fitted by `fit_log_odds` (`flow_trajectory_common.jl`, `model = "escape" | "noescape"`,
both replicates pooled), with the posterior mean e of the same guide (matched by `sequence`) in the
screen (`results/growth/<model>`).

Cell lines are matched by mutant and bio_rep (flow `b1` = screen bio_rep 1). WT lines are not matched
one-to-one, so WT is the mean over the flow WT lines (b3, b4) against the mean over the screen WT bio_reps.

Columns: line, gene, sequence, flow_e, screen_e.
"""

include(joinpath(@__DIR__, "flow_trajectory_common.jl"))
using CodecZlib: GzipDecompressorStream

const GROWTH_DIR = joinpath(ROOT, "results", "growth")

"""
    flow_screen_data(; model) -> DataFrame

Flow and screen growth effects per matched guide and line; see the file header.
"""
function flow_screen_data(; model::AbstractString)
    df = add_control_corrected_log_odds!(CSV.read(DATA_PATH, DataFrame; types=Dict(:sequence => String)))
    screen = CSV.read(GzipDecompressorStream(open(joinpath(GROWTH_DIR, model, "growth_results.csv.gz"))), DataFrame;
        select=[:mutant, :bio_rep, :sequence, :e_mean])

    flow = combine(groupby(df, [:mutant, :bio_rep, :gene, :sequence])) do sub
        (; flow_e=fit_log_odds(Float64.(sub.cell_doublings), sub.z; escape=model == "escape").e)
    end
    flow.bio_rep = parse.(Int, replace.(flow.bio_rep, "b" => ""))
    flow_wt = combine(groupby(filter(:mutant => ==("WT"), flow), [:gene, :sequence]), :flow_e => mean => :flow_e)
    flow_wt.mutant .= "WT"
    flow_mut = select(filter(r -> r.mutant != "WT", flow), :mutant, :gene, :sequence, :flow_e, :bio_rep)

    screen_wt = combine(groupby(filter(:mutant => ==("WT"), screen), :sequence), :e_mean => mean => :screen_e)
    screen_wt.mutant .= "WT"
    screen_mut = select(filter(r -> r.mutant != "WT" && r.bio_rep == 1, screen), :mutant, :sequence, :e_mean => :screen_e)

    result = vcat(innerjoin(flow_wt, screen_wt; on=[:mutant, :sequence]),
        innerjoin(select(flow_mut, Not(:bio_rep)), screen_mut; on=[:mutant, :sequence]))
    rename!(result, :mutant => :line)
    return select(result, :line, :gene, :sequence, :flow_e, :screen_e)
end
