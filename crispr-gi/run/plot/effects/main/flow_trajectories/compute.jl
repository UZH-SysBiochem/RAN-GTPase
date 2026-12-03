"""
    compute.jl — flow_trajectories data: 610a guide+ fraction of the V188M low-effect guide TUBB4B (b1) and of
the single VCP guide in V188M and N122A (b1), with escape and no-escape models fitted by least squares on the control-corrected log odds.

Writes `plot/effects/main/flow_trajectories/data.csv`; columns and model are described in
`../flow_trajectory_common.jl`.
"""

include(joinpath(@__DIR__, "..", "flow_trajectory_common.jl"))

const OUT_PATH = joinpath(ROOT, "plot", "effects", "main", "flow_trajectories", "data.csv")

result = vcat(
    flow_trajectory_data(; mutant="V188M", bio_rep="b1", gene="TUBB4B"),
    flow_trajectory_data(; mutant="V188M", bio_rep="b1", gene="VCP"),
    flow_trajectory_data(; mutant="N122A", bio_rep="b1", gene="VCP"),
)
write_panel(result, OUT_PATH)
