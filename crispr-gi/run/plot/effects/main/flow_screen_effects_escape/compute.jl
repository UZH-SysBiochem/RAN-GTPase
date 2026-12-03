"""
    compute.jl — flow_screen_effects_escape data: growth effect e of each 610a single-guide
flow competition (escape model, least squares on the control-corrected log odds) vs the escape-model effect of the
same guide in the screen, per cell line (WT: mean over WT lines).

Writes `plot/effects/main/flow_screen_effects_escape/data.csv`; columns and matching are described in
`../flow_screen_common.jl`.
"""

include(joinpath(@__DIR__, "..", "flow_screen_common.jl"))

const OUT_PATH = joinpath(ROOT, "plot", "effects", "main", "flow_screen_effects_escape", "data.csv")

result = flow_screen_data(; model="escape")
write_panel(result, OUT_PATH)
