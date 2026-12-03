"""
    compute.jl — guide_effect_control data: posterior of the growth effect of a silent control guide in WT, bio_rep 1.

The guide is the one of `guide_trajectory_control` (see there for the selection criteria).
Writes `plot/effects/main/trajectories/guide_effect_control/data.csv`; columns and scale are described in
`../guide_trajectory_common.jl`.
"""

include(joinpath(@__DIR__, "..", "guide_trajectory_common.jl"))

const OUT_PATH = joinpath(ROOT, "plot", "effects", "main", "trajectories", "guide_effect_control", "data.csv")
const MUTANT = "WT"
const BIO_REP = 1
const SEQUENCE = "CTTTGCTCTAAGTAGACCTG"

result = guide_effect_data(; mutant=MUTANT, bio_rep=BIO_REP, sequence=SEQUENCE, gene="silent")
write_panel(result, OUT_PATH)
