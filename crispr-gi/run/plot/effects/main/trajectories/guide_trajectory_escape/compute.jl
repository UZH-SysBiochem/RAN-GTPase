"""
    compute.jl — guide_trajectory_escape data: trajectory of guide TTCCCGCGCCTCCAAAACCT
in N122A, bio_rep 1: escape-model effect -0.41, `p_esc` ~ 0.23 (plateau). Chosen among escaping
guides whose observed means (incl. the reference point) lie closest to the escape-model curve.

Writes `plot/effects/main/trajectories/guide_trajectory_escape/data.csv`; columns and scale are described in
`../guide_trajectory_common.jl`.
"""

include(joinpath(@__DIR__, "..", "guide_trajectory_common.jl"))

const OUT_PATH = joinpath(ROOT, "plot", "effects", "main", "trajectories", "guide_trajectory_escape", "data.csv")
const MUTANT = "N122A"
const BIO_REP = 1
const SEQUENCE = "TTCCCGCGCCTCCAAAACCT"

result = guide_trajectory_data(; mutant=MUTANT, bio_rep=BIO_REP, sequence=SEQUENCE)
write_panel(result, OUT_PATH)
