"""
    compute.jl — guide_effect_noescape data: posterior of the growth effect of guide GCGCGAAGAAGTCGGTGACG
in T32S, bio_rep 1, which shows no escape: escape-model effect -0.49, `p_esc` ~ 0.006, and a
no-escape fit close to the escape fit. Picked among bio_rep 1 trajectories with ESS >= 150, |o| < 0.25, effect
-0.5 to -0.25 and an effect difference between models < 0.1.

Writes `plot/effects/main/trajectories/guide_effect_noescape/data.csv`; columns and scale are described in
`../guide_trajectory_common.jl`.
"""

include(joinpath(@__DIR__, "..", "guide_trajectory_common.jl"))

const OUT_PATH = joinpath(ROOT, "plot", "effects", "main", "trajectories", "guide_effect_noescape", "data.csv")
const MUTANT = "T32S"
const BIO_REP = 1
const SEQUENCE = "GCGCGAAGAAGTCGGTGACG"

result = guide_effect_data(; mutant=MUTANT, bio_rep=BIO_REP, sequence=SEQUENCE)
write_panel(result, OUT_PATH)
