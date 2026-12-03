"""
    compute.jl — guide_trajectory_control data: trajectory of a silent control guide in WT, bio_rep 1.

The guide is silent (`tier == silent` in `xp_annot_tpm.csv`) and has typical noise: among silent WT bio_rep 1
guides with a flat trajectory (reference and last-timepoint ratio within 15% of 1, RMS log2 ratio < 0.25), the one
that is closest to the medians over all silent guides in mean log2 max/min range between technical replicates
(0.245 vs 0.235) and mean count (541 vs 594), with no single time-point having a much larger replicate range
(maximum 0.30 log2 over the time-points with two replicates and the reference), so that no error bar dominates.
Writes `plot/effects/main/trajectories/guide_trajectory_control/data.csv`; columns and scale are described in
`../guide_trajectory_common.jl`.
"""

include(joinpath(@__DIR__, "..", "guide_trajectory_common.jl"))

const OUT_PATH = joinpath(ROOT, "plot", "effects", "main", "trajectories", "guide_trajectory_control", "data.csv")
const MUTANT = "WT"
const BIO_REP = 1
const SEQUENCE = "CTTTGCTCTAAGTAGACCTG"

result = guide_trajectory_data(; mutant=MUTANT, bio_rep=BIO_REP, sequence=SEQUENCE, gene="silent")
write_panel(result, OUT_PATH)
