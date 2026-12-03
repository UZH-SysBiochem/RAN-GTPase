"""
    compute.jl — single_guide_trajectories data: 610a guide+ fraction of every single guide in
every mutant / bio_rep line (including those of the `flow_trajectories` panel: N122A and V188M, bio_rep b1, VCP), with
escape and no-escape models fitted by least squares on the control-corrected log odds.

Writes `plot/effects/supplemental/single_guide_trajectories/data.csv`; one tidy table with the columns and model described in
`../main/flow_trajectory_common.jl`, stacked over all (mutant, bio_rep, gene) combinations, plus `type` (gene class from 610a_data).
"""

include(joinpath(@__DIR__, "..", "..", "main", "flow_trajectory_common.jl"))

const OUT_PATH = joinpath(ROOT, "plot", "effects", "supplemental", "single_guide_trajectories", "data.csv")

raw = CSV.read(DATA_PATH, DataFrame; types=Dict(:sequence => String))
combos = sort(unique(raw[:, [:mutant, :bio_rep, :gene]]), [:mutant, :bio_rep, :gene])

result = reduce(vcat, [flow_trajectory_data(; mutant=r.mutant, bio_rep=r.bio_rep, gene=r.gene) for r in eachrow(combos)])
gene_type = unique(raw[:, [:gene, :type]])
result = leftjoin(result, gene_type; on=:gene)
write_panel(result, OUT_PATH)
