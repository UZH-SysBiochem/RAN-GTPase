"""
    compute.jl — gi/supplemental power data: power of the guide-level effect difference Δ̂ = ê_mut − ê_wt to detect Δ,
growth model (`escape`) and LFC late/mid/early (`naive_lfc_final1/2/3`).

Simulation shared with `run/plot/gi/main/power_gain` in `run/plot/_common/power_sim.jl` (p_esc drawn from the
empirical distribution of inferred p_esc; absolute Δ grid; 5% FPR at Δ = 0).
Env: N_PER_LEVEL, N_NULL, N_REPEATS, SEED.

Writes `plot/gi/supplemental/power/data.csv` (columns: model, ebar, delta, power, power_se, n_repeats, tau, n_guides).
"""

include(joinpath(@__DIR__, "..", "..", "..", "_common", "power_sim.jl"))

const OUT_PATH = joinpath(@__DIR__, "..", "..", "..", "..", "..", "plot", "gi", "supplemental", "power", "data.csv")

result = rename(simulate_power(["escape", "naive_lfc_final3", "naive_lfc_final2", "naive_lfc_final1"]), :method => :model)

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
