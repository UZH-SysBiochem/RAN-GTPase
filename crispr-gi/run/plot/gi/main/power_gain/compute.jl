"""
    compute.jl — gi/main power_gain data: power of the guide-level effect difference Δ̂ = ê_mut − ê_wt to detect Δ,
growth model (`escape`) vs LFC late (`naive_lfc_final1`).

Simulation shared with `run/plot/gi/supplemental/power` in `run/plot/_common/power_sim.jl` (p_esc drawn from the
empirical distribution of inferred p_esc; absolute Δ grid; 5% FPR at Δ = 0). The plot takes the difference
power(escape) − power(LFC late).
Env: N_PER_LEVEL, N_NULL, N_REPEATS, SEED.

Writes `plot/gi/main/power_gain/data.csv` (columns: model, ebar, delta, power, power_se, n_repeats, tau, n_guides).
"""

include(joinpath(@__DIR__, "..", "..", "..", "_common", "power_sim.jl"))

const OUT_PATH = joinpath(@__DIR__, "..", "..", "..", "..", "..", "plot", "gi", "main", "power_gain", "data.csv")

result = rename(simulate_power(["escape", "naive_lfc_final1"]), :method => :model)

mkpath(dirname(OUT_PATH))
CSV.write(OUT_PATH, result)
println("wrote $(nrow(result)) rows to $OUT_PATH")
