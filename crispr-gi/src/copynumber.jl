"""
    copynumber.jl — copy-number (arm dosage) correction of the GI scores `T`.

CRISPRi knockdown of an essential gene hurts less on a gained arm and more on a lost one, so `T`
tracks the arm's log2 dosage, scaled by how essential the gene is. Genes are binned by their WT
growth effect `e_WT`; within each bin `T ≈ intercept + slope · dosage` is fitted by least squares
(`slope = Σ (dosage − mean)(T − mean) / Σ (dosage − mean)²`) and `T_adj = T − slope · dosage` is
returned. The intercept is fitted but not subtracted: scores need not be centred on 0, and only
the systematic variation with copy number is removed.
Only `T` changes; `Ep` and the other columns are left untouched.
"""

using DataFrames, Statistics
# Upper edges of the first four `e_WT` bins; the fifth bin is `e_WT > -0.02`. Bins are right-closed.
const E_EDGES = [-0.3, -0.15, -0.07, -0.02]

"Bin (1–5) of a WT growth effect `e`."
e_bin(e::Real) = searchsortedfirst(E_EDGES, e)

"""
    cn_correct(df) -> (adjusted, slopes)

`df` has columns `T`, `e_WT`, `arm_dosage` (`missing` = no estimate) and `expressed` (`Bool`).
Pairs that are expressed and have a finite `T`, an `e_WT` and a dosage are used for the per-bin
slope fit and adjusted; all other rows keep `T_adj = T` (`T_correction = 0`, `e_bin = missing` if
there is no `e_WT`). `adjusted` is `df` plus `e_bin, T_correction, T_adj`; `slopes` has one row per
bin with `e_bin, n, slope`.
"""
function cn_correct(df::AbstractDataFrame)
    out = copy(df)
    out.e_bin = [ismissing(e) ? missing : e_bin(e) for e in out.e_WT]
    used = [r.expressed && isfinite(r.T) && !ismissing(r.e_bin) && !ismissing(r.arm_dosage) for r in eachrow(out)]

    slope = zeros(length(E_EDGES) + 1)
    n = zeros(Int, length(E_EDGES) + 1)
    for b in eachindex(slope)
        rows = out[used .& (coalesce.(out.e_bin, 0) .== b), :]
        n[b] = nrow(rows)
        x, y = rows.arm_dosage, rows.T
        sxx = sum(abs2, x .- mean(x); init=0.0)
        slope[b] = sxx > 0 ? sum((x .- mean(x)) .* (y .- mean(y))) / sxx : 0.0
    end

    out.T_correction = [u ? slope[b] * x : 0.0 for (u, b, x) in zip(used, coalesce.(out.e_bin, 1), coalesce.(out.arm_dosage, 0.0))]
    out.T_adj = out.T .- out.T_correction
    return out, DataFrame(e_bin=1:length(slope), n=n, slope=slope)
end
