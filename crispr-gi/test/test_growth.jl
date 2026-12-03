using Test, Statistics, Random, DataFrames
using Distributions: NegativeBinomial, logpdf
using Optim: minimizer
using CrisprGI

# Simulate one escaper-mixture trajectory for given true (o, e, ℓ, α).
# kappa defaults to a realistic sequencing-depth offset (~log2(400)) so
# counts are large enough to carry information about α (at kappa=0, counts
# are tiny and λ²/α is negligible next to λ, making α unidentifiable).
function simulate_trajectory(o::Float64, e::Float64, ℓ::Float64, α::Float64;
    n_obs::Int=40, kappa0::Float64=log2(400.0), rng::AbstractRNG=MersenneTwister(1),
)
    x = collect(range(0.0, 4.0, length=n_obs))
    kappa = fill(kappa0, n_obs)
    p = 1.0 / (1.0 + exp(-ℓ))
    counts = Vector{Int}(undef, n_obs)
    for i in 1:n_obs
        g = (1.0 - p) * exp2(e * x[i]) + p
        λ = exp2(o + kappa[i]) * g
        counts[i] = rand(rng, NegativeBinomial(α, α / (α + λ)))
    end
    return TrajectoryData(counts, x, kappa)
end

@testset "growth.jl" begin
    @testset "nb2_logpdf matches Distributions.NegativeBinomial" begin
        λ, α = 12.3, 40.0
        d = NegativeBinomial(α, α / (α + λ))
        for k in (0, 1, 5, 20)
            @test nb2_logpdf(k, λ, α) ≈ logpdf(d, k) atol = 1e-8
        end
    end

    @testset "E_TRUE_PRIOR truncated at -1" begin
        @test isinf(logpdf(E_TRUE_PRIOR, -1.5))
        @test isfinite(logpdf(E_TRUE_PRIOR, -0.5))
        @test isfinite(logpdf(E_TRUE_PRIOR, 0.0))
    end

    @testset "growth_log_joint vs growth_log_target differ only in e-prior" begin
        traj = simulate_trajectory(0.0, -0.3, -4.0, 65.0)
        lj = growth_log_joint(traj, 0.0, -0.3, -4.0, 65.0)
        lt = growth_log_target(traj, 0.0, -0.3, -4.0, 65.0)
        @test lj != lt
        @test isinf(growth_log_target(traj, 0.0, -1.5, -4.0, 65.0))
        @test isfinite(growth_log_joint(traj, 0.0, -1.5, -4.0, 65.0))
    end

    TRUE_ALPHA = 65.0
    trajectories = [
        simulate_trajectory(0.0, e_true, -4.0, TRUE_ALPHA; rng=MersenneTwister(i))
        for (i, e_true) in enumerate(range(-0.6, 0.6, length=30))
    ]

    @testset "fit_laplace converges and recovers e" begin
        n_converged = 0
        e_errors = Float64[]
        for (traj, e_true) in zip(trajectories, range(-0.6, 0.6, length=30))
            lap = fit_laplace(traj, TRUE_ALPHA)
            n_converged += lap.converged
            push!(e_errors, lap.e_map - e_true)
            @test lap.P11 > 0 && lap.P22 > 0 && lap.P33 > 0
        end
        @test n_converged == length(trajectories)
        @test abs(mean(e_errors)) < 0.1
    end

    @testset "optimise_alpha recovers true α" begin
        result = optimise_alpha(trajectories)
        α_hat = minimizer(result)
        @test abs(α_hat - TRUE_ALPHA) / TRUE_ALPHA < 0.3
    end

    @testset "optimise_alpha_controls recovers true α" begin
        ctrls = [simulate_trajectory(randn(MersenneTwister(100 + i)), 0.0, -4.0, TRUE_ALPHA;
            n_obs=6, rng=MersenneTwister(200 + i)) for i in 1:300]
        @test abs(optimise_alpha_controls(ctrls) - TRUE_ALPHA) / TRUE_ALPHA < 0.15
    end

    @testset "importance_sample! targets the truncated prior" begin
        rng = MersenneTwister(7)
        traj = simulate_trajectory(0.0, -0.3, -4.0, TRUE_ALPHA)
        res = importance_sample!(ISWorkspace(2000), traj, TRUE_ALPHA, rng)
        @test res.ess > 10
        @test abs(res.e_mean - (-0.3)) < 0.3
    end

    @testset "importance_sample! k_save/e_cloud (systematic resampling)" begin
        rng = MersenneTwister(11)
        traj = simulate_trajectory(0.0, -0.3, -4.0, TRUE_ALPHA)
        res0 = importance_sample!(ISWorkspace(2000), traj, TRUE_ALPHA, MersenneTwister(11))
        @test isempty(res0.e_cloud) # opt-in: empty when k_save=0 (default)

        res = importance_sample!(ISWorkspace(2000), traj, TRUE_ALPHA, rng; k_save=5000)
        @test length(res.e_cloud) == 5000
        # equal-weight resampled draws must recover the same weighted moments
        @test abs(mean(res.e_cloud) - res.e_mean) < 0.05
        @test abs(std(res.e_cloud) - res.e_std) < 0.05
        # draws must have genuine spread, not be a single repeated value
        # (broadcast-fusion trap: collapsing to one call of the sampler)
        @test length(unique(res.e_cloud)) > 1
    end

    @testset "importance_sample_adaptive! stops early when the first batch already clears target_ess" begin
        rng = MersenneTwister(21)
        traj = simulate_trajectory(0.0, -0.3, -4.0, TRUE_ALPHA)
        ws = ISWorkspace(5000)
        res, n_used = importance_sample_adaptive!(ws, traj, TRUE_ALPHA, rng; target_ess=10.0, batch_size=500)
        @test n_used == 500 # a well-behaved trajectory should clear ess=10 in one batch
        @test res.ess >= 10.0
        @test abs(res.e_mean - (-0.3)) < 0.3
    end

    @testset "importance_sample_adaptive! grows the pool when target_ess is unreachable in one batch" begin
        rng = MersenneTwister(22)
        traj = simulate_trajectory(0.0, -0.3, -4.0, TRUE_ALPHA)
        ws = ISWorkspace(2000)
        # target far above what 500 particles can typically deliver forces growth
        res, n_used = importance_sample_adaptive!(ws, traj, TRUE_ALPHA, rng; target_ess=400.0, batch_size=500)
        @test n_used > 500
        @test n_used <= 2000
        # pooled result must match a single-shot IS run at n_used particles on the
        # same particles/weights (i.e. finalising early vs. drawing n_used directly
        # give consistent moments) — sanity check via a fresh equivalent-size run
        ref = importance_sample!(ISWorkspace(n_used), traj, TRUE_ALPHA, MersenneTwister(1); k_save=0)
        @test abs(res.e_mean - ref.e_mean) < 0.3
    end

    @testset "importance_sample_adaptive! hits max_particles cap without crashing on an impossible target" begin
        rng = MersenneTwister(23)
        traj = simulate_trajectory(0.0, -0.3, -4.0, TRUE_ALPHA)
        ws = ISWorkspace(1000)
        res, n_used = importance_sample_adaptive!(ws, traj, TRUE_ALPHA, rng; target_ess=1.0e9, batch_size=500)
        @test n_used == 1000 # capped at workspace capacity
        @test isfinite(res.ess)
    end

    @testset "importance_sample_all_adaptive matches importance_sample_all shape and reports n_used" begin
        rng_seed = 5
        res, n_used = importance_sample_all_adaptive(trajectories, TRUE_ALPHA;
            target_ess=50.0, batch_size=200, max_particles=1000, seed=rng_seed)
        @test length(res) == length(trajectories)
        @test length(n_used) == length(trajectories)
        @test all(200 .<= n_used .<= 1000)
        @test all(n -> n % 200 == 0, n_used) # always a whole number of batches
        @test all(r -> r.ess >= 50.0 - 1e-6, res) || any(n -> n == 1000, n_used) # cleared target or hit cap
    end

    # Synthetic counts DataFrame: 2 control guides (e=0, for kappa) + 6 test
    # guides with known e_true in "MUT" (WT always e=0), one reference timepoint
    # (split off into its own table below) plus 3
    # real timepoints, 2 technical replicates each. Shared by the
    # fit_growth/fit_growth_2tp/fit_growth_naive testsets below.
    function simulate_counts_df(e_true::Dict{Int,Float64}; rng::AbstractRNG)
        kappa0, α, p_esc = log2(400.0), 65.0, 0.05
        xs = [0.0, 5.0, 10.0, 15.0]
        rows = NamedTuple[]
        draw(λ) = rand(rng, NegativeBinomial(α, α / (α + λ)))
        for seq in ("CONTROL1", "CONTROL2"), mutant in ("WT", "MUT"), (tp, x) in enumerate(xs), rep in 1:2
            λ = exp2(kappa0)
            push!(rows, (; mutant, sequence=seq, bio_rep=1, replicate=rep,
                timepoint=(x == 0.0 ? -1 : tp), cell_doublings=x, count=draw(λ)))
        end
        for (gi, e) in e_true, mutant in ("WT", "MUT"), (tp, x) in enumerate(xs), rep in 1:2
            e_i = mutant == "WT" ? 0.0 : e
            g = (1 - p_esc) * exp2(e_i * x) + p_esc
            λ = exp2(kappa0) * g
            push!(rows, (; mutant, sequence="GUIDE$gi", bio_rep=1, replicate=rep,
                timepoint=(x == 0.0 ? -1 : tp), cell_doublings=x, count=draw(λ)))
        end
        return DataFrame(rows)
    end

    e_true = Dict(1 => -0.5, 2 => -0.3, 3 => -0.1, 4 => 0.0, 5 => 0.1, 6 => 0.2)
    df, reference = split_reference_timepoint(simulate_counts_df(e_true; rng=MersenneTwister(3)))
    control_sequences = Set(["CONTROL1", "CONTROL2"])

    @testset "fit_growth (synthetic end-to-end)" begin
        results = fit_growth(df, reference, control_sequences;
            p_esc_prior=(mutant, bio_rep) -> (2.0, 14.0), n_particles=300,
            cut_low_t0=10.0, cut_high_all=1.0e6, offtarget_sequences=Set{String}())

        @test nrow(results) == 2 * (length(e_true) + 2) # WT + MUT, 6 guides + 2 controls each
        @test all(isfinite, results.e_mean)
        @test all(>(0), results.ess)
        @test results.alpha[1] > 0 && all(==(results.alpha[1]), results.alpha) # shared scalar α̂
        @test all(n -> 300 <= n <= 3000, results.n_particles_used) # adaptive: [n_particles, max_particles]

        mut = sort(filter(:mutant => ==("MUT"), results), :sequence)
        fitted = [mut.e_mean[findfirst(==("GUIDE$gi"), mut.sequence)] for gi in keys(e_true)]
        truth = [e_true[gi] for gi in keys(e_true)]
        @test cor(fitted, truth) > 0.9 # recovers the true e ranking/magnitude reasonably
    end

    @testset "fit_growth_2tp (synthetic end-to-end)" begin
        results = fit_growth_2tp(df, reference, control_sequences;
            p_esc_prior=(mutant, bio_rep) -> (2.0, 14.0), final_rank=1, n_particles=300,
            cut_low_t0=10.0, cut_high_all=1.0e6, offtarget_sequences=Set{String}())

        @test nrow(results) == 2 * (length(e_true) + 2)
        @test all(isfinite, results.e_mean)
        @test all(isnan, results.mu_o_prior) && all(isnan, results.sigma_o_prior) # not applicable here
        @test all(n -> 300 <= n <= 3000, results.n_particles_used)

        mut = sort(filter(:mutant => ==("MUT"), results), :sequence)
        fitted = [mut.e_mean[findfirst(==("GUIDE$gi"), mut.sequence)] for gi in keys(e_true)]
        truth = [e_true[gi] for gi in keys(e_true)]
        @test cor(fitted, truth) > 0.9
    end

    @testset "fit_growth_naive (synthetic end-to-end)" begin
        results = fit_growth_naive(df, reference, control_sequences; final_rank=1, cut_low_t0=10.0, cut_high_all=1.0e6, offtarget_sequences=Set{String}())

        @test nrow(results) == 2 * (length(e_true) + 2)
        @test all(isfinite, results.e_mean)
        @test all(==(0.0), results.e_std) # point estimate, no UQ
        @test all(isnan, results.alpha) && all(isnan, results.p_esc_mean) # placeholders, no model
        @test all(==(0), results.n_particles_used) # no IS run at all

        mut = sort(filter(:mutant => ==("MUT"), results), :sequence)
        fitted = [mut.e_mean[findfirst(==("GUIDE$gi"), mut.sequence)] for gi in keys(e_true)]
        truth = [e_true[gi] for gi in keys(e_true)]
        @test cor(fitted, truth) > 0.9
    end

    @testset "naive_slope underestimates effect magnitude under escaper dilution" begin
        # Independent of fit_growth_naive above: isolates naive_slope's own bias
        # against the escaper-mixture forward model it ignores, both by direct
        # Monte Carlo simulation and by an analytically-derived closed form for
        # the apparent (biased) slope, so the test doesn't just trust naive_slope
        # against itself.
        logit(p) = log(p / (1 - p))
        x_hi = 4.0 # matches simulate_trajectory's fixed x range [0, 4]
        p_esc = 0.2
        e_values = [-0.2, -0.4, -0.6, -0.8, -1.0] # increasingly strong depletion
        n_reps = 100

        mean_naive(e_true, ℓ) = mean(
            naive_slope(simulate_trajectory(0.0, e_true, ℓ, TRUE_ALPHA; rng=MersenneTwister(1000 * r)))
            for r in 1:n_reps
        )
        # No escapers: naive_slope should recover e_true (its documented unbiased regime).
        no_escape = [mean_naive(e, -20.0) for e in e_values] # ℓ=-20 ⇒ p_esc ≈ 0
        @test all(abs(e - ne) < 0.05 for (e, ne) in zip(e_values, no_escape))

        # With escapers: biased towards 0 (apparent slope is less negative than the truth).
        escaping = [mean_naive(e, logit(p_esc)) for e in e_values]
        bias = escaping .- e_values
        @test all(>(0.02), bias) # systematic underestimation of |e|, for every e_true tested
        @test issorted(bias) # the more negative the true e, the larger the bias (as documented)

        # Cross-check against the closed-form apparent slope implied by the escaper-mixture
        # model itself (g(x) = (1-p)*2^(e*x) + p, g(0) = 1): confirms the simulated bias
        # matches the known analytic dilution formula, not just an artifact of naive_slope.
        apparent(e) = log2((1 - p_esc) * exp2(e * x_hi) + p_esc) / x_hi
        @test all(abs(a - s) < 0.05 for (a, s) in zip(apparent.(e_values), escaping))
    end
end
