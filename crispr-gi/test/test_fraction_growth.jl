using Random

@testset "fraction growth (grid posterior)" begin
    rng = MersenneTwister(1)
    g = FractionGrid(de=0.01, dℓ=0.2)
    x = [0.0, 2.5, 8.0, 14.0, 17.0, 20.0, 24.0, 27.0, 30.0, 36.0]
    e_true, p_true, o_true, σ0 = -0.6, 0.15, log(0.5), 0.1

    η = o_true .+ log.((1 - p_true) .* exp2.(e_true .* x) .+ p_true)
    y = η .+ σ0 .* randn(rng, length(x))
    f = 1 ./ (1 .+ exp.(-y))
    σ = fraction_noise_sd(f; σ0=σ0)

    L = fraction_loglik_grid(g, x, y, σ)
    post = L .+ fraction_logprior(g, 2.0, 14.0)
    s = fraction_posterior_summary(g, post)

    @test abs(s.e_mean - e_true) < 0.1
    @test s.e_lo < e_true < s.e_hi
    @test abs(s.p_mean - p_true) < 0.1

    # o is integrated analytically: brute-force numeric integral over o must agree
    i, j = argmax(post).I
    e, p = g.e[i], 1 / (1 + exp(-g.ℓ[j]))
    z = y .- log.((1 - p) .* exp2.(e .* x) .+ p)
    og = range(-6, 6; length=20001)
    lp(o) = sum(-0.5 .* ((z .- o) ./ σ) .^ 2 .- log.(σ) .- 0.5 * log(2π)) - 0.5 * ((o - y[1]) / 3.0)^2 - log(3.0) - 0.5 * log(2π)
    vals = lp.(og)
    brute = maximum(vals) + log(sum(exp.(vals .- maximum(vals))) * step(og))
    @test isapprox(L[i, j], brute; atol=1e-3)

    # a flat series (control-like) is estimated at e ≈ 0
    yc = o_true .+ σ0 .* randn(rng, length(x))
    fc = 1 ./ (1 .+ exp.(-yc))
    sc = fraction_posterior_summary(g, fraction_loglik_grid(g, x, yc, fraction_noise_sd(fc; σ0=σ0)) .+ fraction_logprior(g, 2.0, 14.0))
    @test abs(sc.e_mean) < 0.05
end
