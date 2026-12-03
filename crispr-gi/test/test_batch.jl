using Test
using CrisprGI
using DataFrames

@testset "batch" begin
    # m1/m2 sit in batch 1 (round 6.17) and batch 2 (round 6.19); m3 is in neither batch.
    annot = DataFrame(mutant=["m1", "m2", "m3", "WT"], bio_rep=[1, 1, 1, 1],
        screen_round=[6.17, 6.19, 6.5, 6.17])
    resid = DataFrame(
        mutant=repeat(["m1", "m2", "m3", "WT"]; inner=1, outer=3),
        bio_rep=1,
        sequence=repeat(["g1", "g2", "g3"]; inner=4),
        delta=[1.0, 3.0, 9.0, 0.0,    # g1: d = 3 - 1 = 2
               0.0, -2.0, 9.0, 0.0,   # g2: d = -2
               1.0, NaN, 9.0, 0.0])   # g3: non-finite in a batch context
    shifts = midpoint_shifts(resid, annot)

    @testset "midpoint_shifts" begin
        @test shifts == Dict("g1" => 1.0, "g2" => -1.0)
    end

    @testset "batch_residual_shifts" begin
        per_context, sequences = batch_residual_shifts(resid, annot)
        @test sequences == Set(["g1", "g2"])
        @test per_context[("m1", 1, "g1")] == 1.0     # batch 1: +d/2
        @test per_context[("m2", 1, "g1")] == -1.0    # batch 2: -d/2
        @test per_context[("m1", 1, "g2")] == -1.0
        @test per_context[("m2", 1, "g2")] == 1.0
        @test !haskey(per_context, ("m3", 1, "g1"))   # other rounds are untouched
        @test !any(k -> k[1] == "WT", keys(per_context))
        @test !any(k -> k[3] == "g3", keys(per_context))
        # after the shift both batches agree at the midpoint
        @test resid.delta[1] + per_context[("m1", 1, "g1")] == resid.delta[2] + per_context[("m2", 1, "g1")]
    end
end
