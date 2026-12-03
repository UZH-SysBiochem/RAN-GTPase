using Test
using CrisprGI
using DataFrames

@testset "copynumber" begin
    @testset "e_bin" begin
        @test e_bin.([-0.5, -0.3, -0.2, -0.15, -0.1, -0.07, -0.03, -0.02, 0.0, 0.5]) == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    end

    @testset "cn_correct" begin
        # Bin 1 (essential): T = 0.02 + 0.07·x exactly → slope 0.07, T_adj = intercept (0.02).
        df = DataFrame(
            T=[0.055, -0.015, 0.02, 0.5, 0.2, 0.3, 0.1, 0.4],
            e_WT=[-0.5, -0.5, -0.5, -0.5, -0.5, missing, 0.0, 0.0],
            arm_dosage=[0.5, -0.5, 0.0, 1.0, missing, 1.0, 1.0, 0.0],
            expressed=[true, true, true, false, true, true, true, true])
        adj, slopes = cn_correct(df)
        @test slopes.slope[1] ≈ 0.07
        @test slopes.n == [3, 0, 0, 0, 2]
        @test adj.T_adj[1:2] ≈ [0.02, 0.02]           # intercept is kept, not subtracted
        @test adj.T_adj[3] == 0.02                     # dosage 0: unchanged
        @test adj.T_adj[4] == 0.5                      # not expressed: unchanged
        @test adj.T_adj[5] == 0.2                      # no dosage: unchanged
        @test adj.T_adj[6] == 0.3                      # no e_WT: unchanged
        @test ismissing(adj.e_bin[6])
        @test slopes.slope[5] ≈ -0.3                   # bin 5: (0,0.4), (1,0.1)
        @test adj.T_adj[7] ≈ 0.1 + 0.3
        @test adj.T_adj[8] == 0.4
    end
end
