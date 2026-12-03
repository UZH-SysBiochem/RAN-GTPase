using Test, DataFrames
using CrisprGI

@testset "data.jl" begin
    @testset "validate_schema" begin
        df = DataFrame(mutant=["WT"], sequence=["AAA"])
        @test_throws ArgumentError validate_schema(df)
    end

    @testset "compute_kappa!" begin
        df = DataFrame(
            mutant=["WT", "WT", "WT"],
            bio_rep=[1, 1, 1],
            replicate=[1, 1, 1],
            timepoint=[0, 0, 0],
            sequence=["A", "B", "C"],
            count=[10, 20, 40],
            cell_doublings=[0.0, 0.0, 0.0],
        )
        compute_kappa!(df, Set(["A", "B", "C"]))
        @test all(df.kappa .== log2(20))
    end

    @testset "compute_kappa! restricts to control_sequences" begin
        df = DataFrame(
            mutant=["WT", "WT", "WT"],
            bio_rep=[1, 1, 1],
            replicate=[1, 1, 1],
            timepoint=[0, 0, 0],
            sequence=["A", "B", "C"],
            count=[10, 20, 1000],
            cell_doublings=[0.0, 0.0, 0.0],
        )
        compute_kappa!(df, Set(["A", "B"]))
        @test all(df.kappa .== log2(15))
    end

    @testset "apply_count_cutoffs" begin
        # "hi" exceeds the high-count cutoff only in (WT, 1); "lo" has a low
        # count in the shared reference, so it is removed in every screen;
        # "ok" survives; "noref" has no reference counts.
        df = DataFrame(
            mutant=["WT", "WT", "WT", "WT", "WT", "WT"],
            bio_rep=[1, 2, 1, 2, 1, 1],
            replicate=[1, 1, 1, 1, 1, 1],
            timepoint=[4, 4, 4, 4, 4, 4],
            sequence=["hi", "hi", "lo", "lo", "ok", "noref"],
            count=[4000, 100, 500, 500, 500, 500],
            cell_doublings=fill(1.0, 6),
        )
        reference = DataFrame(sequence=["hi", "lo", "lo", "ok"], replicate=[1, 1, 2, 1], count=[100, 10, 100, 100])
        kept, excluded = apply_count_cutoffs(df, reference; cut_high_all=3500, cut_low_t0=35,
            offtarget_sequences=Set{String}())

        @test Set(zip(excluded.sequence, excluded.reason)) ==
              Set([("hi", "high_count"), ("lo", "low_t0"), ("noref", "no_reference")])
        @test Set(zip(kept.sequence, kept.bio_rep)) == Set([("hi", 2), ("ok", 1)])

        # reference counts also count towards the high cutoff
        kept2, excluded2 = apply_count_cutoffs(df[df.sequence .== "ok", :],
            DataFrame(sequence=["ok"], replicate=[1], count=[5000]); cut_high_all=3500, cut_low_t0=35,
            offtarget_sequences=Set{String}())
        @test nrow(kept2) == 0 && only(excluded2.reason) == "high_count"

        # off-target guides are removed from every trajectory
        kept3, excluded3 = apply_count_cutoffs(df, reference; cut_high_all=3500, cut_low_t0=35,
            offtarget_sequences=Set(["ok"]))
        @test ("ok", "offtarget") in Set(zip(excluded3.sequence, excluded3.reason))
        @test "ok" ∉ kept3.sequence
    end

    @testset "reference timepoint append/split" begin
        df = DataFrame(mutant=["WT", "M1"], sequence=["A", "A"], bio_rep=[1, 1], replicate=[1, 1],
            timepoint=[4, 4], count=[10, 20], cell_doublings=[3.0, 3.0])
        reference = DataFrame(sequence=["A", "A"], replicate=[1, 2], count=[7, 9])
        appended = append_reference_timepoint(df, reference)
        @test nrow(appended) == 2 + 2 * 2 # reference copied to both screens
        @test all(appended.cell_doublings[appended.timepoint .== REFERENCE_TIMEPOINT] .== 0.0)

        counts, ref_split = split_reference_timepoint(appended)
        @test sort(counts.count) == [10, 20]
        @test nrow(ref_split) == 4 && hasproperty(ref_split, :mutant) # screen-specific
        cols = [:mutant, :bio_rep, :sequence, :replicate]
        @test sort(reference_per_screen(ref_split, df), cols) == sort(reference_per_screen(reference, df), cols)
    end

    @testset "exclude_polyt_guides" begin
        df = DataFrame(
            mutant=["WT", "WT", "WT"],
            bio_rep=[1, 1, 2],
            sequence=["AAATTTTTAAA", "AAATTTAAA", "AAATTTTTAAA"],
            count=[10, 10, 10],
        )
        kept, excluded = exclude_polyt_guides(df; n=5)

        @test nrow(kept) == 1
        @test kept.sequence == ["AAATTTAAA"]
        @test nrow(excluded) == 1
        @test excluded.sequence == ["AAATTTTTAAA"]
        @test all(==("poly_t"), excluded.reason)
    end

    @testset "build_trajectories" begin
        df = DataFrame(
            mutant=["WT", "WT", "WT", "M1"],
            bio_rep=[1, 1, 1, 1],
            sequence=["A", "A", "B", "A"],
            replicate=[1, 2, 1, 1],
            timepoint=[0, 0, 0, 0],
            count=[10, 12, 20, 30],
            cell_doublings=[0.0, 0.0, 0.0, 0.0],
            kappa=[1.0, 1.0, 1.0, 1.0],
        )
        trajectories, groups = build_trajectories(df)

        @test length(trajectories) == 3
        @test nrow(groups) == 3
        wt_a = findfirst(==(("WT", 1, "A")), collect(zip(groups.mutant, groups.bio_rep, groups.sequence)))
        @test length(trajectories[wt_a]) == 2
        @test trajectories[wt_a].counts == [10, 12]
    end
end
