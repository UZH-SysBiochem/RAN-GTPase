using Test
using CrisprGI

@testset "CrisprGI" begin
    include("test_data.jl")
    include("test_growth.jl")
    include("test_fraction_growth.jl")
    include("test_gi.jl")
    include("test_batch.jl")
    include("test_copynumber.jl")
end
