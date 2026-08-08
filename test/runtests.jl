using Test
using GraftCIBasis

@testset "GraftCI workspace bootstrap" begin
    ref = BathReference([true, false])
    space = ConfigSpace(2, 2, ref, 2, StrictChargeTransfer(1))
    @test dimension(space) > 0
    @test all(rank(space, unrank(space, i)) == i for i in 1:dimension(space))
end
