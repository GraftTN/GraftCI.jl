using Test
using GraftCIBasis

@testset "structured spaces and rankers" begin
    ref = BathReference([true, false, true])
    strict = ConfigSpace(3, 2, ref, 2, StrictChargeTransfer(1))
    sorted, product = SortedRanker(strict), ProductCombinadicRanker(strict)
    @test length(strict) == 5
    @test all(rank(sorted, unrank(sorted, i)) == i for i in 1:length(strict))
    @test all(rank(product, unrank(product, i)) == i for i in 1:length(strict))
    @test [rank(sorted, unrank(sorted, i)) for i in 1:length(strict)] == [rank(product, unrank(product, i)) for i in 1:length(strict)]
    @test_throws ArgumentError full_fock_configuration(2, [3])
    wide = ConfigSpace(65, 1, BathReference(falses(65)), 1, StrictChargeTransfer(65))
    @test length(wide) == 66
    @test unrank(wide, 66).nbits == 66
    tie = fermi_reference([0.0, 0.0], EnergyConvention(0.0), 0.0; tie_policy=ExplicitTieOccupations([false, true]))
    @test tie.occupied == (false, true)
end

@testset "independent exhaustive manifold oracle" begin
    for nb in 0:4, ni in 1:3, N in 0:(nb + ni)
        occupied = [isodd(q) for q in 1:nb]
        lv = count(identity, occupied); lc = nb - lv
        for M in 0:(lv + lc)
            space = ConfigSpace(nb, ni, BathReference(occupied), N, StrictChargeTransfer(M))
            oracle = 0
            for bits in 0:(2^(nb + ni)-1)
                count_ones(bits) == N || continue
                h = count(q -> occupied[q] && ((bits >> (ni + q - 1)) & 1) == 0, 1:nb)
                p = count(q -> !occupied[q] && ((bits >> (ni + q - 1)) & 1) == 1, 1:nb)
                h + p <= M && (oracle += 1)
            end
            @test length(space) == oracle
            @test all(rank(ProductCombinadicRanker(space), unrank(space, i)) == i for i in 1:length(space))
        end
    end
    full = ConfigSpace(3, 2, BathReference([true, false, true]), 2, StrictChargeTransfer(99))
    @test length(full) == binomial(5, 2)
    @test_throws ArgumentError ConfigSpace(2, 1, BathReference([true]), 1, StrictChargeTransfer(1))
    @test_throws ArgumentError ConfigSpace(2, 1, BathReference([false, false]), 4, StrictChargeTransfer(1))
    @test_throws ArgumentError full_fock_configuration(65, [66])
    @test_throws ArgumentError GraftCIBasis._config_from_bits(big(1) << 65, 65)
    wide = ConfigSpace(129, 1, BathReference(falses(129)), 1, StrictChargeTransfer(129))
    @test length(wide) == 130
    @test rank(wide, unrank(wide, 130)) == 130
end

@testset "charge DP" begin
    dp = ProductAdditiveRanker([1, -1, 2])
    @test charge_dimension(dp, 2, 0) == 1
    @test charge_rank(dp, [1, 2]) == 0
    @test charge_unrank(dp, 2, 0, 0) == [1, 2]
end

include("g1_independent.jl")
