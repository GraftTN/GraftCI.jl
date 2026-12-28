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

@testset "word-level rank kernel and fixed-width helpers" begin
    # Every 14-bit pattern, inside the space or not (wrong charge, too many
    # holes or particles), must rank exactly as the dictionary ranks it.
    small = ConfigSpace(9, 5, BathReference([q <= 5 for q in 1:9]), 7, RectangularChargeTransfer(1, 1))
    small_ranker = ProductCombinadicRanker(small)
    @test all(rank_words(small_ranker, (UInt64(bits),)) == rank(small, bits) for bits in 0:(2^14 - 1))

    # Holes, particles, and impurity electrons together; the first space is three words wide.
    occupied = [isodd(q) || q % 7 == 0 for q in 1:126]
    for space in (ConfigSpace(126, 4, BathReference(occupied), count(occupied) + 2, RectangularChargeTransfer(1, 1)),
                  ConfigSpace(9, 5, BathReference([q <= 5 for q in 1:9]), 7, RectangularChargeTransfer(2, 2)),
                  ConfigSpace(0, 6, BathReference(Bool[]), 3, StrictChargeTransfer(0)))
        ranker = ProductCombinadicRanker(space)
        words = configuration_words(space)
        @test size(words) == (cld(space.n_bath + space.n_impurity, 64), length(space))
        @test all(Tuple(words[:, i]) == unrank(space, i).words for i in 1:length(space))
        @test all(rank_words(ranker, view(words, :, i)) == i for i in 1:length(space))
        @test all(rank(ranker, unrank(space, i)) == rank(space, unrank(space, i)) for i in 1:length(space))
    end

    # binomial(66, 33) fits Int although its running products do not.
    @test GraftCIBasis._checked_binom(66, 33) == binomial(big(66), 33)
    @test_throws OverflowError GraftCIBasis._checked_binom(70, 35)
    @test GraftCIBasis._checked_product(3, 5, 7) == 105
    @test_throws OverflowError GraftCIBasis._checked_product(typemax(Int), 2)
    @test GraftCIBasis._subset_combinations(5, 3) ==
          sort!([[a, b, c] for a in 1:5 for b in a+1:5 for c in b+1:5]; by=reverse)
    @test GraftCIBasis._subset_combinations(4, 0) == [Int[]]
    @test isempty(GraftCIBasis._subset_combinations(3, 4))
end

include("g1_independent.jl")
include("spin_z.jl")
include("guga.jl")
