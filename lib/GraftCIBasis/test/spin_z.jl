function _spin_z_oracle(ni, reference, pairs, N, policy, two_sz)
    nb = length(reference.occupied)
    out = Int[]
    for bits in 0:(1 << (ni + nb)) - 1
        count_ones(bits) == N || continue
        sz = sum(Int(isodd(bits >> (u - 1))) - Int(isodd(bits >> (d - 1))) for (u, d) in pairs)
        sz == two_sz || continue
        nh = count(q -> reference.occupied[q] && !isodd(bits >> (ni + q - 1)), 1:nb)
        np = count(q -> !reference.occupied[q] && isodd(bits >> (ni + q - 1)), 1:nb)
        allowed = policy isa StrictChargeTransfer ? nh + np <= policy.max_order :
            nh <= policy.max_holes && np <= policy.max_particles
        allowed && push!(out, bits)
    end
    out
end

_spin_z_word_rank_allocations(ranker, words) = @allocated rank_words(ranker, words)

@testset "spin-resolved charge transfer" begin
    # Noncanonical mode indices and pair order; only up-spin bath modes
    # are occupied in the reference.
    pairs = ((8, 6), (4, 1), (5, 7), (2, 3))
    ref = BathReference([true, false, false, true])
    for policy in (StrictChargeTransfer(1), RectangularChargeTransfer(1, 2), StrictChargeTransfer(4)),
        N in (1, 4, 7)
        @test sum(spin_z_dimension(4, 4, ref, N, policy, pairs, sz) for sz in -4:4) ==
              dimension(ConfigSpace(4, 4, ref, N, policy))
        for sz in -4:4
            oracle = _spin_z_oracle(4, ref, pairs, N, policy, sz)
            space = SpinZSpace(4, 4, ref, N, policy, pairs, sz)
            ranker = ProductCombinadicRanker(space)
            @test spin_z_dimension(4, 4, ref, N, policy, pairs, sz) isa BigInt
            @test spin_z_dimension(4, 4, ref, N, policy, pairs, sz) == length(space) == length(oracle)
            @test sort!(configuration_bitpattern.(configurations(space))) == oracle
            @test all(rank(space, unrank(space, i)) == i for i in 1:length(space))
            @test all(rank_words(ranker, unrank(ranker, i).words) == i for i in 1:length(space))
            @test all((rank_words(ranker, (UInt64(bits),)) != 0) == (bits in oracle) for bits in 0:255)
        end
    end

    strict = StrictChargeTransfer(4)
    s = SpinZSpace(4, 4, ref, 4, strict, pairs, 0)
    @test config_identity(s) != config_identity(SpinZSpace(4, 4, ref, 4, strict, pairs, 2))
    @test config_identity(s) != config_identity(SpinZSpace(4, 4, ref, 4, strict, reverse(pairs), 0))
    @test config_identity(s) != config_identity(SpinZSpace(4, 4, ref, 4, RectangularChargeTransfer(4, 4), pairs, 0))
    @test config_identity(s) == config_identity(SpinZSpace(4, 4, ref, 4, StrictChargeTransfer(99), pairs, 0))
    @test tryrank(s, 0) === nothing
    @test isempty(configurations(SpinZSpace(4, 4, ref, 4, strict, pairs, 1)))
    @test spin_z_dimension(4, 4, ref, 4, strict, pairs, typemin(Int)) == 0
    @test_throws ArgumentError SpinZSpace(4, 4, ref, 9, strict, pairs, 0)
    @test_throws ArgumentError spin_z_dimension(4, 4, ref, 4, strict, ((8, 6), (4, 1), (8, 7), (2, 3)), 0)
    @test_throws ArgumentError SpinZSpace(4, 4, ref, 4, strict, ((8, 1), (4, 6), (5, 7), (2, 3)), 0)

    empty_ref = BathReference(Bool[])
    vacuum = SpinZSpace(0, 0, empty_ref, 0, StrictChargeTransfer(0), (), 0)
    @test dimension(vacuum) == rank_words(ProductCombinadicRanker(vacuum), ()) == 1
    large_pairs = Tuple((2i - 1, 2i) for i in 1:70)
    @test spin_z_dimension(0, 140, empty_ref, 70, StrictChargeTransfer(0), large_pairs, 0) == binomial(big(70), 35)^2
    @test_throws OverflowError SpinZSpace(0, 140, empty_ref, 70, StrictChargeTransfer(0), large_pairs, 0)
end

@testset "multiword spin ranks" begin
    occupied = falses(130)
    occupied[[64, 65, 130]] .= true
    pairs = Tuple((i, 131 - i) for i in 1:65)
    space = SpinZSpace(130, 0, BathReference(occupied), 3, RectangularChargeTransfer(1, 1), pairs, 1)
    ranker = ProductCombinadicRanker(space)
    words = configuration_words(space)
    @test size(words) == (3, 191)
    @test all(rank_words(ranker, view(words, :, j)) == j for j in 1:length(space))
    @test rank_words(ranker, full_fock_configuration(130, [64, 65, 130]).words) != 0
    @test rank_words(ranker, full_fock_configuration(130, [64, 66, 130]).words) == 0
    invalid = copy(view(words, :, 1))
    invalid[end] |= UInt64(1) << 2
    @test rank_words(ranker, invalid) == 0
    @test rank_words(ranker, (UInt64(0),)) == 0
    @test _spin_z_word_rank_allocations(ranker, view(words, :, 1)) == 0
end
