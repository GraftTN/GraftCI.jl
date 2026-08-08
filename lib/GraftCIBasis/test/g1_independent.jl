"""
Independent G1 correctness fixtures.

The helpers in this file deliberately build states from a BigInt bit mask and
their own combination enumerator.  They do not call the production bit-packer,
combinadic ranker, or block enumerator, so an agreement here is useful evidence
rather than a self-check of the implementation.
"""

"""Return the number of set bits without relying on the production helper."""
function _g1_popcount(x::BigInt)
    x < 0 && throw(ArgumentError("negative bit mask"))
    n = 0
    while x != 0
        n += isodd(x)
        x >>= 1
    end
    n
end

function _g1_bit(x::BigInt, i::Int)
    i >= 1 || throw(ArgumentError("bit positions are one based"))
    ((x >> (i - 1)) & 1) == 1
end

"Convert an oracle BigInt mask to the public state without using `_config_from_bits`."
function _g1_config(bits::BigInt, nbits::Int)
    bits >= 0 || throw(ArgumentError("negative bit mask"))
    nbits >= 0 || throw(ArgumentError("negative mode count"))
    bits < (big(1) << nbits) || throw(ArgumentError("oracle bits above nbits"))
    words = UInt64[]
    mask = (big(1) << 64) - 1
    for word in 1:cld(nbits, 64)
        push!(words, UInt64((bits >> (64 * (word - 1))) & mask))
    end
    FermionConfiguration(words, nbits)
end

function _g1_colex(subset::Vector{Int})
    sum((binomial(position - 1, j) for (j, position) in enumerate(subset)); init=0)
end

"""Independent fixed-popcount subsets in the public colex convention."""
function _g1_subsets(n::Int, k::Int)
    out = Vector{Vector{Int}}()
    (0 <= k <= n) || return out
    function visit!(start::Int, left::Int, current::Vector{Int})
        if left == 0
            push!(out, copy(current))
            return
        end
        start <= n - left + 1 || return
        for position in start:(n - left + 1)
            push!(current, position)
            visit!(position + 1, left - 1, current)
            pop!(current)
        end
    end
    visit!(1, k, Int[])
    sort!(out, by=_g1_colex)
    out
end

function _g1_expected(nb::Int, ni::Int, occupied::AbstractVector{Bool}, target::Int, policy)
    lv, lc = count(identity, occupied), count(x -> !x, occupied)
    max_holes = policy isa StrictChargeTransfer ? lv : min(policy.max_holes, lv)
    max_particles = policy isa StrictChargeTransfer ? lc : min(policy.max_particles, lc)
    max_order = policy isa StrictChargeTransfer ? min(policy.max_order, lv + lc) : typemax(Int)
    states = FermionConfiguration{UInt64}[]
    blocks = NamedTuple{(:nh, :np, :nf, :hole_dim, :particle_dim, :impurity_dim, :offset),
                        Tuple{Int, Int, Int, Int, Int, Int, Int}}[]
    offset = 0
    occupied_positions = Int[q for q in 1:nb if occupied[q]]
    empty_positions = Int[q for q in 1:nb if !occupied[q]]
    for nh in 0:max_holes, np in 0:max_particles
        if policy isa StrictChargeTransfer
            nh + np <= max_order || continue
        end
        nf = target - lv + nh - np
        0 <= nf <= ni || continue
        hd, pd, fd = binomial(lv, nh), binomial(lc, np), binomial(ni, nf)
        dim = hd * pd * fd
        push!(blocks, (nh=nh, np=np, nf=nf, hole_dim=hd, particle_dim=pd,
                       impurity_dim=fd, offset=offset))
        for holes in _g1_subsets(lv, nh), particles in _g1_subsets(lc, np), impurity in _g1_subsets(ni, nf)
            bits = big(0)
            for q in occupied_positions
                bits |= big(1) << (ni + q - 1)
            end
            for position in holes
                bits &= ~(big(1) << (ni + occupied_positions[position] - 1))
            end
            for position in particles
                bits |= big(1) << (ni + empty_positions[position] - 1)
            end
            for position in impurity
                bits |= big(1) << (position - 1)
            end
            push!(states, _g1_config(bits, ni + nb))
        end
        offset += dim
    end
    states, blocks
end

function _g1_fock_set(nb::Int, ni::Int, occupied::AbstractVector{Bool}, target::Int, policy)
    total = nb + ni
    out = Set{FermionConfiguration{UInt64}}()
    for bits in big(0):(big(1) << total) - 1
        _g1_popcount(bits) == target || continue
        holes = count(q -> occupied[q] && !_g1_bit(bits, ni + q), 1:nb)
        particles = count(q -> !occupied[q] && _g1_bit(bits, ni + q), 1:nb)
        allowed = policy isa StrictChargeTransfer ? holes + particles <= policy.max_order :
            holes <= policy.max_holes && particles <= policy.max_particles
        allowed && push!(out, _g1_config(bits, total))
    end
    out
end

function _g1_tuple(block)
    (block.nh, block.np, block.nf, block.hole_dim, block.particle_dim,
     block.impurity_dim, block.offset)
end

@testset "G1 independent strict and rectangular enumeration" begin
    # Exhaustive references for up to three bath modes and representative
    # open/closed references at the four-mode boundary keep this deterministic
    # while covering every small dimension and cap shape.
    for nb in 0:4, ni in 0:3
        references = if nb <= 3
            [Bool[_g1_bit(BigInt(mask), q) for q in 1:nb]
             for mask in 0:(2^nb - 1)]
        else
            [Bool[true, false, true, false], Bool[false, true, false, true],
             falses(nb), trues(nb)]
        end
        for occupied in references
            lv, lc = count(identity, occupied), count(x -> !x, occupied)
            for target in 0:(nb + ni)
                strict_caps = 0:(lv + lc)
                rectangular_caps = [(h, p) for h in 0:lv for p in 0:lc]
                for policy in [StrictChargeTransfer(m) for m in strict_caps]
                    space = ConfigSpace(nb, ni, BathReference(occupied), target, policy)
                    expected, expected_blocks = _g1_expected(nb, ni, occupied, target, policy)
                    @test collect(configurations(space)) == expected
                    @test length(space) == length(expected) == length(_g1_fock_set(nb, ni, occupied, target, policy))
                    @test Set(configurations(space)) == _g1_fock_set(nb, ni, occupied, target, policy)
                    @test [_g1_tuple(block) for block in block_infos(space)] ==
                          [_g1_tuple(block) for block in expected_blocks]
                    sorted, product = SortedRanker(space), ProductCombinadicRanker(space)
                    for i in eachindex(expected)
                        state = expected[i]
                        @test unrank(sorted, i) == state
                        @test unrank(product, i) == state
                        @test rank(sorted, state) == i
                        @test rank(product, state) == i
                    end
                end
                for (max_holes, max_particles) in rectangular_caps
                    policy = RectangularChargeTransfer(max_holes, max_particles)
                    space = ConfigSpace(nb, ni, BathReference(occupied), target, policy)
                    expected, expected_blocks = _g1_expected(nb, ni, occupied, target, policy)
                    @test collect(configurations(space)) == expected
                    @test Set(configurations(space)) == _g1_fock_set(nb, ni, occupied, target, policy)
                    @test [_g1_tuple(block) for block in block_infos(space)] ==
                          [_g1_tuple(block) for block in expected_blocks]
                    sorted, product = SortedRanker(space), ProductCombinadicRanker(space)
                    @test all(rank(sorted, state) == i && rank(product, state) == i
                              for (i, state) in enumerate(expected))
                end
            end
        end
    end
end

@testset "G1 full-CI limit, nesting, and known colex ranks" begin
    occupied = Bool[true, false, true, false]
    nb, ni, target = 4, 3, 3
    lv, lc = count(identity, occupied), count(x -> !x, occupied)
    strict_full = ConfigSpace(nb, ni, BathReference(occupied), target,
                               StrictChargeTransfer(lv + lc))
    rect_full = ConfigSpace(nb, ni, BathReference(occupied), target,
                            RectangularChargeTransfer(lv, lc))
    all_fixed = _g1_fock_set(nb, ni, occupied, target,
                             RectangularChargeTransfer(lv, lc))
    @test length(strict_full) == binomial(nb + ni, target)
    @test Set(configurations(strict_full)) == all_fixed
    @test Set(configurations(rect_full)) == all_fixed
    @test config_identity(strict_full) == config_identity(rect_full) ||
          Set(configurations(strict_full)) == Set(configurations(rect_full))

    strict_small = ConfigSpace(nb, ni, BathReference(occupied), target, StrictChargeTransfer(1))
    strict_large = ConfigSpace(nb, ni, BathReference(occupied), target, StrictChargeTransfer(2))
    @test Set(configurations(strict_small)) ⊆ Set(configurations(strict_large))
    rect_small = ConfigSpace(nb, ni, BathReference(occupied), target, RectangularChargeTransfer(1, 0))
    rect_large = ConfigSpace(nb, ni, BathReference(occupied), target, RectangularChargeTransfer(1, 1))
    @test Set(configurations(rect_small)) ⊆ Set(configurations(rect_large))

    colex = ConfigSpace(0, 5, BathReference(Bool[]), 3, StrictChargeTransfer(0))
    expected_ranks = Dict{Vector{Int}, Int}(
        [1, 2, 3] => 0, [1, 2, 4] => 1, [1, 3, 4] => 2,
        [2, 3, 4] => 3, [3, 4, 5] => 9)
    for (subset, zero_rank) in expected_ranks
        bits = sum(big(1) << (i - 1) for i in subset; init=big(0))
        state = _g1_config(bits, 5)
        @test rank(ProductCombinadicRanker(colex), state) == zero_rank + 1
    end
end

@testset "G1 multiword configurations and checked boundaries" begin
    wide65 = ConfigSpace(65, 1, BathReference(falses(65)), 1, StrictChargeTransfer(65))
    top65 = full_fock_configuration(66, [66])
    @test length(top65.words) == 2
    @test top65[66] && !top65[65]
    @test rank(wide65, top65) == 66
    @test rank(ProductCombinadicRanker(wide65), top65) == 66
    @test unrank(wide65, 66) == top65

    wide129 = ConfigSpace(129, 1, BathReference(falses(129)), 1, StrictChargeTransfer(129))
    top129 = full_fock_configuration(130, [130])
    @test length(top129.words) == 3
    @test top129[130] && !top129[129]
    @test rank(wide129, top129) == 130
    @test rank(ProductCombinadicRanker(wide129), top129) == 130
    @test unrank(wide129, 130) == top129
    @test FermionConfiguration(UInt64[0, 1], 65)[65]

    @test_throws ArgumentError FermionConfiguration(UInt64[0xff], 3)
    @test_throws ArgumentError FermionConfiguration(UInt64[0, 0, 0x04], 130)
    @test_throws ArgumentError FermionConfiguration(UInt64[], 65)
    @test_throws ArgumentError FermionConfiguration(UInt64[1], -1)
    @test_throws ArgumentError StrictChargeTransfer(-1)
    @test_throws ArgumentError RectangularChargeTransfer(-1, 0)
    @test_throws ArgumentError RectangularChargeTransfer(0, -1)

    small = ConfigSpace(2, 1, BathReference([true, false]), 1, StrictChargeTransfer(1))
    mismatch = FermionConfiguration(UInt64[1], 4)
    @test rank(small, mismatch) == 0
    @test rank(SortedRanker(small), mismatch) == 0
    @test rank(ProductCombinadicRanker(small), mismatch) == 0
    @test_throws BoundsError unrank(small, 0)
    @test_throws BoundsError unrank(small, length(small) + 1)
    @test_throws BoundsError unrank(SortedRanker(small), 0)
    @test_throws BoundsError unrank(ProductCombinadicRanker(small), length(small) + 1)
    @test_throws ArgumentError rank(small, big(1) << 3)
    @test_throws ArgumentError rank(ProductCombinadicRanker(small), big(1) << 3)
    @test_throws BoundsError small[0]
    @test_throws BoundsError small[length(small) + 1]
    @test_throws BoundsError top65[0]
end

@testset "G1 BathReference inference, ties, tolerance, and identity" begin
    convention = EnergyConvention(0.25)
    inferred = fermi_reference([-1.0, -0.6, 0.8], convention, 0.0)
    @test inferred.occupied == (true, true, false)
    equivalent = BathReference(collect(inferred.occupied); mu_ref=0.0,
                               reference_atol=0.0, reference_rtol=0.0,
                               tie_policy=:explicit)
    @test inferred.occupied == equivalent.occupied
    @test ConfigSpace(3, 1, inferred, 1, StrictChargeTransfer(1)).states ==
          ConfigSpace(3, 1, equivalent, 1, StrictChargeTransfer(1)).states

    @test_throws ArgumentError fermi_reference([0.1], EnergyConvention(0.0), 0.0;
                                                reference_atol=0.1, tie_policy=RejectTie())
    resolved = fermi_reference([0.1], EnergyConvention(0.0), 0.0;
                               reference_atol=0.1,
                               tie_policy=ExplicitTieOccupations([true]))
    @test resolved.occupied == (true,)
    @test resolved.tie_occupations == (true,)
    @test_throws ArgumentError fermi_reference([0.1, 0.2], EnergyConvention(0.0), 0.0;
                                                reference_atol=0.1,
                                                tie_policy=ExplicitTieOccupations([true]))
    @test_throws ArgumentError BathReference([true]; tie_occupations=[true, false])
    @test_throws ArgumentError EnergyConvention(Inf)

    base = BathReference([true, false]; mu_ref=0.0)
    variants = BathReference[
        BathReference([true, false]; mu_ref=1.0),
        BathReference([true, false]; mu_ref=0.0, reference_atol=1e-8),
        BathReference([true, false]; mu_ref=0.0, reference_rtol=1e-8),
        BathReference([false, true]; mu_ref=0.0),
        BathReference([true, false]; mu_ref=0.0, tie_occupations=[true, false]),
    ]
    base_id = config_identity(ConfigSpace(2, 1, base, 1, StrictChargeTransfer(1)))
    @test all(config_identity(ConfigSpace(2, 1, variant, 1, StrictChargeTransfer(1))) != base_id
              for variant in variants)
    @test canonical_digest(base_id) != canonical_digest(config_identity(
        ConfigSpace(2, 1, variants[4], 1, StrictChargeTransfer(1))))
    @test canonical_digest((:complex, ComplexF64(1, 2))) !=
          canonical_digest((:complex, ComplexF64(1, 3)))
    @test canonical_bytes(ComplexF64(1, 2)) isa Vector{UInt8}

    overspecified = ConfigSpace(2, 1, base, 1, StrictChargeTransfer(99))
    canonical = ConfigSpace(2, 1, base, 1, StrictChargeTransfer(2))
    @test config_identity(overspecified) == config_identity(canonical)
    roverspecified = ConfigSpace(2, 1, base, 1, RectangularChargeTransfer(99, 99))
    rcanonical = ConfigSpace(2, 1, base, 1, RectangularChargeTransfer(1, 1))
    @test config_identity(roverspecified) == config_identity(rcanonical)
end

@testset "G1 source snapshots and finite-factor protocol" begin
    occupied = Bool[true, false]
    reference = BathReference(occupied)
    occupied[1] = false
    @test reference.occupied == (true, false)
    space = ConfigSpace(2, 1, reference, 1, StrictChargeTransfer(1))
    occupied[2] = true
    @test space.reference.occupied == (true, false)

    words = UInt64[1, 0]
    config = FermionConfiguration(words, 65)
    words[1] = 0
    @test config[1]
    tie_values = Bool[true, false]
    ties = ExplicitTieOccupations(tie_values)
    tie_values[1] = false
    @test ties.occupations[1]
    weights = Int[1, -1, 2]
    additive = ProductAdditiveRanker(weights)
    weights[1] = 99
    @test charge_dimension(additive, 1, 1) == 1

    radix = RadixFactorSpace(3)
    @test factor_dimension(radix) == 4
    @test factor_identity(radix) == (:radix, 3)
    @test all(factor_contains(radix, n) for n in 0:3)
    @test !factor_contains(radix, -1) && !factor_contains(radix, 4)
    @test [factor_rank(radix, factor_unrank(radix, n)) for n in 0:3] == collect(0:3)
    @test_throws BoundsError factor_rank(radix, 4)
    @test_throws BoundsError factor_unrank(radix, 4)

    ladder = zeros(Float64, 4, 4)
    for source in 1:3
        ladder[source, source + 1] = sqrt(source)
    end
    ladder_op = DenseFactorOperator(radix, radix, ladder)
    @test collect(incoming_transitions(ladder_op, 0)) == [(1, 1.0)]
    @test collect(incoming_transitions(ladder_op, 1)) == [(2, sqrt(2.0))]
    @test isempty(collect(incoming_transitions(ladder_op, 3)))
    dense = zeros(Float64, 4, 4)
    dense[4, 1], dense[4, 2] = 2.0, -3.0
    dense_op = DenseFactorOperator(radix, radix, dense)
    @test collect(incoming_transitions(dense_op, 3)) == [(0, 2.0), (1, -3.0)]
    @test_throws BoundsError incoming_transitions(dense_op, 4)
end

@testset "G1 exact additive DP rank/unrank and fail-closed inputs" begin
    weights = [2, -1, 3, 0]
    ranker = ProductAdditiveRanker(weights)
    for k in 0:length(weights)
        groups = Dict{Int, Vector{Vector{Int}}}()
        for subset in _g1_subsets(length(weights), k)
            q = sum(weights[i] for i in subset; init=0)
            push!(get!(groups, q, Vector{Vector{Int}}()), subset)
        end
        for (q, subsets) in groups
            @test charge_dimension(ranker, k, q) == length(subsets)
            for (zero_rank, subset) in enumerate(subsets)
                @test charge_rank(ranker, subset) == zero_rank - 1
                @test charge_unrank(ranker, k, q, zero_rank - 1) == subset
            end
        end
    end
    @test charge_dimension(ranker, 1, 99) == 0
    @test_throws ArgumentError charge_rank(ranker, [1, 1])
    @test_throws ArgumentError charge_rank(ranker, [0])
    @test_throws BoundsError charge_unrank(ranker, 1, 99, 0)
    @test_throws BoundsError charge_unrank(ranker, 1, 2, -1)
    @test_throws ArgumentError ProductAdditiveRanker(Int[])
    @test_throws ArgumentError ProductAdditiveRanker([1.0, 2.0])
    @test_throws ArgumentError charge_rank(ranker, [5])
    @test_throws OverflowError ProductAdditiveRanker(fill(0, 67))
end
