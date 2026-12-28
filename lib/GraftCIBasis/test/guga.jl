_guga_pattern_allocations(space, occupation) = @allocated guga_pattern(space, occupation)

@testset "direct GUGA paths and configuration order" begin
    # Filled and empty bath pairs are interleaved with impurity pairs. Up/down
    # order is not always ascending, and double modes of distinct pairs cross.
    pairs = ((8, 6), (4, 1), (5, 7), (2, 3))
    ref = BathReference([false, true, false, true])
    for policy in (StrictChargeTransfer(1), RectangularChargeTransfer(1, 2), StrictChargeTransfer(4)),
        N in (1, 4, 7), two_s in 0:4
        guga = GUGASpace(4, 4, ref, N, policy, pairs, two_s)
        projected = CSFSpace(4, 4, ref, N, policy, pairs, two_s)
        @test length(guga) == length(projected) == csf_dimension(4, 4, ref, N, policy, pairs, two_s)
        @test guga.offsets[1] == 1 && guga.offsets[end] == length(guga) + 1
        @test config_identity(guga) != config_identity(projected)
        for p in axes(guga.occupations, 2)
            occ = view(guga.occupations, :, p)
            @test guga_pattern(guga, occ) == p
            doubles = Int[]
            for (k, pair) in enumerate(pairs)
                occ[k] == 0x02 && append!(doubles, pair)
            end
            inversions = sum((doubles[i] > doubles[j] for i in eachindex(doubles) for j in i+1:length(doubles)); init=0)
            @test guga.phases[p] == (-1)^inversions
            for j in guga.offsets[p]:(guga.offsets[p + 1] - 1)
                determinant = projected.determinants[first(first(projected.expansion[j]))]
                @test occ == [Int(determinant[u]) + Int(determinant[d]) for (u, d) in pairs]
                @test guga.spins[1, j] == 0 && guga.spins[end, j] == two_s
                @test all(abs(guga.spins[k + 1, j] - guga.spins[k, j]) == (occ[k] == 0x01) for k in 1:4)
            end
        end
    end

    strict = StrictChargeTransfer(4)
    guga = GUGASpace(4, 4, ref, 4, strict, pairs, 0)
    p = guga_pattern(guga, fill(0x01, 4))
    @test guga.spins[:, guga.offsets[p]:(guga.offsets[p + 1] - 1)] == [0 0; 1 1; 2 0; 1 1; 0 0]
    @test _guga_pattern_allocations(guga, view(guga.occupations, :, p)) == 0
    @test guga_pattern(guga, UInt8[0, 0, 0, 0]) == 0
    @test guga_pattern(guga, [1, 1, 1, -1]) == 0
    @test_throws ArgumentError GUGASpace(4, 4, BathReference([true, false, false, true]), 4, strict, pairs, 0)
end

@testset "wide GUGA basis without determinant words" begin
    pairs = Tuple((i, 141 - i) for i in 1:70)
    ref = BathReference(Bool[])
    policy = StrictChargeTransfer(0)
    space = GUGASpace(0, 140, ref, 1, policy, pairs, 1)
    @test size(space.occupations) == (70, 70)
    @test space.occupations == [UInt8(i == j) for i in 1:70, j in 1:70]
    @test all(guga_pattern(space, view(space.occupations, :, j)) == j for j in 1:70)
    @test guga_storage_bytes(0, 140, ref, 1, policy, pairs, 1) >=
          sum(sizeof, (space.occupations, space.offsets, space.spins, space.phases, space.slots))
end
