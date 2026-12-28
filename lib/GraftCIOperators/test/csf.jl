function _csf_test_expansion(space, full)
    full_rows = Dict(configuration_bits(state) => i for (i, state) in enumerate(configurations(full)))
    U = zeros(length(full), length(space))
    for (j, column) in enumerate(space.expansion), (i, weight) in column
        U[full_rows[configuration_bits(configurations(space.determinants)[i])], j] = weight
    end
    U
end

function _csf_test_matrix(A)
    dense = zeros(ComplexF64, size(A))
    for (i, row) in enumerate(A.incoming), (j, coefficient) in row
        dense[i, j] = coefficient
    end
    dense
end

@testset "Highest-weight CSF projection with interleaved modes" begin
    pairs = ((5, 2), (1, 4), (6, 3))
    reference = BathReference(Bool[])
    policy = StrictChargeTransfer(0)
    space = CSFSpace(0, 6, reference, 3, policy, pairs, 1)
    quartet = CSFSpace(0, 6, reference, 3, policy, pairs, 3)
    @test length(space) == csf_dimension(0, 6, reference, 3, policy, pairs, 1) == 8
    @test length(quartet) == 1
    @test 2 * length(space) + 4 * length(quartet) == binomial(6, 3)
    @test config_identity(space) != config_identity(quartet)

    full = ConfigSpace(0, 6, reference, 3, policy)
    U = _csf_test_expansion(space, full)
    raising = [NormalizedFermionMonomial(1.0, (Annihilate(down), Create(up))) for (up, down) in pairs]
    @test U' * U ≈ I atol=1e-14 rtol=0
    @test norm(projected_dense(full, raising) * U) <= 1e-14

    orbital_h = ComplexF64[0.3 0.1+0.2im 0.5; 0.1-0.2im -0.7 -0.1im; 0.5 0.1im 0.9]
    h = zeros(ComplexF64, 6, 6)
    for a in 1:3, b in 1:3, spin in 1:2
        h[pairs[a][spin], pairs[b][spin]] = orbital_h[a, b]
    end
    terms = one_body_terms(h)
    A = compile_hamiltonian(space, terms)
    H = _csf_test_matrix(A)
    @test hermiticity_certificate(A) && ishermitian(H)
    @test H ≈ U' * projected_dense(full, terms) * U atol=1e-14 rtol=0

    lower_full = ConfigSpace(0, 6, reference, 2, policy)
    lower_rows = Dict(configuration_bits(state) => i for (i, state) in enumerate(configurations(lower_full)))
    for (two_s, mode) in ((0, 5), (2, 2))
        lower = CSFSpace(0, 6, reference, 2, policy, pairs, two_s)
        V = _csf_test_expansion(lower, lower_full)
        factors = (Annihilate(mode),)
        oracle = zeros(length(lower_full), length(full))
        for (j, state) in enumerate(configurations(full))
            result = apply_rightmost_first(configuration_bits(state), factors)
            result === nothing && continue
            bits, coefficient = result
            oracle[lower_rows[bits], j] = coefficient
        end
        B = compile_transition(space, lower, factors)
        @test _csf_test_matrix(B) ≈ V' * oracle * U atol=1e-14 rtol=0
    end
end

@testset "CSF transfer-truncated storage bound" begin
    reference = BathReference([true, false, true, false])
    pairs = ((1, 2), (3, 4), (7, 5), (6, 8))
    for policy in (StrictChargeTransfer(1), RectangularChargeTransfer(1, 1))
        space = CSFSpace(4, 4, reference, 4, policy, pairs, 0)
        bound = GraftCIBasis.csf_storage_bound(4, 4, reference, 4, policy, pairs, 0)
        @test sum(length, space.expansion) <= bound.expansion
        @test maximum(length, space.couplings) <= bound.per_determinant
    end
end
