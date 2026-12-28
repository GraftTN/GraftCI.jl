@testset "spin symmetry certification" begin
    pairs = ((3, 4), (1, 2))

    zeeman = zeros(ComplexF64, 4, 4)
    zeeman[3, 3] = 0.4
    zeeman[4, 4] = -0.4
    zeeman_terms = normalize_monomials(one_body_terms(zeeman))
    @test certify_spin_symmetry(zeeman_terms, pairs; su2=false) === nothing
    @test_throws ArgumentError certify_spin_symmetry(zeeman_terms, pairs; su2=true)

    spin_mixing = zeros(ComplexF64, 4, 4)
    spin_mixing[3, 4] = 0.1im
    spin_mixing[4, 3] = -0.1im
    @test_throws ArgumentError certify_spin_symmetry(
        normalize_monomials(one_body_terms(spin_mixing)), pairs; su2=false)

    tiny_zeeman = zeros(Float64, 2, 2)
    tiny_zeeman[2, 2] = 1e-30
    @test_throws ArgumentError certify_spin_symmetry(
        normalize_monomials(one_body_terms(tiny_zeeman)), ((1, 2),); su2=true)

    equal_hybridization = zeros(ComplexF64, 4, 4)
    equal_hybridization[3, 1] = 0.31 + 0.17im
    equal_hybridization[1, 3] = conj(equal_hybridization[3, 1])
    equal_hybridization[4, 2] = equal_hybridization[3, 1]
    equal_hybridization[2, 4] = conj(equal_hybridization[4, 2])
    @test certify_spin_symmetry(
        normalize_monomials(one_body_terms(equal_hybridization)), pairs; su2=true) === nothing

    unequal_hybridization = copy(equal_hybridization)
    unequal_hybridization[4, 2] = 0.32 + 0.17im
    unequal_hybridization[2, 4] = conj(unequal_hybridization[4, 2])
    unequal_terms = normalize_monomials(one_body_terms(unequal_hybridization))
    @test certify_spin_symmetry(unequal_terms, pairs; su2=false) === nothing
    @test_throws ArgumentError certify_spin_symmetry(unequal_terms, pairs; su2=true)

    kanamori_pairs = [(3, 4), (1, 2)]
    rotational = normalize_monomials(kanamori_terms(
        5.1, 5.1 - 2 * 0.73, 0.73, kanamori_pairs;
        spin_flip=true, pair_hopping=true))
    @test certify_spin_symmetry(rotational, pairs; su2=true) === nothing

    without_spin_flip = normalize_monomials(kanamori_terms(
        5.1, 5.1 - 2 * 0.73, 0.73, kanamori_pairs;
        spin_flip=false, pair_hopping=true))
    @test certify_spin_symmetry(without_spin_flip, pairs; su2=false) === nothing
    @test_throws ArgumentError certify_spin_symmetry(without_spin_flip, pairs; su2=true)

    scalar_interaction = normalize_monomials(density_density_terms([0.0 2.0; 2.0 0.0]))
    @test certify_spin_symmetry(scalar_interaction, ((2, 1),); su2=true) === nothing
end
