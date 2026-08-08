@testset "G4 Ritz and manifold seeds preserve the declared span" begin
    C = ComplexF64[1 0; 0 1; 0 0]
    values = [-1.0, 0.25]
    identity = (configuration=:fixture, target=:N2)
    seed = RitzSubspaceSeed(C, values, :config_space, identity, nothing)
    @test seed isa RitzSubspaceSeed
    @test seed.coefficients' * seed.coefficients ≈ I(2)
    @test seed.values == values
    @test seed.weights === nothing

    # Acceptance observables are projectors, not phases or a particular QR
    # basis.  A unitary rotation in the represented degenerate subspace must
    # denote exactly the same full-space projector.
    rotation = ComplexF64[0 1; 1 0]
    rotated = RitzSubspaceSeed(C * rotation, values, :config_space, identity,
                               nothing)
    @test seed.coefficients * seed.coefficients' ≈
          rotated.coefficients * rotated.coefficients'

    projector_seed = ManifoldProjectorSeed(:config_space, identity, 3)
    @test projector_seed isa ManifoldProjectorSeed
    @test projector_seed.dimension == 3
    @test !hasproperty(projector_seed, :values)
    @test !hasproperty(projector_seed, :residuals)
    @test_throws ArgumentError RitzSubspaceSeed(ComplexF64[1 1; 0 0; 0 0],
                                               values,
                                               :config_space, identity,
                                               nothing)
    @test_throws ArgumentError RitzSubspaceSeed(C, [-1.0], :config_space,
                                                identity, nothing)
end

@testset "G4 explicit canonical and grand-canonical weights" begin
    L = ComplexF64[1 0; 0 2]
    W = normalized_weight(L)
    @test W ≈ ComplexF64[0.2 0; 0 0.8]
    @test ishermitian(W)
    @test minimum(eigvals(Hermitian(W))) >= -10eps()
    @test tr(W) ≈ 1
    @test_throws ArgumentError normalized_weight(zeros(2, 2))

    canonical = canonical_weights([-2.0, 0.0, 3.0], 2.5)
    shifted = canonical_weights([4.0, 6.0, 9.0], 2.5)
    @test canonical ≈ shifted
    @test all(canonical .> 0)
    @test sum(canonical) ≈ 1
    @test_throws ArgumentError canonical_weights([0.0], 0.0)
    @test_throws ArgumentError canonical_weights([0.0], Inf)

    grand = grand_canonical_weights([-1.0, 0.5, 2.0], [0, 1, 2], 2.0, 0.25)
    κ = [-1.0, 0.25, 1.5]
    expected = exp.(-2 .* κ); expected ./= sum(expected)
    @test grand ≈ expected
    @test sum(grand) ≈ 1
end
