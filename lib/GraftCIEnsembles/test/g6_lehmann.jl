using Test
using LinearAlgebra
using GraftCIEnsembles

"Independent scalar CAR transition oracle for one isolated fermion mode."
function g6_isolated_transitions(; epsilon=0.7, μ=0.5, μin=0.2)
    # |0> has N=0, E=0; |1>=f†|0> has N=1, E=epsilon.  The two
    # transitions use the same one-particle residue, so their weighted sum
    # obeys the anticommutator sum rule exactly.
    R = ComplexF64[1.0 0.0; 0.0 1.0]
    add = LehmannTransition(0, 0.0, 1, epsilon, R, true; source_state=1)
    rem = LehmannTransition(1, epsilon, 0, 0.0, R, false; source_state=1)
    (; transitions=[add, rem], epsilon, μ, μin, residue=R)
end

function g6_dense_grid(poles, zgrid)
    n = size(first(poles).residue, 1)
    values = zeros(ComplexF64, n, n, length(zgrid))
    for (k, z) in enumerate(zgrid), pole in poles
        values[:, :, k] .+= pole.residue ./ (z - pole.energy)
    end
    values
end

@testset "G6 Lehmann transition validation and independent isolated poles" begin
    fixture = g6_isolated_transitions()
    @test_throws ArgumentError LehmannTransition(0, 0.0, 2, 1.0,
                                                  Matrix{ComplexF64}(I, 2, 2), true;
                                                  source_state=1)
    @test_throws ArgumentError LehmannTransition(2, 0.0, 4, 1.0,
                                                  Matrix{ComplexF64}(I, 2, 2), false;
                                                  source_state=1)
    @test_throws ArgumentError LehmannTransition(1, 0.0, 0, 1.0,
                                                  Matrix{ComplexF64}(I, 2, 2), true;
                                                  source_state=1)
    @test_throws ArgumentError LehmannTransition(0, NaN, 1, 1.0,
                                                  Matrix{ComplexF64}(I, 2, 2), true;
                                                  source_state=1)
    @test_throws ArgumentError LehmannTransition(0, 0.0, 1, 1.0,
                                                  Matrix{ComplexF64}(I, 2, 2), true)
    @test fixture.transitions[1].source_identity_explicit
    @test_throws ArgumentError LehmannPole(0.0, ComplexF64[0 1; 0 0])
    @test_throws ArgumentError LehmannPole(0.0, ComplexF64[1 0; 0 -1])

    β = 3.0
    result = accumulate_lehmann_poles(fixture.transitions;
                                      beta=β, mu=fixture.μ,
                                      included_mu=fixture.μin)
    @test result isa LehmannResult
    @test result.coverage_status == :complete
    @test result.diagnostics.ensemble_status == :finite_temperature
    @test length(result.poles) == 2
    expected_pole = fixture.epsilon - (fixture.μ - fixture.μin)
    @test all(pole.energy ≈ expected_pole for pole in result.poles)
    @test all(pole.residue ≈ pole.residue' for pole in result.poles)
    @test all(minimum(eigvals(Hermitian(pole.residue))) >= -1e-12
              for pole in result.poles)
    @test all(all(real.(diag(pole.residue)) .>= -1e-12)
              for pole in result.poles)

    # Independent pole/grid evaluation; the production evaluator is checked
    # only against this direct rational sum and not used to build the oracle.
    zgrid = ComplexF64[0.1 + 0.2im, 1.7 + 0.4im]
    expected_grid = g6_dense_grid(result.poles, zgrid)
    evaluated = evaluate_lehmann(result, zgrid)
    @test evaluated.values ≈ expected_grid atol=1e-12
    @test evaluated.diagnostics.grid_points == length(zgrid)
    @test_throws ArgumentError evaluate_lehmann(result, ComplexF64[])
    @test_throws ArgumentError evaluate_lehmann(result, ComplexF64[expected_pole])
    @test_throws ArgumentError evaluate_lehmann(result, ComplexF64[NaN + 0im])

    # Weighted addition+removal residues satisfy the one-particle
    # anticommutator sum rule exactly in this complete isolated model.
    total_residue = reduce(+, (pole.residue for pole in result.poles))
    @test total_residue ≈ fixture.residue atol=1e-12
end

@testset "G6 finite-temperature and explicit zero-temperature ensembles" begin
    R = ComplexF64[1.0 0.0; 0.0 1.0]
    transitions = [
        LehmannTransition(0, 0.0, 1, 2.0, R, true; source_state=1),
        LehmannTransition(0, 1.0, 1, 3.0, R, true; source_state=2),
    ]
    finite = accumulate_lehmann_poles(transitions; beta=2.0, mu=0.0,
                                      included_mu=0.0,
                                      coverage_status=:partial)
    @test finite.coverage_status == :partial
    @test finite.diagnostics.omitted_sectors == 1
    @test finite.diagnostics.ensemble_status == :finite_temperature
    @test length(finite.poles) == 2
    finite_weight_sum = sum(real(tr(pole.residue)) / 2 for pole in finite.poles)
    @test finite_weight_sum ≈ 1.0 atol=1e-12

    zero = accumulate_lehmann_poles(transitions; zero_temperature=true,
                                    mu=0.0, included_mu=0.0)
    @test zero.coverage_status == :complete
    @test zero.diagnostics.ensemble_status == :zero_temperature_degenerate
    @test length(zero.poles) == 1
    @test zero.poles[1].energy ≈ 2.0
    @test_throws ArgumentError accumulate_lehmann_poles(
        transitions; zero_temperature=true, beta=1.0)
    @test_throws ArgumentError accumulate_lehmann_poles(
        transitions; beta=Inf)
    @test_throws ArgumentError accumulate_lehmann_poles(
        transitions; beta=1.0, mu=NaN)
    @test_throws ArgumentError accumulate_lehmann_poles(
        transitions; zero_temperature=true, mu=NaN)
    @test_throws ArgumentError accumulate_lehmann_poles(
        transitions; beta=1.0, coverage_status=:invalid)

    # Two target poles originate from one source eigenstate.  Their residues
    # must receive one shared Boltzmann source weight; normalizing per pole
    # would produce a different spectral sum.
    R1 = ComplexF64[1.0 0.0; 0.0 0.0]
    R2 = ComplexF64[0.0 0.0; 0.0 1.0]
    R3 = ComplexF64[1.0 0.0; 0.0 1.0]
    grouped = [
        LehmannTransition(0, 0.0, 1, 2.0, R1, true; source_state=1),
        LehmannTransition(0, 0.0, 1, 3.0, R2, true; source_state=1),
        LehmannTransition(0, 1.0, 1, 5.0, R3, true; source_state=2),
    ]
    grouped_result = accumulate_lehmann_poles(grouped; beta=2.0)
    @test grouped_result.diagnostics.transition_count == 3
    w1 = 1 / (1 + exp(-2.0)); w2 = 1 - w1
    pole_by_energy = Dict(p.energy => p for p in grouped_result.poles)
    @test pole_by_energy[2.0].residue ≈ w1 .* R1 atol=1e-12
    @test pole_by_energy[3.0].residue ≈ w1 .* R2 atol=1e-12
    @test pole_by_energy[4.0].residue ≈ w2 .* R3 atol=1e-12

    @test_throws ArgumentError accumulate_lehmann_poles(
        grouped; beta=1.0, source_states=[(9, -1, 0.0)])
    @test_throws ArgumentError accumulate_lehmann_poles(
        grouped; beta=1.0, source_states=[(1, 0.0, 0.0),
                                           (1, 0.0, 1.0)])

    # Equal-energy source states still have distinct exact integer identities;
    # no Float64-energy fallback may collapse their Boltzmann groups.
    equal_energy = [
        LehmannTransition(0, 0.0, 1, 2.0, R1, true; source_state=101),
        LehmannTransition(0, 0.0, 1, 3.0, R2, true; source_state=202),
    ]
    equal_result = accumulate_lehmann_poles(equal_energy; beta=4.0)
    @test equal_result.diagnostics.source_state_count == 2
    @test length(equal_result.poles) == 2
    @test equal_result.poles[1].residue ≈ 0.5 .* R1 atol=1e-12
    @test equal_result.poles[2].residue ≈ 0.5 .* R2 atol=1e-12

    # Source identities remain exact integers rather than passing through a
    # lossy Float64 conversion at the 2^53 boundary.
    large_id = big(2)^53
    large_ids = [
        LehmannTransition(0, 0.0, 1, 1.0, R1, true; source_state=large_id),
        LehmannTransition(0, 1.0, 1, 2.0, R2, true; source_state=large_id + 1),
    ]
    large_result = accumulate_lehmann_poles(
        large_ids; beta=1.0,
        source_states=[(large_id, 0, 0.0), (large_id + 1, 0, 1.0)])
    @test large_result.diagnostics.source_state_count == 2
end

@testset "G6 exact requested-mu kappa and no double shift" begin
    R = ComplexF64[1.0;;]
    transition = LehmannTransition(0, 0.0, 1, 1.4, R, true; source_state=1)
    # The included frame is μin=0.4 and the requested frame is μ=0.9;
    # kappa gives 1.4 - (0.9-0.4) = 0.9 exactly once.
    result = accumulate_lehmann_poles([transition]; beta=2.0,
                                      mu=0.9, included_mu=0.4)
    @test length(result.poles) == 1
    @test result.poles[1].energy ≈ 0.9 atol=1e-12
    @test result.diagnostics.mu == 0.9
    @test result.diagnostics.included_mu == 0.4

    # V=0/U=0 isolated-pole limits are represented without broadening or
    # artificial companion poles.
    @test result.poles[1].residue[1, 1] ≈ 1.0
    zero_transition = LehmannTransition(0, 0.0, 1, 1.4,
                                        ComplexF64[0.0;;], true;
                                        source_state=1)
    @test zero_transition.residue[1, 1] == 0
end

@testset "G6 zero-source, coverage, and invalid-grid outcomes" begin
    Rzero = zeros(ComplexF64, 1, 1)
    zero_source = LehmannTransition(0, 0.0, 1, 1.0, Rzero, true;
                                    source_state=1)
    result = accumulate_lehmann_poles([zero_source]; beta=1.0,
                                      coverage_status=:partial)
    @test isempty(result.poles)
    @test result.coverage_status == :partial
    @test result.diagnostics.transition_count == 1
    @test result.diagnostics.omitted_sectors == 1
    @test_throws ArgumentError evaluate_lehmann(result, ComplexF64[0.5 + 0im])
    @test_throws ArgumentError accumulate_lehmann_poles(LehmannTransition[];
                                                       beta=1.0)
end
