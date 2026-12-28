@testset "Discrete self-energy for a complex interacting impurity" begin
    U = 0.8
    fixture = g4_fixture(; U=[0.0 U; U 0.0])
    included_mu, mu = 0.2, 0.47
    truncation = StrictChargeTransfer(2)
    solver = CISolver(fixture.reference; truncation,
        energy_convention=EnergyConvention(included_mu), subspace_policy=g6_policy())
    zgrid = ComplexF64[0.7im, 2.1im]
    kwargs = (; zero_temperature=true, mu, included_mu, zgrid,
              coverage_status=:complete, coverage_certified=true)
    workspace = CIWorkspace()
    dyson = solve!(workspace, solver, fixture.problem,
        CIGreensRequest((2,); self_energy=true, kwargs...))
    indices = [2, 1]
    result = solve!(workspace, solver, fixture.problem,
        CIGreensRequest((2,); indices, self_energy=SymmetricImprovedEstimator(), kwargs...))

    @test result isa CIGreensResult
    @test result.green ≈ dyson.green[indices, indices, :] atol=1e-7
    @test result.self_energy ≈ dyson.self_energy[indices, indices, :] atol=1e-7
    discrete = result.discrete_self_energy
    @test !isempty(discrete.poles)
    @test all(minimum(eigvals(Hermitian(pole.residue))) >=
              -1e-12 * max(1, norm(pole.residue, Inf)) for pole in discrete.poles)

    # The dense removal weights sum to rho[i,j] = <a_j† a_i>.
    H = g4_dense_aim(fixture)
    source = ConfigSpace(2, 2, fixture.reference, 2, truncation)
    removal = g6_dense_source(source, H, 2, 1, 1, indices, false)
    rho = sum(pole.residue for pole in removal)
    @test discrete.hartree_fock ≈ U * (tr(rho) * I - rho) atol=1e-7
end

@testset "Discrete self-energy for the thermal GUGA Hubbard atom" begin
    U, epsilon = 0.9, -0.15
    fixture = g4_fixture(; bath_energies=[0.8, 0.8],
        couplings=[[0.0, 0.0], [0.0, 0.0]],
        h_loc=[epsilon 0.0; 0.0 epsilon], U=[0.0 U; U 0.0])
    included_mu, mu, beta = 0.12, 0.32, 1.7
    solver = CISolver(fixture.reference; truncation=StrictChargeTransfer(0),
        energy_convention=EnergyConvention(included_mu), subspace_policy=g6_policy())
    spin_pairing = SpinPairing(((1, 2),), ((1, 2),))
    starts = (CIGreensStart(0; spin_sector=TotalSpin(0)),
              CIGreensStart(1; spin_sector=TotalSpin(1)),
              CIGreensStart(2; spin_sector=TotalSpin(0)))
    workspace = CIWorkspace()
    result = solve!(workspace, solver, fixture.problem,
        CIGreensRequest(starts; spin_pairing, indices=[2], beta, mu, included_mu,
            self_energy=SymmetricImprovedEstimator(), coverage_status=:complete,
            coverage_certified=true))

    @test result isa CIGreensResult
    @test all(lane.space isa GUGASpace for lane in workspace.lanes)
    @test result.grid === nothing && result.green === nothing && result.self_energy === nothing

    # Empty bath at CT0 leaves one singlet, one doublet, and one singlet.
    xi = epsilon - (mu - included_mu)
    w1, w2 = exp(-beta * xi), exp(-beta * (2xi + U))
    n = (w1 + w2) / (1 + 2w1 + w2)
    hf, residue, energy = U * n, U^2 * n * (1 - n), xi + U * (1 - n)
    discrete = result.discrete_self_energy
    @test discrete.hartree_fock ≈ fill(hf, 1, 1) atol=1e-10
    @test sum(pole.residue[1, 1] for pole in discrete.poles) ≈ residue atol=1e-10

    zgrid = ComplexF64[0.6im, 1.4im]
    sigma = evaluate_self_energy(discrete, zgrid)
    @test sigma ≈ reshape(hf .+ residue ./ (zgrid .- energy), 1, 1, :) atol=1e-7
    green = [sum(pole.residue[1, 1] / (z - pole.energy) for pole in result.poles)
             for z in zgrid]
    @test green ≈ (1 - n) ./ (zgrid .- xi) .+ n ./ (zgrid .- xi .- U) atol=1e-7
end

@testset "Noninteracting impurity has no SIE poles even with a truncated bath" begin
    fixture = g4_fixture()
    solver = CISolver(fixture.reference; truncation=StrictChargeTransfer(1),
        energy_convention=EnergyConvention(0.0), subspace_policy=g6_policy())
    result = solve!(CIWorkspace(), solver, fixture.problem,
        CIGreensRequest((2,); zero_temperature=true, zgrid=ComplexF64[0.7im],
            self_energy=SymmetricImprovedEstimator(), coverage_status=:complete,
            coverage_certified=true))

    @test result isa CIGreensResult
    @test isempty(result.discrete_self_energy.poles)
    @test result.self_energy ≈ zeros(ComplexF64, 2, 2, 1) atol=1e-10
end
