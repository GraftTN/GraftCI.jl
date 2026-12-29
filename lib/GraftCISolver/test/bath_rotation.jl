include("bath_oracle.jl")

function bath_spectrum(sector)
    H = sector.hamiltonian
    n = length(sector.space)
    matrix = zeros(ComplexF64, n, n)
    e = zeros(ComplexF64, n)
    ws = GraftCIOperators.action_workspace(H, 1)
    for j in 1:n
        e[j] = 1
        mul!(view(matrix, :, j), H, e, 1, 0, ws)
        e[j] = 0
    end
    eigvals(Hermitian(matrix))
end

function check_bath_rotation(complex_case)
    f = bath_fixture(complex_case)
    beta, mu, included_mu = 2.4, 0.13, 0.06
    zgrid = ComplexF64[0.57im, 1.41im, 3.2im]
    indices = [3, 1, 2]
    policy = SubspaceIterationPolicy(block_size=4, max_subspace=128, restart_keep=12,
        max_iterations=400, max_matvecs=50_000, max_bytes=600_000_000,
        residual_atol=1e-12, residual_rtol=1e-12, orthogonality_atol=1e-13,
        orthogonality_rtol=1e-13)
    solver(basis, M) = CISolver(basis; truncation=StrictChargeTransfer(M),
        energy_convention=EnergyConvention(included_mu), subspace_policy=policy)
    sz = ((2, 0), (3, 1), (3, -1))
    det = Tuple(CIGreensStart(N; spin_sector=SpinZ(m)) for (N, m) in sz)
    su2 = (CIGreensStart(2; spin_sector=TotalSpin(0)), CIGreensStart(3; spin_sector=TotalSpin(1)))
    thermal(s, starts) = thermal_ensemble(s, f.problem, starts; beta, mu, spin_pairing=f.pairing)
    function response(s, ensemble; dyson=false, workspace=CIWorkspace())
        request = dyson ? CIGreensRequest(ensemble; zgrid, self_energy=true) :
            CIGreensRequest(ensemble; zgrid, indices, self_energy=SymmetricImprovedEstimator())
        result = solve!(workspace, s, f.problem, request)
        result isa CIGreensResult || error("Green response terminated: $(result.reason) $(result.sector_status)")
        @test result.coverage_status == :complete
        @test result.diagnostics.thermodynamic_coverage == :partial
        @test all(status -> status in (:converged, :zero_source), result.sector_status)
        @test all(isfinite, result.green) && all(isfinite, result.self_energy)
        result
    end
    errors = Dict{Symbol,Float64}()
    function compare(name, a, b, tol=1e-7)
        err = maximum(abs, a - b)
        errors[name] = max(get(errors, name, 0.0), err)
        @test isfinite(err) && err <= tol
    end
    W0 = Matrix{ComplexF64}(I, 8, 8)
    direct(W, M) = bath_trace([bath_ed(f, W, M, N, m) for (N, m) in sz], beta, mu - included_mu)
    M = 3
    star = solver(f.reference, M)
    pilot = thermal(star, su2)
    members = thermal(star, det)
    oracle = direct(W0, M)
    D = bath_rdm(oracle)
    @test maximum(abs, D[5:8, 9:12]) > 1e-7
    for ensemble in (pilot, members)
        compare(:bath_rdm, bath_density(ensemble), D[5:12, 5:12], 1e-10)
        compare(:impurity, ensemble.impurity_density, D[1:4, 1:4])
        compare(:charge, tr(ensemble.bath_density) + tr(ensemble.impurity_density),
            sum(s.N * sum(w) for (s, w) in zip(oracle.sectors, oracle.weights)), 1e-10)
        compare(:partition, ensemble.partition * exp(-beta * ensemble.minimum_energy), oracle.partition)
        @test ensemble.provenance.coverage == :partial
    end
    compare(:weights, pilot.weights, [members.weights[1], sum(members.weights[2:3])], 1e-10)
    @test all(s -> s.space isa GUGASpace, pilot.sectors)
    if complex_case
        # A global per-member cut can exclude an entire candidate sector.
        K = sort!([s.values[j] - (mu - included_mu) * s.N
                   for s in oracle.sectors[1:2] for j in 1:2])
        selected = thermal_ensemble(star, f.problem, su2; beta, mu, spin_pairing=f.pairing,
            relative_cutoff=exp(-beta * (K[2] - K[1]) / 2))
        @test length(selected.sectors) == 1
        compare(:selected_minimum, selected.minimum_energy, K[1])
        @test_throws CIPreflightError thermal_ensemble(star, f.problem, su2;
            beta, mu, spin_pairing=f.pairing, relative_cutoff=1e-12)
    end
    frame = natural_bath_frame(f.problem, pilot)
    W = frame.rotation
    spatial = W[1:2:end, 1:2:end]
    @test W == kron(spatial, Matrix(I, 2, 2))
    @test frame.reference.occupied == f.reference.occupied
    @test frame.provenance.weights == pilot.weights
    block = only(frame.diagnostics.blocks)
    @test block.rank == 2 && block.gap > 0
    @test all(x -> -1e-10 <= x <= 1 + 1e-10, block.occupations)
    @test issorted(block.occupations; rev=true)
    compare(:unitary, W' * W, W0, 1e-10)
    Dspin = (D[5:2:11, 5:2:11] + D[6:2:12, 6:2:12]) / 2
    compare(:occupations, block.occupations, reverse(eigvals(Hermitian(Dspin))), 1e-10)
    compare(:projector, frame.diagnostics.projector, spatial[:, 1:2] * spatial[:, 1:2]', 1e-10)
    compare(:cost, frame.diagnostics.cost_after,
        2 + real(tr(Dspin)) - 2sum(block.occupations[1:2]), 1e-10)
    @test frame.diagnostics.cost_after < frame.diagnostics.cost_before
    @test_throws ArgumentError natural_bath_frame(f.problem, f.reference,
        0.5 * Matrix(I, 4, 4); spin_pairing=f.pairing)
    h, V = f.h0[5:12, 5:12], f.h0[1:4, 5:12]
    @test ishermitian(frame.h) && !iszero(frame.h[1:4, 5:8])
    @test isdiag(frame.h[1:4, 1:4]) && isdiag(frame.h[5:8, 5:8])
    compare(:bath_h, W * frame.h * W', h, 1e-10)
    compare(:coupling, frame.V * W', V, 1e-10)
    for z in zgrid
        compare(:delta, V * ((z*I - h) \ V'), frame.V * ((z*I - frame.h) \ frame.V'), 1e-10)
    end
    lift = bath_lift_report(f.problem, ChargeU1(f.layout); frame)
    @test lift.certified && !isempty(lift.diagnostics.bath_hopping_support)

    # Non-diagonal within-side gauges must not alter any finite-M observables.
    R = [0.8 -0.6; 0.6 0.8]
    within = CIBathFrame(f.problem, f.reference, kron(Matrix(I, 2, 2), R); spin_pairing=f.pairing)
    side = solver(within, M)
    same = thermal(side, su2)
    baseline = response(star, pilot)
    unchanged = response(side, same)
    compare(:within_G, unchanged.green, baseline.green)
    compare(:within_sigma, unchanged.self_energy, baseline.self_energy)
    compare(:within_density, same.impurity_density, pilot.impurity_density)
    compare(:within_bath, bath_density(same), bath_density(pilot))
    for (a, b) in zip(same.sectors, pilot.sectors)
        compare(:within_spectrum, bath_spectrum(a), bath_spectrum(b))
    end

    rotated = solver(frame, M)
    rotated_members = thermal(rotated, det)
    rotated_su2 = thermal(rotated, su2)
    projected = direct(W, M)
    projected_D = bath_rdm(projected)
    for (a, b, e) in zip(rotated_members.sectors, members.sectors, projected.sectors)
        @test length(a.space) == length(b.space) == length(e.states)
        compare(:projected_spectrum, bath_spectrum(a), e.values)
    end
    for (a, b) in zip(rotated_su2.sectors, pilot.sectors)
        @test length(a.space) == length(b.space)
    end
    expected_G = bath_green(f, W, M, projected, indices, zgrid)
    workspace = CIWorkspace()
    for ensemble in (rotated_members, rotated_su2)
        compare(:projected_density, ensemble.impurity_density, projected_D[1:4, 1:4])
        compare(:projected_bath, ensemble.bath_density, projected_D[5:12, 5:12])
        result = response(rotated, ensemble; workspace)
        compare(:projected_G, result.green, expected_G)
        hf = f.U .* real.(diag(projected_D)[[4, 2, 1]])
        compare(:Hartree, result.discrete_self_energy.hartree_fock, Diagonal(hf))
        for A in (result.green, result.self_energy), g in eachslice(A; dims=3)
            @test eigmax(Hermitian((g - g') / (2im))) <= 1e-7
        end
    end
    # Same dimensions and occupied slots are not proof of physical identity.
    before = workspace.state
    @test_throws CIPreflightError solve!(workspace, star, f.problem, CIGreensRequest(pilot; zgrid))
    @test workspace.state === before
    @test_throws CIPreflightError solve!(CIWorkspace(), rotated, f.problem, CIGreensRequest(pilot; zgrid))
    @test_throws ArgumentError compile_transition(pilot.sectors[1].space,
        rotated_su2.sectors[2].space, (Create(1),))
    req = CISolveRequest(TargetIrrep(ChargeU1(f.layout), GraftCISolver.U1Irrep(2)),
        Lowest(1); spin_pairing=f.pairing, spin_sector=TotalSpin(0))
    seed = solve!(CIWorkspace(), star, f.problem, req).seed
    @test_throws CIPreflightError solve!(CIWorkspace(), rotated, f.problem, req; initial_subspace=seed)

    # Full CI removes the bath truncation, not the selected thermal window.
    full_star, full_rot = solver(f.reference, 8), solver(frame, 8)
    a, b = thermal(full_star, su2), thermal(full_rot, su2)
    for (sa, sb) in zip(a.sectors, b.sectors)
        compare(:full_spectrum, bath_spectrum(sa), bath_spectrum(sb))
    end
    full = direct(W0, 8)
    full_D = bath_rdm(full)
    full_G = bath_green(f, W0, 8, full, indices, zgrid)
    for ensemble in (a, b)
        compare(:full_impurity, ensemble.impurity_density, full_D[1:4, 1:4])
        compare(:full_bath, bath_density(ensemble), full_D[5:12, 5:12])
    end
    unrot = response(full_star, a)
    rot = response(full_rot, b)
    dyson = response(full_rot, b; dyson=true)
    compare(:full_G, unrot.green, full_G)
    compare(:full_G, rot.green, full_G)
    compare(:full_sigma, rot.self_energy, unrot.self_energy)
    compare(:full_Dyson, dyson.self_energy[indices, indices, :], rot.self_energy)
    complete = bath_full_thermal(f, W0, beta, mu - included_mu)
    @test complete.partition > full.partition
    println("bath rotation complex=", complex_case, " maxima=", sort!(collect(errors); by=first),
        " pilot_cost_per_spin=", (frame.diagnostics.cost_before, frame.diagnostics.cost_after),
        " selected_vs_full_thermal_density=", maximum(abs, full_D - complete.rdm))
end

@testset "Thermal bath rotation: real and complex projected Fock oracles" begin
    for complex_case in (false, true)
        @testset "complex=$complex_case" begin
            check_bath_rotation(complex_case)
        end
    end
end
