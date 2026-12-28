@testset "Spin-resolved CI and finite-temperature Green functions" begin
    v = 0.41 + 0.23im
    fixture = g4_fixture(; bath_energies=[-0.55, -0.55],
        couplings=[[0, v], [v, 0]], h_loc=[-0.2 0.0; 0.0 -0.2], U=[0.0 0.8; 0.8 0.0])
    # Bath mode order is down, up; impurity mode order is up, down.
    pairing = SpinPairing(((1, 2),), ((2, 1),))
    truncation = StrictChargeTransfer(2)
    included_mu, mu, beta = 0.2, 0.6, 1.3
    energy_convention = EnergyConvention(included_mu)
    subspace_policy = SubspaceIterationPolicy(block_size=2, max_subspace=16,
        restart_keep=6, max_matvecs=20_000, residual_atol=1e-9, residual_rtol=1e-8)
    solver = CISolver(fixture.reference; truncation, energy_convention, subspace_policy)
    H = g4_dense_aim(fixture)
    spaces = [ConfigSpace(2, 2, fixture.reference, n, truncation) for n in 0:4]
    manifold = TargetIrrep(ChargeU1(fixture.layout), GraftCISolver.U1Irrep(2))

    @testset "Davidson energies and spin multiplicities" begin
        space = spaces[3]
        dense = g6_sector_dense(H, space)
        spin = g4_spin_oracle(space, pairing)
        two_sz = 2 .* real.(diag(spin.sz))
        workspace = CIWorkspace()
        for (reduction, labels) in ((SpinZ, (-2, 0, 2)), (TotalSpin, (0, 2)))
            spectrum = Float64[]
            for label in labels
                rows = findall(==(label), two_sz)
                block = dense[rows, rows]
                multiplicity = 1
                if reduction === TotalSpin
                    # Restrict the dense highest-weight block to S² = S(S+1).
                    s2 = eigen(Hermitian(spin.s2[rows, rows]))
                    s = label / 2
                    vectors = s2.vectors[:, findall(x -> isapprox(x, s * (s + 1); atol=1e-9), s2.values)]
                    block = vectors' * block * vectors
                    multiplicity = label + 1
                end
                expected = eigvals(Hermitian(block))
                result = solve!(workspace, solver, fixture.problem,
                    CISolveRequest(manifold, Lowest(length(expected));
                        spin_pairing=pairing, spin_sector=reduction(label)))
                @test result isa CIRitzSolveResult
                if reduction === TotalSpin
                    @test result.seed.space isa GUGASpace
                end
                @test result.values ≈ expected atol=1e-9 rtol=1e-8
                @test all(result.residuals .< 1e-8)
                append!(spectrum, repeat(result.values, inner=multiplicity))
            end
            @test sort!(spectrum) ≈ eigvals(Hermitian(dense)) atol=1e-9 rtol=1e-8
        end

        # A nonclosed reference must not replace an already committed lane.
        open_solver = CISolver(BathReference([true, false]);
            truncation, energy_convention, subspace_policy)
        before = workspace.state
        @test_throws CIPreflightError solve!(workspace, open_solver, fixture.problem,
            CISolveRequest(manifold, Lowest(1); spin_pairing=pairing, spin_sector=TotalSpin(0)))
        @test workspace.state === before

        spin_mixing = ImpurityOneBody([-0.2 0.1im; -0.1im -0.2], fixture.layout)
        bad_problem = ImpurityProblem(fixture.bath, spin_mixing, fixture.interaction, fixture.symmetry)
        empty_workspace = CIWorkspace()
        before = empty_workspace.state
        @test_throws CIPreflightError solve!(empty_workspace, solver, bad_problem,
            CISolveRequest(manifold, Lowest(1); spin_pairing=pairing, spin_sector=SpinZ(0)))
        @test empty_workspace.state === before
    end

    @testset "Full thermal trace and fermion sum rule" begin
        indices = [3, 1, 2]
        zgrid = ComplexF64[0.4im, 1.1 + 0.9im]
        kwargs = (; indices, zgrid, beta, mu, included_mu,
                    coverage_status=:complete, coverage_certified=true)
        charge_starts = Tuple(CIGreensStart(n, collect(1:binomial(4, n))) for n in 0:4)
        sz_starts = Tuple(CIGreensStart(nup + ndown, collect(1:(binomial(2, nup) * binomial(2, ndown)));
                              spin_sector=SpinZ(nup - ndown)) for nup in 0:2 for ndown in 0:2)
        su2_starts = Tuple(CIGreensStart(n, collect(1:dim); spin_sector=TotalSpin(two_s))
            for (n, two_s, dim) in ((0, 0, 1), (1, 1, 2), (2, 0, 3), (2, 2, 1), (3, 1, 2), (4, 0, 1)))

        # The existing dense CAR oracle gives compiled-frame poles. Use the
        # grand energy both in the Boltzmann weights and in the pole shift.
        delta_mu = mu - included_mu
        weights = [exp.(-beta .* (eigvals(Hermitian(g6_sector_dense(H, spaces[n + 1]))) .- delta_mu * n))
                   for n in 0:4]
        partition = sum(sum, weights)
        expected = zeros(ComplexF64, length(indices), length(indices), length(zgrid))
        for n in 0:4, state in eachindex(weights[n + 1]), addition in (true, false)
            target = n + (addition ? 1 : -1)
            0 <= target <= 4 || continue
            weight = weights[n + 1][state] / partition
            for pole in g6_dense_source(spaces[n + 1], H, n, target, state, indices, addition),
                (k, z) in enumerate(zgrid)
                expected[:, :, k] .+= weight .* pole.residue ./ (z - (pole.energy - delta_mu))
            end
        end

        workspace = CIWorkspace()
        charge = solve!(workspace, solver, fixture.problem, CIGreensRequest(charge_starts; kwargs...))
        @test charge isa CIGreensResult
        @test charge.diagnostics.thermodynamic_coverage == :complete
        @test charge.green ≈ expected atol=1e-7
        for starts in (sz_starts, su2_starts)
            result = solve!(workspace, solver, fixture.problem,
                CIGreensRequest(starts; spin_pairing=pairing, kwargs...))
            @test result isa CIGreensResult
            @test result.diagnostics.thermodynamic_coverage == :complete
            @test result.diagnostics.indices == indices
            @test result.green ≈ charge.green atol=1e-7
            @test reduce(+, (pole.residue for pole in result.poles)) ≈ I(length(indices)) atol=1e-7
        end
        direct = workspace.last_result
        @test all(s.space isa GUGASpace for s in workspace.lanes)
        projection = CISolver(fixture.reference; truncation, energy_convention,
                              subspace_policy, spin_basis=CSFSpace)
        reference = solve!(workspace, projection, fixture.problem,
            CIGreensRequest(su2_starts; spin_pairing=pairing, kwargs...))
        @test all(s.space isa CSFSpace for s in workspace.lanes)
        @test direct.green ≈ reference.green atol=1e-7
    end
end
