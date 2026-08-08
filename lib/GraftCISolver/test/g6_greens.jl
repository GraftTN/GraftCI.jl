using Test
using LinearAlgebra
using GraftCIBasis
using GraftCIOperators
using GraftCISubspaces
using GraftCIEnsembles: LehmannPole
using GraftImpurityFoundations
using GraftImpurityBaths
using GraftImpurityInteractions
using GraftImpurityProblems
using GraftCISolver

isdefined(@__MODULE__, :g4_fixture) || include("fixtures.jl")

g6_policy() = SubspaceIterationPolicy(block_size=2, max_subspace=16,
                                      restart_keep=4, max_iterations=120,
                                      max_matvecs=20_000, max_bytes=10^8,
                                      residual_atol=1e-9,
                                      residual_rtol=1e-8)

function g6_car(bits::UInt64, factors::Tuple)
    state = bits
    phase = 1.0
    for factor in factors
        mask = UInt64(1) << (factor.index - 1)
        below = factor.index == 1 ? UInt64(0) : mask - UInt64(1)
        isodd(count_ones(state & below)) && (phase = -phase)
        if factor isa Create
            state & mask != 0 && return nothing
            state |= mask
        else
            state & mask == 0 && return nothing
            state &= ~mask
        end
    end
    state, phase
end

function g6_sector_dense(H, space)
    nbits = space.n_impurity + space.n_bath
    states = [Int(configuration_bitpattern(s)) + 1 for s in configurations(space)]
    H[states, states]
end

function g6_dense_source(space, H, charge, target_charge, source_index,
                         indices, addition)
    source_H = Hermitian(g6_sector_dense(H, space))
    source_eigen = eigen(source_H)
    source_energy = source_eigen.values[source_index]
    source_vector = source_eigen.vectors[:, source_index]
    dest = ConfigSpace(space.n_bath, space.n_impurity, space.reference,
                       target_charge, space.policy)
    dest_H = eigen(Hermitian(g6_sector_dense(H, dest)))
    nbits = space.n_impurity + space.n_bath
    poles = LehmannPole[]
    for target_index in eachindex(dest_H.values)
        q = zeros(ComplexF64, length(indices))
        for (column, mode) in enumerate(indices)
            image = zeros(ComplexF64, length(dest))
            for (source_row, state) in enumerate(configurations(space))
                bits = UInt64(configuration_bitpattern(state))
                output = g6_car(bits, addition ? (Create(mode),) : (Annihilate(mode),))
                output === nothing && continue
                destination_state = configuration_from_bits(output[1], nbits)
                destination_row = GraftCIBasis.rank(dest, destination_state)
                destination_row == 0 && continue
                image[destination_row] += output[2] * source_vector[source_row]
            end
            q[column] = dot(view(dest_H.vectors, :, target_index), image)
        end
        # Greater/addition uses q_i* q_j; lesser/removal uses q_i q_j* per
        # G<(z)_{ij}=<f_j†(z-K)^{-1}f_i>.  Keeping the orientation distinct is
        # what makes the independent anticommutator sum equal identity.
        residue = addition ? conj.(q) * transpose(q) : q * conj.(transpose(q))
        # Round-off in the independently diagonalized destination/source
        # vectors can leave a tiny anti-Hermitian component.  LehmannPole's
        # contract is exact Hermiticity, so symmetrize the oracle residue
        # before constructing the typed pole (without relying on production).
        residue = (residue + residue') / 2
        all(iszero, residue) && continue
        target_energy = dest_H.values[target_index]
        push!(poles, LehmannPole(addition ? target_energy - source_energy :
                                 source_energy - target_energy, residue))
    end
    poles
end

function g6_dense_h0(fixture)
    nimp = length(fixture.layout.flavors)
    nbath = length(fixture.orbitals)
    H0 = zeros(ComplexF64, nimp + nbath, nimp + nbath)
    H0[1:nimp, 1:nimp] .= ComplexF64.(fixture.local_term.matrix)
    for q in 1:nbath
        mode = nimp + q
        H0[mode, mode] = fixture.orbitals.energies[q]
        for p in 1:nimp
            value = fixture.orbitals.couplings[q][p]
            H0[p, mode] = value
            H0[mode, p] = conj(value)
        end
    end
    H0
end

@testset "G6 canonical sector request and independent dense Lehmann oracle" begin
    fixture = g4_fixture()
    solver = CISolver(fixture.reference;
                      truncation=StrictChargeTransfer(10),
                      energy_convention=EnergyConvention(0.2),
                      subspace_policy=g6_policy())
    indices = collect(1:4)
    zgrid = ComplexF64[20.0 + 0.3im, 21.0 + 0.4im]
    request = CIGreensRequest((2,); indices, addition=true, removal=true,
                              beta=1.0, mu=0.6, included_mu=0.2,
                              zgrid, source_states=[1],
                              coverage_status=:complete,
                              coverage_certified=true)
    workspace = CIWorkspace()
    result = solve!(workspace, solver, fixture.problem, request)
    @test result isa CIGreensResult
    @test result.coverage_status == :complete
    @test result.grid == zgrid
    @test size(result.green) == (4, 4, length(zgrid))
    @test result.self_energy === nothing
    @test result.diagnostics.indices == indices
    @test result.diagnostics.requested_mu == 0.6
    @test result.diagnostics.included_mu == 0.2
    @test result.diagnostics.coverage_scope == :requested_source_set
    @test result.diagnostics.thermodynamic_coverage == :partial
    @test result.diagnostics.part_diagnostics isa Tuple
    @test !isempty(result.diagnostics.part_diagnostics)
    for part in result.diagnostics.part_diagnostics
        @test hasproperty(part, :source_charge)
        @test hasproperty(part, :source_state)
        @test hasproperty(part, :addition)
        @test hasproperty(part, :target_charge)
        @test length(part.source_norms) == length(indices)
        @test length(part.zero_source) == length(indices)
        @test all(isfinite, part.source_norms)
        @test all(x -> x isa Bool, part.zero_source)
        @test part.resolver_status in (:converged, :zero_source)
    end
    @test result.identities.request isa RequestIdentity
    @test all(pole.residue ≈ pole.residue' for pole in result.poles)
    @test all(minimum(eigvals(Hermitian(pole.residue))) >= -1e-10
              for pole in result.poles)
    @test all(all(real.(diag(pole.residue)) .>= -1e-10)
              for pole in result.poles)
    @test workspace.workspace_generation == 1

    # Independent dense AIM eigensystems and CAR actions for the same full
    # strict-transfer sector provide the pole/residue oracle.  The source is
    # exactly the first returned ground state requested by source_states=[1].
    H = g4_dense_aim(fixture)
    source_space = ConfigSpace(2, 2, fixture.reference, 2,
                               StrictChargeTransfer(10))
    dense_poles = vcat(
        g6_dense_source(source_space, H, 2, 3, 1, indices, true),
        g6_dense_source(source_space, H, 2, 1, 1, indices, false))
    # Convert the independent physical-frame poles to the requested grand
    # frame exactly once: Δμ = 0.6 - 0.2, and every adjacent sector differs
    # from N=2 by one particle.
    dense_grid = zeros(ComplexF64, 4, 4, length(zgrid))
    for (k, z) in enumerate(zgrid), pole in dense_poles
        dense_grid[:, :, k] .+= pole.residue ./ (z - (pole.energy - 0.4))
    end
    @test result.green ≈ dense_grid atol=1e-7
    @test reduce(+, (pole.residue for pole in result.poles)) ≈
          reduce(+, (pole.residue for pole in dense_poles)) atol=1e-7
    @test reduce(+, (pole.residue for pole in result.poles)) ≈
          Matrix{ComplexF64}(I, 4, 4) atol=1e-7

    @test all(isfinite, result.green)

    # The explicit start object is the canonical per-sector state-set API;
    # charge-only integers remain a shorthand for a one-state start.
    start_request = CIGreensRequest((CIGreensStart(2, [1]),);
                                    indices, addition=true, removal=true,
                                    beta=1.0, mu=0.6, included_mu=0.2,
                                    zgrid, source_states=nothing,
                                    coverage_status=:complete,
                                    coverage_certified=true)
    start_result = solve!(CIWorkspace(), solver, fixture.problem,
                          start_request)
    @test start_result isa CIGreensResult
    @test start_result.green ≈ result.green atol=1e-8
    @test start_result.diagnostics.coverage_scope == :requested_source_set
    @test start_result.diagnostics.thermodynamic_coverage == :partial
    @test_throws ArgumentError CIGreensStart(2, [0])

    # A repeated request reuses the certified starting-sector lane while
    # retaining the same structural request identity.  A changed physical
    # problem must be rejected against that snapshot without mutating it.
    reuse_request = CIGreensRequest((2,); indices=[1], addition=true,
                                    removal=false, beta=1.0, mu=0.6,
                                    included_mu=0.2,
                                    zgrid=ComplexF64[25.0 + 0.3im],
                                    source_states=[1],
                                    coverage_status=:complete,
                                    coverage_certified=true)
    reuse_workspace = CIWorkspace()
    reused_first = solve!(reuse_workspace, solver, fixture.problem,
                          reuse_request)
    first_generation = reuse_workspace.workspace_generation
    reused_second = solve!(reuse_workspace, solver, fixture.problem,
                           reuse_request)
    @test first_generation == 1
    @test reuse_workspace.workspace_generation == first_generation + 1
    @test reused_second.identities.request == reused_first.identities.request
    @test reused_second.green == reused_first.green
    changed_fixture = g4_fixture(h_loc=[-0.1 0.07 + 0.03im;
                                         0.07 - 0.03im 0.25])
    changed_error = try
        solve!(reuse_workspace, solver, changed_fixture.problem, reuse_request)
        nothing
    catch exception
        exception
    end
    @test changed_error isa CIPreflightError
    @test changed_error.reason == :snapshot_identity
    @test reuse_workspace.workspace_generation == first_generation + 1

    # Cached lanes are keyed by the full solver identity, not merely the
    # physical problem.  A changed action policy, iterative policy, truncation,
    # or included-energy convention may either rematerialize a fresh sector
    # or reject before mutating the workspace; silently reusing stale vectors
    # is forbidden.
    cache_workspace = CIWorkspace()
    cache_first = solve!(cache_workspace, solver, fixture.problem, reuse_request)
    cache_cases = (
        CISolver(fixture.reference;
                 action_policy=ActionPolicy(ThreadedRows(), 1),
                 truncation=StrictChargeTransfer(10),
                 energy_convention=EnergyConvention(0.2),
                 subspace_policy=g6_policy()),
        CISolver(fixture.reference;
                 truncation=StrictChargeTransfer(10),
                 energy_convention=EnergyConvention(0.2),
                 subspace_policy=SubspaceIterationPolicy(max_subspace=8,
                                                          max_iterations=120,
                                                          max_matvecs=20_000,
                                                          max_bytes=10^8)),
        CISolver(fixture.reference;
                 truncation=StrictChargeTransfer(2),
                 energy_convention=EnergyConvention(0.2),
                 subspace_policy=g6_policy()),
        CISolver(fixture.reference;
                 truncation=StrictChargeTransfer(10),
                 energy_convention=EnergyConvention(0.4),
                 subspace_policy=g6_policy()),
    )
    for changed_solver in cache_cases
        before_generation = cache_workspace.workspace_generation
        changed_outcome = try
            solve!(cache_workspace, changed_solver, fixture.problem, reuse_request)
        catch exception
            exception
        end
        if changed_outcome isa CIGreensResult
            @test cache_workspace.workspace_generation == before_generation + 1
            @test changed_outcome.identities.solver_policy !=
                  cache_first.identities.solver_policy
        else
            @test changed_outcome isa CIPreflightError
            @test cache_workspace.workspace_generation == before_generation
        end
    end

    # Requesting state 2 after a cached one-root sector must rematerialize at
    # least two source vectors; it may not fail as an out-of-range source ID.
    state2_request = CIGreensRequest((2,); indices=[1], addition=true,
                                     removal=false, beta=1.0, mu=0.6,
                                     included_mu=0.2,
                                     zgrid=ComplexF64[25.0 + 0.3im],
                                     source_states=[2],
                                     coverage_status=:complete,
                                     coverage_certified=true)
    state2_before = cache_workspace.workspace_generation
    state2_outcome = solve!(cache_workspace, solver, fixture.problem,
                            state2_request)
    @test state2_outcome isa CIGreensResult
    @test cache_workspace.workspace_generation == state2_before + 1
    @test size(first(cache_workspace.lanes).vectors, 2) >= 2
end

@testset "G6 Green serial and threaded ActionPolicy agreement" begin
    fixture = g4_fixture()
    serial_solver = CISolver(fixture.reference;
                             action_policy=ActionPolicy(SerialRows(), 1),
                             truncation=StrictChargeTransfer(10),
                             energy_convention=EnergyConvention(0.2),
                             subspace_policy=g6_policy())
    threaded_threads = max(1, min(Base.Threads.nthreads(), 2))
    threaded_solver = CISolver(fixture.reference;
                               action_policy=ActionPolicy(ThreadedRows(),
                                                           threaded_threads),
                               truncation=StrictChargeTransfer(10),
                               energy_convention=EnergyConvention(0.2),
                               subspace_policy=g6_policy())
    request = CIGreensRequest((2,); indices=collect(1:4), addition=true,
                              removal=true, beta=1.0, mu=0.6,
                              included_mu=0.2,
                              zgrid=ComplexF64[18.0 + 0.4im],
                              source_states=[1],
                              coverage_status=:complete,
                              coverage_certified=true)
    serial_result = solve!(CIWorkspace(), serial_solver, fixture.problem,
                           request)
    threaded_result = solve!(CIWorkspace(), threaded_solver, fixture.problem,
                             request)
    @test serial_result isa CIGreensResult
    @test threaded_result isa CIGreensResult
    @test threaded_result.green == serial_result.green
    @test [(pole.energy, pole.residue) for pole in threaded_result.poles] ==
          [(pole.energy, pole.residue) for pole in serial_result.poles]
    @test threaded_result.identities.request == serial_result.identities.request
end

@testset "G6 requested-mu Sigma and full-matrix-only rule" begin
    fixture = g4_fixture()
    solver = CISolver(fixture.reference;
                      truncation=StrictChargeTransfer(10),
                      energy_convention=EnergyConvention(0.2),
                      subspace_policy=g6_policy())
    zgrid = ComplexF64[30.0 + 0.2im]
    request = CIGreensRequest((2,); indices=collect(1:4),
                              addition=true, removal=true, beta=1.0,
                              mu=0.6, included_mu=0.2, zgrid=zgrid,
                              self_energy=true, source_states=[1],
                              coverage_status=:complete,
                              coverage_certified=true)
    result = solve!(CIWorkspace(), solver, fixture.problem, request)
    @test result isa CIGreensResult
    @test result.self_energy !== nothing
    @test size(result.self_energy) == (4, 4, 1)
    @test result.diagnostics.sigma_condition !== nothing
    @test result.diagnostics.coverage_scope == :requested_source_set
    @test result.diagnostics.thermodynamic_coverage == :partial
    h0 = g6_dense_h0(fixture)
    h0 .-= (0.6 - 0.2) .* Matrix{ComplexF64}(I, 4, 4)
    H = g4_dense_aim(fixture)
    source_space = ConfigSpace(2, 2, fixture.reference, 2,
                               StrictChargeTransfer(10))
    dense_poles = vcat(
        g6_dense_source(source_space, H, 2, 3, 1, collect(1:4), true),
        g6_dense_source(source_space, H, 2, 1, 1, collect(1:4), false))
    dense_green = zeros(ComplexF64, 4, 4, 1)
    for pole in dense_poles
        dense_green[:, :, 1] .+= pole.residue ./ (zgrid[1] - (pole.energy - 0.4))
    end
    @test result.green ≈ dense_green atol=1e-8
    expected_sigma = zgrid[1] .* Matrix{ComplexF64}(I, 4, 4) .- h0 .-
                     inv(dense_green[:, :, 1])
    @test result.self_energy[:, :, 1] ≈ expected_sigma atol=1e-8

    @test_throws CIPreflightError solve!(CIWorkspace(), solver, fixture.problem,
        CIGreensRequest((2,); indices=[1, 2, 3], beta=1.0, mu=0.6,
                        included_mu=0.2, zgrid=zgrid, self_energy=true,
                        source_states=[1], coverage_status=:complete,
                        coverage_certified=true))
    @test_throws CIPreflightError solve!(CIWorkspace(), solver, fixture.problem,
        CIGreensRequest((2,); indices=collect(1:4), beta=1.0, mu=0.6,
                        included_mu=0.2, zgrid=zgrid, self_energy=true,
                        coverage_status=:partial, source_states=[1],
                        coverage_certified=false))
    # Full Dyson self-energy requires both physical addition and removal
    # lanes; a one-sided request is incomplete even when its enabled lane
    # converges and the caller labels coverage :complete.
    one_sided = CIGreensRequest((2,); indices=collect(1:4), addition=true,
                                removal=false, beta=1.0, mu=0.6,
                                included_mu=0.2, zgrid=zgrid,
                                self_energy=true, source_states=[1],
                                coverage_status=:complete,
                                coverage_certified=true)
    one_sided_error = try
        solve!(CIWorkspace(), solver, fixture.problem, one_sided)
        nothing
    catch exception
        exception
    end
    @test one_sided_error isa CIPreflightError
    @test one_sided_error.reason == :incomplete_coverage
end

@testset "G6 zero-temperature, coverage, and typed Green preflight" begin
    fixture = g4_fixture()
    solver = CISolver(fixture.reference;
                      truncation=StrictChargeTransfer(10),
                      energy_convention=EnergyConvention(0.2),
                      subspace_policy=g6_policy())
    @test_throws ArgumentError CIGreensRequest((2,); beta=Inf)
    @test_throws ArgumentError CIGreensRequest((2,); zero_temperature=true,
                                               beta=1.0)
    @test_throws ArgumentError CIGreensRequest((2,); beta=1.0, indices=[0])
    @test_throws ArgumentError CIGreensRequest((2,); beta=1.0,
                                               zgrid=[NaN + 0im])
    @test_throws ArgumentError CIGreensRequest((2,); beta=1.0,
                                               source_states=[0])
    partial = CIGreensRequest((2,); indices=collect(1:4), beta=1.0,
                              mu=0.6, included_mu=0.2,
                              zgrid=[10.0 + 0.1im], coverage_status=:partial,
                              source_states=[1], coverage_certified=false)
    partial_result = solve!(CIWorkspace(), solver, fixture.problem, partial)
    @test partial_result isa CIGreensResult
    @test partial_result.coverage_status == :partial
    @test partial_result.diagnostics.source_count > 0
    zero_temperature = CIGreensRequest((2,); indices=collect(1:4),
                                       zero_temperature=true, mu=0.6,
                                       included_mu=0.2,
                                       zgrid=[10.0 + 0.1im], source_states=[1],
                                       coverage_status=:complete,
                                       coverage_certified=true)
    zero_result = solve!(CIWorkspace(), solver, fixture.problem,
                         zero_temperature)
    @test zero_result isa CIGreensResult
    @test zero_result.diagnostics.ensemble_status == :zero_temperature_degenerate
    @test :GreenFunc ∉ names(GraftCISolver)

    # A starting charge is a unique physical ensemble lane.  Duplicating it,
    # or duplicating source-state IDs within a lane, would double-count the
    # Lehmann residues and violate the anticommutator normalization.
    @test_throws ArgumentError CIGreensRequest((2, 2); beta=1.0)
    @test_throws ArgumentError CIGreensRequest((2,);
                                               beta=1.0,
                                               source_states=[1, 1])
    @test_throws ArgumentError CIGreensRequest((CIGreensStart(2, [1, 1]),);
                                               beta=1.0)
    @test_throws ArgumentError CIGreensRequest((2,); beta=1.0,
                                               source_state_sets=([1, 1],))
    @test_throws ArgumentError CIGreensRequest((2,); beta=1.0,
                                               source_state_sets=([0],))
    @test_throws ArgumentError CIGreensRequest((2,); beta=1.0,
                                               source_state_sets=([1.5],))
end

@testset "G6 boundary sectors retain exact zero-source outcomes" begin
    fixture = g4_fixture()
    solver = CISolver(fixture.reference;
                      truncation=StrictChargeTransfer(10),
                      energy_convention=EnergyConvention(0.0),
                      subspace_policy=g6_policy())
    for request in (
        CIGreensRequest((0,); indices=[1], addition=false, removal=true,
                        beta=1.0, mu=0.0, included_mu=0.0),
        CIGreensRequest((4,); indices=[1], addition=true, removal=false,
                        beta=1.0, mu=0.0, included_mu=0.0),
    )
        workspace = CIWorkspace()
        outcome = solve!(workspace, solver, fixture.problem, request)
        @test outcome isa CIGreensTermination
        @test outcome.reason == :zero_source
        @test outcome.coverage_status == :partial
        @test workspace.workspace_generation == 1
        @test workspace.last_result === outcome
        @test !isempty(workspace.lanes)
    end
end

@testset "G6 V=0/U=0 isolated-pole limit" begin
    isolated = g4_fixture(
        couplings=[[0.0 + 0.0im, 0.0 + 0.0im],
                   [0.0 + 0.0im, 0.0 + 0.0im]],
        h_loc=ComplexF64[-0.2 0.0; 0.0 0.25], U=zeros(2, 2))
    solver = CISolver(isolated.reference;
                      truncation=StrictChargeTransfer(10),
                      energy_convention=EnergyConvention(0.0),
                      subspace_policy=g6_policy())
    zgrid = ComplexF64[40.0 + 0.3im]
    request = CIGreensRequest((2,); indices=collect(1:4), beta=1.0,
                              mu=0.0, included_mu=0.0, zgrid=zgrid,
                              source_states=[1], coverage_status=:complete,
                              coverage_certified=true)
    result = solve!(CIWorkspace(), solver, isolated.problem, request)
    @test result isa CIGreensResult
    @test !isempty(result.poles)
    @test all(isfinite, [pole.energy for pole in result.poles])
    @test all(minimum(eigvals(Hermitian(pole.residue))) >= -1e-10
              for pole in result.poles)
    H = g4_dense_aim(isolated)
    source_space = ConfigSpace(2, 2, isolated.reference, 2,
                               StrictChargeTransfer(10))
    dense = vcat(g6_dense_source(source_space, H, 2, 3, 1, collect(1:4), true),
                 g6_dense_source(source_space, H, 2, 1, 1, collect(1:4), false))
    expected = zeros(ComplexF64, 4, 4, 1)
    for pole in dense
        expected[:, :, 1] .+= pole.residue ./ (zgrid[1] - pole.energy)
    end
    @test result.green ≈ expected atol=1e-8

    # Explicit expert source: in the isolated diagonal Hamiltonian, the
    # |impurity-up, impurity-down> determinant has mode 1 occupied, so its
    # addition source f_1†|N,alpha> is exactly zero.  The typed zero-source
    # outcome must preserve that fact rather than renormalizing the column.
    zero_space = ConfigSpace(2, 2, isolated.reference, 2,
                             StrictChargeTransfer(10))
    zero_terms = one_body_terms(isolated.local_term.matrix)
    append!(zero_terms, [NormalizedFermionMonomial(isolated.orbitals.energies[q],
                                                   (Annihilate(2 + q), Create(2 + q)))
                         for q in 1:2])
    zero_hamiltonian = compile_hamiltonian(zero_space, zero_terms)
    zero_vector = zeros(ComplexF64, length(zero_space), 1)
    zero_vector[GraftCIBasis.rank(zero_space, UInt64(3)), 1] = 1
    zero_sector = CIGreensSector(2, [0.05], zero_vector, zero_space,
                                 zero_hamiltonian)
    zero_request = CIGreensRequest((zero_sector,); indices=[1],
                                   addition=true, removal=false, beta=1.0,
                                   mu=0.0, included_mu=0.0,
                                   zgrid=[40.0 + 0.3im],
                                   coverage_status=:complete,
                                   coverage_certified=true)
    zero_workspace = CIWorkspace()
    zero_outcome = try
        solve!(zero_workspace, solver, isolated.problem, zero_request)
    catch exception
        exception
    end
    @test zero_outcome isa CIGreensTermination
    @test zero_outcome.reason == :zero_source
    @test zero_outcome.coverage_status == :partial
    @test :zero_source in zero_outcome.diagnostics.reached_limits
    @test zero_outcome.diagnostics.primary_reason == :zero_source
    @test !isempty(zero_outcome.diagnostics.part_diagnostics)
    @test all(part.resolver_status == :zero_source &&
              all(iszero, part.source_norms) && all(part.zero_source)
              for part in zero_outcome.diagnostics.part_diagnostics)
    @test zero_workspace.workspace_generation == 1
    @test zero_workspace.last_result === zero_outcome
end

@testset "G6 Green memory preflight and expert-sector identities" begin
    fixture = g4_fixture()
    tiny_policy = SubspaceIterationPolicy(block_size=2, max_subspace=16,
                                           restart_keep=4, max_iterations=10,
                                           max_matvecs=100, max_bytes=1,
                                           residual_atol=1e-9,
                                           residual_rtol=1e-8)
    tiny_solver = CISolver(fixture.reference;
                           truncation=StrictChargeTransfer(10),
                           energy_convention=EnergyConvention(0.2),
                           subspace_policy=tiny_policy)
    tiny_workspace = CIWorkspace()
    tiny_request = CIGreensRequest((CIGreensStart(2, [1]),);
                                   indices=collect(1:4), beta=1.0,
                                   mu=0.6, included_mu=0.2,
                                   zgrid=[20.0 + 0.2im])
    @test_throws CIPreflightError solve!(tiny_workspace, tiny_solver,
                                         fixture.problem, tiny_request)
    @test tiny_workspace.workspace_generation == 0
    @test isempty(tiny_workspace.lanes)
    @test tiny_workspace.committed === nothing

    # Combined Green storage is charged once across all adjacent lanes,
    # source residues, the full matrix grid, and Sigma.  This larger sparse
    # fixture has individually affordable CI sectors but an intentionally
    # oversized full-matrix output that must fail before any lane allocation.
    large_fixture = g4_fixture(
        bath_energies=collect(-0.8:0.2:0.6),
        couplings=[ComplexF64[0.0, 0.0] for _ in 1:8])
    aggregate_policy = SubspaceIterationPolicy(block_size=2, max_subspace=24,
                                               restart_keep=4,
                                               max_iterations=8, max_matvecs=100,
                                               max_bytes=100_000,
                                               residual_atol=1e-8,
                                               residual_rtol=1e-8)
    aggregate_solver = CISolver(large_fixture.reference;
                                truncation=StrictChargeTransfer(10),
                                energy_convention=EnergyConvention(0.0),
                                subspace_policy=aggregate_policy,
                                max_iterations=8, max_matvecs=100,
                                max_bytes=100_000)
    large_grid = ComplexF64[1000.0 + i + 0.2im for i in 1:1024]
    aggregate_request = CIGreensRequest((2,); indices=collect(1:10),
                                        addition=true, removal=true,
                                        beta=1.0, mu=0.0, included_mu=0.0,
                                        zgrid=large_grid, self_energy=true,
                                        source_states=[1])
    aggregate_workspace = CIWorkspace()
    aggregate_error = try
        solve!(aggregate_workspace, aggregate_solver, large_fixture.problem,
               aggregate_request)
        nothing
    catch exception
        exception
    end
    @test aggregate_error isa CIPreflightError
    @test aggregate_error.reason == :memory_budget
    @test aggregate_workspace.workspace_generation == 0
    @test isempty(aggregate_workspace.lanes)
    @test aggregate_workspace.committed === nothing

    # Explicit expert sectors with a mismatched global mode order cannot be
    # injected into the physical four-mode problem, even when their local
    # vectors are otherwise orthonormal.
    wrong_space = ConfigSpace(0, 2, BathReference(Bool[]), 1,
                              StrictChargeTransfer(10))
    wrong_h = compile_hamiltonian(wrong_space, NormalizedFermionMonomial[])
    wrong_v = Matrix{ComplexF64}(I, length(wrong_space), length(wrong_space))
    wrong_sector = CIGreensSector(1, zeros(length(wrong_space)), wrong_v,
                                  wrong_space, wrong_h)
    wrong_request = CIGreensRequest((wrong_sector,); indices=[1], beta=1.0,
                                   mu=0.6, included_mu=0.2,
                                   zgrid=[20.0 + 0.2im])
    wrong_workspace = CIWorkspace()
    @test_throws CIPreflightError solve!(wrong_workspace, tiny_solver,
                                         fixture.problem, wrong_request)
    @test wrong_workspace.workspace_generation == 0
    @test isempty(wrong_workspace.lanes)

    # Same-space expert sectors still carry an owned Hamiltonian identity;
    # injecting an empty/wrong Hamiltonian must not be accepted as a certified
    # eigenpair source for this physical problem.
    right_space = ConfigSpace(2, 2, fixture.reference, 2,
                              StrictChargeTransfer(10))
    wrong_hamiltonian = compile_hamiltonian(right_space,
                                            NormalizedFermionMonomial[])
    right_vectors = Matrix{ComplexF64}(I, length(right_space), length(right_space))
    wrong_h_sector = CIGreensSector(2, zeros(length(right_space)), right_vectors,
                                   right_space, wrong_hamiltonian)
    normal_solver = CISolver(fixture.reference;
                             truncation=StrictChargeTransfer(10),
                             energy_convention=EnergyConvention(0.2),
                             subspace_policy=g6_policy())
    wrong_h_request = CIGreensRequest((wrong_h_sector,); indices=[1],
                                      beta=1.0, mu=0.6, included_mu=0.2,
                                      zgrid=[20.0 + 0.2im], source_states=[1])
    wrong_h_workspace = CIWorkspace()
    @test_throws CIPreflightError solve!(wrong_h_workspace, normal_solver,
                                         fixture.problem, wrong_h_request)
    @test wrong_h_workspace.workspace_generation == 0
    @test isempty(wrong_h_workspace.lanes)

    mismatch_request = CIGreensRequest((2,); indices=[1], beta=1.0,
                                       mu=0.6, included_mu=0.0,
                                       zgrid=[20.0 + 0.2im], source_states=[1])
    mismatch_workspace = CIWorkspace()
    @test_throws CIPreflightError solve!(mismatch_workspace, normal_solver,
                                         fixture.problem, mismatch_request)
    @test mismatch_workspace.workspace_generation == 0
    @test isempty(mismatch_workspace.lanes)
end

@testset "G6 post-start resolver termination is typed and committed" begin
    fixture = g4_fixture()
    # Build a certified expert source sector independently: the physical AIM
    # is diagonalized only to construct the supplied source certificate, while
    # the requested adjacent Green lane must still use the matrix-free
    # resolvent backend.
    source_space = ConfigSpace(2, 2, fixture.reference, 2,
                               StrictChargeTransfer(10))
    terms = GraftCISolver._impurity_terms(fixture.problem)
    source_hamiltonian = compile_hamiltonian(source_space, terms)
    dense_source = Hermitian(g6_sector_dense(g4_dense_aim(fixture), source_space))
    source_eigen = eigen(dense_source)
    source_sector = CIGreensSector(2, source_eigen.values,
                                   source_eigen.vectors, source_space,
                                   source_hamiltonian)
    limited_policy = SubspaceIterationPolicy(block_size=1, max_subspace=8,
                                              restart_keep=2,
                                              max_iterations=8, max_matvecs=1,
                                              max_bytes=10^8,
                                              residual_atol=1e-9,
                                              residual_rtol=1e-8)
    solver = CISolver(fixture.reference;
                      truncation=StrictChargeTransfer(10),
                      energy_convention=EnergyConvention(0.2),
                      subspace_policy=limited_policy,
                      max_iterations=8, max_matvecs=1, max_bytes=10^8)
    request = CIGreensRequest((source_sector,); indices=[1], addition=true,
                              removal=false, beta=1.0, mu=0.6,
                              included_mu=0.2)
    workspace = CIWorkspace()
    outcome = solve!(workspace, solver, fixture.problem, request)
    @test outcome isa CIGreensTermination
    @test outcome.reason == :matvec_budget
    @test outcome.coverage_status != :complete
    @test :matvec_budget in outcome.diagnostics.reached_limits
    @test outcome.diagnostics.primary_reason == :matvec_budget
    @test :matvec_budget in outcome.sector_status
    @test outcome.diagnostics.part_diagnostics isa Tuple
    @test !isempty(outcome.diagnostics.part_diagnostics)
    @test all(hasproperty(part, :source_charge) &&
              hasproperty(part, :source_state) &&
              hasproperty(part, :addition) &&
              hasproperty(part, :target_charge) &&
              hasproperty(part, :source_norms) &&
              hasproperty(part, :zero_source) &&
              hasproperty(part, :resolver_status)
              for part in outcome.diagnostics.part_diagnostics)
    @test any(part -> part.resolver_status == :matvec_budget,
              outcome.diagnostics.part_diagnostics)
    @test outcome.diagnostics.source_count >= 0
    @test workspace.workspace_generation == 1
    @test workspace.last_result === outcome
    @test workspace.committed !== nothing
end
