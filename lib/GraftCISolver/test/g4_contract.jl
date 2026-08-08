using Test
using LinearAlgebra
using GraftCIBasis
using GraftCIOperators
using GraftCISubspaces
using GraftImpurityFoundations
using GraftImpurityBaths
using GraftImpurityInteractions
using GraftImpurityProblems
using GraftCIEnsembles
using GraftCISolver

include("fixtures.jl")

# Test-only external interaction owner.  The production solver must consume
# this extension through the normalized_ci_monomials protocol and validate
# that every interaction factor remains in impurity mode order.
struct G4ExternalInteraction <: GraftImpurityFoundations.AbstractImpurityInteraction
    layout::FlavorLayout
    terms::Vector{NormalizedFermionMonomial}
    tag::Symbol
end
GraftImpurityFoundations.interaction_layout(x::G4ExternalInteraction) = x.layout
GraftImpurityFoundations.interaction_identity(x::G4ExternalInteraction) =
    (tag=x.tag,
     terms=Tuple((term.coefficient, term.factors) for term in x.terms))
GraftCISolver.normalized_ci_monomials(x::G4ExternalInteraction, layout) =
    x.layout == layout ? x.terms : throw(ArgumentError("external interaction layout mismatch"))

"Independent dense spin oracle based only on CAR bit actions and pairing metadata."
function g4_spin_oracle(space::ConfigSpace, pairing::SpinPairing)
    n = length(space)
    nbits = space.n_impurity + space.n_bath
    pairs = collect((up, down) for (up, down) in pairing.impurity_pairs)
    append!(pairs, (space.n_impurity + up, space.n_impurity + down)
            for (up, down) in pairing.bath_pairs)
    raising = zeros(ComplexF64, n, n)
    lowering = zeros(ComplexF64, n, n)
    sz = zeros(ComplexF64, n, n)
    for (ket_index, configuration) in enumerate(configurations(space))
        bits = UInt64(configuration_bitpattern(configuration))
        for (up, down) in pairs
            raised = g4_apply(bits, (Annihilate(down), Create(up)), nbits)
            raised === nothing || begin
                bra = GraftCIBasis.rank(space, raised[1])
                bra == 0 || (raising[bra, ket_index] += raised[2])
            end
            lowered = g4_apply(bits, (Annihilate(up), Create(down)), nbits)
            lowered === nothing || begin
                bra = GraftCIBasis.rank(space, lowered[1])
                bra == 0 || (lowering[bra, ket_index] += lowered[2])
            end
            up_occ = ((bits >> (up - 1)) & UInt64(1)) == UInt64(1)
            down_occ = ((bits >> (down - 1)) & UInt64(1)) == UInt64(1)
            sz[ket_index, ket_index] += 0.5 * (Int(up_occ) - Int(down_occ))
        end
    end
    s2 = lowering * raising + sz * sz + sz
    (raising=raising, lowering=lowering, sz=sz, s2=s2)
end

g4_policy(; max_iterations=100, max_matvecs=10_000) =
    SubspaceIterationPolicy(block_size=2, max_subspace=16, restart_keep=4,
                            max_iterations=max_iterations,
                            max_matvecs=max_matvecs,
                            max_bytes=10^8, residual_atol=1e-9,
                            residual_rtol=1e-8)

function g4_request(fixture; charge=2, target=Lowest(1; guard_roots=1),
                    spin_pairing=nothing, spin_tolerance=1e-8)
    action = ChargeU1(fixture.layout)
    manifold = TargetIrrep(action, GraftCISolver.U1Irrep(charge))
    CISolveRequest(manifold, target;
                   spin_pairing=spin_pairing, spin_tolerance=spin_tolerance)
end

@testset "G4 Foundations subtype table and exact solve dispatch" begin
    @test !isdefined(GraftCISolver, :GraftTTNSSolver)
    @test !isdefined(GraftCISolver, :TensorKit)
    @test !isdefined(GraftCISolver, :GreenFunc)
    @test CISolver <: AbstractImpuritySolver
    @test CIWorkspace <: AbstractImpurityWorkspace
    @test CISolveRequest <: AbstractImpuritySolveRequest
    @test AbstractCISolveResult <: AbstractImpuritySolveResult
    @test CIRitzSolveResult <: AbstractCISolveResult
    @test CIManifoldResult <: AbstractCISolveResult
    @test CINonconvergedResult <: AbstractImpuritySolveResult
    @test CIScanResult <: AbstractImpuritySolveResult
    @test CIGreensRequest <: AbstractImpuritySolveRequest
    @test CIGreensResult <: AbstractCISolveResult
    @test hasmethod(solve!, Tuple{CIWorkspace, CISolver,
                                  ImpurityProblem, CISolveRequest})

    fixture = g4_fixture()
    solver = CISolver(fixture.reference;
                      truncation=StrictChargeTransfer(2),
                      energy_convention=EnergyConvention(0.0),
                      subspace_policy=g4_policy())
    @test solver isa CISolver
    @test_throws ArgumentError CISolver(fixture.reference)
    @test_throws ArgumentError CISolveRequest(
        TargetIrrep(ChargeU1(fixture.layout), GraftCISolver.U1Irrep(2)), nothing)
    @test_throws Exception CISolveRequest(
        TargetIrrep(ChargeU1(fixture.layout), GraftCISolver.U1Irrep(2)),
        CompleteManifold(); guard_roots=1)
end

@testset "G4 energy convention and target boundary constructors" begin
    convention = EnergyConvention(0.35)
    @test convention.included_mu == 0.35
    @test kappa(1.3, 2, 0.7, convention) ≈ 0.6
    @test_throws ArgumentError EnergyConvention(NaN)
    @test_throws ArgumentError EnergyConvention(Inf)

    low = Lowest(2; guard_roots=3)
    @test low.roots == 2 && low.guard_roots == 3
    @test_throws ArgumentError Lowest(0)
    @test_throws ArgumentError Lowest(1; guard_roots=-1)

    below = Below(0.5, 3; guard_roots=2, coordinate=:grand)
    @test below.cutoff == 0.5 && below.max_returned_roots == 3
    @test below.guard_roots == 2 && below.coordinate == :grand
    @test_throws ArgumentError Below(NaN, 1)
    @test_throws ArgumentError Below(0.0, 0)
    @test_throws ArgumentError Below(0.0, 1; coordinate=:not_a_coordinate)
    @test CompleteManifold() isa CompleteManifold
end

@testset "G4 independent dense AIM lowering and ChargeU1 execution gate" begin
    fixture = g4_fixture()
    charge_identity = action_identity(ChargeU1(fixture.layout))
    @test charge_identity.semantics.generator == (1, 1)
    @test action_layout(charge_identity) == fixture.layout
    flavor_action = FlavorU1(:flavor, [1.0, 2.0], fixture.layout)
    flavor_identity = action_identity(flavor_action)
    @test flavor_identity.semantics.generator == (1.0, 2.0)
    H = g4_dense_aim(fixture)
    @test H ≈ H'
    sector, states = g4_sector_dense(H, 4, 2)
    expected = eigvals(Hermitian(sector))
    solver = CISolver(fixture.reference;
                      truncation=StrictChargeTransfer(2),
                      energy_convention=EnergyConvention(0.0),
                      subspace_policy=g4_policy())
    workspace = CIWorkspace()
    request = g4_request(fixture; charge=2,
                         target=Lowest(2; guard_roots=1))
    result = solve!(workspace, solver, fixture.problem, request)
    @test result isa CIRitzSolveResult
    @test result.values ≈ expected[1:2] atol=1e-9 rtol=1e-8
    @test size(result.vectors, 2) == 2
    @test all(result.residuals .< 1e-8)
    @test result.invariance_status in (:certified, :stable)
    @test hasproperty(result, :seed)
    @test hasproperty(result, :identities)
    @test result.seed isa RitzSubspaceSeed
    @test result.seed.weights === nothing
    @test result isa CIRitzSolveResult{<:Any,<:RitzSubspaceSeed}
    @test result.identities.compiled_hamiltonian isa CompiledHamiltonianIdentity
    @test result.identities.solver_policy isa SolverPolicyIdentity
    @test result.identities.request isa RequestIdentity
    @test result.vectors' * result.vectors ≈ I(2) atol=1e-9

    # Below uses the residual-inclusive energy window, not an exact-value
    # filter.  The dense reference puts the first boundary just below the
    # second level, so the returned set must remain on the requested side.
    boundary = expected[1] + 1e-7
    below = solve!(CIWorkspace(), solver, fixture.problem,
                   g4_request(fixture; charge=2,
                              target=Below(boundary, 1; guard_roots=1)))
    @test below isa Union{CIRitzSolveResult,CINonconvergedResult}
    below isa CIRitzSolveResult && @test maximum(below.values) <= boundary + 1e-6
    broad_below = solve!(CIWorkspace(), solver, fixture.problem,
                         g4_request(fixture; charge=2,
                                    target=Below(100.0, 2; guard_roots=1)))
    @test broad_below isa Union{CIRitzSolveResult,CINonconvergedResult}
    broad_below isa CIRitzSolveResult && @test length(broad_below.values) <= 2
    grand_target = Below(boundary; max_returned_roots=1, guard_roots=1,
                         coordinate=:grand, mu=0.7)
    @test grand_target.chemical_potential == 0.7
    @test grand_target.mu == 0.7
    @test_throws ArgumentError Below(boundary; coordinate=:grand, mu=NaN)
    grand_result = solve!(CIWorkspace(), solver, fixture.problem,
                          g4_request(fixture; charge=2, target=grand_target))
    @test grand_result isa Union{CIRitzSolveResult,CINonconvergedResult}
    if grand_result isa CIRitzSolveResult
        @test grand_result.diagnostics.coordinate == :grand
        @test grand_result.diagnostics.chemical_potential == 0.7
    elseif hasproperty(grand_result.diagnostics, :coordinate)
        @test grand_result.diagnostics.coordinate == :grand
    end
    capacity = solve!(CIWorkspace(), solver, fixture.problem,
                      g4_request(fixture; charge=2,
                                 target=Below(expected[2] + 1e-7;
                                              max_returned_roots=1,
                                              guard_roots=1)))
    @test capacity isa CINonconvergedResult
    @test capacity.reason in (:root_capacity, :ambiguous_returned_boundary,
                              :no_roots_below_cutoff)

    # ChargeU1 is the only physical execution action in G4.  Unsupported
    # statistics/action declarations must fail before a basis or workspace is
    # committed, rather than silently dropping the symmetry declaration.
    bosonic = g4_fixture(statistics=:boson)
    bosolver = CISolver(bosonic.reference;
                        truncation=StrictChargeTransfer(2),
                        energy_convention=EnergyConvention(0.0),
                        subspace_policy=g4_policy())
    bworkspace = CIWorkspace()
    generation = bworkspace.workspace_generation
    @test_throws Exception solve!(bworkspace, bosolver, bosonic.problem,
                                   g4_request(bosonic; charge=2))
    @test bworkspace.workspace_generation == generation

    noncharge = ImpuritySymmetryDeclaration((
        FlavorU1(:flavor, [1.0, 2.0], fixture.layout),))
    noncharge_problem = ImpurityProblem(fixture.bath, fixture.local_term,
                                        fixture.interaction, noncharge)
    nworkspace = CIWorkspace()
    @test_throws Exception solve!(nworkspace, solver, noncharge_problem,
                                  g4_request(fixture; charge=2))
    @test nworkspace.workspace_generation == 0

    su2_problem = ImpurityProblem(
        fixture.bath, fixture.local_term, fixture.interaction,
        ImpuritySymmetryDeclaration((SU2Reduce(fixture.layout),)))
    @test_throws Exception solve!(CIWorkspace(), solver, su2_problem,
                                  g4_request(fixture; charge=2))

    # A zero-coupling (dark) bath mode is still a physical unit-charge mode;
    # ChargeU1 must not infer or discard it from coupling support.
    dark = g4_fixture(couplings=[[0.42 + 0.11im, -0.08 + 0.17im],
                                 [0.0 + 0.0im, 0.0 + 0.0im]])
    dark_solver = CISolver(dark.reference;
                           truncation=StrictChargeTransfer(2),
                           energy_convention=EnergyConvention(0.0),
                           subspace_policy=g4_policy())
    dark_result = solve!(CIWorkspace(), dark_solver, dark.problem,
                         g4_request(dark; charge=2))
    @test dark_result isa Union{CIRitzSolveResult,CINonconvergedResult}
end

@testset "G4 CompleteManifold is a zero-diagonalization projector seed" begin
    fixture = g4_fixture()
    solver = CISolver(fixture.reference;
                      truncation=StrictChargeTransfer(2),
                      energy_convention=EnergyConvention(0.0),
                      subspace_policy=g4_policy())
    workspace = CIWorkspace()
    result = solve!(workspace, solver, fixture.problem,
                    g4_request(fixture; charge=2, target=CompleteManifold()))
    @test result isa CIManifoldResult
    @test result.seed isa ManifoldProjectorSeed
    @test result.dimension > 0
    @test !hasproperty(result, :values)
    @test !hasproperty(result, :vectors)
    @test !hasproperty(result, :residuals)
    @test !hasproperty(result, :weights)
end

@testset "G4 atomic scan and post-start typed outcomes" begin
    fixture = g4_fixture()
    solver = CISolver(fixture.reference;
                      truncation=StrictChargeTransfer(2),
                      energy_convention=EnergyConvention(0.0),
                      subspace_policy=g4_policy())
    workspace = CIWorkspace()
    generation = workspace.generation
    action = ChargeU1(fixture.layout)
    good = TargetIrrep(action, GraftCISolver.U1Irrep(2))
    empty = TargetIrrep(action, GraftCISolver.U1Irrep(99))
    scan = CISolveRequest(IrrepScan(action,
                                    (GraftCISolver.U1Irrep(2),
                                     GraftCISolver.U1Irrep(99))),
                          Lowest(1; guard_roots=1))
    @test_throws Exception solve!(workspace, solver, fixture.problem, scan)
    @test workspace.workspace_generation == generation

    ordered = CISolveRequest(IrrepScan(action,
                                       (GraftCISolver.U1Irrep(1),
                                        GraftCISolver.U1Irrep(2))),
                             Lowest(1; guard_roots=1))
    ordered_result = solve!(CIWorkspace(), solver, fixture.problem, ordered)
    @test ordered_result isa CIScanResult
    @test length(ordered_result.lanes) == 2
    @test length(ordered_result.statuses) == 2
    @test ordered_result.lanes[1].identities.request !=
          ordered_result.lanes[2].identities.request

    # A finite but insufficient iterative budget is a numerical termination,
    # not an exception and not a fabricated successful seed.
    limited = CISolver(fixture.reference;
                       truncation=StrictChargeTransfer(2),
                       energy_convention=EnergyConvention(0.0),
                       subspace_policy=g4_policy(max_iterations=1, max_matvecs=1))
    outcome = solve!(CIWorkspace(), limited, fixture.problem,
                     g4_request(fixture; charge=2))
    @test outcome isa CINonconvergedResult
    @test outcome.reason in (:iteration_budget, :matvec_budget, :preflight, :stagnation)
    @test outcome.diagnostics isa NamedTuple
end

@testset "G4 snapshot identities reject changed inputs without mutation" begin
    fixture = g4_fixture()
    solver = CISolver(fixture.reference;
                      truncation=StrictChargeTransfer(2),
                      energy_convention=EnergyConvention(0.0),
                      subspace_policy=g4_policy())
    workspace = CIWorkspace()
    request = g4_request(fixture; charge=2)
    first_result = solve!(workspace, solver, fixture.problem, request)
    committed_generation = workspace.workspace_generation
    committed = workspace.committed
    changed = g4_fixture(h_loc=[-0.1 0.07 + 0.03im;
                                0.07 - 0.03im 0.25]).problem
    @test_throws Exception solve!(workspace, solver, changed, request)
    @test workspace.workspace_generation == committed_generation
    @test workspace.committed === committed
    @test first_result.identities isa NamedTuple

    # Explicit workspace exclusivity is part of the public protocol.
    busy = CIWorkspace()
    entered = Channel{Bool}(1)
    release = Channel{Bool}(1)
    holder = @async begin
        lock(busy.lock)
        put!(entered, true)
        take!(release)
        unlock(busy.lock)
    end
    take!(entered)
    try
        @test_throws BusyWorkspaceError solve!(busy, solver, fixture.problem, request)
    finally
        put!(release, true)
        wait(holder)
    end

    # Mutating caller-owned bath arrays after a committed snapshot cannot
    # alter that snapshot or silently overwrite the committed lane.
    old_energy = fixture.problem.bath.orbitals.energies[1]
    fixture.problem.bath.orbitals.energies[1] = old_energy + 0.37
    @test_throws Exception solve!(workspace, solver, fixture.problem, request)
    @test workspace.workspace_generation == committed_generation
    @test workspace.committed === committed
end

@testset "G4 typed preflight failures are atomic" begin
    fixture = g4_fixture()
    solver = CISolver(fixture.reference;
                      truncation=StrictChargeTransfer(2),
                      energy_convention=EnergyConvention(0.0),
                      subspace_policy=g4_policy())
    request = g4_request(fixture; charge=2)

    function assert_preflight_unchanged(thunk, workspace)
        generation = workspace.workspace_generation
        committed = workspace.committed
        snapshot = workspace.snapshot
        @test_throws CIPreflightError thunk()
        @test workspace.workspace_generation == generation
        @test workspace.committed === committed
        @test workspace.snapshot === snapshot
    end

    bad_rows = CIWorkspace()
    assert_preflight_unchanged(bad_rows) do
        solve!(bad_rows, solver, fixture.problem, request;
               initial_subspace=zeros(1, 1))
    end
    bad_finite = CIWorkspace()
    assert_preflight_unchanged(bad_finite) do
        solve!(bad_finite, solver, fixture.problem, request;
               initial_subspace=fill(NaN, 6, 1))
    end
    bad_complete = CIWorkspace()
    assert_preflight_unchanged(bad_complete) do
        solve!(bad_complete, solver, fixture.problem,
               g4_request(fixture; charge=2, target=CompleteManifold());
               initial_subspace=zeros(6, 1))
    end

    # A returned Ritz seed carries the exact configuration and request
    # identities. It is the only accepted initial-subspace representation.
    seed_request = g4_request(fixture; charge=2,
                              target=Lowest(1; guard_roots=0))
    source_result = solve!(CIWorkspace(), solver, fixture.problem, seed_request)
    @test source_result isa CIRitzSolveResult
    valid_seed = source_result.seed
    reused = CIWorkspace()
    reused_result = solve!(reused, solver, fixture.problem, seed_request;
                           initial_subspace=valid_seed)
    @test reused_result isa CIRitzSolveResult
    @test reused_result.identities.request != source_result.identities.request

    raw_initial = CIWorkspace()
    assert_preflight_unchanged(raw_initial) do
        solve!(raw_initial, solver, fixture.problem, seed_request;
               initial_subspace=valid_seed.coefficients)
    end
    bad_config_seed = RitzSubspaceSeed(
        valid_seed.coefficients, valid_seed.values, valid_seed.space,
        (configuration_space=:wrong_configuration, target=valid_seed.identity.target),
        nothing)
    bad_config = CIWorkspace()
    assert_preflight_unchanged(bad_config) do
        solve!(bad_config, solver, fixture.problem, seed_request;
               initial_subspace=bad_config_seed)
    end
    bad_target_seed = RitzSubspaceSeed(
        valid_seed.coefficients, valid_seed.values, valid_seed.space,
        (configuration_space=valid_seed.identity.configuration_space,
         target=RequestIdentity((:wrong_target,))), nothing)
    bad_target = CIWorkspace()
    assert_preflight_unchanged(bad_target) do
        solve!(bad_target, solver, fixture.problem, seed_request;
               initial_subspace=bad_target_seed)
    end

    # Unknown keywords are rejected before the workspace lock commits state.
    bad_keyword = CIWorkspace()
    assert_preflight_unchanged(bad_keyword) do
        solve!(bad_keyword, solver, fixture.problem, request; unknown_policy=true)
    end

    changed_problem = g4_fixture(h_loc=[-0.11 0.07 + 0.03im;
                                        0.07 - 0.03im 0.25]).problem
    first = solve!(CIWorkspace(), solver, fixture.problem, request)
    reused = CIWorkspace()
    solve!(reused, solver, fixture.problem, request)
    generation = reused.workspace_generation
    committed = reused.committed
    @test_throws CIPreflightError solve!(reused, solver, changed_problem, request)
    @test reused.workspace_generation == generation
    @test reused.committed === committed
    @test first.identities.request isa RequestIdentity
end

@testset "G4 local partition budgets and diagnostic non-execution" begin
    fixture = g4_fixture()
    request = g4_request(fixture; charge=2)
    capped = CISolver(fixture.reference;
                      truncation=StrictChargeTransfer(2),
                      energy_convention=EnergyConvention(0.0),
                      local_partition_policy=ExactLocalConnectivity(1),
                      subspace_policy=g4_policy())
    capped_workspace = CIWorkspace()
    @test_throws CIPreflightError solve!(capped_workspace, capped,
                                         fixture.problem, request)
    @test capped_workspace.workspace_generation == 0

    diagnostic = CISolver(fixture.reference;
                          truncation=StrictChargeTransfer(2),
                          energy_convention=EnergyConvention(0.0),
                          local_partition_policy=DiagnosticThresholdConnectivity(1e-12, 0.0),
                          subspace_policy=g4_policy())
    diagnostic_workspace = CIWorkspace()
    @test_throws CIPreflightError solve!(diagnostic_workspace, diagnostic,
                                         fixture.problem, request)
    @test diagnostic_workspace.workspace_generation == 0

    report = local_partition_report(
        [NormalizedFermionMonomial(1e-14,
                                   (Annihilate(1), Create(2)))], 2,
        DiagnosticThresholdConnectivity(1e-12, 0.0))
    @test !report.execution_eligible
    @test !isempty(report.diagnostic_edges)
end

@testset "G4 external interaction lowering is fail-closed and atomic" begin
    fixture = g4_fixture()
    solver = CISolver(fixture.reference;
                      truncation=StrictChargeTransfer(2),
                      energy_convention=EnergyConvention(0.0),
                      subspace_policy=g4_policy())
    request = g4_request(fixture; charge=2)

    function external_problem(factors, coefficient, tag)
        interaction = G4ExternalInteraction(
            fixture.layout,
            [NormalizedFermionMonomial(coefficient, factors)], tag)
        ImpurityProblem(fixture.bath, fixture.local_term, interaction,
                        fixture.symmetry)
    end
    function assert_external_preflight(problem)
        workspace = CIWorkspace()
        generation = workspace.workspace_generation
        committed = workspace.committed
        snapshot = workspace.snapshot
        error = try
            solve!(workspace, solver, problem, request)
            nothing
        catch e
            e
        end
        @test error isa CIPreflightError
        @test workspace.workspace_generation == generation
        @test workspace.committed === committed
        @test workspace.snapshot === snapshot
        @test isempty(workspace.lanes)
    end

    # Interaction terms are impurity-local.  Index 3 is the first bath mode
    # in this fixture and must not be accepted as a duplicate physical bath
    # term from an extension lowering.
    bath_injection = external_problem(
        (Annihilate(3), Create(3)), 0.2, :bath_injection)
    assert_external_preflight(bath_injection)

    # Number-conserving is not enough: a non-Hermitian/non-adjoint-complete
    # extension term must fail before compile/workspace publication.
    noncanonical = external_problem(
        (Annihilate(1), Create(2)), 0.2 + 0.1im, :missing_adjoint)
    assert_external_preflight(noncanonical)

    # A valid impurity-only extension is accepted and participates in the
    # independent dense solve, proving this protocol is executable rather
    # than merely declared.
    valid = external_problem(
        (Annihilate(1), Create(1)), 0.125, :impurity_diagonal)
    valid_solver = CISolver(fixture.reference;
                            truncation=StrictChargeTransfer(2),
                            energy_convention=EnergyConvention(0.0),
                            subspace_policy=g4_policy())
    valid_result = solve!(CIWorkspace(), valid_solver, valid, request)
    @test valid_result isa CIRitzSolveResult
    @test all(isfinite, valid_result.values)

    # A one-shot initial-subspaces stream may be consumed during preflight;
    # the API must either retain the collected starts or reject it as a typed
    # preflight error, never fail after partially publishing scan lanes.
    action = ChargeU1(fixture.layout)
    scan = CISolveRequest(
        IrrepScan(action, (GraftCISolver.U1Irrep(1),
                           GraftCISolver.U1Irrep(2))),
        Lowest(1; guard_roots=0))
    one_shot = Iterators.Stateful((nothing, nothing))
    stream_workspace = CIWorkspace()
    stream_outcome = try
        solve!(stream_workspace, solver, fixture.problem, scan;
               initial_subspaces=one_shot)
    catch e
        e
    end
    @test stream_outcome isa CIPreflightError
    @test stream_outcome.reason == :initial_subspaces
    @test stream_workspace.workspace_generation == 0
    @test isempty(stream_workspace.lanes)
end

@testset "G4 Below residual-window straddles are never successful" begin
    # Deliberately stop after one Davidson iteration.  The independent
    # returned Ritz data contain a nonzero residual interval crossing the
    # cutoff: θ-r <= c < θ+r.  Such an interval is not a certified Below
    # root, even when its Ritz value itself lies below c.
    fixture = g4_fixture()
    policy = SubspaceIterationPolicy(block_size=2, max_subspace=16,
                                     restart_keep=4, max_iterations=1,
                                     max_matvecs=100, max_bytes=10^8,
                                     residual_atol=1e-9,
                                     residual_rtol=1e-8)
    solver = CISolver(fixture.reference;
                      truncation=StrictChargeTransfer(2),
                      energy_convention=EnergyConvention(0.0),
                      subspace_policy=policy)
    request = g4_request(fixture; charge=2,
                         target=Below(0.0; max_returned_roots=1,
                                      guard_roots=1))
    result = solve!(CIWorkspace(), solver, fixture.problem, request)
    @test result isa CINonconvergedResult
    @test !(result isa CIRitzSolveResult)
    intervals = zip(result.values, result.residuals)
    @test any(θ - r <= 0.0 && θ + r > 0.0 for (θ, r) in intervals)
end

@testset "G4 solver budgets are authoritative and preflight is atomic" begin
    fixture = g4_fixture()
    request = g4_request(fixture; charge=2)

    # Explicit solver budget keywords cannot diverge from an explicitly
    # supplied SubspaceIterationPolicy.  A backend must reject this at
    # construction (normalizing to the policy would also be acceptable, but
    # silently retaining two independent limits is not).
    policy = SubspaceIterationPolicy(block_size=2, max_subspace=16,
                                     restart_keep=4, max_iterations=7,
                                     max_matvecs=17, max_bytes=10^7,
                                     residual_atol=1e-9,
                                     residual_rtol=1e-8)
    @test_throws ArgumentError CISolver(
        fixture.reference; truncation=StrictChargeTransfer(2),
        energy_convention=EnergyConvention(0.0), subspace_policy=policy,
        max_iterations=8, max_matvecs=17, max_bytes=10^7)
    @test_throws ArgumentError CISolver(
        fixture.reference; truncation=StrictChargeTransfer(2),
        energy_convention=EnergyConvention(0.0), subspace_policy=policy,
        max_iterations=7, max_matvecs=18, max_bytes=10^7)
    @test_throws ArgumentError CISolver(
        fixture.reference; truncation=StrictChargeTransfer(2),
        energy_convention=EnergyConvention(0.0), subspace_policy=policy,
        max_iterations=7, max_matvecs=17, max_bytes=10^7 + 1)

    # Memory preflight must happen before ConfigSpace/action work and leave
    # every persistent workspace field untouched.
    tiny_policy = SubspaceIterationPolicy(block_size=2, max_subspace=16,
                                           restart_keep=4, max_iterations=7,
                                           max_matvecs=17, max_bytes=1,
                                           residual_atol=1e-9,
                                           residual_rtol=1e-8)
    tiny_solver = CISolver(
        fixture.reference; truncation=StrictChargeTransfer(2),
        energy_convention=EnergyConvention(0.0),
        subspace_policy=tiny_policy)
    tiny_workspace = CIWorkspace()
    generation = tiny_workspace.workspace_generation
    committed = tiny_workspace.committed
    snapshot = tiny_workspace.snapshot
    @test_throws CIPreflightError solve!(tiny_workspace, tiny_solver,
                                         fixture.problem, request)
    @test tiny_workspace.workspace_generation == generation
    @test tiny_workspace.committed === committed
    @test tiny_workspace.snapshot === snapshot
    @test isempty(tiny_workspace.lanes)

    # A large global mode count with a strict zero-transfer truncation has a
    # one-dimensional actual configuration space.  The preflight estimate
    # must scale with that realized space, not with the full 2^D Fock space.
    n_bath = 20
    large = g4_fixture(
        bath_energies=collect(range(-0.4, 0.4; length=n_bath)),
        couplings=[ComplexF64[0.0, 0.0] for _ in 1:n_bath])
    sparse_policy = SubspaceIterationPolicy(block_size=1, max_subspace=4,
                                             restart_keep=2, max_iterations=4,
                                             max_matvecs=20, max_bytes=100_000,
                                             residual_atol=1e-8,
                                             residual_rtol=1e-8)
    sparse_solver = CISolver(
        large.reference; truncation=StrictChargeTransfer(0),
        energy_convention=EnergyConvention(0.0),
        subspace_policy=sparse_policy)
    sparse_request = g4_request(large;
                                charge=sum(large.reference.occupied),
                                target=Lowest(1; guard_roots=0))
    sparse_result = solve!(CIWorkspace(), sparse_solver, large.problem,
                           sparse_request)
    @test sparse_result isa Union{CIRitzSolveResult,CINonconvergedResult}
    @test !(sparse_result isa CIPreflightError)

    # Lane-owned configuration/terms and G3-owned active/workspace storage
    # share one logical max_bytes budget.  For this fixed six-dimensional
    # lane, 9 kB is larger than each estimate in isolation but smaller than
    # their sum; the engine must return a typed memory termination, never a
    # fabricated successful Ritz result or an over-budget allocation.
    combined_policy = SubspaceIterationPolicy(
        block_size=2, max_subspace=16, restart_keep=4, max_iterations=2,
        max_matvecs=100, max_bytes=9_000, residual_atol=1e-9,
        residual_rtol=1e-8)
    combined_solver = CISolver(
        fixture.reference; truncation=StrictChargeTransfer(2),
        energy_convention=EnergyConvention(0.0),
        subspace_policy=combined_policy)
    combined_workspace = CIWorkspace()
    combined_error = try
        solve!(combined_workspace, combined_solver, fixture.problem, request)
        nothing
    catch e
        e
    end
    @test combined_error isa CIPreflightError
    @test combined_error.reason == :memory_budget
    @test combined_workspace.workspace_generation == 0
    @test isempty(combined_workspace.lanes)
    @test combined_workspace.committed === nothing
    @test combined_workspace.snapshot === nothing

    # Irrep scans are atomic too: two lanes that each fit against the same
    # cap can still exceed the cap when their configuration/kernel storage and
    # one workspace snapshot are owned concurrently.  The scan must reject
    # before publishing either lane.
    scan_policy = SubspaceIterationPolicy(
        block_size=2, max_subspace=16, restart_keep=4, max_iterations=2,
        max_matvecs=100, max_bytes=14_000, residual_atol=1e-9,
        residual_rtol=1e-8)
    scan_solver = CISolver(
        fixture.reference; truncation=StrictChargeTransfer(2),
        energy_convention=EnergyConvention(0.0),
        subspace_policy=scan_policy)
    action = ChargeU1(fixture.layout)
    scan_request = CISolveRequest(
        IrrepScan(action, (GraftCISolver.U1Irrep(1),
                           GraftCISolver.U1Irrep(2))),
        Lowest(1; guard_roots=0))
    scan_workspace = CIWorkspace()
    scan_generation = scan_workspace.workspace_generation
    scan_committed = scan_workspace.committed
    @test_throws CIPreflightError solve!(scan_workspace, scan_solver,
                                         fixture.problem, scan_request)
    @test scan_workspace.workspace_generation == scan_generation
    @test scan_workspace.committed === scan_committed
    @test isempty(scan_workspace.lanes)
end

@testset "G4 empty truncated spaces fail atomically" begin
    fixture = g4_fixture()
    # With zero bath transfer and a zero-particle target, an occupied bath
    # reference cannot produce any allowed impurity configuration.  This is a
    # typed preflight failure, not a committed empty lane.
    reference = BathReference([true, true]; mu_ref=0.0)
    solver = CISolver(reference;
                      truncation=StrictChargeTransfer(0),
                      energy_convention=EnergyConvention(0.0),
                      subspace_policy=g4_policy())
    workspace = CIWorkspace()
    request = g4_request(fixture; charge=0,
                         target=Lowest(1; guard_roots=0))
    generation = workspace.workspace_generation
    committed = workspace.committed
    error = try
        solve!(workspace, solver, fixture.problem, request)
        nothing
    catch e
        e
    end
    @test error isa CIPreflightError
    @test error.reason == :empty_space
    @test workspace.workspace_generation == generation
    @test workspace.committed === committed
    @test isempty(workspace.lanes)
end

@testset "G4 typed identity equality and request sensitivity" begin
    a = CompiledHamiltonianIdentity((kernel=:ci, terms=(1, 2)))
    b = CompiledHamiltonianIdentity((kernel=:ci, terms=(1, 2)))
    c = CompiledHamiltonianIdentity((kernel=:ci, terms=(1, 3)))
    @test a == b
    @test canonical_identity(a) == canonical_identity(b)
    @test canonical_identity(a) != canonical_identity(c)

    policy_a = SolverPolicyIdentity((block_size=2, max_subspace=16))
    policy_b = SolverPolicyIdentity((block_size=2, max_subspace=16))
    policy_c = SolverPolicyIdentity((block_size=2, max_subspace=24))
    @test policy_a == policy_b
    @test canonical_identity(policy_a) != canonical_identity(policy_c)

    fixture = g4_fixture()
    manifold = TargetIrrep(ChargeU1(fixture.layout), GraftCISolver.U1Irrep(2))
    spin_pairing = SpinPairing(((1, 2),), ((1, 2),))
    initial = zeros(ComplexF64, 6, 1); initial[1] = 1
    req_low = RequestIdentity((manifold, Lowest(1; guard_roots=1), nothing,
                               nothing))
    req_below = RequestIdentity((manifold,
                                 Below(0.0; max_returned_roots=1,
                                       guard_roots=1, coordinate=:grand,
                                       mu=0.5), nothing, nothing))
    req_spin = RequestIdentity((manifold, Lowest(1; guard_roots=1), nothing,
                                (spin_pairing, 1e-8)))
    req_initial = RequestIdentity((manifold, Lowest(1; guard_roots=1),
                                   GraftCISolver._stable_value(initial), nothing))
    @test req_low == RequestIdentity((manifold, Lowest(1; guard_roots=1),
                                      nothing, nothing))
    @test canonical_identity(req_low) != canonical_identity(req_below)
    @test canonical_identity(req_low) != canonical_identity(req_spin)
    @test canonical_identity(req_low) != canonical_identity(req_initial)
end

@testset "G4 full AIM action audit, bath support, dark modes, and gauge" begin
    fixture = g4_fixture()
    charge = bath_lift_report(fixture.problem, ChargeU1(fixture.layout))
    @test charge isa BathLiftReport
    @test charge.status == :certified
    @test charge.execution_status == :certified
    @test charge.certified
    @test charge.impurity_weights == (1, 1)
    @test charge.bath_weights == (1, 1)
    @test charge.weights == (1, 1, 1, 1)
    @test charge.support == ((1, 2), (1, 2))

    dark = g4_fixture(couplings=[[0.42 + 0.11im, -0.08 + 0.17im],
                                 [0.0 + 0.0im, 0.0 + 0.0im]])
    dark_charge = bath_lift_report(dark.problem, ChargeU1(dark.layout))
    @test dark_charge.status == :certified
    @test dark_charge.dark_modes == (2,)
    @test dark_charge.bath_weights == (1, 1)

    flavor_action = FlavorU1(:flavor, [1.0, 2.0], fixture.layout)
    mixed = bath_lift_report(fixture.problem, flavor_action)
    @test mixed.status == :broken
    @test mixed.certified == false
    @test mixed.mixed_support == (1, 2)
    uniform_action = FlavorU1(:uniform, [1.0, 1.0], fixture.layout)
    missing_dark = bath_lift_report(dark.problem, uniform_action)
    @test missing_dark.status == :missing_bath_weights
    @test missing_dark.dark_modes == (2,)
    explicit_dark = bath_lift_report(dark.problem, uniform_action;
                                     explicit_bath_weights=[1, 1])
    @test explicit_dark.status == :certified
    @test explicit_dark.certified == false # audit-only non-Charge action
    @test explicit_dark.execution_status == :audit_only

    gauge_fixture = g4_fixture(bath_energies=[0.4, 0.4],
                               couplings=[[0.0 + 0.0im, 0.0 + 0.0im],
                                          [0.0 + 0.0im, 0.0 + 0.0im]])
    gauge = bath_lift_report(gauge_fixture.problem, flavor_action;
                             explicit_bath_weights=[1, 2])
    @test gauge.status == :gauge_underdetermined
    @test gauge.certified == false

    good_terms = [NormalizedFermionMonomial(1.0,
                  (Annihilate(1), Create(1)))]
    full = full_aim_action_audit(fixture.problem, ChargeU1(fixture.layout),
                                 good_terms)
    @test full isa FullAIMActionAudit
    @test full.certified
    @test full.covariance_certified
    @test all(iszero, full.monomial_deltas)
    @test audit_aim_symmetry(fixture.problem, ChargeU1(fixture.layout),
                             good_terms).certified
    bad_terms = [NormalizedFermionMonomial(1.0, (Create(1),))]
    bad = full_aim_action_audit(fixture.problem, ChargeU1(fixture.layout),
                                bad_terms)
    @test bad.certified == false
    @test bad.covariance_certified == false
    @test any(delta -> !iszero(delta), bad.monomial_deltas)
end

@testset "G4 explicit SpinPairing S² diagnostics" begin
    fixture = g4_fixture()
    pairing = SpinPairing(((1, 2),), ((1, 2),))
    @test pairing.impurity_pairs == ((1, 2),)
    @test pairing.bath_pairs == ((1, 2),)
    @test_throws ArgumentError SpinPairing(((1, 1),), ((1, 2),))
    @test_throws ArgumentError SpinPairing(((1, 2),), ((1, 2), (1, 2)))

    # A closed-shell impurity determinant is an exact singlet in the dense
    # configuration space; the oracle does not call solver lowering.
    closed_reference = BathReference([true, true]; mu_ref=0.0)
    space = ConfigSpace(2, 2, closed_reference, 2, StrictChargeTransfer(2))
    singlet = zeros(ComplexF64, length(space))
    singlet[GraftCIBasis.rank(space, UInt64(3))] = 1
    singlet_report = spin_diagnostic(pairing, space, reshape(singlet, :, 1))
    @test singlet_report.status == :diagnostic
    @test singlet_report.spin_invariant
    @test singlet_report.expectations[1] ≈ 0 atol=1e-12
    @test singlet_report.variances[1] ≈ 0 atol=1e-12
    @test singlet_report.spin_labels[1] == 0.0

    # A one-particle determinant is a spin doublet with <S²>=3/4 and zero
    # variance, while still using the same explicit pairing metadata.
    doublet_space = ConfigSpace(2, 2, closed_reference, 1,
                                 StrictChargeTransfer(2))
    doublet = zeros(ComplexF64, length(doublet_space))
    doublet[GraftCIBasis.rank(doublet_space, UInt64(1))] = 1
    doublet_report = spin_diagnostic(doublet_space,
                                     reshape(doublet, :, 1), pairing)
    @test doublet_report.expectations[1] ≈ 0.75 atol=1e-12
    @test doublet_report.variances[1] ≈ 0 atol=1e-12
    @test doublet_report.spin_labels[1] == 0.5

    # Two equal-spin labels in distinct returned clusters must not be pooled
    # globally when deciding multiplet completeness.
    down = zeros(ComplexF64, length(doublet_space))
    down[GraftCIBasis.rank(doublet_space, UInt64(2))] = 1
    doublet_pair = hcat(doublet, down)
    separate = GraftCISolver._spin_result_diagnostics(
        pairing, doublet_space, doublet_pair, 1e-8, ((1,), (2,)))
    pooled = GraftCISolver._spin_result_diagnostics(
        pairing, doublet_space, doublet_pair, 1e-8, ((1, 2),))
    @test separate.multiplet_member_counts == (1, 1)
    @test separate.multiplet_required_members == (2, 2)
    @test separate.multiplet_incomplete == (true, true)
    @test pooled.multiplet_member_counts == (2, 2)
    @test pooled.multiplet_incomplete == (false, false)

    solver = CISolver(fixture.reference;
                      truncation=StrictChargeTransfer(2),
                      energy_convention=EnergyConvention(0.0),
                      subspace_policy=g4_policy())
    integrated = solve!(CIWorkspace(), solver, fixture.problem,
                        g4_request(fixture; charge=2,
                                   spin_pairing=pairing))
    @test integrated isa CIRitzSolveResult
    @test hasproperty(integrated.diagnostics, :spin)
    @test integrated.diagnostics.spin.status == :diagnostic
    @test length(integrated.diagnostics.spin.expectations) ==
          length(integrated.values)
end

@testset "G4 independent dense S² oracle and structural flags" begin
    pairing = SpinPairing(((1, 2),), ((1, 2),))
    fixture = g4_fixture()
    closed_space = ConfigSpace(2, 2, BathReference([true, true]; mu_ref=0.0),
                               2, StrictChargeTransfer(2))
    closed_oracle = g4_spin_oracle(closed_space, pairing)
    space = ConfigSpace(2, 2, fixture.reference, 2, StrictChargeTransfer(2))
    oracle = g4_spin_oracle(space, pairing)
    @test oracle.raising' ≈ oracle.lowering atol=1e-12
    @test oracle.sz' ≈ oracle.sz atol=1e-12
    @test oracle.s2' ≈ oracle.s2 atol=1e-12

    singlet = zeros(ComplexF64, length(closed_space), 1)
    singlet[GraftCIBasis.rank(closed_space, UInt64(3)), 1] = 1
    singlet_s2 = closed_oracle.s2 * view(singlet, :, 1)
    singlet_expectation = real(dot(view(singlet, :, 1), singlet_s2))
    singlet_variance = real(dot(singlet_s2, singlet_s2)) -
                       singlet_expectation^2
    singlet_report = spin_diagnostic(pairing, closed_space, singlet)
    @test singlet_report.expectations[1] ≈ singlet_expectation atol=1e-12
    @test singlet_report.variances[1] ≈ singlet_variance atol=1e-12
    @test singlet_expectation ≈ 0 atol=1e-12
    @test singlet_report.spin_invariant

    # The bath reference has one occupied member of its spin pair.  Mix an
    # exact singlet determinant with a distinct one-up/one-down bath/impurity
    # component to produce a deliberately spin-straddling vector.  The dense
    # CAR oracle, rather than solver lowering, defines the expected S² moments.
    straddling = zeros(ComplexF64, length(space), 1)
    straddling[GraftCIBasis.rank(space, UInt64(3)), 1] = inv(sqrt(2))
    straddling[GraftCIBasis.rank(space, UInt64(6)), 1] = 0.5
    straddling[GraftCIBasis.rank(space, UInt64(9)), 1] = 0.5
    s2_vector = oracle.s2 * view(straddling, :, 1)
    expected = real(dot(view(straddling, :, 1), s2_vector))
    expected_variance = real(dot(s2_vector, s2_vector)) - expected^2
    straddling_report = spin_diagnostic(pairing, space, straddling)
    @test straddling_report.expectations[1] ≈ expected atol=1e-12
    @test straddling_report.variances[1] ≈ expected_variance atol=1e-12
    @test expected_variance > 1e-8
    @test !straddling_report.spin_invariant
    @test straddling_report.multiplet_incomplete == (false,)

    # Cluster-local multiplet accounting remains independent of this oracle:
    # two equal spin labels in distinct clusters each lack their partner.
    cluster_space = ConfigSpace(2, 2,
                                BathReference([true, true]; mu_ref=0.0),
                                1, StrictChargeTransfer(2))
    cluster_oracle = g4_spin_oracle(cluster_space, pairing)
    cluster_vectors = zeros(ComplexF64, length(cluster_space), 2)
    cluster_vectors[GraftCIBasis.rank(cluster_space, UInt64(1)), 1] = 1
    cluster_vectors[GraftCIBasis.rank(cluster_space, UInt64(2)), 2] = 1
    cluster_report = spin_diagnostic(pairing, cluster_space, cluster_vectors)
    @test all(value -> value ≈ 0.75, cluster_report.expectations)
    @test all(j -> cluster_report.expectations[j] ≈
                    real(dot(view(cluster_vectors, :, j),
                             cluster_oracle.s2 * view(cluster_vectors, :, j))),
              axes(cluster_vectors, 2))
    @test cluster_report.spin_invariant
    cluster = GraftCISolver._spin_result_diagnostics(
        pairing, cluster_space, cluster_vectors, 1e-8, ((1,), (2,)))
    @test cluster.multiplet_member_counts == (1, 1)
    @test cluster.multiplet_incomplete == (true, true)
end

@testset "G4 physical audit and S2 seams are explicit" begin
    # These are named ownership boundaries in the accepted contract. Their
    # absence is a failing test (rather than silently treating a diagnostic
    # or spin label as a physical certificate); all independent cells above
    # still run so the report identifies every missing seam.
    @test isdefined(GraftCISolver, :AIMSymmetryCertificate)
    @test isdefined(GraftCISolver, :SpinPairing)
    @test isdefined(GraftCISolver, :audit_aim_symmetry)
    @test isdefined(GraftCISolver, :spin_diagnostic)
end
