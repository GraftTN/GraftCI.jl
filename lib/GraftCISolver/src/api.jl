const AbstractImpurityManifold = GraftImpurityProblems.AbstractImpurityManifold
abstract type AbstractCISolveResult <: AbstractImpuritySolveResult end
const TargetIrrep = GraftImpurityProblems.TargetIrrep
const IrrepScan = GraftImpurityProblems.IrrepScan

"Canonical target marker re-exported from GraftImpurityProblems' direct dependency."
const U1Irrep = GraftImpurityProblems.U1Irrep

const Lowest = GraftCISubspaces.Lowest
const Below = GraftCISubspaces.Below
const CompleteManifold = GraftCISubspaces.CompleteManifold
const ConfigurationSpaceIdentity = GraftCIBasis.ConfigurationSpaceIdentity

"""Typed, immutable identity for the compiled Hamiltonian kernel."""
struct CompiledHamiltonianIdentity
    digest::String
    function CompiledHamiltonianIdentity(digest::AbstractString)
        isempty(digest) && throw(ArgumentError("compiled Hamiltonian identity digest must be nonempty"))
        new(String(digest))
    end
end
CompiledHamiltonianIdentity(x) = CompiledHamiltonianIdentity(canonical_identity(x))
canonical_identity(x::CompiledHamiltonianIdentity) = x.digest
Base.:(==)(a::CompiledHamiltonianIdentity, b::CompiledHamiltonianIdentity) = a.digest == b.digest
Base.hash(a::CompiledHamiltonianIdentity, h::UInt) = hash(a.digest, h)

"""Typed, immutable identity for the solver policy and resource budgets."""
struct SolverPolicyIdentity
    digest::String
    function SolverPolicyIdentity(digest::AbstractString)
        isempty(digest) && throw(ArgumentError("solver policy identity digest must be nonempty"))
        new(String(digest))
    end
end
SolverPolicyIdentity(x) = SolverPolicyIdentity(canonical_identity(x))
canonical_identity(x::SolverPolicyIdentity) = x.digest
Base.:(==)(a::SolverPolicyIdentity, b::SolverPolicyIdentity) = a.digest == b.digest
Base.hash(a::SolverPolicyIdentity, h::UInt) = hash(a.digest, h)

"""Typed, immutable identity for a request and its initial-subspace lane."""
struct RequestIdentity
    digest::String
    function RequestIdentity(digest::AbstractString)
        isempty(digest) && throw(ArgumentError("request identity digest must be nonempty"))
        new(String(digest))
    end
end
RequestIdentity(x) = RequestIdentity(canonical_identity(x))
canonical_identity(x::RequestIdentity) = x.digest
Base.:(==)(a::RequestIdentity, b::RequestIdentity) = a.digest == b.digest
Base.hash(a::RequestIdentity, h::UInt) = hash(a.digest, h)

"""Return the canonical basis identity while retaining its typed payload."""
_configuration_identity(space::GraftCIBasis.ConfigSpace) = GraftCIBasis.config_identity(space)

const LocalPartitionPolicy = Union{DisabledLocalPartition,ExactLocalConnectivity,
                                   DiagnosticThresholdConnectivity}
const SubspacePolicy = Union{Nothing,GraftCISubspaces.SubspaceIterationPolicy}
const SolverPolicy = Union{Nothing,SolverPolicyIdentity}

struct CISolver{A<:ActionPolicy,L<:LocalPartitionPolicy,S<:SubspacePolicy,P<:SolverPolicy} <: AbstractImpuritySolver
    reference::BathReference
    truncation::Union{StrictChargeTransfer,RectangularChargeTransfer}
    energy_convention::EnergyConvention
    action_policy::A
    local_partition_policy::L
    subspace_policy::S
    policy::P
    max_iterations::Int
    max_matvecs::Int
    max_bytes::Int
end

function CISolver(reference::BathReference;
                  truncation::Union{StrictChargeTransfer,RectangularChargeTransfer}=StrictChargeTransfer(0),
                  policy=nothing, action_policy=nothing,
                  local_partition_policy=DisabledLocalPartition(),
                  subspace_policy=nothing, energy_convention=nothing,
                  max_iterations=nothing, max_matvecs=nothing,
                  max_bytes=nothing)
    energy_convention isa EnergyConvention || throw(ArgumentError("EnergyConvention must be explicit"))
    action = action_policy === nothing ? ActionPolicy() : action_policy
    action isa ActionPolicy || throw(ArgumentError("action_policy must be an ActionPolicy"))
    local_partition_policy isa LocalPartitionPolicy ||
        throw(ArgumentError("unsupported local partition policy"))
    if subspace_policy === nothing
        mi = max_iterations === nothing ? 100 : Int(max_iterations)
        mv = max_matvecs === nothing ? 1000 : Int(max_matvecs)
        mb = max_bytes === nothing ? 10^8 : Int(max_bytes)
        mi > 0 && mv > 0 && mb > 0 || throw(ArgumentError("invalid solver budgets"))
        sub = GraftCISubspaces.SubspaceIterationPolicy(max_iterations=mi,
            max_matvecs=mv, max_bytes=mb)
    else
        subspace_policy isa GraftCISubspaces.SubspaceIterationPolicy ||
            throw(ArgumentError("subspace_policy must be a SubspaceIterationPolicy"))
        mi = max_iterations === nothing ? subspace_policy.max_iterations : Int(max_iterations)
        mv = max_matvecs === nothing ? subspace_policy.max_matvecs : Int(max_matvecs)
        mb = max_bytes === nothing ? subspace_policy.max_bytes : Int(max_bytes)
        (mi, mv, mb) == (subspace_policy.max_iterations, subspace_policy.max_matvecs,
                          subspace_policy.max_bytes) ||
            throw(ArgumentError("solver budgets must match explicit SubspaceIterationPolicy"))
        sub = subspace_policy
    end
    policy === nothing || policy isa SolverPolicyIdentity ||
        throw(ArgumentError("policy must be nothing or SolverPolicyIdentity"))
    CISolver(reference, truncation, energy_convention, action,
             local_partition_policy, sub, policy, mi, mv, mb)
end

struct _WorkspaceState
    generation::Int
    committed::Union{Nothing,Tuple}
    lanes::Tuple
    last_result::Union{Nothing,AbstractImpuritySolveResult}
    snapshot::Union{Nothing,GraftImpurityProblems.ImpurityProblem}
end

mutable struct CIWorkspace <: AbstractImpurityWorkspace
    lock::ReentrantLock
    state::_WorkspaceState
end
CIWorkspace() = CIWorkspace(ReentrantLock(), _WorkspaceState(0, nothing, (), nothing, nothing))
function Base.getproperty(workspace::CIWorkspace, name::Symbol)
    name === :lock && return getfield(workspace, :lock)
    state = getfield(workspace, :state)
    name === :workspace_generation && return state.generation
    name === :generation && return state.generation
    name === :committed && return state.committed
    name === :lanes && return state.lanes
    name === :last_result && return state.last_result
    name === :snapshot && return state.snapshot
    name === :state && return state
    throw(ArgumentError("unknown CIWorkspace property $name"))
end
Base.propertynames(::CIWorkspace, private::Bool=false) =
    (:lock, :state, :workspace_generation, :generation, :committed, :lanes, :last_result, :snapshot)

struct BusyWorkspaceError <: Exception end
Base.showerror(io::IO, ::BusyWorkspaceError) = print(io, "CIWorkspace is busy")

struct CIPreflightError <: Exception
    reason::Symbol
    message::String
end
Base.showerror(io::IO, error::CIPreflightError) = print(io, error.message)

function _preflight_reason(error)
    error isa OverflowError && return :overflow
    error isa DimensionMismatch && return :dimension
    error isa GraftCISubspaces.UnsupportedCapability && return :unsupported_capability
    error isa GraftCISubspaces.InvalidInitialSubspace && return :initial_subspace
    error isa ArgumentError && return :invalid_input
    :preflight
end

function _raise_preflight(error)
    error isa CIPreflightError && throw(error)
    throw(CIPreflightError(_preflight_reason(error), sprint(showerror, error)))
end

struct CISolveRequest{M,T,S} <: AbstractImpuritySolveRequest
    manifold::M
    target::T
    spin_pairing::S
    spin_tolerance::Float64
    initial_rank_policy::Symbol
    function CISolveRequest(manifold, target, spin_pairing, spin_tolerance, initial_rank_policy)
        manifold isa AbstractImpurityManifold || throw(ArgumentError("CISolveRequest manifold must be action-bound"))
        target isa Union{Lowest,Below,CompleteManifold} || throw(ArgumentError("unsupported CI subspace target"))
        spin_pairing === nothing || spin_pairing isa SpinPairing ||
            throw(ArgumentError("spin_pairing must be nothing or SpinPairing"))
        tolerance = Float64(spin_tolerance)
        isfinite(tolerance) && tolerance >= 0 ||
            throw(ArgumentError("spin_tolerance must be finite and nonnegative"))
        initial_rank_policy in (:reject, :fill) ||
            throw(ArgumentError("initial_rank_policy must be :reject or :fill"))
        new{typeof(manifold),typeof(target),typeof(spin_pairing)}(manifold, target, spin_pairing, tolerance, initial_rank_policy)
    end
end
CISolveRequest(manifold, target; spin_pairing=nothing, spin_tolerance=1e-8,
               initial_rank_policy=:reject) =
    CISolveRequest(manifold, target, spin_pairing, spin_tolerance, initial_rank_policy)

struct CIRitzSolveResult{T,S<:RitzSubspaceSeed} <: AbstractCISolveResult
    values::Vector{Float64}
    vectors::Matrix{T}
    residuals::Vector{Float64}
    invariance_status::Symbol
    ordering_status::Symbol
    returned_boundary_status::Symbol
    crosscheck_status::Symbol
    identities::NamedTuple
    seed::S
    diagnostics::NamedTuple
end
struct CIManifoldResult{S<:ManifoldProjectorSeed} <: AbstractCISolveResult
    dimension::Int
    identities::NamedTuple
    seed::S
    diagnostics::NamedTuple
end
struct CINonconvergedResult{T} <: AbstractImpuritySolveResult
    reason::Symbol
    diagnostics::NamedTuple
    values::Vector{Float64}
    vectors::Matrix{T}
    residuals::Vector{Float64}
    identities::NamedTuple
end
struct CIScanResult <: AbstractImpuritySolveResult
    lanes::Vector{AbstractImpuritySolveResult}
    statuses::Vector{Symbol}
end
struct CIGreensRequest <: AbstractImpuritySolveRequest
    sectors::Tuple
    indices::Vector{Int}
    addition::Bool
    removal::Bool
    beta::Float64
    mu::Float64
end
struct CIGreensResult{T} <: AbstractCISolveResult
    poles::Vector{LehmannPole{T}}
    grid::Union{Nothing,Vector{ComplexF64}}
    green::Union{Nothing,Array{ComplexF64,3}}
    self_energy::Union{Nothing,Array{ComplexF64,3}}
    coverage_status::Symbol
    identities::NamedTuple
end

"Persistent identities use a tagged structural encoding and SHA-256, never Julia hash."
function _stable_value(x)
    x isa Union{Nothing,Bool,Symbol,AbstractString,Integer,AbstractFloat,Complex,Char} && return x
    x isa Type && return (:type, string(x))
    x isa Tuple && return Tuple(_stable_value(y) for y in x)
    x isa NamedTuple && return (:named, Tuple(keys(x)), Tuple(_stable_value(y) for y in values(x)))
    x isa AbstractArray && return (:array, size(x), Tuple(_stable_value(y) for y in x))
    x isa AbstractDict && begin
        entries = collect((_stable_value(k), _stable_value(v)) for (k, v) in x)
        sort!(entries; by=string)
        return (:dict, Tuple(entries))
    end
    fields = fieldnames(typeof(x))
    (:struct, string(typeof(x)), Tuple((fields[i], _stable_value(getfield(x, i))) for i in eachindex(fields)))
end
canonical_identity(x) = canonical_digest(_stable_value(x))

function _initial_seed_semantics(seed)
    seed === nothing && return nothing
    seed isa RitzSubspaceSeed || return (:invalid_initial_type, typeof(seed))
    (identity=_stable_value(seed.identity), coefficients=_stable_value(seed.coefficients),
     values=_stable_value(seed.values), weights=_stable_value(seed.weights))
end
kappa(lambda::Real, N::Integer, μ::Real, convention::EnergyConvention) =
    Float64(lambda) - (Float64(μ) - convention.included_mu) * Int(N)

"Explicit external lowering seam. Unsupported interactions fail closed."
function normalized_ci_monomials(interaction, layout)
    throw(ArgumentError("interaction does not implement normalized_ci_monomials(interaction, layout)"))
end

function normalized_ci_monomials(interaction::GraftImpurityInteractions.DensityDensityInteraction, layout)
    interaction.layout == layout || throw(ArgumentError("interaction layout mismatch"))
    density_density_terms(interaction.U)
end
function normalized_ci_monomials(interaction::GraftImpurityInteractions.KanamoriInteraction, layout)
    interaction.layout == layout || throw(ArgumentError("interaction layout mismatch"))
    pairs = Tuple((GraftImpurityFoundations.flavor_index(layout, p[1]), GraftImpurityFoundations.flavor_index(layout, p[2])) for p in interaction.flavor_map.orbital_pairs)
    kanamori_terms(interaction.U, interaction.Uprime, interaction.J, pairs;
                   spin_flip=interaction.terms.spin_flip,
                   pair_hopping=interaction.terms.pair_hopping)
end
function normalized_ci_monomials(interaction::GraftImpurityInteractions.FullCoulombInteraction, layout)
    interaction.layout == layout || throw(ArgumentError("interaction layout mismatch"))
    marker = interaction.convention isa GraftImpurityInteractions.BareCoulombTensor ? BareCoulombTensor() :
             interaction.convention isa GraftImpurityInteractions.AntisymmetrizedVertex ? AntisymmetrizedVertex() :
             throw(ArgumentError("unsupported Coulomb convention"))
    coulomb_terms(interaction.U, marker)
end

function _number_conserving(terms)
    all(sum(f isa Create ? 1 : -1 for f in m.factors) == 0 for m in terms)
end

function _validate_interaction_terms(terms, nimp::Int)
    terms = terms isa Tuple ? collect(terms) : terms
    terms isa AbstractVector || throw(ArgumentError("normalized_ci_monomials must return a vector or tuple"))
    all(term -> term isa NormalizedFermionMonomial, terms) ||
        throw(ArgumentError("interaction lowering must return NormalizedFermionMonomial values"))
    all(term -> isfinite(real(term.coefficient)) && isfinite(imag(complex(term.coefficient))) &&
               all(factor -> factor isa Union{Create,Annihilate} && 1 <= factor.index <= nimp,
                   term.factors), terms) ||
        throw(ArgumentError("interaction lowering contains a nonfinite or non-impurity factor"))
    normalized = normalize_monomials(terms)
    normalized == terms || throw(ArgumentError("interaction lowering is not in canonical normalized form"))
    _number_conserving(normalized) || throw(ArgumentError("interaction lowering changes particle number"))
    coefficients = Dict{Tuple,Number}()
    for term in normalized
        coefficients[term.factors] = get(coefficients, term.factors, zero(term.coefficient)) + term.coefficient
    end
    for (factors, coefficient) in coefficients
        adjoint_factors = Tuple((factor isa Create ? Annihilate(factor.index) : Create(factor.index))
                                for factor in reverse(factors))
        get(coefficients, adjoint_factors, nothing) == conj(coefficient) ||
            throw(ArgumentError("interaction lowering is not exactly Hermitian"))
    end
    normalized
end

function _impurity_terms(problem::GraftImpurityProblems.ImpurityProblem)
    layout = GraftImpurityProblems.problem_layout(problem)
    nimp = length(GraftImpurityFoundations.flavors(layout)); bath = GraftImpurityBaths.bath_orbitals(problem.bath)
    terms = NormalizedFermionMonomial[]
    append!(terms, one_body_terms(problem.h_loc.matrix))
    for q in eachindex(bath.energies)
        mode = nimp + q
        bath.energies[q] != 0 && push!(terms, NormalizedFermionMonomial(bath.energies[q], (Annihilate(mode), Create(mode))))
        block = GraftImpurityFoundations.block_names(problem.bath.partition)[bath.block_indices[q]]
        block_flavor_order = GraftImpurityFoundations.block_flavors(problem.bath.partition, block)
        for (local_index, flavor) in enumerate(block_flavor_order)
            global_index = GraftImpurityFoundations.flavor_index(layout, flavor)
            v = bath.couplings[q][local_index]
            v == 0 && continue
            push!(terms, NormalizedFermionMonomial(v, (Annihilate(mode), Create(global_index))))
            push!(terms, NormalizedFermionMonomial(conj(v), (Annihilate(global_index), Create(mode))))
        end
    end
    interaction_terms = _validate_interaction_terms(
        normalized_ci_monomials(problem.interaction, layout), nimp)
    append!(terms, interaction_terms)
    normalized = normalize_monomials(terms)
    _number_conserving(normalized) || throw(ArgumentError("CI supports only number-conserving Hamiltonian terms"))
    normalized
end

function _target_charge(manifold, problem)
    if manifold isa TargetIrrep
        GraftImpurityProblems.validate_manifold(problem, manifold)
        identity = GraftImpurityProblems.manifold_action_identity(manifold)
        sem = GraftImpurityProblems.action_semantics(identity)
        sem isa GraftImpurityProblems.ChargeU1ActionSemantics || throw(ArgumentError("only ChargeU1 execution is supported"))
        all(w -> w == 1, sem.generator) || throw(ArgumentError("ChargeU1 generator must have unit weights"))
        target = manifold.target
        target isa GraftImpurityProblems.U1Irrep || throw(ArgumentError("ChargeU1 target must be GraftFoundation.U1Irrep"))
        return Int(getproperty(target, :charge)), identity
    end
    throw(ArgumentError("CISolver requires a fixed action-bound TargetIrrep"))
end

function _validate_spin_pairing_counts(pairing::SpinPairing, nimp::Int, nbath::Int)
    all(1 <= index <= nimp for pair in pairing.impurity_pairs for index in pair) ||
        throw(ArgumentError("impurity SpinPairing index is outside FlavorLayout order"))
    all(1 <= index <= nbath for pair in pairing.bath_pairs for index in pair) ||
        throw(ArgumentError("bath SpinPairing index is outside BathOrbitals order"))
    length(pairing.impurity_pairs) * 2 == nimp ||
        throw(ArgumentError("SpinPairing must cover every impurity mode exactly once"))
    length(pairing.bath_pairs) * 2 == nbath ||
        throw(ArgumentError("SpinPairing must cover every bath mode exactly once"))
    nothing
end

function _validate_target_capacity(target, policy)
    target isa CompleteManifold && return nothing
    policy === nothing && throw(ArgumentError("iterative target requires a subspace policy"))
    roots = target isa Lowest ? target.roots : target.max_returned_roots
    guards = target isa Lowest ? target.guard_roots : target.guard_roots
    roots > 0 && guards >= 0 || throw(ArgumentError("target root counts must be valid"))
    policy.max_subspace >= policy.restart_keep + policy.block_size ||
        throw(ArgumentError("max_subspace is smaller than restart_keep + block_size"))
    required = policy.locking_policy isa GraftCISubspaces.SoftClusterLock ? roots + guards :
        policy.block_size + guards
    policy.restart_keep >= required ||
        throw(ArgumentError("restart_keep is too small for target roots and guards"))
    nothing
end

function _validate_initial_subspace(initial_subspace, space, target, rank_policy::Symbol,
                                    target_identity=nothing)
    initial_subspace === nothing && return nothing
    initial_subspace isa RitzSubspaceSeed ||
        throw(CIPreflightError(:initial_identity,
                               "initial_subspace must be a RitzSubspaceSeed with layered identity"))
    seed_identity = initial_subspace.identity
    seed_configuration = seed_identity isa NamedTuple && hasproperty(seed_identity, :configuration_space) ?
        seed_identity.configuration_space : seed_identity
    canonical_identity(seed_configuration) == canonical_identity(space.identity) ||
        throw(CIPreflightError(:initial_identity, "initial seed configuration-space identity mismatch"))
    target_identity === nothing || begin
        seed_target = seed_identity isa NamedTuple && hasproperty(seed_identity, :target) ? seed_identity.target : nothing
        seed_target === nothing || canonical_identity(seed_target) == canonical_identity(target_identity) ||
            throw(CIPreflightError(:initial_identity, "initial seed target identity mismatch"))
        seed_target === nothing && throw(CIPreflightError(:initial_identity, "initial seed is missing target identity"))
    end
    coefficients = initial_subspace.coefficients
    rows, columns = size(coefficients)
    rows == length(space) ||
        throw(CIPreflightError(:initial_subspace, "initial_subspace row dimension mismatch"))
    columns > 0 || throw(CIPreflightError(:initial_subspace, "initial_subspace must have at least one column"))
    required = target isa Lowest ? target.roots + target.guard_roots :
        target isa Below ? target.max_returned_roots + target.guard_roots : 0
    rank_policy in (:reject, :fill) ||
        throw(CIPreflightError(:initial_subspace, "invalid initial rank policy"))
    rank_policy === :reject && columns < required &&
        throw(CIPreflightError(:initial_rank, "initial subspace does not cover requested roots and guards"))
    all(value -> isfinite(real(value)) && isfinite(imag(complex(value))), coefficients) ||
        throw(CIPreflightError(:initial_subspace, "initial_subspace contains nonfinite values"))
    target isa CompleteManifold && throw(CIPreflightError(:initial_subspace, "CompleteManifold does not accept an initial subspace"))
    nothing
end

function _big_binom(n::Int, k::Int)
    0 <= k <= n || return big(0)
    k = min(k, n - k)
    value = big(1)
    for i in 1:k
        value = (value * (n - k + i)) ÷ i
    end
    value
end

function _preflight_lane_bytes(solver::CISolver, n_modes::Int, term_count::Int,
                               bath_count::Int, impurity_count::Int,
                               reference::BathReference, target_charge::Int)
    n_modes >= 0 || throw(CIPreflightError(:dimension, "negative global mode count"))
    # This is a saturating upper estimate for owned configuration arrays,
    # incoming kernel storage, normalized terms, and the copied physical
    # snapshot.  It is intentionally conservative and charged before
    # ConfigSpace/compile allocations begin.
    occ = sum(reference.occupied)
    empty = bath_count - occ
    truncation = solver.truncation
    max_holes = truncation isa StrictChargeTransfer ? min(truncation.max_order, occ + empty) : truncation.max_holes
    max_particles = truncation isa StrictChargeTransfer ? min(truncation.max_order, occ + empty) : truncation.max_particles
    dim = big(0)
    for holes in 0:min(occ, max_holes), particles in 0:min(empty, max_particles)
        truncation isa StrictChargeTransfer && holes + particles > max_holes && continue
        nf = target_charge - occ + holes - particles
        0 <= nf <= impurity_count || continue
        dim += _big_binom(occ, holes) * _big_binom(empty, particles) * _big_binom(impurity_count, nf)
    end
    words = (BigInt(n_modes) + 63) ÷ 64
    config_bytes = dim * (max(words, big(1)) * BigInt(sizeof(UInt64)) + 32)
    kernel_bytes = dim * BigInt(max(term_count, 1)) * BigInt(sizeof(Int) + sizeof(ComplexF64))
    term_bytes = BigInt(max(term_count, 1)) * BigInt(128)
    required = config_bytes + kernel_bytes + term_bytes
    required > BigInt(solver.max_bytes) &&
        throw(CIPreflightError(:memory_budget,
                               "G4 lane preflight estimate exceeds max_bytes"))
    required
end

function _problem_snapshot_bytes(problem::GraftImpurityProblems.ImpurityProblem)
    layout = GraftImpurityProblems.problem_layout(problem)
    bath = GraftImpurityBaths.bath_orbitals(problem.bath)
    nimp = length(GraftImpurityFoundations.flavors(layout))
    nmodes = nimp + length(bath.energies)
    BigInt(7000) + BigInt(max(nmodes, 1)) * BigInt(128) +
        BigInt(max(nimp * nimp, 1)) * BigInt(sizeof(ComplexF64))
end

function _preflight_aggregate_budget(solver::CISolver,
                                     problem::GraftImpurityProblems.ImpurityProblem,
                                     request::CISolveRequest)
    layout = GraftImpurityProblems.problem_layout(problem)
    bath_count = length(GraftImpurityBaths.bath_orbitals(problem.bath))
    impurity_count = length(GraftImpurityFoundations.flavors(layout))
    total = bath_count + impurity_count
    terms = _impurity_terms(problem)
    manifolds = request.manifold isa IrrepScan ?
        Tuple(TargetIrrep(request.manifold.action_identity, target) for target in request.manifold.targets) :
        (request.manifold,)
    estimates = BigInt[]
    for manifold in manifolds
        target_charge, _ = _target_charge(manifold, problem)
        0 <= target_charge <= total || throw(CIPreflightError(:invalid_target,
                                                               "ChargeU1 target lies outside global mode count"))
        push!(estimates, _preflight_lane_bytes(solver, total, length(terms),
                                               bath_count, impurity_count,
                                               solver.reference, target_charge))
    end
    snapshot_charge = _problem_snapshot_bytes(problem)
    total_required = sum(estimates; init=big(0)) + snapshot_charge
    total_required <= BigInt(solver.max_bytes) ||
        throw(CIPreflightError(:memory_budget,
                               "aggregate CI lane and snapshot bytes exceed max_bytes"))
    nothing
end

function _policy_with_max_bytes(policy::GraftCISubspaces.SubspaceIterationPolicy,
                                max_bytes::Int)
    max_bytes > 0 || throw(CIPreflightError(:memory_budget,
                                            "lane-owned bytes leave no solver workspace budget"))
    GraftCISubspaces.SubspaceIterationPolicy(
        block_size=policy.block_size, max_subspace=policy.max_subspace,
        restart_keep=policy.restart_keep, max_iterations=policy.max_iterations,
        max_matvecs=policy.max_matvecs, max_bytes=max_bytes,
        residual_atol=policy.residual_atol, residual_rtol=policy.residual_rtol,
        orthogonality_atol=policy.orthogonality_atol,
        orthogonality_rtol=policy.orthogonality_rtol,
        degeneracy_atol=policy.degeneracy_atol,
        degeneracy_rtol=policy.degeneracy_rtol,
        locking_policy=policy.locking_policy,
        stagnation_window=policy.stagnation_window,
        min_residual_improvement=policy.min_residual_improvement,
        ordering_requirement=policy.ordering_requirement,
        crosscheck_starts=policy.crosscheck_starts,
        rank_reveal_method=policy.rank_reveal_method,
        cholqr_condition_limit=policy.cholqr_condition_limit,
        complement_rng_policy=policy.complement_rng_policy,
        factorization_reproducibility=policy.factorization_reproducibility,
        expansion=policy.expansion)
end

function _build_lane(solver::CISolver, problem::GraftImpurityProblems.ImpurityProblem, manifold;
                     request_target=nothing, initial_subspace=nothing,
                     request_identity=nothing)
    GraftImpurityProblems.problem_statistics(problem) == :fermion || throw(ArgumentError("CISolver requires a fermionic DiscreteBath"))
    N, action_identity = _target_charge(manifold, problem)
    request_target === nothing || _validate_target_capacity(request_target, solver.subspace_policy)
    layout = GraftImpurityProblems.problem_layout(problem)
    bath_count = length(GraftImpurityBaths.bath_orbitals(problem.bath)); imp_count = length(GraftImpurityFoundations.flavors(layout)); total = imp_count + bath_count
    request_identity === nothing || request_identity.spin_pairing === nothing ||
        _validate_spin_pairing_counts(request_identity.spin_pairing, imp_count, bath_count)
    0 <= N <= total || throw(ArgumentError("ChargeU1 target lies outside the global fermion mode count"))
    terms = _impurity_terms(problem)
    audit = full_aim_action_audit(problem, action_identity, terms)
    audit.certified || throw(ArgumentError("full-AIM ChargeU1 action audit failed: $(audit.status)"))
    lane_bytes = _preflight_lane_bytes(solver, total, length(terms), bath_count,
                                       imp_count, solver.reference, N)
    local_terms = [term for term in terms if all(factor.index <= imp_count for factor in term.factors)]
    partition_report = local_partition_report(local_terms, imp_count, solver.local_partition_policy)
    # Diagnostic threshold connectivity is explicitly non-executable.  Exact
    # connectivity is retained as a report and may be consumed by a future
    # block backend, but never changes the physical Hamiltonian here.
    solver.local_partition_policy isa DiagnosticThresholdConnectivity &&
        throw(CIPreflightError(:diagnostic_only,
                               "DiagnosticThresholdConnectivity is diagnostic-only and cannot execute CI"))
    space = ConfigSpace(bath_count, imp_count, solver.reference, N, solver.truncation)
    length(space) == 0 && throw(CIPreflightError(:empty_space,
                                             "requested ChargeU1/truncation space is empty"))
    target_identity = request_target === nothing ? nothing : RequestIdentity((manifold, request_target,
        request_identity === nothing ? nothing :
        (request_identity.spin_pairing, request_identity.spin_tolerance)))
    request_target === nothing || _validate_initial_subspace(initial_subspace, space, request_target,
                                                             request_identity === nothing ? :reject : request_identity.initial_rank_policy,
                                                             target_identity)
    hamiltonian = compile_hamiltonian(space, terms)
    hermiticity_certificate(hamiltonian) || throw(ArgumentError("compiled Hamiltonian failed exact Hermiticity certification"))
    config_id = config_identity(space)
    ham_id = CompiledHamiltonianIdentity((config_id, terms, solver.energy_convention, :ci_kernel_v1))
    request_id = RequestIdentity((target_identity,
                                  _initial_seed_semantics(initial_subspace),
                                  request_identity === nothing ? nothing :
                                  (request_identity.spin_pairing, request_identity.spin_tolerance,
                                   request_identity.initial_rank_policy)))
    policy_id = SolverPolicyIdentity((solver.action_policy, solver.local_partition_policy,
                                      solver.subspace_policy, solver.policy,
                                      solver.max_iterations, solver.max_matvecs,
                                      solver.max_bytes))
    identities = (configuration_space=config_id, target=target_identity,
                  compiled_hamiltonian=ham_id,
                  solver_policy=policy_id, request=request_id,
                  action=action_identity)
    (space=space, hamiltonian=hamiltonian, terms=terms, audit=audit,
     partition_report=partition_report, lane_bytes=lane_bytes,
     subspace_policy=request_target isa CompleteManifold ? nothing : solver.subspace_policy,
     identities=identities,
     target_charge=N, action_identity=action_identity)
end

struct _CompiledHermitianMap{T,A} <: GraftCISubspaces.AbstractHermitianLinearMap{T}
    operator::A
    identity::String
    action_policy::ActionPolicy
end
Base.size(A::_CompiledHermitianMap) = (length(A.operator.space), length(A.operator.space))
Base.size(A::_CompiledHermitianMap, d::Integer) = size(A)[d]
Base.eltype(::_CompiledHermitianMap{T}) where {T} = T
GraftCISubspaces.action_workspace(A::_CompiledHermitianMap, n::Integer) = action_workspace(A.operator, n; policy=A.action_policy)
GraftCISubspaces.action_workspace_bytes(A::_CompiledHermitianMap, n::Integer) =
    BigInt(sizeof(eltype(A))) * BigInt(size(A, 1)) * BigInt(n)
function LinearAlgebra.mul!(Y::AbstractMatrix, A::_CompiledHermitianMap, X::AbstractMatrix, α::Number, β::Number, ws)
    size(Y) == size(X) && size(Y,1) == size(A,1) || throw(DimensionMismatch("compiled map block shape"))
    for j in axes(X,2)
        LinearAlgebra.mul!(view(Y,:,j), A.operator, view(X,:,j), α, β, ws)
    end
    Y
end
GraftCISubspaces.diagonal!(d::AbstractVector, A::_CompiledHermitianMap, ws) = diagonal!(d, A.operator, ws)
GraftCISubspaces.operator_identity(A::_CompiledHermitianMap) = A.identity
GraftCISubspaces.hermiticity_certificate(A::_CompiledHermitianMap) = hermiticity_certificate(A.operator)

function _target_parts(target)
    target isa Lowest && return target.roots, target.guard_roots, :lowest
    target isa Below && return target.max_returned_roots, target.guard_roots, :below
    target isa CompleteManifold && return 0, 0, :complete
    throw(ArgumentError("unsupported CI target"))
end

function _spin_result_diagnostics(pairing, space, vectors, tolerance=1e-8, clusters=nothing,
                                  action_policy=ActionPolicy())
    pairing === nothing && return (;)
    size(vectors, 2) == 0 && return (; spin_status=:not_applicable)
    report = spin_diagnostic(pairing, space, vectors; tolerance=tolerance,
                             action_policy=action_policy)
    labels = report.spin_labels
    if clusters === nothing || !report.multiplet_counting_applicable
        counts = Tuple(nothing for _ in labels)
        required = Tuple(nothing for _ in labels)
        incomplete = Tuple(nothing for _ in labels)
    else
        counts = Tuple(begin
            cluster = findfirst(c -> i in c, clusters)
            cluster === nothing ? nothing : count(j -> j <= length(labels) && labels[j] == label, clusters[cluster])
        end for (i, label) in enumerate(labels))
        required = Tuple(label === nothing ? nothing : Int(round(2 * label + 1)) for label in labels)
        incomplete = Tuple(counts[i] === nothing || required[i] === nothing ? nothing :
                           counts[i] < required[i] for i in eachindex(labels))
    end
    merge(report, (multiplet_incomplete=incomplete,
                   multiplet_member_counts=counts,
                   multiplet_required_members=required))
end

function _result_from_subspace(sub, lane; spin_pairing=nothing, spin_tolerance=1e-8,
                               action_policy=ActionPolicy())
    seed = RitzSubspaceSeed(sub.vectors, sub.values, lane.space,
                            (configuration_space=lane.identities.configuration_space,
                             target=lane.identities.target), nothing)
    CIRitzSolveResult(sub.values, sub.vectors, sub.residuals, sub.invariance_status,
        sub.ordering_status, sub.returned_boundary_status, sub.crosscheck_status,
        lane.identities, seed,
        merge(sub.diagnostics,
              (local_partition=lane.partition_report,
               spin=_spin_result_diagnostics(spin_pairing, lane.space, sub.vectors,
                                             spin_tolerance,
                                             hasproperty(sub.diagnostics, :clusters) ? sub.diagnostics.clusters : nothing,
                                             action_policy))))
end

function _execute_lane(solver, lane, request; initial_subspace=nothing)
    roots, guards, mode = _target_parts(request.target)
    mode === :complete && return CIManifoldResult(length(lane.space), lane.identities,
        ManifoldProjectorSeed(lane.space, lane.identities.configuration_space, length(lane.space)),
        (diagonalization=false, dimension=length(lane.space),
         spin=request.spin_pairing === nothing ? nothing : :not_applicable,
         local_partition=lane.partition_report))
    lane.subspace_policy === nothing && throw(ArgumentError("CISolver requires an explicit subspace policy for iterative targets"))
    _validate_initial_subspace(initial_subspace, lane.space, request.target,
                               request.initial_rank_policy)
    scalar_type = isempty(lane.hamiltonian.terms) ? Float64 : typeof(lane.hamiltonian.terms[1].coefficient)
    solver.max_iterations == 0 && return CINonconvergedResult(:iteration_budget,
        (reached_limits=(:iteration_budget,), primary_reason=:iteration_budget),
        Float64[], Matrix{ComplexF64}(undef, 0, 0), Float64[], lane.identities)
    map = _CompiledHermitianMap{scalar_type,typeof(lane.hamiltonian)}(
        lane.hamiltonian, lane.identities.compiled_hamiltonian.digest, solver.action_policy)
    coefficients = initial_subspace === nothing ? nothing : initial_subspace.coefficients
    sub = GraftCISubspaces.solve_subspace(map; nev=roots, guard_roots=guards,
        policy=lane.subspace_policy, initial_subspace=coefficients,
        fill_missing_rank=request.initial_rank_policy === :fill)
    if !(sub isa GraftCISubspaces.SubspaceSuccess)
        diagnostics = merge(sub.diagnostics,
            (local_partition=lane.partition_report,
             spin=_spin_result_diagnostics(request.spin_pairing, lane.space, sub.vectors,
                                           request.spin_tolerance,
                                           hasproperty(sub.diagnostics, :clusters) ? sub.diagnostics.clusters : nothing,
                                           solver.action_policy)))
        return CINonconvergedResult(sub.reason, diagnostics, sub.values,
            ComplexF64.(sub.vectors), sub.residuals, lane.identities)
    end
    if mode === :below
        all_values = hasproperty(sub.diagnostics, :all_values) ? sub.diagnostics.all_values : sub.values
        all_vectors = hasproperty(sub.diagnostics, :all_vectors) ? sub.diagnostics.all_vectors : sub.vectors
        all_residuals = hasproperty(sub.diagnostics, :all_residuals) ? sub.diagnostics.all_residuals : sub.residuals
        target = request.target
        μ = target.coordinate === :grand ?
            (target.chemical_potential === nothing ? solver.energy_convention.included_mu : target.chemical_potential) :
            nothing
        coordinates = target.coordinate === :grand ?
            Float64.(all_values) .- (Float64(μ) - solver.energy_convention.included_mu) .* lane.target_charge :
            Float64.(all_values)
        cutoff = target.cutoff
        τ = lane.subspace_policy.residual_atol +
            lane.subspace_policy.residual_rtol * max(1.0, abs(cutoff))
        # A returned state is safely below the requested window only when the
        # inclusive upper residual endpoint is below the cutoff.  A straddling
        # interval remains an honest boundary ambiguity.
        eligible = [i for i in eachindex(coordinates) if coordinates[i] + all_residuals[i] <= cutoff + τ]
        isempty(eligible) && return CINonconvergedResult(:no_roots_below_cutoff,
            (cutoff=cutoff, coordinate=target.coordinate, chemical_potential=μ,
             all_values=coordinates, all_residuals=all_residuals,
             local_partition=lane.partition_report,
             spin=_spin_result_diagnostics(request.spin_pairing, lane.space, sub.vectors,
                                           request.spin_tolerance,
                                           hasproperty(sub.diagnostics, :clusters) ? sub.diagnostics.clusters : nothing,
                                           solver.action_policy),
             returned_boundary_status=:empty), sub.values, ComplexF64.(sub.vectors), sub.residuals, lane.identities)
        # A returned interval that touches the cutoff must include its full
        # transitive boundary cluster.  A close unreturned guard is therefore
        # an honest typed ambiguity, never silently truncated.
        boundary_index = maximum(eligible)
        eligible == collect(1:boundary_index) || return CINonconvergedResult(:ambiguous_returned_boundary,
            (cutoff=cutoff, coordinate=target.coordinate, chemical_potential=μ,
             all_values=coordinates, all_residuals=all_residuals,
             returned_boundary_status=:ambiguous), sub.values,
            ComplexF64.(sub.vectors), sub.residuals, lane.identities)
        boundary_index == length(coordinates) && return CINonconvergedResult(:ambiguous_returned_boundary,
            (cutoff=cutoff, coordinate=target.coordinate, chemical_potential=μ,
             all_values=coordinates, all_residuals=all_residuals,
             returned_boundary_status=:ambiguous), sub.values,
            ComplexF64.(sub.vectors), sub.residuals, lane.identities)
        if boundary_index < length(coordinates)
            gap = max(0.0, coordinates[boundary_index + 1] - all_residuals[boundary_index + 1] -
                      (coordinates[boundary_index] + all_residuals[boundary_index]))
            cluster_tol = lane.subspace_policy.degeneracy_atol +
                lane.subspace_policy.degeneracy_rtol *
                max(1.0, abs(coordinates[boundary_index]), abs(coordinates[boundary_index + 1]))
            gap <= cluster_tol && return CINonconvergedResult(:ambiguous_returned_boundary,
                (cutoff=cutoff, coordinate=target.coordinate, chemical_potential=μ,
                 all_values=coordinates, all_residuals=all_residuals,
                 returned_boundary_status=:ambiguous), sub.values,
                ComplexF64.(sub.vectors), sub.residuals, lane.identities)
        end
        boundary_index <= target.max_returned_roots || return CINonconvergedResult(:root_capacity,
            (cutoff=cutoff, coordinate=target.coordinate, chemical_potential=μ,
             all_values=coordinates, all_residuals=all_residuals,
             local_partition=lane.partition_report,
             spin=_spin_result_diagnostics(request.spin_pairing, lane.space, sub.vectors,
                                           request.spin_tolerance,
                                           hasproperty(sub.diagnostics, :clusters) ? sub.diagnostics.clusters : nothing,
                                           solver.action_policy),
             returned_boundary_status=:ambiguous), sub.values, ComplexF64.(sub.vectors), sub.residuals, lane.identities)
        selected = collect(1:boundary_index)
        selected_values = Float64.(all_values[selected]); selected_vectors = all_vectors[:, selected]
        selected_residuals = Float64.(all_residuals[selected])
        seed = RitzSubspaceSeed(selected_vectors, selected_values, lane.space,
                                (configuration_space=lane.identities.configuration_space,
                                 target=lane.identities.target), nothing)
        return CIRitzSolveResult(selected_values, selected_vectors, selected_residuals,
            sub.invariance_status, sub.ordering_status, :closed, sub.crosscheck_status,
            lane.identities, seed, merge(sub.diagnostics, (cutoff=cutoff,
                                                           coordinate=target.coordinate,
                                                           chemical_potential=μ,
                                                           all_values=coordinates,
                                                           all_residuals=all_residuals,
                                                           local_partition=lane.partition_report,
                                                           spin=_spin_result_diagnostics(request.spin_pairing, lane.space, selected_vectors,
                                                                                         request.spin_tolerance,
                                                                                         hasproperty(sub.diagnostics, :clusters) ? sub.diagnostics.clusters : nothing,
                                                                                         solver.action_policy))))
    end
    _result_from_subspace(sub, lane; spin_pairing=request.spin_pairing,
                          spin_tolerance=request.spin_tolerance,
                          action_policy=solver.action_policy)
end

function _execute_checked(solver, lane, request; initial_subspace=nothing)
    try
        _execute_lane(solver, lane, request; initial_subspace=initial_subspace)
    catch error
        error isa CIPreflightError && rethrow()
        CINonconvergedResult(:execution_error,
            (exception=typeof(error), message=sprint(showerror, error),
             reached_limits=(:execution_error,), primary_reason=:execution_error),
            Float64[], Matrix{ComplexF64}(undef, 0, 0), Float64[], lane.identities)
    end
end

function _validated_lanes(solver, problem, request; initial_subspaces=nothing, initial_subspace=nothing)
    lanes = request.manifold isa IrrepScan ? begin
        identities = request.manifold.action_identity
        Tuple(TargetIrrep(identities, target) for target in request.manifold.targets) |>
            targets -> Tuple(_build_lane(solver, problem, t; request_target=request.target,
                                         initial_subspace=initial_subspaces === nothing ? nothing : initial_subspaces[i],
                                         request_identity=request)
                             for (i, t) in enumerate(targets))
    end : (_build_lane(solver, problem, request.manifold;
        request_target=request.target, initial_subspace=initial_subspace,
        request_identity=request),)
    snapshot_charge = _problem_snapshot_bytes(problem)
    persistent = sum((lane.lane_bytes for lane in lanes); init=big(0)) + snapshot_charge
    persistent <= BigInt(solver.max_bytes) ||
        throw(CIPreflightError(:memory_budget,
                               "aggregate CI lane and snapshot bytes exceed max_bytes"))
    remaining = BigInt(solver.max_bytes) - persistent
    all(lane.subspace_policy === nothing for lane in lanes) && return lanes
    remaining > 0 || throw(CIPreflightError(:memory_budget,
                                            "aggregate lane leaves no iterative workspace budget"))
    remaining_int = Int(remaining)
    Tuple(lane.subspace_policy === nothing ? lane :
          merge(lane, (subspace_policy=_policy_with_max_bytes(lane.subspace_policy, remaining_int),))
          for lane in lanes)
end

function solve!(workspace::CIWorkspace, solver::CISolver,
                problem::GraftImpurityProblems.ImpurityProblem,
                request::CISolveRequest; initial_subspace=nothing,
                initial_subspaces=nothing, kwargs...)
    isempty(kwargs) || throw(CIPreflightError(:unsupported_keyword,
        "unsupported solve! option(s): $(join(string.(keys(kwargs)), ", "))"))
    Base.trylock(workspace.lock) || throw(BusyWorkspaceError())
    try
        preflight_starts = nothing
        try
            request.manifold isa IrrepScan && initial_subspace !== nothing && throw(ArgumentError("scan requests use initial_subspaces"))
            request.manifold isa TargetIrrep && initial_subspaces !== nothing && throw(ArgumentError("fixed requests use initial_subspace"))
            initial_subspaces === nothing || initial_subspaces isa AbstractVector || initial_subspaces isa Tuple ||
                throw(CIPreflightError(:initial_subspaces, "scan initial_subspaces must be a reusable vector or tuple"))
            existing = workspace.state.snapshot
            existing === nothing || canonical_identity(existing) == canonical_identity(problem) || throw(ArgumentError("CIWorkspace snapshot identity mismatch"))
            preflight_starts = request.manifold isa IrrepScan && initial_subspaces !== nothing ? collect(initial_subspaces) : nothing
            preflight_starts === nothing || length(preflight_starts) == length(request.manifold.targets) || throw(DimensionMismatch("initial_subspaces lane count"))
        catch error
            _raise_preflight(error)
        end
        preflight_problem = try
            _preflight_aggregate_budget(solver, problem, request)
            deepcopy(problem)
        catch error
            _raise_preflight(error)
        end
        lanes = try
            _validated_lanes(solver, preflight_problem, request;
                initial_subspaces=preflight_starts, initial_subspace=initial_subspace)
        catch error
            _raise_preflight(error)
        end
        if request.manifold isa IrrepScan
            starts = preflight_starts === nothing ? fill(nothing, length(lanes)) : preflight_starts
            length(starts) == length(lanes) || throw(DimensionMismatch("initial_subspaces lane count"))
            results = AbstractImpuritySolveResult[_execute_checked(solver, lanes[i], CISolveRequest(TargetIrrep(request.manifold.action_identity, request.manifold.targets[i]), request.target; spin_pairing=request.spin_pairing, spin_tolerance=request.spin_tolerance, initial_rank_policy=request.initial_rank_policy); initial_subspace=starts[i]) for i in eachindex(lanes)]
            statuses = [r isa CINonconvergedResult ? :nonconverged : :success for r in results]
            result = CIScanResult(results, statuses)
        else
            result = _execute_checked(solver, only(lanes), request; initial_subspace=initial_subspace)
        end
        previous = workspace.state
        workspace.state = _WorkspaceState(previous.generation + 1,
                                          lanes, lanes, result,
                                          preflight_problem)
        result
    finally
        Base.unlock(workspace.lock)
    end
end
