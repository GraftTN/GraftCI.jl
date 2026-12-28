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

const LocalPartitionPolicy = Union{DisabledLocalPartition,ExactLocalConnectivity,
                                   DiagnosticThresholdConnectivity}
const SubspacePolicy = Union{Nothing,GraftCISubspaces.SubspaceIterationPolicy}
const SolverPolicy = Union{Nothing,SolverPolicyIdentity}
const SpinBasis = Union{Type{CSFSpace},Type{GUGASpace}}

struct CISolver{A<:ActionPolicy,L<:LocalPartitionPolicy,S<:SubspacePolicy,P<:SolverPolicy} <: AbstractImpuritySolver
    reference::BathReference
    truncation::Union{StrictChargeTransfer,RectangularChargeTransfer}
    spin_basis::SpinBasis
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
                  spin_basis::SpinBasis=GUGASpace,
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
    CISolver(reference, truncation, spin_basis, energy_convention, action,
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

"""Fix the signed spin projection, expressed as the integer `2Sz = N↑ - N↓`."""
struct SpinZ
    two_sz::Int
    SpinZ(two_sz::Integer) = new(Int(two_sz))
end

"""Keep one highest-weight CSF representative per multiplet of spin `two_s/2`."""
struct TotalSpin
    two_s::Int
    function TotalSpin(two_s::Integer)
        two_s >= 0 || throw(ArgumentError("2S must be nonnegative"))
        new(Int(two_s))
    end
end
const SpinSector = Union{Nothing,SpinZ,TotalSpin}
_spin_sector(::ConfigSpace) = nothing
_spin_sector(space::SpinZSpace) = SpinZ(space.two_sz)
_spin_sector(space::Union{CSFSpace,GUGASpace}) = TotalSpin(space.two_s)
_multiplicity(::Union{Nothing,SpinZ}) = 1
_multiplicity(spin::TotalSpin) = spin.two_s + 1

struct CISolveRequest{M,T,S} <: AbstractImpuritySolveRequest
    manifold::M
    target::T
    spin_pairing::S
    spin_sector::SpinSector
    spin_tolerance::Float64
    initial_rank_policy::Symbol
    function CISolveRequest(manifold, target; spin_pairing=nothing,
                            spin_sector::SpinSector=nothing, spin_tolerance=1e-8,
                            initial_rank_policy=:reject)
        manifold isa AbstractImpurityManifold || throw(ArgumentError("CISolveRequest manifold must be action-bound"))
        target isa Union{Lowest,Below,CompleteManifold} || throw(ArgumentError("unsupported CI subspace target"))
        spin_pairing === nothing || spin_pairing isa SpinPairing ||
            throw(ArgumentError("spin_pairing must be nothing or SpinPairing"))
        spin_sector === nothing || spin_pairing !== nothing ||
            throw(ArgumentError("a spin sector requires an explicit SpinPairing"))
        tolerance = Float64(spin_tolerance)
        isfinite(tolerance) && tolerance >= 0 ||
            throw(ArgumentError("spin_tolerance must be finite and nonnegative"))
        initial_rank_policy in (:reject, :fill) ||
            throw(ArgumentError("initial_rank_policy must be :reject or :fill"))
        new{typeof(manifold),typeof(target),typeof(spin_pairing)}(
            manifold, target, spin_pairing, spin_sector, tolerance, initial_rank_policy)
    end
end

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
"""Certified eigenvectors for one charge or joint charge-spin sector."""
struct CIGreensSector{S,A}
    charge::Int
    energies::Vector{Float64}
    vectors::Matrix{ComplexF64}
    space::S
    hamiltonian::A
    identity::RequestIdentity
    status::Symbol
    function CIGreensSector(charge::Integer, energies::AbstractVector{<:Real},
                            vectors::AbstractMatrix{<:Number}, space, hamiltonian;
                            identity=nothing, status::Symbol=:converged)
        charge >= 0 || throw(ArgumentError("sector charge must be nonnegative"))
        E = Float64.(energies); V = ComplexF64.(vectors)
        length(E) == size(V, 2) || throw(DimensionMismatch("sector energies and vectors disagree"))
        size(V, 1) == length(space) || throw(DimensionMismatch("sector vectors do not match ConfigSpace"))
        isempty(E) && throw(ArgumentError("sector must contain at least one eigenpair"))
        all(isfinite, E) && all(isfinite, real.(V)) && all(isfinite, imag.(V)) ||
            throw(ArgumentError("sector eigenpairs must be finite"))
        isapprox(V' * V, I(size(V,2)); atol=1e-8, rtol=1e-8) ||
            throw(ArgumentError("sector vectors must be orthonormal"))
        status in (:converged, :partial, :uncertified) ||
            throw(ArgumentError("unsupported sector convergence status"))
        identity_value = identity === nothing ? RequestIdentity((:greens_sector, charge, E, V, GraftCIBasis.config_identity(space))) :
            (identity isa RequestIdentity ? identity : RequestIdentity(identity))
        new{typeof(space),typeof(hamiltonian)}(Int(charge), E, V, space, hamiltonian,
                                                identity_value, status)
    end
end

"""Input to explicit cross-sector Lehmann assembly."""
struct CIGreensStart
    charge::Int
    states::Vector{Int}
    spin_sector::SpinSector
    function CIGreensStart(charge::Integer, states::AbstractVector{<:Integer}=[1];
                           spin_sector::SpinSector=nothing)
        charge >= 0 || throw(ArgumentError("starting-sector charge must be nonnegative"))
        values = Int.(collect(states)); !isempty(values) && all(>(0), values) && allunique(values) ||
            throw(ArgumentError("starting-sector state indices must be positive"))
        new(Int(charge), values, spin_sector)
    end
end

_sector_key(charge::Integer) = (Int(charge), nothing)
_sector_key(start::CIGreensStart) = (start.charge, start.spin_sector)
_sector_key(sector::CIGreensSector) = (sector.charge, _spin_sector(sector.space))

"""Request the discrete symmetric improved estimator of the impurity self-energy from joint (a, [a,H₁]) poles."""
struct SymmetricImprovedEstimator end

struct CIGreensRequest <: AbstractImpuritySolveRequest
    sectors::Tuple
    spin_pairing::Union{Nothing,SpinPairing}
    indices::Vector{Int}
    addition::Bool
    removal::Bool
    beta::Union{Nothing,Float64}
    mu::Float64
    included_mu::Float64
    zero_temperature::Bool
    zgrid::Union{Nothing,Vector{ComplexF64}}
    self_energy::Union{Bool,SymmetricImprovedEstimator}
    coverage_status::Symbol
    coverage_certified::Bool
    source_states::Union{Nothing,Vector{Int}}
    source_state_sets::Tuple
    function CIGreensRequest(sectors::Tuple; spin_pairing::Union{Nothing,SpinPairing}=nothing,
                             indices=nothing, addition::Bool=true,
                             removal::Bool=true, beta=nothing, mu::Real=0.0,
                             included_mu::Real=0.0, zero_temperature::Bool=false,
                             zgrid=nothing, self_energy::Union{Bool,SymmetricImprovedEstimator}=false,
                             coverage_status::Symbol=:unknown, coverage_certified::Bool=false,
                             source_states=nothing,
                             source_state_sets=nothing)
        isempty(sectors) && throw(ArgumentError("CIGreensRequest requires at least one starting sector"))
        all(s -> s isa CIGreensSector || s isa Integer || s isa CIGreensStart, sectors) ||
            throw(ArgumentError("sectors must be CIGreensSector, CIGreensStart, or charge values"))
        addition || removal || throw(ArgumentError("at least one of addition/removal must be enabled"))
        μ = Float64(mu); μin = Float64(included_mu)
        isfinite(μ) && isfinite(μin) || throw(ArgumentError("chemical potentials must be finite"))
        β = if zero_temperature
            beta === nothing || throw(ArgumentError("zero-temperature requests use an explicit zero_temperature flag"))
            nothing
        else
            beta === nothing && throw(ArgumentError("finite-temperature requests require beta"))
            value = Float64(beta); isfinite(value) && value > 0 || throw(ArgumentError("beta must be finite and positive")); value
        end
        grid = if zgrid === nothing
            nothing
        else
            values = ComplexF64.(collect(zgrid)); isempty(values) && throw(ArgumentError("zgrid must be nonempty"))
            all(z -> isfinite(real(z)) && isfinite(imag(z)), values) || throw(ArgumentError("zgrid must be finite"))
            all(k -> (real(values[k]), imag(values[k])) < (real(values[k+1]), imag(values[k+1])),
                1:max(0, length(values)-1)) || throw(ArgumentError("zgrid must be strictly ordered"))
            values
        end
        states = source_states === nothing ? nothing : Int.(collect(source_states))
        states === nothing || ((!isempty(states) && all(>(0), states) && allunique(states)) ||
            throw(ArgumentError("source state indices must be positive and unique")))
        coverage_status in (:complete, :partial, :unknown) || throw(ArgumentError("invalid coverage status"))
        idx = indices === nothing ? Int[] : Int.(collect(indices))
        (all(>(0), idx) && allunique(idx)) ||
            throw(ArgumentError("one-particle indices must be unique positive integers"))
        sets = source_state_sets === nothing ?
            ntuple(i -> sectors[i] isa CIGreensStart ? sectors[i].states :
                   sectors[i] isa Integer && states === nothing ? [1] : states,
                   length(sectors)) : Tuple(source_state_sets)
        length(sets) == length(sectors) || throw(DimensionMismatch("source-state set count"))
        for set in sets
            if set !== nothing
                (set isa AbstractVector && !isempty(set) &&
                 all(x -> x isa Integer && x > 0, set) && allunique(set)) ||
                    throw(ArgumentError("source_state_sets entries must be nonempty unique positive integers"))
            end
        end
        keys = map(_sector_key, sectors)
        allunique(keys) || throw(ArgumentError("starting charge-spin sectors must be unique"))
        spin = last(first(keys))
        all(key -> typeof(last(key)) === typeof(spin), keys) ||
            throw(ArgumentError("cannot mix charge, SpinZ and TotalSpin ensembles"))
        (spin === nothing) == (spin_pairing === nothing) ||
            throw(ArgumentError("supply SpinPairing exactly for spin-resolved Green sectors"))
        new(sectors, spin_pairing, idx, addition, removal, β, μ, μin, zero_temperature, grid,
            self_energy, coverage_status, coverage_certified, states, sets)
    end
end

CIGreensRequest(sectors, indices, addition::Bool, removal::Bool, beta, mu) =
    CIGreensRequest(Tuple(sectors); indices, addition, removal, beta, mu)
struct CIGreensResult{T} <: AbstractCISolveResult
    poles::Vector{LehmannPole{T}}
    grid::Union{Nothing,Vector{ComplexF64}}
    green::Union{Nothing,Array{ComplexF64,3}}
    self_energy::Union{Nothing,Array{ComplexF64,3}}
    discrete_self_energy::Union{Nothing,DiscreteSelfEnergy}
    coverage_status::Symbol
    identities::NamedTuple
    diagnostics::NamedTuple
    sector_status::Tuple
end

CIGreensResult(poles::Vector{LehmannPole{T}}, grid, green, self_energy,
               coverage_status::Symbol, identities::NamedTuple) where {T} =
    CIGreensResult{T}(poles, grid, green, self_energy, nothing, coverage_status, identities, (;), ())

struct CIGreensTermination <: AbstractCISolveResult
    reason::Symbol
    poles::Vector{LehmannPole{ComplexF64}}
    coverage_status::Symbol
    identities::NamedTuple
    diagnostics::NamedTuple
    sector_status::Tuple
end
struct _GreensSectorTermination <: Exception
    reason::Symbol
    diagnostics::NamedTuple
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
    normalize_monomials(density_density_terms(interaction.U))
end
function normalized_ci_monomials(interaction::GraftImpurityInteractions.KanamoriInteraction, layout)
    interaction.layout == layout || throw(ArgumentError("interaction layout mismatch"))
    pairs = [(GraftImpurityFoundations.flavor_index(layout, up),
              GraftImpurityFoundations.flavor_index(layout, down))
             for (up, down) in interaction.flavor_map.orbital_pairs]
    normalize_monomials(kanamori_terms(real(interaction.U), real(interaction.Uprime), real(interaction.J), pairs;
                   spin_flip=interaction.terms.spin_flip,
                   pair_hopping=interaction.terms.pair_hopping))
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
    hermiticity_certificate(normalized) ||
        throw(ArgumentError("interaction lowering is not exactly Hermitian"))
    normalized
end

function _interaction_terms(problem::GraftImpurityProblems.ImpurityProblem)
    layout = GraftImpurityProblems.problem_layout(problem)
    _validate_interaction_terms(normalized_ci_monomials(problem.interaction, layout),
                                length(GraftImpurityFoundations.flavors(layout)))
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
    append!(terms, _interaction_terms(problem))
    normalized = normalize_monomials(terms)
    _number_conserving(normalized) || throw(ArgumentError("CI supports only number-conserving Hamiltonian terms"))
    normalized
end

function _target_charge(manifold, problem)
    if manifold isa TargetIrrep
        GraftImpurityProblems.validate_manifold(problem, manifold)
        identity = GraftImpurityProblems.manifold_action_identity(manifold)
        sem = GraftImpurityProblems.action_semantics(identity)
        sem isa GraftImpurityProblems.ChargeU1ActionSemantics || throw(ArgumentError("CI requires a ChargeU1 manifold; select spin via spin_sector"))
        all(w -> w == 1, sem.generator) || throw(ArgumentError("ChargeU1 generator must have unit weights"))
        target = manifold.target
        target isa GraftImpurityProblems.U1Irrep || throw(ArgumentError("ChargeU1 target must be GraftFoundation.U1Irrep"))
        return Int(getproperty(target, :charge)), identity
    end
    throw(ArgumentError("CISolver requires a fixed action-bound TargetIrrep"))
end

function _spin_pairs(pairing, spin, nimp, nbath, terms)
    pairing === nothing && return ()
    _validate_spin_pairing_counts(pairing, nimp, nbath)
    spin === nothing && return () # diagnostic only, never project
    pairs = _spin_global_pairs(pairing, nimp)
    certify_spin_symmetry(terms, pairs; su2=spin isa TotalSpin)
    pairs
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

function _charge_dimension(solver, bath_count, impurity_count, target_charge)
    occ = count(solver.reference.occupied)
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
    dim
end

# Budget the selected representation before constructing any basis.
function _sector_estimate(solver, nb, ni, term_count, N, spin, pairs)
    0 <= N <= nb + ni || throw(CIPreflightError(:invalid_target,
        "target charge lies outside the global mode count"))
    args = (nb, ni, solver.reference, N, solver.truncation)
    nt = max(term_count, 1)
    if spin isa TotalSpin && solver.spin_basis === GUGASpace
        dim = csf_dimension(args..., pairs, spin.two_s)
        bytes = guga_storage_bytes(args..., pairs, spin.two_s) + 256 * big(nt) +
                sizeof(Float64) * dim + GraftCIOperators.guga_segment_bytes(length(pairs))
        bytes <= solver.max_bytes ||
            throw(CIPreflightError(:memory_budget, "GUGA lane exceeds max_bytes"))
        return (; dim, det=big(0), width=big(0), bytes)
    end
    if spin === nothing
        det = _charge_dimension(solver, nb, ni, N)
    else
        m = spin isa SpinZ ? spin.two_sz : spin.two_s
        det = spin_z_dimension(args..., pairs, m)
    end
    dim = det
    width = big(1)
    bytes = det * (8 * max(1, cld(ni + nb, 64)) + 32) + 128 * big(nt)
    bytes += det * nt * (sizeof(Int) + sizeof(ComplexF64))
    if spin isa TotalSpin
        dim = csf_dimension(args..., pairs, spin.two_s)
        bound = GraftCIBasis.csf_storage_bound(args..., pairs, spin.two_s)
        width = bound.per_determinant
        bytes += 2 * bound.expansion * (sizeof(Int) + sizeof(Float64)) + 64 * (det + dim)
        bytes += min(dim^2, bound.expansion * nt * width) * (sizeof(Int) + sizeof(ComplexF64))
    end
    bytes > solver.max_bytes &&
        throw(CIPreflightError(:memory_budget,
                               "G4 lane preflight estimate exceeds max_bytes"))
    (; dim, det, width, bytes)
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
    terms = _impurity_terms(problem)
    pairs = _spin_pairs(request.spin_pairing, request.spin_sector, impurity_count, bath_count, terms)
    manifolds = request.manifold isa IrrepScan ?
        Tuple(TargetIrrep(request.manifold.action_identity, target) for target in request.manifold.targets) :
        (request.manifold,)
    estimates = BigInt[]
    for manifold in manifolds
        target_charge, _ = _target_charge(manifold, problem)
        estimate = _sector_estimate(solver, bath_count, impurity_count, length(terms),
                                    target_charge, request.spin_sector, pairs)
        push!(estimates, estimate.bytes)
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
                     request_identity=nothing, allow_empty=false)
    GraftImpurityProblems.problem_statistics(problem) == :fermion || throw(ArgumentError("CISolver requires a fermionic DiscreteBath"))
    N, action_identity = _target_charge(manifold, problem)
    request_target === nothing || _validate_target_capacity(request_target, solver.subspace_policy)
    layout = GraftImpurityProblems.problem_layout(problem)
    bath_count = length(GraftImpurityBaths.bath_orbitals(problem.bath))
    imp_count = length(GraftImpurityFoundations.flavors(layout))
    spin = request_identity === nothing ? nothing : request_identity.spin_sector
    pairing = request_identity === nothing ? nothing : request_identity.spin_pairing
    terms = _impurity_terms(problem)
    pairs = _spin_pairs(pairing, spin, imp_count, bath_count, terms)
    audit = full_aim_action_audit(problem, action_identity, terms)
    audit.certified || throw(ArgumentError("full-AIM ChargeU1 action audit failed: $(audit.status)"))
    estimate = _sector_estimate(solver, bath_count, imp_count, length(terms), N, spin, pairs)
    if iszero(estimate.dim)
        allow_empty && return nothing
        throw(CIPreflightError(:empty_space, "requested charge-spin/truncation space is empty"))
    end
    local_terms = [term for term in terms if all(factor.index <= imp_count for factor in term.factors)]
    partition_report = local_partition_report(local_terms, imp_count, solver.local_partition_policy)
    # Diagnostic threshold connectivity is explicitly non-executable.  Exact
    # connectivity is retained as a report and may be consumed by a future
    # block backend, but never changes the physical Hamiltonian here.
    solver.local_partition_policy isa DiagnosticThresholdConnectivity &&
        throw(CIPreflightError(:diagnostic_only,
                               "DiagnosticThresholdConnectivity is diagnostic-only and cannot execute CI"))
    args = (bath_count, imp_count, solver.reference, N, solver.truncation)
    space = spin isa TotalSpin ? solver.spin_basis(args..., pairs, spin.two_s) :
            spin isa SpinZ ? SpinZSpace(args..., pairs, spin.two_sz) : ConfigSpace(args...)
    spin_identity = request_identity === nothing ? nothing :
        spin === nothing ? (pairing, request_identity.spin_tolerance) :
        (pairing, spin, request_identity.spin_tolerance)
    target_identity = request_target === nothing ? nothing :
        RequestIdentity((manifold, request_target, spin_identity))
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
    policy_id = SolverPolicyIdentity((solver.spin_basis, solver.action_policy, solver.local_partition_policy,
                                      solver.subspace_policy, solver.policy,
                                      solver.max_iterations, solver.max_matvecs,
                                      solver.max_bytes))
    identities = (configuration_space=config_id, target=target_identity,
                  compiled_hamiltonian=ham_id,
                  solver_policy=policy_id, request=request_id,
                  action=action_identity)
    (space=space, hamiltonian=hamiltonian, terms=terms, audit=audit,
     partition_report=partition_report, lane_bytes=estimate.bytes,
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
    A.operator isa GUGAHamiltonian ? big(length(A.operator.space.pairs)) * A.action_policy.thread_count :
        BigInt(sizeof(eltype(A))) * BigInt(size(A, 1)) * BigInt(n)
function LinearAlgebra.mul!(Y::AbstractMatrix, A::_CompiledHermitianMap, X::AbstractMatrix, α::Number, β::Number, ws)
    size(Y) == size(X) && size(Y,1) == size(A,1) || throw(DimensionMismatch("compiled map block shape"))
    A.operator isa GUGAHamiltonian && return mul!(Y, A.operator, X, α, β, ws)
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
    space isa SpinZSpace && return (; status=:fixed_sz, two_sz=space.two_sz)
    space isa Union{CSFSpace,GUGASpace} && return (; status=:spin_adapted, two_s=space.two_s,
        multiplicity=space.two_s + 1, basis=typeof(space))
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
         spin=request.spin_sector === nothing ?
              (request.spin_pairing === nothing ? nothing : :not_applicable) :
              _spin_result_diagnostics(request.spin_pairing, lane.space, nothing),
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
            results = AbstractImpuritySolveResult[_execute_checked(solver, lanes[i], request;
                initial_subspace=starts[i]) for i in eachindex(lanes)]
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

# ---------------------------------------------------------------------------
# G6 cross-sector Lehmann assembly

function _greens_charge_action(problem)
    action = GraftImpurityProblems.ChargeU1(GraftImpurityProblems.problem_layout(problem))
    identity = GraftImpurityProblems.action_identity(action)
    identity in GraftImpurityProblems.symmetry_action_identities(problem.symmetry) ||
        throw(CIPreflightError(:unsupported_action, "Green-function execution requires ChargeU1"))
    identity
end

function _greens_with_sectors(request, sectors)
    CIGreensRequest(Tuple(sectors); spin_pairing=request.spin_pairing, indices=request.indices,
                    addition=request.addition, removal=request.removal,
                    beta=request.beta, mu=request.mu, included_mu=request.included_mu,
                    zero_temperature=request.zero_temperature,
                    zgrid=request.zgrid, self_energy=request.self_energy,
                    coverage_status=request.coverage_status, coverage_certified=request.coverage_certified,
                    source_states=request.source_states, source_state_sets=request.source_state_sets)
end

function _materialize_greens_sectors(solver::CISolver,
                                     problem::GraftImpurityProblems.ImpurityProblem,
                                     request::CIGreensRequest,
                                     available_bytes::Int=solver.max_bytes)
    if all(s -> s isa CIGreensSector, request.sectors)
        # Only supplied or cached sectors need a separate comparison against
        # the physical kernel. Fresh lanes below already own that kernel.
        charge_action = _greens_charge_action(problem)
        for sector in request.sectors
            manifold = TargetIrrep(charge_action, U1Irrep(sector.charge))
            check = CISolveRequest(manifold, CompleteManifold(); spin_pairing=request.spin_pairing,
                                   spin_sector=_spin_sector(sector.space))
            expected = _build_lane(solver, problem, manifold;
                                   request_target=check.target, request_identity=check)
            config_identity(expected.space) == config_identity(sector.space) ==
                config_identity(sector.hamiltonian.space) ||
                throw(CIPreflightError(:sector_identity, "starting sector does not match problem basis identity"))
            expected.identities.compiled_hamiltonian ==
                _greens_hamiltonian_identity(solver, sector.hamiltonian, sector.space) ||
                throw(CIPreflightError(:sector_identity, "starting sector Hamiltonian does not match the problem kernel"))
        end
        return request
    end
    all(s -> s isa Integer || s isa CIGreensStart, request.sectors) ||
        throw(CIPreflightError(:sector_identity, "Green sectors must be uniformly typed"))
    action_identity = _greens_charge_action(problem)
    sectors = CIGreensSector[]
    for (sector_index, entry) in enumerate(request.sectors)
        charge, spin = _sector_key(entry)
        manifold = TargetIrrep(action_identity, U1Irrep(charge))
        selected_states = request.source_state_sets[sector_index]
        roots = selected_states === nothing ? 1 : maximum(selected_states)
        subtarget = Lowest(roots)
        solve_request = CISolveRequest(manifold, subtarget; spin_sector=spin,
                                       spin_pairing=request.spin_pairing)
        lane = try
            _build_lane(solver, problem, manifold; request_target=subtarget,
                        request_identity=solve_request)
        catch error
            _raise_preflight(error)
        end
        lane.subspace_policy === nothing ||
            (lane = merge(lane, (subspace_policy=_policy_with_max_bytes(lane.subspace_policy,
                                                                         available_bytes),)))
        result = _execute_checked(solver, lane, solve_request)
        result isa CIRitzSolveResult || throw(_GreensSectorTermination(
            result isa CINonconvergedResult ? result.reason : :unsupported,
            (charge=charge, result_type=typeof(result),
             diagnostics=result isa CINonconvergedResult ? result.diagnostics : (;))))
        push!(sectors, CIGreensSector(charge, result.values, result.vectors,
                                      lane.space, lane.hamiltonian;
                                      identity=result.identities.request,
                                      status=:converged))
    end
    _greens_with_sectors(request, sectors)
end

_greens_policy_identity(solver) =
    SolverPolicyIdentity((solver.reference, solver.truncation, solver.spin_basis,
        solver.energy_convention, solver.action_policy, solver.subspace_policy,
        solver.max_iterations, solver.max_matvecs, solver.max_bytes))

function _reuse_greens_sectors(workspace::CIWorkspace, request::CIGreensRequest,
                               solver::CISolver)
    all(s -> s isa Integer || s isa CIGreensStart, request.sectors) || return request
    current_policy = _greens_policy_identity(solver)
    workspace.last_result isa CIGreensResult || return request
    hasproperty(workspace.last_result.identities, :solver_policy) || return request
    workspace.last_result.identities.solver_policy == current_policy || return request
    cached = Dict{Tuple{Int,SpinSector},CIGreensSector}()
    for lane in workspace.lanes
        lane isa CIGreensSector && (cached[_sector_key(lane)] = lane)
    end
    for (i, entry) in enumerate(request.sectors)
        sector = get(cached, _sector_key(entry), nothing)
        sector === nothing && return request
        if request.spin_pairing !== nothing
            sector.space.pairs == _spin_global_pairs(request.spin_pairing, sector.space.n_impurity) ||
                return request
        end
        needed = request.source_state_sets[i] === nothing ? 1 : maximum(request.source_state_sets[i])
        size(sector.vectors, 2) >= needed || return request
    end
    _greens_with_sectors(request, (cached[_sector_key(entry)] for entry in request.sectors))
end

_reachable_spins(::Nothing) = (nothing,)
_reachable_spins(spin::SpinZ) = (SpinZ(spin.two_sz + 1), SpinZ(spin.two_sz - 1))
_reachable_spins(spin::TotalSpin) = spin.two_s == 0 ? (TotalSpin(1),) :
    (TotalSpin(spin.two_s + 1), TotalSpin(spin.two_s - 1))

function _greens_targets(key, addition, total)
    N, spin = key
    target = N + (addition ? 1 : -1)
    0 <= target <= total || return ()
    Tuple((target, next) for next in _reachable_spins(spin))
end

function _greens_preflight_budget(solver::CISolver,
                                 problem::GraftImpurityProblems.ImpurityProblem,
                                 request::CIGreensRequest)
    nimp = length(GraftImpurityFoundations.flavors(GraftImpurityProblems.problem_layout(problem)))
    nbath = length(GraftImpurityBaths.bath_orbitals(problem.bath))
    total = nimp + nbath
    terms = _impurity_terms(problem)
    spin = last(_sector_key(first(request.sectors)))
    pairs = _spin_pairs(request.spin_pairing, spin, nimp, nbath, terms)
    # The cache and all size estimates use the same (N, spin) key. A source
    # may also serve as a destination for several other sectors.
    estimates = Dict{Tuple{Int,SpinSector},NamedTuple}()
    estimate(key) = get!(estimates, key) do
        _sector_estimate(solver, nbath, nimp, length(terms), key..., pairs)
    end
    symmetric = request.self_energy isa SymmetricImprovedEstimator
    nindices = isempty(request.indices) ? (symmetric ? nimp : total) : length(request.indices)
    ncolumns = symmetric ? 2 * nimp : nindices
    retained = big(0)
    pole_storage = big(0)
    transition_storage = big(0)
    max_target_dim = big(1)
    source_count = 0
    for (i, entry) in enumerate(request.sectors)
        key = _sector_key(entry)
        start = estimate(key)
        iszero(start.dim) && throw(CIPreflightError(:empty_space, "starting Green sector is empty"))
        selected = request.source_state_sets[i]
        stored = entry isa CIGreensSector ? size(entry.vectors, 2) :
                 selected === nothing ? 1 : maximum(selected)
        count = selected === nothing ? stored : length(selected)
        stored <= start.dim && (selected === nothing || maximum(selected) <= stored) ||
            throw(CIPreflightError(:invalid_source_state, "source state lies outside its sector"))
        source_count += count
        retained += start.dim * stored
        for (addition, enabled) in ((true, request.addition), (false, request.removal))
            enabled || continue
            for target in _greens_targets(key, addition, total)
                dest = estimate(target)
                iszero(dest.dim) && continue
                max_target_dim = max(max_target_dim, dest.dim)
                pole_storage += count * dest.dim
                # One fermion factor maps each determinant to at most one
                # determinant. CSF expansion can spread it over several rows.
                entries = min(start.dim * dest.dim, start.det * start.width * dest.width)
                spin isa TotalSpin && (entries += min(start.det, dest.det))
                transition_storage = max(transition_storage, entries)
            end
        end
    end
    persistent = _problem_snapshot_bytes(problem) +
                 sum(e.bytes for e in values(estimates) if e.dim > 0)
    persistent += transition_storage * (sizeof(Int) + sizeof(Float64))
    if spin isa TotalSpin && solver.spin_basis === GUGASpace
        persistent += GraftCIOperators.guga_segment_bytes(length(pairs)) +
                      length(pairs) * solver.action_policy.thread_count
    end
    persistent += sizeof(ComplexF64) * (3 * retained + big(source_count) * ncolumns +
                  max_target_dim * (ncolumns + 1) + max(pole_storage, 1) * big(ncolumns)^2)
    if symmetric
        # H₁ is applied in each source/destination sector. Keep the joint
        # transition residues and weighted poles until the Schur projection.
        interaction = _interaction_terms(problem)
        spin === nothing || certify_spin_symmetry(interaction, pairs; su2=spin isa TotalSpin)
        for ((N, label), e) in estimates
            iszero(e.dim) && continue
            persistent += _sector_estimate(solver, nbath, nimp, length(interaction), N, label, pairs).bytes
        end
        persistent += sizeof(ComplexF64) * (retained + 2 * max_target_dim +
                      pole_storage * (big(ncolumns)^2 + big(nindices)^2))
    end
    if request.zgrid !== nothing
        persistent += sizeof(ComplexF64) * big(nindices)^2 * length(request.zgrid) *
                      (request.self_energy === false ? 1 : 2)
    end
    remaining = solver.max_bytes - persistent
    remaining > 0 || throw(CIPreflightError(:memory_budget,
        "Green-function sectors and outputs leave no resolvent budget"))
    Int(remaining)
end

const _GREENS_TERMINATION_PRECEDENCE = (:nonfinite, :memory_budget, :matvec_budget,
    :iteration_budget, :recurrence_failure, :orthogonality, :deflation_breakdown,
    :stagnation, :coverage)
_greens_primary_reason(reasons) = begin
    unique_reasons = unique(Symbol.(reasons))
    for reason in _GREENS_TERMINATION_PRECEDENCE
        reason in unique_reasons && return reason
    end
    isempty(unique_reasons) ? :greens_termination : first(unique_reasons)
end

function _greens_thermodynamic_coverage(request::CIGreensRequest)
    total = first(request.sectors).space.n_impurity + first(request.sectors).space.n_bath
    represented = big(0)
    for (i, sector) in enumerate(request.sectors)
        selected = request.source_state_sets[i]
        n = selected === nothing ? size(sector.vectors, 2) : length(selected)
        n == length(sector.space) || return :partial
        represented += big(n) * _multiplicity(_spin_sector(sector.space))
    end
    represented == (big(1) << total) ? :complete : :partial
end

function _greens_request_identity(request::CIGreensRequest, sectors=request.sectors;
                                  indices=request.indices)
    RequestIdentity((:greens_request, indices, request.spin_pairing, request.addition, request.removal,
        request.beta, request.mu, request.included_mu, request.zero_temperature,
        request.zgrid, request.self_energy, request.coverage_status,
        request.coverage_certified, request.source_state_sets,
        Tuple(s isa CIGreensSector ? s.identity : s for s in sectors)))
end

function _greens_global_modes(sector::CIGreensSector)
    sector.space.n_impurity + sector.space.n_bath
end
_greens_hamiltonian_identity(solver::CISolver, A, space) =
    CompiledHamiltonianIdentity((GraftCIBasis.config_identity(space), A.terms,
                                 solver.energy_convention, :ci_kernel_v1))

function _greens_validate_sectors(request::CIGreensRequest, solver::CISolver,
                                  problem::GraftImpurityProblems.ImpurityProblem)
    sectors = request.sectors
    nbits = _greens_global_modes(first(sectors))
    all(_greens_global_modes(s) == nbits for s in sectors) ||
        throw(CIPreflightError(:sector_identity, "all Green-function sectors must share global mode order"))
    all(s -> size(s.vectors, 1) == length(s.space), sectors) ||
        throw(CIPreflightError(:dimension, "Green-function sector vectors do not match their spaces"))
    all(s -> s.status == :converged, sectors) ||
        throw(CIPreflightError(:sector_status, "Green-function sectors must be residual-certified converged results"))
    for sector in sectors
        hermiticity_certificate(sector.hamiltonian) ||
            throw(CIPreflightError(:nonhermitian, "starting sector Hamiltonian failed exact Hermiticity certification"))
        size(sector.hamiltonian) == (length(sector.space), length(sector.space)) ||
            throw(CIPreflightError(:dimension, "starting sector Hamiltonian dimension mismatch"))
        map = _CompiledHermitianMap{ComplexF64,typeof(sector.hamiltonian)}(
            sector.hamiltonian, _greens_hamiltonian_identity(solver, sector.hamiltonian, sector.space).digest,
            solver.action_policy)
        residual_atol = solver.subspace_policy === nothing ? 1e-8 : solver.subspace_policy.residual_atol
        residual_rtol = solver.subspace_policy === nothing ? 1e-8 : solver.subspace_policy.residual_rtol
        ws = GraftCISubspaces.action_workspace(map, size(sector.vectors,2))
        HV = zeros(ComplexF64, size(sector.vectors))
        LinearAlgebra.mul!(HV, map, sector.vectors, 1, 0, ws)
        residuals = [norm(view(HV,:,j) - sector.energies[j] .* view(sector.vectors,:,j)) for j in axes(HV,2)]
        all(residuals[j] <= residual_atol + residual_rtol * max(1.0, abs(sector.energies[j])) for j in eachindex(residuals)) ||
            throw(CIPreflightError(:sector_residual, "starting sector eigenpairs are not residual-certified"))
    end
    symmetric = request.self_energy isa SymmetricImprovedEstimator
    limit = symmetric ? first(sectors).space.n_impurity : nbits
    indices = isempty(request.indices) ? collect(1:limit) : copy(request.indices)
    allunique(indices) && all(1 <= i <= limit for i in indices) ||
        throw(CIPreflightError(:invalid_indices, symmetric ?
            "symmetric self-energy indices must be impurity modes" :
            "one-particle indices must be unique global mode indices"))
    request.self_energy === true && indices != collect(1:nbits) &&
        throw(CIPreflightError(:unsupported_self_energy, "self-energy requires the full impurity-plus-bath matrix"))
    request.self_energy === true && request.zgrid === nothing &&
        throw(CIPreflightError(:invalid_grid, "self-energy requires an explicit finite z grid"))
    request.source_states === nothing || all(i -> 1 <= i <= size(first(sectors).vectors,2), request.source_states) ||
        throw(CIPreflightError(:invalid_source_state, "source state index is outside the starting sector"))
    indices
end

# A spinor connects M to M±1/2. For a highest-weight CSF source we
# evaluate only the component taking M=S to M'=S', then reconstruct the
# isotropic trace. The Clebsch-Gordan squares for the upper/lower branches
# are 1 and 2S/(2S+1); the traced weight per spin is
# (2S'+1) / [2(2S+1) |CG|²]. The source multiplicity is applied separately.
function _green_channels(indices, space, target_spin, addition)
    if target_spin === nothing
        return (; modes=indices, columns=eachindex(indices), spins=ones(Int, length(indices)),
                amplitude=1.0)
    end
    su2 = target_spin isa TotalSpin
    upper = su2 ? target_spin.two_s > space.two_s : target_spin.two_sz > space.two_sz
    component = upper == addition ? 1 : 2
    weight = su2 ? (upper ? (space.two_s + 2) / (2 * (space.two_s + 1)) : 0.5) : 1.0
    spins = zeros(Int, space.n_impurity + space.n_bath)
    representatives = similar(spins)
    for pair in space.pairs, σ in 1:2
        spins[pair[σ]] = σ
        representatives[pair[σ]] = pair[component]
    end
    modes = Int[]
    columns = zeros(Int, length(indices))
    for (i, mode) in enumerate(indices)
        !su2 && spins[mode] != component && continue
        rep = representatives[mode]
        column = findfirst(==(rep), modes)
        if column === nothing
            push!(modes, rep)
            column = length(modes)
        end
        columns[i] = column
    end
    (; modes, columns, spins=spins[indices], amplitude=sqrt(weight))
end

function _green_residue(residue, channels, addition)
    columns = channels.columns
    result = zeros(ComplexF64, length(columns), length(columns))
    for j in eachindex(columns), i in eachindex(columns)
        a, b = columns[i], columns[j]
        (a == 0 || b == 0 || channels.spins[i] != channels.spins[j]) && continue
        result[i, j] = addition ? residue[a, b] : residue[b, a]
    end
    result
end

# H₁ is impurity-local: it preserves the bath-transfer cutoff and, for
# spin-resolved runs, the chosen spin sector. Thus the commutator can be
# formed directly in the two projected spaces, also on the GUGA backend.
function _interaction_images(H₁, source, selected, policy)
    ws = action_workspace(H₁, 1; policy)
    images = Matrix{ComplexF64}(undef, length(source.space), length(selected))
    for (j, state) in enumerate(selected)
        mul!(view(images, :, j), H₁, view(source.vectors, :, state), 1, 0, ws)
    end
    images
end

function _green_source_block(source, destination, vector, channels, addition, policy,
                             interaction_image, destination_interaction, interaction_ws)
    m = length(channels.modes)
    joint = interaction_image !== nothing
    block = Matrix{ComplexF64}(undef, length(destination), joint ? 2m : m)
    for (column, mode) in enumerate(channels.modes)
        factor = addition ? Create(mode) : Annihilate(mode)
        transition = compile_transition(source, destination, (factor,))
        ws = action_workspace(transition, 1; policy)
        a = view(block, :, column)
        mul!(a, transition, vector, channels.amplitude, 0, ws)
        joint || continue
        # q = a H₁ - H₁ a, q† = H₁ a† - a† H₁. The same spinor amplitude
        # multiplies both source columns before the common Lanczos run.
        q = view(block, :, m + column)
        sign = addition ? 1 : -1
        mul!(q, destination_interaction, a, sign, 0, interaction_ws)
        mul!(q, transition, interaction_image, -sign * channels.amplitude, 1, ws)
    end
    block
end

function _greens_transition_set(request::CIGreensRequest, indices::Vector{Int},
                               solver::CISolver, problem, available_bytes::Int)
    transitions = LehmannTransition[]
    statuses = Symbol[]
    source_catalog = NamedTuple[]
    termination_reasons = Symbol[]
    part_diagnostics = NamedTuple[]
    action = _greens_charge_action(problem)
    maps = Dict{Tuple{Int,SpinSector},Union{Nothing,CompiledHamiltonian,GUGAHamiltonian}}(
        _sector_key(sector) => sector.hamiltonian for sector in request.sectors)
    symmetric = request.self_energy isa SymmetricImprovedEstimator
    # Eliminate every impurity a channel, even for a requested submatrix.
    modes = symmetric ? collect(1:first(request.sectors).space.n_impurity) : indices
    interaction = symmetric ? _interaction_terms(problem) : nothing
    local_maps = Dict{Tuple{Int,SpinSector},Union{CompiledHamiltonian,GUGAHamiltonian}}()
    interaction_map(key, space) = get!(local_maps, key) do
        compile_hamiltonian(space, interaction)
    end
    p = solver.subspace_policy
    resolver_policy = GraftCISubspaces.ResolventPolicy(
        max_iterations=p.max_iterations, max_matvecs=p.max_matvecs,
        max_bytes=min(p.max_bytes, available_bytes),
        orthogonality_atol=p.orthogonality_atol,
        orthogonality_rtol=p.orthogonality_rtol,
        rank_reveal_atol=p.orthogonality_atol,
        rank_reveal_rtol=p.orthogonality_rtol)
    state_offset = 0
    for (source_index, source) in enumerate(request.sectors)
        key = _sector_key(source)
        spin = last(key)
        selected = request.source_state_sets[source_index]
        selected === nothing && (selected = axes(source.vectors, 2))
        all(i -> 1 <= i <= size(source.vectors,2), selected) ||
            throw(CIPreflightError(:invalid_source_state, "source state index is outside a starting sector"))
        images = symmetric ? _interaction_images(interaction_map(key, source.space),
            source, selected, solver.action_policy) : nothing
        # Lehmann identities are (charge, integer): disjoint ranges prevent
        # two different spins at the same N from sharing a Boltzmann group.
        for state in selected
            push!(source_catalog, (id=(source.charge, state_offset + state), charge=source.charge,
                  energy=source.energies[state], multiplicity=_multiplicity(spin)))
        end
        for (addition, enabled) in ((true, request.addition), (false, request.removal))
            enabled || continue
            targets = _greens_targets(key, addition, _greens_global_modes(source))
            if isempty(targets)
                push!(statuses, :zero_source)
                for state in selected
                    push!(part_diagnostics, (source_charge=source.charge, source_spin=spin,
                        source_state=state, addition, target_charge=source.charge + (addition ? 1 : -1),
                        target_spin=nothing, source_norms=zeros(Float64, length(indices)),
                        zero_source=trues(length(indices)), resolver_status=:zero_source))
                end
            end
            for target in targets
                charge, target_spin = target
                channels = _green_channels(modes, source.space, target_spin, addition)
                isempty(channels.modes) && continue
                if symmetric
                    m = length(channels.modes)
                    aux = [j == 0 ? 0 : j + m for j in channels.columns]
                    channels = merge(channels, (columns=vcat(channels.columns, aux),
                                                spins=repeat(channels.spins, 2)))
                end
                H = get!(maps, target) do
                    manifold = TargetIrrep(action, U1Irrep(charge))
                    check = CISolveRequest(manifold, CompleteManifold();
                        spin_pairing=request.spin_pairing, spin_sector=target_spin)
                    lane = _build_lane(solver, problem, manifold; request_target=check.target,
                                       request_identity=check, allow_empty=true)
                    lane === nothing ? nothing : lane.hamiltonian
                end
                if H === nothing
                    push!(statuses, :zero_source)
                    for state in selected
                        push!(part_diagnostics, (source_charge=source.charge, source_spin=spin,
                            source_state=state, addition, target_charge=charge, target_spin,
                            source_norms=zeros(Float64, length(indices)), zero_source=trues(length(indices)),
                            resolver_status=:zero_source))
                    end
                    continue
                end
                map = _CompiledHermitianMap{ComplexF64,typeof(H)}(H,
                    _greens_hamiltonian_identity(solver, H, H.space).digest, solver.action_policy)
                H₁ = symmetric ? interaction_map(target, H.space) : nothing
                interaction_ws = symmetric ? action_workspace(H₁, 1; policy=solver.action_policy) : nothing
                for (j, state) in enumerate(selected)
                    vector = view(source.vectors, :, state)
                    block = _green_source_block(source.space, H.space, vector, channels,
                        addition, solver.action_policy, symmetric ? view(images, :, j) : nothing,
                        H₁, interaction_ws)
                    norms = [norm(view(block, :, j)) for j in axes(block, 2)]
                    resolved = try
                        GraftCISubspaces.band_lanczos_resolvent(map, block;
                            policy=resolver_policy, source_norms=norms)
                    catch error
                        error isa GraftCISubspaces.ResolventPreflightError &&
                            throw(CIPreflightError(:resolvent, sprint(showerror, error)))
                        rethrow()
                    end
                    physical = symmetric ? view(channels.columns, indices) : channels.columns
                    source_norms = [k == 0 ? 0.0 : norms[k] for k in physical]
                    status = resolved isa GraftCISubspaces.ResolventSuccess ? :converged : resolved.reason
                    push!(statuses, status)
                    push!(part_diagnostics, (source_charge=source.charge, source_spin=spin,
                        source_state=state, addition, target_charge=charge, target_spin, source_norms,
                        zero_source=source_norms .== 0, resolver_status=status,
                        resolver_diagnostics=resolved.diagnostics))
                    if resolved isa GraftCISubspaces.ResolventTermination
                        any(>(resolver_policy.rank_reveal_atol), norms) &&
                            push!(termination_reasons, resolved.reason)
                        continue
                    end
                    for pole in resolved.poles
                        residue = _green_residue(pole.residue, channels, addition)
                        push!(transitions, LehmannTransition(source.charge, source.energies[state],
                            charge, pole.energy, residue, addition; source_state=state_offset + state))
                    end
                end
            end
        end
        state_offset += size(source.vectors, 2)
    end
    transitions, Tuple(statuses), source_catalog, Tuple(termination_reasons), Tuple(part_diagnostics)
end

function _physical_green_poles(joint, indices)
    poles = LehmannPole{ComplexF64}[]
    for pole in joint
        weight = view(pole.residue, indices, indices)
        all(iszero, weight) || push!(poles, LehmannPole(pole.energy, weight))
    end
    poles
end

function _greens_h0(problem::GraftImpurityProblems.ImpurityProblem)
    layout = GraftImpurityProblems.problem_layout(problem)
    nimp = length(GraftImpurityFoundations.flavors(layout))
    orbitals = GraftImpurityBaths.bath_orbitals(problem.bath)
    nbath = length(orbitals); H = zeros(ComplexF64, nimp + nbath, nimp + nbath)
    H[1:nimp, 1:nimp] .= ComplexF64.(problem.h_loc.matrix)
    for q in 1:nbath
        mode = nimp + q
        H[mode, mode] = orbitals.energies[q]
        block = GraftImpurityFoundations.block_names(problem.bath.partition)[orbitals.block_indices[q]]
        block_flavors = GraftImpurityFoundations.block_flavors(problem.bath.partition, block)
        for (local_index, flavor) in enumerate(block_flavors)
            global_index = GraftImpurityFoundations.flavor_index(layout, flavor)
            v = orbitals.couplings[q][local_index]
            H[global_index, mode] += v
            H[mode, global_index] += conj(v)
        end
    end
    H
end

function _greens_sigma(values::Array{ComplexF64,3}, grid::Vector{ComplexF64}, h0::Matrix{ComplexF64})
    n = size(values, 1); size(values, 2) == n == size(h0,1) || throw(DimensionMismatch("Green/H0 dimensions disagree"))
    sigma = zeros(ComplexF64, n, n, length(grid)); condition = Float64[]
    for k in eachindex(grid)
        G = values[:, :, k]
        singular_values = svdvals(G); isempty(singular_values) && throw(ArgumentError("empty Green matrix"))
        minimum(singular_values) > sqrt(eps(Float64)) * max(1.0, maximum(singular_values)) ||
            throw(ArgumentError("Green matrix is too ill-conditioned for self-energy inversion"))
        push!(condition, cond(G))
        sigma[:, :, k] .= grid[k] .* Matrix{ComplexF64}(I, n, n) .- h0 .- inv(G)
    end
    sigma, condition
end

function solve!(workspace::CIWorkspace, solver::CISolver,
                problem::GraftImpurityProblems.ImpurityProblem,
                request::CIGreensRequest; kwargs...)
    isempty(kwargs) || throw(CIPreflightError(:unsupported_keyword,
        "unsupported Green-function solve! option(s): $(join(string.(keys(kwargs)), ", "))"))
    Base.trylock(workspace.lock) || throw(BusyWorkspaceError())
    try
        _greens_charge_action(problem)
        request.self_energy !== false && (!request.addition || !request.removal) &&
            throw(CIPreflightError(:incomplete_coverage,
                "self-energy requires both addition and removal Green-function parts"))
        existing = workspace.state.snapshot
        existing === nothing || canonical_identity(existing) == canonical_identity(problem) ||
            throw(CIPreflightError(:snapshot_identity, "CIWorkspace snapshot identity mismatch"))
        request.included_mu == solver.energy_convention.included_mu ||
            throw(CIPreflightError(:energy_frame,
                "CIGreensRequest.included_mu must match solver EnergyConvention"))
        available_bytes = try
            _greens_preflight_budget(solver, problem, request)
        catch error
            _raise_preflight(error)
        end
        request = try
            _materialize_greens_sectors(solver, problem,
                                        _reuse_greens_sectors(workspace, request, solver),
                                        available_bytes)
        catch error
            if error isa _GreensSectorTermination
                identities = (configuration_space=(),
                              compiled_hamiltonian=CompiledHamiltonianIdentity((:greens_sector_termination, request.sectors)),
                              solver_policy=_greens_policy_identity(solver),
                                  request=_greens_request_identity(request, request.sectors))
                result = CIGreensTermination(error.reason, LehmannPole{ComplexF64}[],
                    :partial, identities, error.diagnostics, ())
                previous = workspace.state
                workspace.state = _WorkspaceState(previous.generation + 1, (), (), result, deepcopy(problem))
                return result
            end
            _raise_preflight(error)
        end
        indices = try
            _greens_validate_sectors(request, solver, problem)
        catch error
            _raise_preflight(error)
        end
        transitions, sector_status, source_catalog, termination_reasons, part_diagnostics = try
            _greens_transition_set(request, indices, solver, problem, available_bytes)
        catch error
            _raise_preflight(error)
        end
        if !isempty(termination_reasons)
            config_id = Tuple(GraftCIBasis.config_identity(s.space) for s in request.sectors)
            policy_id = _greens_policy_identity(solver)
            request_id = _greens_request_identity(request, request.sectors; indices)
            identities = (configuration_space=config_id,
                          compiled_hamiltonian=CompiledHamiltonianIdentity((:greens_termination,
                              Tuple(_greens_hamiltonian_identity(solver, s.hamiltonian, s.space).digest for s in request.sectors))),
                          solver_policy=policy_id, request=request_id)
            partial_poles = try
                isempty(transitions) ? LehmannPole{ComplexF64}[] :
                    accumulate_lehmann_poles(transitions; beta=request.beta,
                        mu=request.mu, included_mu=request.included_mu,
                        zero_temperature=request.zero_temperature,
                        source_states=source_catalog, coverage_status=:partial).poles
            catch
                LehmannPole{ComplexF64}[]
            end
            if request.self_energy isa SymmetricImprovedEstimator
                partial_poles = _physical_green_poles(partial_poles, indices)
            end
            result = CIGreensTermination(_greens_primary_reason(termination_reasons),
                partial_poles, :partial, identities,
                (sector_status=sector_status, termination_reasons=termination_reasons,
                 reached_limits=unique(termination_reasons), primary_reason=_greens_primary_reason(termination_reasons),
                 source_count=length(transitions), indices=indices,
                 part_diagnostics=part_diagnostics), sector_status)
            previous = workspace.state
            workspace.state = _WorkspaceState(previous.generation + 1,
                Tuple(request.sectors), Tuple(request.sectors), result, deepcopy(problem))
            return result
        end
        if isempty(transitions)
            config_id = Tuple(GraftCIBasis.config_identity(s.space) for s in request.sectors)
            identities = (configuration_space=config_id,
                          compiled_hamiltonian=CompiledHamiltonianIdentity((:greens_zero_source,
                              Tuple(_greens_hamiltonian_identity(solver, s.hamiltonian, s.space).digest for s in request.sectors))),
                          solver_policy=_greens_policy_identity(solver),
                          request=_greens_request_identity(request, request.sectors; indices))
            result = CIGreensTermination(:zero_source, LehmannPole{ComplexF64}[],
                :partial, identities,
                (sector_status=sector_status, reached_limits=(:zero_source,),
                 primary_reason=:zero_source, source_count=0, indices=indices,
                 part_diagnostics=part_diagnostics), sector_status)
            previous = workspace.state
            workspace.state = _WorkspaceState(previous.generation + 1,
                Tuple(request.sectors), Tuple(request.sectors), result, deepcopy(problem))
            return result
        end
        result = try
            ensemble = accumulate_lehmann_poles(transitions; beta=request.beta,
                mu=request.mu, included_mu=request.included_mu,
                zero_temperature=request.zero_temperature,
                source_states=source_catalog,
                coverage_status=(request.coverage_status == :complete && request.coverage_certified &&
                    all(status -> status in (:converged, :zero_source), sector_status) ? :complete : :partial))
            if isempty(ensemble.poles)
                config_id = Tuple(GraftCIBasis.config_identity(s.space) for s in request.sectors)
                zero_ids = (configuration_space=config_id,
                            compiled_hamiltonian=CompiledHamiltonianIdentity((:greens_zero_source,
                                Tuple(_greens_hamiltonian_identity(solver, s.hamiltonian, s.space).digest for s in request.sectors))),
                            solver_policy=_greens_policy_identity(solver),
                            request=_greens_request_identity(request, request.sectors; indices))
                zero_result = CIGreensTermination(:zero_source, LehmannPole{ComplexF64}[],
                    :partial, zero_ids,
                    (sector_status=sector_status, reached_limits=(:zero_source,),
                     primary_reason=:zero_source, source_count=length(transitions),
                     indices=indices, part_diagnostics=part_diagnostics), sector_status)
                previous = workspace.state
                workspace.state = _WorkspaceState(previous.generation + 1,
                    Tuple(request.sectors), Tuple(request.sectors), zero_result, deepcopy(problem))
                return zero_result
            end
            discrete = nothing
            if request.self_energy isa SymmetricImprovedEstimator
                # Combine all thermal sources *before* the nonlinear Schur
                # complement. The public Green function contains only G₁₁.
                discrete = symmetric_improved_estimator(ensemble.poles; indices, max_bytes=available_bytes)
                physical = _physical_green_poles(ensemble.poles, indices)
                ensemble = LehmannResult(physical, nothing, ensemble.coverage_status, ensemble.diagnostics)
            end
            evaluated = request.zgrid === nothing ? ensemble : evaluate_lehmann(ensemble, request.zgrid)
            green = evaluated.values
            sigma = nothing; sigma_condition = nothing
            if discrete !== nothing
                request.zgrid === nothing || (sigma = evaluate_self_energy(discrete, request.zgrid))
            elseif request.self_energy === true
                evaluated.coverage_status == :complete ||
                    throw(CIPreflightError(:incomplete_coverage,
                        "self-energy requires complete addition/removal sector coverage"))
                green === nothing && throw(ArgumentError("self-energy requires explicit Green-function values"))
                h0 = _greens_h0(problem)
                # The compiled one-body operator is stored in the included
                # chemical-potential frame.  Pole positions above are in the
                # requested frame, so shift H0 exactly once for Dyson.
                h0 .-= (request.mu - request.included_mu) .* Matrix{ComplexF64}(I, size(h0,1), size(h0,2))
                sigma, sigma_condition = _greens_sigma(green, request.zgrid, h0)
            end
            config_id = Tuple(GraftCIBasis.config_identity(s.space) for s in request.sectors)
            ham_id = CompiledHamiltonianIdentity((:greens_hamiltonians,
                Tuple(_greens_hamiltonian_identity(solver, s.hamiltonian, s.space).digest for s in request.sectors)))
            policy_id = _greens_policy_identity(solver)
            request_id = _greens_request_identity(request, request.sectors; indices)
            identities = (configuration_space=config_id, compiled_hamiltonian=ham_id,
                          solver_policy=policy_id, request=request_id)
            diagnostics = merge(evaluated.diagnostics,
                (indices=indices, sector_status=sector_status,
                 part_diagnostics=part_diagnostics,
                 sigma_condition=sigma_condition, source_count=length(transitions),
                 requested_mu=request.mu, included_mu=request.included_mu,
                 coverage_scope=:requested_source_set,
                 thermodynamic_coverage=_greens_thermodynamic_coverage(request)))
            CIGreensResult(evaluated.poles, request.zgrid, green, sigma, discrete,
                           evaluated.coverage_status, identities, diagnostics,
                           sector_status)
        catch error
            error isa CIPreflightError && rethrow()
            error isa GraftCIEnsembles.DiscreteSelfEnergyBudgetError &&
                throw(CIPreflightError(:memory_budget, sprint(showerror, error)))
            throw(CIPreflightError(:greens_assembly, sprint(showerror, error)))
        end
        previous = workspace.state
        workspace.state = _WorkspaceState(previous.generation + 1,
            Tuple(request.sectors), Tuple(request.sectors), result, deepcopy(problem))
        result
    finally
        Base.unlock(workspace.lock)
    end
end
