abstract type AbstractCISolveResult <: AbstractImpuritySolveResult end

struct U1Irrep
    charge::Int
    U1Irrep(n::Integer) = new(Int(n))
end
struct TargetIrrep{I}
    irrep::I
end
TargetIrrep(i::U1Irrep) = TargetIrrep{typeof(i)}(i)
struct IrrepScan{T<:Tuple}
    targets::T
    function IrrepScan(targets::Tuple)
        isempty(targets) && throw(ArgumentError("IrrepScan cannot be empty"))
        new{typeof(targets)}(targets)
    end
end
IrrepScan(targets::AbstractVector) = IrrepScan(Tuple(targets))

struct Lowest
    roots::Int
    guard_roots::Int
    function Lowest(roots::Integer; guard_roots::Integer=0)
        roots > 0 && guard_roots >= 0 || throw(ArgumentError("invalid Lowest target")); new(Int(roots), Int(guard_roots))
    end
end
struct Below
    cutoff::Float64
    max_returned_roots::Int
    guard_roots::Int
    coordinate::Symbol
    function Below(cutoff::Real, max_returned_roots::Integer; guard_roots::Integer=0, coordinate::Symbol=:compiled)
        isfinite(Float64(cutoff)) && max_returned_roots > 0 && guard_roots >= 0 || throw(ArgumentError("invalid Below target"))
        coordinate in (:compiled, :grand) || throw(ArgumentError("coordinate must be :compiled or :grand"))
        new(Float64(cutoff), Int(max_returned_roots), Int(guard_roots), coordinate)
    end
end
struct CompleteManifold end

struct CISolver <: AbstractImpuritySolver
    reference::BathReference
    policy::Any
    energy_convention::EnergyConvention
end
CISolver(reference::BathReference; policy=nothing, energy_convention=nothing) = energy_convention === nothing ? throw(ArgumentError("EnergyConvention must be explicit")) : CISolver(reference, policy, energy_convention)
mutable struct CIWorkspace <: AbstractImpurityWorkspace
    lock::ReentrantLock
    generation::Int
    committed::Any
end
CIWorkspace() = CIWorkspace(ReentrantLock(), 0, nothing)
struct BusyWorkspaceError <: Exception end
struct CISolveRequest{M,T} <: AbstractImpuritySolveRequest
    manifold::M
    target::T
    function CISolveRequest(manifold, target)
        new{typeof(manifold),typeof(target)}(manifold, target)
    end
end

struct CIRitzSolveResult{T} <: AbstractCISolveResult
    values::Vector{Float64}
    vectors::Matrix{T}
    residuals::Vector{Float64}
    invariance_status::Symbol
    ordering_status::Symbol
    returned_boundary_status::Symbol
    crosscheck_status::Symbol
    identities::NamedTuple
end
struct CIManifoldResult <: AbstractCISolveResult
    dimension::Int
    identities::NamedTuple
    seed::Any
end
struct CINonconvergedResult <: AbstractImpuritySolveResult
    reason::Symbol
    diagnostics::NamedTuple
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

canonical_identity(x) = canonical_digest(x)
kappa(lambda::Real, N::Integer, μ::Real, convention::EnergyConvention) = Float64(lambda) - (Float64(μ) - convention.included_mu) * Int(N)

function solve!(workspace::CIWorkspace, solver::CISolver, problem, request::CISolveRequest; kwargs...)
    lock(workspace.lock) do
        workspace.committed === nothing || nothing
        throw(ArgumentError("CI execution lowering is added in G4"))
    end
end
