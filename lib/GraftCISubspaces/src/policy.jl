abstract type AbstractHermitianLinearMap{T} end

"The two native expansion policies supported by the version-1 engine."
struct DavidsonExpansion
    denominator_atol::Float64
    denominator_rtol::Float64
    function DavidsonExpansion(a::Real=1e-10, r::Real=1e-8)
        aa, rr = Float64(a), Float64(r)
        isfinite(aa) && isfinite(rr) && aa >= 0 && rr >= 0 ||
            throw(ArgumentError("Davidson denominator tolerances must be finite and nonnegative"))
        new(aa, rr)
    end
end
struct BlockKrylovExpansion end

struct SoftClusterLock end
struct HardReturnedClusterLock end
struct AllowUncertified end
struct RequireIndependentStartStability end
struct RequireCertified end
struct PivotedQRWithSVDCheck end
struct SVDRankReveal end
struct SameRecordedEnvironment end
struct InvariantSpan end

"Immutable complement-stream policy; no mutable RNG object crosses the API."
struct ComplementRNGPolicy
    algorithm::Symbol
    base_seed::UInt64
    stream_scheme_version::Int
    function ComplementRNGPolicy(algorithm::Symbol, base_seed::Integer, version::Integer)
        algorithm == :xoshiro || throw(ArgumentError("unsupported complement RNG algorithm"))
        base_seed >= 0 || throw(ArgumentError("base_seed must be nonnegative"))
        version > 0 || throw(ArgumentError("stream_scheme_version must be positive"))
        new(algorithm, UInt64(base_seed), Int(version))
    end
end
ComplementRNGPolicy(x::NamedTuple{(:algorithm,:base_seed,:stream_scheme_version)}) =
    ComplementRNGPolicy(Symbol(x.algorithm), x.base_seed, x.stream_scheme_version)
ComplementRNGPolicy() = ComplementRNGPolicy(:xoshiro, 0, 1)

struct SubspaceIterationPolicy{E,L,O,R,C,F}
    block_size::Int
    max_subspace::Int
    restart_keep::Int
    max_iterations::Int
    max_matvecs::Int
    max_bytes::Int
    residual_atol::Float64
    residual_rtol::Float64
    orthogonality_atol::Float64
    orthogonality_rtol::Float64
    degeneracy_atol::Float64
    degeneracy_rtol::Float64
    locking_policy::L
    stagnation_window::Int
    min_residual_improvement::Float64
    ordering_requirement::O
    crosscheck_starts::Int
    rank_reveal_method::R
    cholqr_condition_limit::Float64
    complement_rng_policy::C
    factorization_reproducibility::F
    expansion::E
end

function _positive_int(name::Symbol, x)
    x isa Integer && x > 0 || throw(ArgumentError("$name must be a positive integer"))
    Int(x)
end
function _tolerance_pair(a, r, name::Symbol)
    aa, rr = Float64(a), Float64(r)
    isfinite(aa) && isfinite(rr) && aa >= 0 && rr >= 0 && (aa > 0 || rr > 0) ||
        throw(ArgumentError("$name tolerances must be finite, nonnegative, and not both zero"))
    aa, rr
end
function _coerce_rng(x)
    x isa ComplementRNGPolicy && return x
    x isa NamedTuple && hasproperty(x, :algorithm) && hasproperty(x, :base_seed) && hasproperty(x, :stream_scheme_version) && return ComplementRNGPolicy(x)
    throw(ArgumentError("complement_rng_policy must be a ComplementRNGPolicy or canonical named tuple"))
end

function SubspaceIterationPolicy(; block_size=2, max_subspace=16, restart_keep=4,
                                  max_iterations=100, max_matvecs=1000, max_bytes=10^8,
                                  residual_atol=1e-10, residual_rtol=1e-8,
                                  orthogonality_atol=1e-12, orthogonality_rtol=1e-10,
                                  degeneracy_atol=1e-8, degeneracy_rtol=1e-6,
                                  locking_policy=SoftClusterLock(), stagnation_window=8,
                                  min_residual_improvement=1e-4,
                                  ordering_requirement=AllowUncertified(), crosscheck_starts=1,
                                  rank_reveal_method=PivotedQRWithSVDCheck(),
                                  cholqr_condition_limit=1e8,
                                  complement_rng_policy=ComplementRNGPolicy(),
                                  factorization_reproducibility=InvariantSpan(),
                                  expansion=DavidsonExpansion())
    bs, ms, rk = _positive_int(:block_size, block_size), _positive_int(:max_subspace, max_subspace), _positive_int(:restart_keep, restart_keep)
    mi, mv, mb = _positive_int(:max_iterations, max_iterations), _positive_int(:max_matvecs, max_matvecs), _positive_int(:max_bytes, max_bytes)
    rk < ms && ms >= rk + bs || throw(ArgumentError("require restart_keep < max_subspace and max_subspace >= restart_keep + block_size"))
    ra, rr = _tolerance_pair(residual_atol, residual_rtol, :residual)
    oa, orr = _tolerance_pair(orthogonality_atol, orthogonality_rtol, :orthogonality)
    da, dr = _tolerance_pair(degeneracy_atol, degeneracy_rtol, :degeneracy)
    sw = _positive_int(:stagnation_window, stagnation_window)
    improvement = Float64(min_residual_improvement)
    isfinite(improvement) && 0 < improvement < 1 || throw(ArgumentError("min_residual_improvement must lie in (0,1)"))
    cross = _positive_int(:crosscheck_starts, crosscheck_starts)
    locking_policy isa Union{SoftClusterLock,HardReturnedClusterLock} || throw(ArgumentError("unsupported locking policy"))
    ordering_requirement isa Union{AllowUncertified,RequireIndependentStartStability,RequireCertified} || throw(ArgumentError("unsupported ordering requirement"))
    ordering_requirement isa RequireIndependentStartStability && cross < 2 && throw(ArgumentError("independent-start ordering requires crosscheck_starts >= 2"))
    rank_reveal_method isa Union{PivotedQRWithSVDCheck,SVDRankReveal} || throw(ArgumentError("unsupported rank reveal method"))
    limit = Float64(cholqr_condition_limit)
    isfinite(limit) && limit >= 1 || throw(ArgumentError("cholqr_condition_limit must be finite and at least one"))
    rng = _coerce_rng(complement_rng_policy)
    factorization_reproducibility isa Union{SameRecordedEnvironment,InvariantSpan} || throw(ArgumentError("unsupported factorization reproducibility"))
    expansion isa Union{DavidsonExpansion,BlockKrylovExpansion} || throw(ArgumentError("unsupported expansion policy"))
    SubspaceIterationPolicy{typeof(expansion),typeof(locking_policy),typeof(ordering_requirement),typeof(rank_reveal_method),typeof(rng),typeof(factorization_reproducibility)}(
        bs, ms, rk, mi, mv, mb, ra, rr, oa, orr, da, dr, locking_policy, sw, improvement,
        ordering_requirement, cross, rank_reveal_method, limit, rng, factorization_reproducibility, expansion)
end

struct Lowest
    roots::Int
    guard_roots::Int
    function Lowest(roots::Integer; guard_roots::Integer=0)
        roots > 0 && guard_roots >= 0 || throw(ArgumentError("invalid Lowest target"))
        new(Int(roots), Int(guard_roots))
    end
end
Base.getproperty(target::Lowest, name::Symbol) = name === :k ? getfield(target, :roots) : getfield(target, name)
Base.propertynames(::Lowest, private::Bool=false) = (:roots, :k, :guard_roots)
struct Below
    cutoff::Float64
    max_returned_roots::Int
    guard_roots::Int
    coordinate::Symbol
    chemical_potential::Union{Nothing,Float64}
    function Below(cutoff::Real; max_returned_roots::Integer=1, guard_roots::Integer=0,
                   coordinate::Symbol=:compiled, mu=nothing)
        isfinite(Float64(cutoff)) && max_returned_roots > 0 && guard_roots >= 0 || throw(ArgumentError("invalid Below target"))
        coordinate in (:compiled, :grand) || throw(ArgumentError("coordinate must be :compiled or :grand"))
        μ = mu === nothing ? nothing : Float64(mu)
        μ === nothing || isfinite(μ) || throw(ArgumentError("grand-energy chemical potential must be finite"))
        new(Float64(cutoff), Int(max_returned_roots), Int(guard_roots), coordinate, μ)
    end
end
Base.getproperty(target::Below, name::Symbol) =
    name === :mu ? getfield(target, :chemical_potential) : getfield(target, name)
Base.propertynames(::Below, private::Bool=false) =
    (:cutoff, :max_returned_roots, :guard_roots, :coordinate, :chemical_potential, :mu)
Below(cutoff::Real, max_returned_roots::Integer; kwargs...) = Below(cutoff; max_returned_roots, kwargs...)
struct CompleteManifold
    function CompleteManifold(; guard_roots=0)
        guard_roots == 0 || throw(ArgumentError("CompleteManifold does not accept guard roots"))
        new()
    end
end

struct SubspaceSuccess{T}
    values::Vector{Float64}
    vectors::Matrix{T}
    residuals::Vector{Float64}
    iterations::Int
    matvecs::Int
    invariance_status::Symbol
    ordering_status::Symbol
    returned_boundary_status::Symbol
    crosscheck_status::Symbol
    diagnostics::NamedTuple
end
struct SubspaceTermination{T}
    reason::Symbol
    diagnostics::NamedTuple
    values::Vector{Float64}
    vectors::Matrix{T}
    residuals::Vector{Float64}
    iterations::Int
    matvecs::Int
    invariance_status::Symbol
    ordering_status::Symbol
    returned_boundary_status::Symbol
    crosscheck_status::Symbol
end
SubspaceTermination(reason::Symbol, diagnostics::NamedTuple) = SubspaceTermination(reason, diagnostics, Float64[], Matrix{Float64}(undef, 0, 0), Float64[], 0, 0, :failed, :uncertified, :ambiguous, :not_requested)

"Protocol hooks. Concrete maps implement these methods in their owning package."
Base.size(A::AbstractHermitianLinearMap) = throw(MethodError(size, (A,)))
Base.size(A::AbstractHermitianLinearMap, d::Integer) = size(A)[d]
Base.eltype(::AbstractHermitianLinearMap{T}) where {T} = T
action_workspace(A::AbstractHermitianLinearMap, block_columns::Integer) = throw(MethodError(action_workspace, (A, block_columns)))
action_workspace_bytes(A::AbstractHermitianLinearMap, block_columns::Integer) =
    Int(sizeof(eltype(A)) * size(A, 1) * max(Int(block_columns), 1))
diagonal!(d::AbstractVector, A::AbstractHermitianLinearMap, workspace) = throw(MethodError(diagonal!, (d, A, workspace)))
operator_identity(A::AbstractHermitianLinearMap) = throw(MethodError(operator_identity, (A,)))
hermiticity_certificate(A::AbstractHermitianLinearMap) = throw(MethodError(hermiticity_certificate, (A,)))
