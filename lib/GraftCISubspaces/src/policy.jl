abstract type AbstractHermitianLinearMap{T} end
struct DavidsonExpansion
    denominator_atol::Float64
    denominator_rtol::Float64
end
DavidsonExpansion(a::Real=1e-10, r::Real=1e-8) = DavidsonExpansion(Float64(a), Float64(r))
struct BlockKrylovExpansion end
struct SoftClusterLock end
struct HardReturnedClusterLock end
struct AllowUncertified end
struct RequireIndependentStartStability end
struct RequireCertified end
struct SubspaceIterationPolicy{E,L,O}
    block_size::Int; max_subspace::Int; restart_keep::Int; max_iterations::Int; max_matvecs::Int; max_bytes::Int
    residual_atol::Float64; residual_rtol::Float64; degeneracy_atol::Float64; degeneracy_rtol::Float64
    expansion::E; locking_policy::L; ordering_requirement::O
end
function SubspaceIterationPolicy(; block_size=2, max_subspace=16, restart_keep=4,
                                  max_iterations=100, max_matvecs=1000, max_bytes=10^8,
                                  residual_atol=1e-10, residual_rtol=1e-8,
                                  degeneracy_atol=1e-8, degeneracy_rtol=1e-6,
                                  expansion=DavidsonExpansion(), locking_policy=SoftClusterLock(),
                                  ordering_requirement=AllowUncertified())
    block_size > 0 && max_subspace > restart_keep > 0 || throw(ArgumentError("invalid subspace dimensions"))
    SubspaceIterationPolicy(block_size, max_subspace, restart_keep, max_iterations, max_matvecs, max_bytes,
        Float64(residual_atol), Float64(residual_rtol), Float64(degeneracy_atol), Float64(degeneracy_rtol), expansion, locking_policy, ordering_requirement)
end
struct SubspaceSuccess{T}
    values::Vector{Float64}; vectors::Matrix{T}; residuals::Vector{Float64}; iterations::Int; matvecs::Int
end
struct SubspaceTermination
    reason::Symbol; diagnostics::NamedTuple
end
function hermitian_eigensolve(A::AbstractMatrix{T}; nev::Int=1, kwargs...) where {T<:Number}
    F = eigen(Hermitian(Matrix(A))); k = min(nev, length(F.values)); vals = F.values[1:k]; vecs = F.vectors[:,1:k]; r = [norm(A*vecs[:,j] - vals[j]*vecs[:,j]) for j in 1:k]; SubspaceSuccess(vals, vecs, r, 1, 1)
end
solve_subspace(A::AbstractMatrix; nev::Int=1, kwargs...) = hermitian_eigensolve(A; nev, kwargs...)
