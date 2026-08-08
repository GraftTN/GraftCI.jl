"""
Independent dense/Krylov oracles for the G3 subspace tests.

The fixture deliberately keeps a dense matrix as the source of truth and
implements the `AbstractHermitianLinearMap` protocol by direct block products.
It does not call the package's matrix eigensolver, diagonalizer, or residual
helpers, so test acceptance is based on an independently formed reference.
"""
module G3Oracle

using LinearAlgebra
using Random
using GraftCISubspaces

export DenseHermitianMap, dense_reference, projector, residuals,
       random_orthonormal, projector_angle, connected_clusters

struct DenseHermitianMap{T<:Number} <: AbstractHermitianLinearMap{T}
    data::Matrix{T}
    key::Symbol
    finite::Bool
    nonfinite_action::Bool
    action_calls::Base.RefValue{Int}
    workspace_calls::Base.RefValue{Int}
    workspace_maxwidth::Base.RefValue{Int}
    nan_after::Int
end

function DenseHermitianMap(A::AbstractMatrix{T}; key=:dense, finite=true, nonfinite_action=false,
                           action_calls=Ref(0), workspace_calls=Ref(0), workspace_maxwidth=Ref(0),
                           nan_after=0) where {T<:Number}
    size(A, 1) == size(A, 2) || throw(DimensionMismatch("Hermitian map must be square"))
    DenseHermitianMap{T}(Matrix(A), Symbol(key), finite, nonfinite_action, action_calls, workspace_calls, workspace_maxwidth, nan_after)
end

Base.size(A::DenseHermitianMap) = size(A.data)
Base.size(A::DenseHermitianMap, d::Integer) = size(A.data, d)
Base.eltype(::DenseHermitianMap{T}) where {T} = T

"A fresh workspace is required for each call; no package state is shared."
GraftCISubspaces.action_workspace(A::DenseHermitianMap, block_columns::Integer) =
    (A.workspace_calls[] += 1; A.workspace_maxwidth[] = max(A.workspace_maxwidth[], Int(block_columns));
     (block_columns=Int(block_columns), buffer=similar(A.data, size(A, 1), Int(block_columns))))

function LinearAlgebra.mul!(Y::AbstractMatrix, A::DenseHermitianMap, X::AbstractMatrix,
                           α::Number, β::Number, workspace)
    size(X, 1) == size(A, 1) || throw(DimensionMismatch("X row count"))
    size(Y) == size(X) || throw(DimensionMismatch("Y shape"))
    size(X, 2) <= workspace.block_columns || throw(DimensionMismatch("workspace columns"))
    A.action_calls[] += 1
    if A.nonfinite_action || (A.nan_after > 0 && A.action_calls[] > A.nan_after)
        fill!(Y, convert(eltype(Y), NaN))
        return Y
    end
    mul!(Y, A.data, X, α, β)
end

function LinearAlgebra.mul!(Y::AbstractVector, A::DenseHermitianMap, X::AbstractVector,
                           α::Number, β::Number, workspace)
    size(X, 1) == size(A, 1) || throw(DimensionMismatch("X length"))
    length(Y) == length(X) || throw(DimensionMismatch("Y length"))
    A.action_calls[] += 1
    if A.nonfinite_action || (A.nan_after > 0 && A.action_calls[] > A.nan_after)
        fill!(Y, convert(eltype(Y), NaN))
        return Y
    end
    mul!(Y, A.data, X, α, β)
end

GraftCISubspaces.diagonal!(d::AbstractVector, A::DenseHermitianMap, workspace) =
    (length(d) == size(A, 1) || throw(DimensionMismatch("diagonal length"));
     copyto!(d, real.(diag(A.data))); d)
GraftCISubspaces.operator_identity(A::DenseHermitianMap) = A.key
GraftCISubspaces.hermiticity_certificate(A::DenseHermitianMap) = A.finite

"Dense reference Ritz values/vectors, independent of `solve_subspace`."
function dense_reference(A::DenseHermitianMap; nev::Integer=size(A, 1))
    F = eigen(Hermitian(A.data))
    k = min(Int(nev), length(F.values))
    F.values[1:k], F.vectors[:, 1:k]
end

projector(X::AbstractMatrix) = X * X'
residuals(A::DenseHermitianMap, X::AbstractMatrix, θ::AbstractVector) =
    [norm(A.data * X[:, j] - θ[j] * X[:, j]) for j in axes(X, 2)]

"Deterministic orthonormal columns with an explicit local RNG."
function random_orthonormal(n::Integer, k::Integer; seed::Integer=0, complex::Bool=false)
    n > 0 && k > 0 && k <= n || throw(ArgumentError("invalid random dimensions"))
    rng = Xoshiro(seed)
    X = complex ? randn(rng, ComplexF64, n, k) : randn(rng, n, k)
    Matrix(qr(X).Q[:, 1:k])
end

"Largest principal angle (in radians) between two equal-rank spans."
function projector_angle(X::AbstractMatrix, Y::AbstractMatrix)
    size(X, 1) == size(Y, 1) || throw(DimensionMismatch("projector rows"))
    size(X, 2) == size(Y, 2) || throw(DimensionMismatch("projector ranks"))
    s = svdvals(qr(X).Q[:, 1:size(X, 2)]' * qr(Y).Q[:, 1:size(Y, 2)])
    σ = minimum(s)
    σ >= 1 - 1e-12 ? 0.0 : acos(clamp(σ, -1, 1))
end

"Connected components of residual intervals, with transitive edges."
function connected_clusters(values::AbstractVector, residuals::AbstractVector;
                            atol::Real=0, rtol::Real=0)
    n = length(values); n == length(residuals) || throw(DimensionMismatch())
    parent = collect(1:n)
    find(i) = parent[i] == i ? i : (parent[i] = find(parent[i]))
    union!(i, j) = begin
        ri, rj = find(i), find(j)
        ri == rj || (parent[rj] = ri)
        nothing
    end
    for i in 1:n, j in i+1:n
        τ = atol + rtol * max(1, abs(values[i]), abs(values[j]))
        gap = max(0, max(values[i] - residuals[i], values[j] - residuals[j]) -
                     min(values[i] + residuals[i], values[j] + residuals[j]))
        gap <= τ && union!(i, j)
    end
    groups = Dict{Int,Vector{Int}}()
    for i in 1:n
        push!(get!(groups, find(i), Int[]), i)
    end
    sort!(collect(Base.values(groups)); by=first)
end

end # module G3Oracle
