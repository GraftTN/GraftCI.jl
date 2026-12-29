"""Backend-neutral block resolvents for certified Hermitian linear maps.

This layer deliberately knows nothing about impurity sectors or physical
operator sources.  A caller supplies a source block ``B`` in the coordinate
space of an `AbstractHermitianLinearMap`; the result represents the projected
matrix resolvent ``B'*(z*I-A)^(-1)*B`` through explicit poles and positive
semidefinite residues.  The source columns are not normalized or discarded:
their actual norms are retained in the result, including exact zero columns.
"""

abstract type AbstractResolventResult end

"""Full block reorthogonalization used by the native band-Lanczos engine."""
struct FullReorthogonalization end

"""Selective reorthogonalization threshold for accepted block frontiers."""
struct SelectiveReorthogonalization
    threshold::Float64
    function SelectiveReorthogonalization(threshold::Real=1e-10)
        value = Float64(threshold)
        isfinite(value) && value >= 0 ||
            throw(ArgumentError("selective reorthogonalization threshold must be finite and nonnegative"))
        new(value)
    end
end

struct ResolventPolicy{R}
    max_iterations::Int
    max_matvecs::Int
    max_bytes::Int
    orthogonality_atol::Float64
    orthogonality_rtol::Float64
    rank_reveal_atol::Float64
    rank_reveal_rtol::Float64
    reorthogonalization::R
end

function ResolventPolicy(; max_iterations::Integer=64, max_matvecs::Integer=1000,
                         max_bytes::Integer=10^8,
                         orthogonality_atol::Real=1e-12,
                         orthogonality_rtol::Real=1e-10,
                         rank_reveal_atol::Real=1e-12,
                         rank_reveal_rtol::Real=1e-10,
                         reorthogonalization=FullReorthogonalization())
    mi = _res_positive_int(:max_iterations, max_iterations)
    mv = _res_positive_int(:max_matvecs, max_matvecs)
    mb = _res_positive_int(:max_bytes, max_bytes)
    oa, or = _res_tol_pair(orthogonality_atol, orthogonality_rtol,
                           :orthogonality)
    ra, rr = _res_tol_pair(rank_reveal_atol, rank_reveal_rtol,
                           :rank_reveal)
    reorthogonalization isa Union{FullReorthogonalization,
                                  SelectiveReorthogonalization} ||
        throw(ArgumentError("unsupported reorthogonalization policy"))
    ResolventPolicy{typeof(reorthogonalization)}(mi, mv, mb, oa, or, ra, rr,
                                                 reorthogonalization)
end

"""Map the common eigensolver policy onto the resolvent budget/orthogonality seam."""
ResolventPolicy(policy::SubspaceIterationPolicy;
                reorthogonalization=FullReorthogonalization()) =
    ResolventPolicy(max_iterations=policy.max_iterations,
                    max_matvecs=policy.max_matvecs,
                    max_bytes=policy.max_bytes,
                    orthogonality_atol=policy.orthogonality_atol,
                    orthogonality_rtol=policy.orthogonality_rtol,
                    rank_reveal_atol=policy.orthogonality_atol,
                    rank_reveal_rtol=policy.orthogonality_rtol,
                    reorthogonalization=reorthogonalization)

function _res_positive_int(name::Symbol, x)
    x isa Integer && x > 0 || throw(ArgumentError("$name must be a positive integer"))
    try
        Int(x)
    catch
        throw(ArgumentError("$name does not fit in Int"))
    end
end

function _res_tol_pair(a, r, name::Symbol)
    aa, rr = Float64(a), Float64(r)
    isfinite(aa) && isfinite(rr) && aa >= 0 && rr >= 0 && (aa > 0 || rr > 0) ||
        throw(ArgumentError("$name tolerances must be finite, nonnegative, and not both zero"))
    aa, rr
end

struct ResolventPole{T<:Number}
    energy::Float64
    residue::Matrix{T}
    function ResolventPole(energy::Real, residue::AbstractMatrix{T}) where {T<:Number}
        value = Float64(energy)
        isfinite(value) || throw(ArgumentError("pole energy must be finite"))
        R = Matrix{T}(residue)
        size(R, 1) == size(R, 2) ||
            throw(DimensionMismatch("residue matrix must be square"))
        all(isfinite, real.(R)) && all(isfinite, imag.(complex.(R))) ||
            throw(ArgumentError("residue matrix must be finite"))
        scale = max(1.0, norm(R, Inf))
        norm(R - R', Inf) <= 1e-10 * scale ||
            throw(ArgumentError("residue matrix must be Hermitian"))
        isempty(R) || minimum(eigvals(Hermitian((R + R') / 2))) >= -1e-10 * scale ||
            throw(ArgumentError("residue matrix must be positive semidefinite"))
        new{T}(value, R)
    end
end

struct ResolventSuccess{T<:Number,R<:AbstractMatrix{T}} <: AbstractResolventResult
    status::Symbol
    poles::Vector{ResolventPole{T}}
    source_norms::Vector{Float64}
    source_rank::Int
    iterations::Int
    matvecs::Int
    basis::R
    projected_matrix::Matrix{T}
    tridiagonal::Matrix{T}
    diagnostics::NamedTuple
end

struct ResolventTermination{T<:Number,R<:AbstractMatrix{T}} <: AbstractResolventResult
    reason::Symbol
    poles::Vector{ResolventPole{T}}
    source_norms::Vector{Float64}
    source_rank::Int
    iterations::Int
    matvecs::Int
    basis::R
    projected_matrix::Matrix{T}
    tridiagonal::Matrix{T}
    diagnostics::NamedTuple
end

struct ResolventGridResult{T<:Number} <: AbstractResolventResult
    status::Symbol
    poles::Vector{ResolventPole{T}}
    grid::Vector{ComplexF64}
    values::Array{ComplexF64,3}
    source_norms::Vector{Float64}
    diagnostics::NamedTuple
end

struct ResolventPreflightError <: Exception
    reason::Symbol
    message::String
end
Base.showerror(io::IO, error::ResolventPreflightError) = print(io, error.message)

struct _ResolventOrthogonalityFailure <: Exception
    message::String
end

function _res_reached_limits(reason::Symbol, iterations::Int, matvecs::Int,
                             policy::ResolventPolicy)
    limits = Symbol[reason]
    matvecs >= policy.max_matvecs && reason != :matvec_budget &&
        push!(limits, :matvec_budget)
    iterations >= policy.max_iterations && reason != :iteration_budget &&
        push!(limits, :iteration_budget)
    Tuple(limits)
end

function _res_empty_basis(::Type{T}, n::Int) where {T<:Number}
    Matrix{T}(undef, n, 0)
end

function _res_termination(reason::Symbol, ::Type{T}, n::Int, source_norms,
                          source_rank::Int, iterations::Int, matvecs::Int,
                          diagnostics::NamedTuple; basis=nothing,
                          projected_matrix=nothing, tridiagonal=nothing,
                          poles=nothing) where {T<:Number}
    Q = basis === nothing ? _res_empty_basis(T, n) : Matrix{T}(basis)
    P = projected_matrix === nothing ? Matrix{T}(undef, 0, 0) : Matrix{T}(projected_matrix)
    L = tridiagonal === nothing ? Matrix{T}(undef, 0, 0) : Matrix{T}(tridiagonal)
    diag = hasproperty(diagnostics, :reached_limits) ? diagnostics :
           merge(diagnostics, (reached_limits=(reason,), primary_reason=reason))
    ResolventTermination{T,typeof(Q)}(reason, poles === nothing ? ResolventPole{T}[] : poles,
                                      Float64.(source_norms), source_rank,
                                      iterations, matvecs, Q, P, L, diag)
end

"""
Termination at a budget.  The block Lanczos matrix of the iterations that
were completed is a valid Krylov truncation of the resolvent, so its Ritz
poles are reported together with that matrix.  They have not passed the
projected-matrix audit a `ResolventSuccess` carries, which the diagnostics
record as `pole_source = :truncated_krylov`.
"""
function _res_budget_termination(reason::Symbol, ::Type{T}, n::Int, source_norms,
                                 source_rank::Int, iterations::Int, matvecs::Int,
                                 diagnostics::NamedTuple, basis,
                                 alpha_blocks, beta_blocks, R::AbstractMatrix{T},
                                 source_columns::Int) where {T<:Number}
    if isempty(alpha_blocks)
        return _res_termination(reason, T, n, source_norms, source_rank, iterations,
                                matvecs, merge(diagnostics, (pole_source=:none,));
                                basis=basis)
    end
    tridiagonal = _res_block_tridiagonal(alpha_blocks, beta_blocks)
    poles = _res_poles(tridiagonal, R, source_columns)
    _res_termination(reason, T, n, source_norms, source_rank, iterations, matvecs,
                     merge(diagnostics, (pole_source=:truncated_krylov,
                                         tridiagonal_dimension=size(tridiagonal, 1)));
                     basis=basis, tridiagonal=tridiagonal, poles=poles)
end

function _res_validate_map(A::AbstractHermitianLinearMap{T}) where {T<:Number}
    dims = try
        size(A)
    catch error
        error isa MethodError || rethrow(error)
        throw(ResolventPreflightError(:unsupported_capability,
                                      "Hermitian map must implement size"))
    end
    length(dims) == 2 && dims[1] == dims[2] && dims[1] > 0 ||
        throw(ResolventPreflightError(:dimension,
                                      "Hermitian resolvent map must be nonempty and square"))
    certificate = try
        hermiticity_certificate(A)
    catch error
        error isa MethodError || rethrow(error)
        throw(ResolventPreflightError(:unsupported_capability,
                                      "Hermitian map must implement hermiticity_certificate"))
    end
    certificate === true ||
        throw(ResolventPreflightError(:nonhermitian,
                                      "Hermitian certification failed"))
    identity = try
        operator_identity(A)
    catch error
        error isa MethodError || rethrow(error)
        throw(ResolventPreflightError(:unsupported_capability,
                                      "Hermitian map must implement operator_identity"))
    end
    identity === nothing &&
        throw(ResolventPreflightError(:unsupported_capability,
                                      "operator_identity must be nonnothing"))
    n = dims[1]
    n, identity
end

function _res_protocol_failure(context::AbstractString, error)
    error isa ResolventPreflightError && throw(error)
    if error isa MethodError || error isa DimensionMismatch || error isa ArgumentError
        reason = error isa DimensionMismatch ? :dimension : :unsupported_capability
        throw(ResolventPreflightError(reason,
                                      "$context: $(sprint(showerror, error))"))
    end
    throw(error)
end

function _res_source_norms(B::AbstractMatrix)
    norms = Float64[norm(view(B, :, j)) for j in axes(B, 2)]
    all(isfinite, norms) ||
        throw(ResolventPreflightError(:nonfinite_source,
                                      "source block contains nonfinite values"))
    norms
end

function _res_source_qr(B::AbstractMatrix{T}, policy::ResolventPolicy;
                        source_norms=nothing) where {T<:Number}
    n, m = size(B)
    norms = source_norms === nothing ? _res_source_norms(B) : source_norms
    length(norms) == m ||
        throw(ResolventPreflightError(:source_norms,
                                      "source norms must match source column count"))
    m == 0 && throw(ResolventPreflightError(:zero_source,
                                            "source block must have at least one column"))
    if m == 1
        # A single column is its own rank-revealing factorization: its norm is
        # the only singular value, so no decomposition is needed.
        σ = Float64(norms[1])
        σ > policy.rank_reveal_atol + policy.rank_reveal_rtol * σ ||
            return (_res_empty_basis(T, n), Matrix{T}(undef, 0, m), norms, 0)
        Q = Matrix{T}(undef, n, 1)
        Q .= B ./ σ
        err = abs(real(dot(Q, Q)) - 1)
        err <= policy.orthogonality_atol + policy.orthogonality_rtol ||
            throw(ResolventPreflightError(:rank_reveal,
                                          "source rank revelation failed orthogonality check"))
        return Q, fill(convert(T, dot(Q, B)), 1, 1), norms, 1
    end
    S = svd(Matrix(B); full=false)
    σ = S.S
    σmax = isempty(σ) ? 0.0 : Float64(maximum(σ))
    threshold = policy.rank_reveal_atol + policy.rank_reveal_rtol * σmax
    rank = count(>(threshold), σ)
    rank == 0 && return (_res_empty_basis(T, n), Matrix{T}(undef, 0, m), norms, 0)
    Q = Matrix{T}(S.U[:, 1:rank])
    R = Q' * B
    # The rank-revealed source must satisfy the declared orthogonality bound;
    # failing closed here is preferable to silently changing source weights.
    err = norm(Q' * Q - I(rank), 2)
    err <= policy.orthogonality_atol + policy.orthogonality_rtol ||
        throw(ResolventPreflightError(:rank_reveal,
                                      "source rank revelation failed orthogonality check"))
    Q, Matrix{T}(R), norms, rank
end

function _res_validate_source_norms(actual::Vector{Float64}, supplied)
    supplied === nothing && return actual
    supplied isa AbstractVector && length(supplied) == length(actual) ||
        throw(ResolventPreflightError(:source_norms,
                                      "source_norms must match source column count"))
    declared = Float64.(supplied)
    all(isfinite, declared) && all(>=(0), declared) ||
        throw(ResolventPreflightError(:source_norms,
                                      "source_norms must be finite and nonnegative"))
    for j in eachindex(actual)
        isapprox(actual[j], declared[j]; atol=1e-12, rtol=1e-10) ||
            throw(ResolventPreflightError(:source_norm_mismatch,
                                          "declared source norm does not match source block"))
    end
    declared
end

function _res_bytes(A, n::Int, basis_columns::Int, source_columns::Int,
                    ::Type{T}, policy::ResolventPolicy;
                    workspace_columns::Int=source_columns) where {T<:Number}
    # Logical owned storage includes the accumulated basis, one action block,
    # the projected matrix, and the map-declared action workspace.
    cols = max(basis_columns + source_columns, 1)
    vectors = Int128(sizeof(T)) * Int128(n) * Int128(cols) * 2
    projected = Int128(sizeof(T)) * Int128(max(basis_columns, 1))^2
    workspace = try
        raw = action_workspace_bytes(A, max(workspace_columns, 1))
        raw isa Integer && raw >= 0 ||
            throw(ResolventPreflightError(:unsupported_capability,
                                          "action_workspace_bytes must be nonnegative"))
        Int128(raw)
    catch error
        error isa ResolventPreflightError && rethrow(error)
        throw(ResolventPreflightError(:unsupported_capability,
                                      "Hermitian map must implement action_workspace_bytes"))
    end
    vectors > typemax(Int128) - projected && return typemax(Int128)
    total = vectors + projected
    total > typemax(Int128) - workspace ? typemax(Int128) : total + workspace
end

function _res_protocol_preflight(A::AbstractHermitianLinearMap{T}, n::Int,
                                 workspace_columns::Int) where {T<:Number}
    workspace = try
        action_workspace(A, max(workspace_columns, 1))
    catch error
        _res_protocol_failure("action_workspace preflight failed", error)
    end
    workspace === nothing &&
        throw(ResolventPreflightError(:unsupported_capability,
                                      "action_workspace must return a workspace object"))
    diagonal = zeros(Float64, n)
    returned = try
        diagonal!(diagonal, A, workspace)
    catch error
        _res_protocol_failure("diagonal! preflight failed", error)
    end
    returned === diagonal ||
        throw(ResolventPreflightError(:unsupported_capability,
                                      "diagonal! must return its destination vector"))
    all(isfinite, diagonal) ||
        throw(ResolventPreflightError(:nonfinite,
                                      "Hermitian map diagonal is nonfinite"))
    width = max(workspace_columns, 1)
    X = zeros(T, max(n - 1, 0), width)
    Y = zeros(T, n, width)
    applicable(LinearAlgebra.mul!, Y, A, X, one(T), zero(T), workspace) ||
        throw(ResolventPreflightError(:unsupported_capability,
                                      "Hermitian map must implement block mul!"))
    try
        # Probe dispatch with an intentionally malformed row shape.  A map
        # that owns the block method should reject this before touching an
        # operator action; a missing method raises MethodError and is mapped
        # to the typed capability failure above.
        LinearAlgebra.mul!(Y, A, X, one(T), zero(T), workspace)
    catch error
        error isa ResolventPreflightError && throw(error)
        error isa MethodError &&
            throw(ResolventPreflightError(:unsupported_capability,
                                          "block mul! preflight failed: $(sprint(showerror, error))"))
        # A concrete block action is allowed to reject the intentionally
        # malformed probe shape; this is evidence that dispatch exists and
        # leaves the action counter untouched.  ArgumentError, by contrast,
        # denotes a capability-local failure rather than shape validation.
        error isa DimensionMismatch ||
            _res_protocol_failure("block mul! preflight failed", error)
    end
    workspace
end

"Column store for the accepted Krylov blocks; grows geometrically, never by concatenation."
mutable struct _ResBasis{T<:Number}
    data::Matrix{T}
    columns::Int
    widths::Vector{Int}
    limit::Int          # column count the run cannot exceed
end

function _ResBasis(Q0::AbstractMatrix{T}, limit::Int) where {T<:Number}
    n, width = size(Q0)
    data = Matrix{T}(undef, n, max(width, min(limit, max(4 * width, 16))))
    copyto!(view(data, :, 1:width), Q0)
    _ResBasis{T}(data, width, Int[width], limit)
end

_res_columns(basis::_ResBasis) = view(basis.data, :, 1:basis.columns)

"Block `back` steps behind the frontier (`back = 0` is the frontier itself)."
function _res_block(basis::_ResBasis, back::Int)
    stop = basis.columns - sum(view(basis.widths, (length(basis.widths) - back + 1):length(basis.widths)); init=0)
    view(basis.data, :, (stop - basis.widths[end - back] + 1):stop)
end

function _res_push!(basis::_ResBasis{T}, block::AbstractMatrix{T}) where {T<:Number}
    needed = basis.columns + size(block, 2)
    if needed > size(basis.data, 2)
        capacity = max(needed, min(max(basis.limit, needed), 2 * size(basis.data, 2)))
        grown = Matrix{T}(undef, size(basis.data, 1), capacity)
        copyto!(view(grown, :, 1:basis.columns), _res_columns(basis))
        basis.data = grown
    end
    copyto!(view(basis.data, :, (basis.columns + 1):needed), block)
    push!(basis.widths, size(block, 2))
    basis.columns = needed
    basis
end

# `Q' * W` and `W -= Q * C` for a block `W`.  A single-column block, the
# common case of one source vector, goes through the matrix-vector kernels.
function _res_overlap(Q::AbstractMatrix{T}, W::AbstractMatrix{T}) where {T<:Number}
    size(W, 2) == 1 || return Q' * W
    overlap = Matrix{T}(undef, size(Q, 2), 1)
    LinearAlgebra.mul!(view(overlap, :, 1), Q', view(W, :, 1))
    overlap
end

function _res_subtract!(W::AbstractMatrix{T}, Q::AbstractMatrix{T},
                        C::AbstractMatrix{T}) where {T<:Number}
    if size(W, 2) == 1
        LinearAlgebra.mul!(view(W, :, 1), Q, view(C, :, 1), -one(T), one(T))
    else
        LinearAlgebra.mul!(W, Q, C, -one(T), one(T))
    end
    W
end

"Remove from `W`, in place, its components along the orthonormal columns `Q`."
function _res_reorthogonalize!(W::AbstractMatrix{T}, Q::AbstractMatrix{T},
                               ::FullReorthogonalization) where {T<:Number}
    # Classical Gram-Schmidt, applied twice.
    for _ in 1:2
        _res_subtract!(W, Q, _res_overlap(Q, W))
    end
    W
end

function _res_reorthogonalize!(W::AbstractMatrix{T}, Q::AbstractMatrix{T},
                               mode::SelectiveReorthogonalization) where {T<:Number}
    overlap = _res_overlap(Q, W)
    if norm(overlap) > mode.threshold * max(norm(W), eps(Float64))
        _res_subtract!(W, Q, overlap)
    end
    W
end

"Orthonormal basis of the already projected block `W`, audited against `Q`."
function _res_reveal(W::AbstractMatrix{T}, Q::AbstractMatrix{T},
                     policy::ResolventPolicy) where {T<:Number}
    Qnext = _res_source_qr(W, policy)[1]
    if size(Q, 2) > 0 && size(Qnext, 2) > 0
        tolerance = policy.orthogonality_atol + policy.orthogonality_rtol
        overlap = _res_overlap(Q, Qnext)
        if policy.reorthogonalization isa FullReorthogonalization && norm(overlap, 2) > tolerance
            # Normalizing a weak singular direction can amplify its component
            # in the old basis. Orthogonalize the *normalized* block, preserving
            # the rank already selected from W. Never complete a lost direction.
            _res_subtract!(Qnext, Q, overlap)
            F = qr!(Qnext)
            minimum(abs, diag(F.R)) > policy.rank_reveal_atol + policy.rank_reveal_rtol ||
                throw(_ResolventOrthogonalityFailure("normalized frontier lost rank after projection"))
            Qnext = Matrix(F.Q)
            norm(Qnext' * Qnext - I, 2) <= tolerance ||
                throw(_ResolventOrthogonalityFailure("normalized frontier is not orthonormal"))
            overlap = _res_overlap(Q, Qnext)
        end
        norm(overlap, 2) <= tolerance ||
            throw(_ResolventOrthogonalityFailure(
                "accepted resolvent block violates declared orthogonality tolerance"))
    end
    Qnext
end

function _res_action(A::AbstractHermitianLinearMap{T}, X::AbstractMatrix{T}) where {T<:Number}
    size(X, 2) == 0 && return Matrix{T}(undef, size(A, 1), 0)
    ws = action_workspace(A, size(X, 2))
    Y = zeros(T, size(A, 1), size(X, 2))
    LinearAlgebra.mul!(Y, A, X, one(T), zero(T), ws)
    Y
end

function _res_poles(Tproj::AbstractMatrix{T}, R::AbstractMatrix{T}, source_columns::Int) where {T<:Number}
    isempty(Tproj) && return ResolventPole{T}[]
    F = eigen(Hermitian((Tproj + Tproj') / 2))
    nproj = length(F.values)
    first_block = min(size(R, 1), nproj)
    poles = ResolventPole{T}[]
    for j in 1:nproj
        c = zeros(T, source_columns)
        first_block > 0 && (c .= R' * F.vectors[1:first_block, j])
        residue = c * c'
        # Force exact Hermiticity in the reported representation while keeping
        # the PSD outer-product construction as the source of truth.
        residue = (residue + residue') / 2
        push!(poles, ResolventPole(F.values[j], residue))
    end
    poles
end

function _res_block_tridiagonal(alpha_blocks::Vector{<:AbstractMatrix{T}},
                                beta_blocks::Vector{<:AbstractMatrix{T}}) where {T<:Number}
    isempty(alpha_blocks) && return Matrix{T}(undef, 0, 0)
    widths = Int[size(block, 1) for block in alpha_blocks]
    offsets = cumsum(vcat(1, widths[1:end-1]))
    total = sum(widths)
    banded = zeros(T, total, total)
    for i in eachindex(alpha_blocks)
        rows = offsets[i]:(offsets[i] + widths[i] - 1)
        banded[rows, rows] .= (alpha_blocks[i] + alpha_blocks[i]') / 2
        i == 1 && continue
        β = beta_blocks[i - 1]
        cols = offsets[i]:(offsets[i] + widths[i] - 1)
        prev = offsets[i - 1]:(offsets[i - 1] + widths[i - 1] - 1)
        size(β) == (length(prev), length(cols)) || continue
        banded[prev, cols] .= β
        banded[cols, prev] .= β'
    end
    banded
end

function _res_band_from_projected(projected::AbstractMatrix{T},
                                  widths::Vector{Int}) where {T<:Number}
    total = sum(widths)
    size(projected) == (total, total) || return Matrix{T}(projected)
    offsets = cumsum(vcat(1, widths[1:end-1]))
    banded = zeros(T, total, total)
    for i in eachindex(widths)
        for j in max(1, i - 1):min(length(widths), i + 1)
            ri = offsets[i]:(offsets[i] + widths[i] - 1)
            cj = offsets[j]:(offsets[j] + widths[j] - 1)
            banded[ri, cj] .= projected[ri, cj]
        end
    end
    (banded + banded') / 2
end

function _resolve_backend(A::AbstractHermitianLinearMap{T}, B::AbstractMatrix{T},
                          policy::ResolventPolicy; source_norms=nothing,
                          grid=nothing) where {T<:Number}
    n, identity = _res_validate_map(A)
    size(B, 1) == n || throw(ResolventPreflightError(:dimension,
                                                     "source row count must match map dimension"))
    # Precharge before rank revelation or action workspace allocation.  This is
    # a conservative logical limit and intentionally excludes Julia allocator
    # overhead, matching SubspaceIterationPolicy's budget semantics.
    # Source norms are part of every outcome, including a precharged memory
    # termination.  Computing these local norms does not reveal rank or invoke
    # the operator, and keeps the early budget refusal from fabricating zeros.
    actual_norms = _res_source_norms(B)
    declared_norms = _res_validate_source_norms(actual_norms, source_norms)
    initial_bytes = _res_bytes(A, n, size(B, 2), size(B, 2), T, policy)
    initial_bytes <= policy.max_bytes ||
        return _res_termination(:memory_budget, T, n,
                                declared_norms, 0, 0, 0,
                                (operator_identity=identity,
                                 required_bytes=initial_bytes,
                                 max_bytes=policy.max_bytes,
                                 reached_limits=(:memory_budget,),
                                 primary_reason=:memory_budget))
    workspace_width = max(size(B, 2), 1)
    workspace = _res_protocol_preflight(A, n, workspace_width)
    Q0, R, _, rank0 = _res_source_qr(B, policy; source_norms=actual_norms)
    rank0 == 0 && return _res_termination(:zero_source, T, n, declared_norms, 0,
                                          0, 0,
                                          (operator_identity=identity,
                                           source_rank=0, deflations=0,
                                           reached_limits=(:zero_source,),
                                           primary_reason=:zero_source);
                                          basis=Q0)
    # Every iteration adds at most `rank0` columns and the basis never has
    # more than `n`; the store grows geometrically up to that bound.
    limit = policy.max_iterations < n ÷ rank0 ? rank0 * (policy.max_iterations + 1) : n
    basis = _ResBasis(Q0, limit)
    # One action block and the preflight workspace serve every iteration; a
    # frontier is never wider than the source block they were sized for.
    action_block = Matrix{T}(undef, n, rank0)
    iterations = 0
    matvecs = 0
    deflations = 0
    rank_previous = rank0
    alpha_blocks = Matrix{T}[]
    beta_blocks = Matrix{T}[]
    terminal_status = :converged
    # The counters are passed in rather than captured, so they stay unboxed.
    budget(reason, done_iterations, done_matvecs, diagnostics) =
        _res_budget_termination(reason, T, n, declared_norms, rank0, done_iterations,
                                done_matvecs, diagnostics, _res_columns(basis),
                                alpha_blocks, beta_blocks, R, size(B, 2))
    while true
        Qj = _res_block(basis, 0)
        width = size(Qj, 2)
        required_bytes = _res_bytes(A, n, basis.columns, size(B, 2), T, policy;
                                    workspace_columns=width)
        required_bytes <= policy.max_bytes ||
            return budget(:memory_budget, iterations, matvecs,
                          (required_bytes=required_bytes,
                           max_bytes=policy.max_bytes,
                           deflations=deflations,
                           reached_limits=(:memory_budget,),
                           primary_reason=:memory_budget))
        if matvecs + width > policy.max_matvecs
            reached = iterations >= policy.max_iterations ?
                      (:matvec_budget, :iteration_budget) : (:matvec_budget,)
            return budget(:matvec_budget, iterations, matvecs,
                          (deflations=deflations,
                           reached_limits=reached,
                           primary_reason=:matvec_budget))
        end
        iterations == policy.max_iterations &&
            return budget(:iteration_budget, iterations, matvecs,
                          (deflations=deflations,
                           reached_limits=(:iteration_budget,),
                           primary_reason=:iteration_budget))
        W = view(action_block, :, 1:width)
        fill!(W, zero(T))
        LinearAlgebra.mul!(W, A, Qj, one(T), zero(T), workspace)
        matvecs += width
        all(isfinite, W) ||
            return _res_termination(:nonfinite, T, n, declared_norms, rank0,
                                    iterations + 1, matvecs,
                                    (deflations=deflations,
                                     reached_limits=_res_reached_limits(
                                         :nonfinite, iterations + 1, matvecs, policy),
                                     primary_reason=:nonfinite);
                                    basis=_res_columns(basis))
        iterations += 1
        # The deflation test below is relative to the action as the map
        # returned it, so its norm is taken before W is projected in place.
        action_norm = norm(W)
        alpha = _res_overlap(Qj, W)
        push!(alpha_blocks, Matrix{T}((alpha + alpha') / 2))
        _res_subtract!(W, Qj, alpha)
        if length(basis.widths) > 1
            Qprev = _res_block(basis, 1)
            beta = _res_overlap(Qprev, W)
            push!(beta_blocks, beta)
            _res_subtract!(W, Qprev, beta)
        end
        Qold = _res_columns(basis)
        _res_reorthogonalize!(W, Qold, policy.reorthogonalization)
        residual_norm = norm(W)
        threshold = policy.rank_reveal_atol + policy.rank_reveal_rtol *
                    max(1.0, action_norm)
        if residual_norm <= threshold
            terminal_status = :deflated
            break
        end
        Qnext = try
            _res_reveal(W, Qold, policy)
        catch error
            if error isa _ResolventOrthogonalityFailure
                reason = :orthogonality_failure
                message = error.message
            elseif error isa ResolventPreflightError
                reason = error.reason in (:nonfinite_source, :nonfinite) ?
                         :nonfinite : :rank_reveal_failure
                message = error.message
            else
                rethrow(error)
            end
            return _res_termination(reason, T, n, declared_norms,
                                    rank0, iterations, matvecs,
                                    (deflations=deflations,
                                     message=message,
                                     reached_limits=_res_reached_limits(
                                         reason, iterations, matvecs, policy),
                                     primary_reason=reason);
                                    basis=Qold)
        end
        next_rank = size(Qnext, 2)
        if next_rank == 0
            deflations += 1
            return _res_termination(:deflation_breakdown, T, n, declared_norms,
                                    rank0, iterations, matvecs,
                                    (deflations=deflations,
                                     residual_norm=residual_norm,
                                     reached_limits=_res_reached_limits(
                                         :deflation_breakdown, iterations, matvecs, policy),
                                     primary_reason=:deflation_breakdown);
                                    basis=Qold)
        end
        next_rank < rank_previous && (deflations += 1)
        rank_previous = next_rank
        _res_push!(basis, Qnext)
        # The accepted frontier still needs one further operator action before
        # its projected poles are certified.  Charge that future expansion
        # before returning a seemingly complete basis at the iteration limit.
        if matvecs + basis.columns > policy.max_matvecs
            reached = iterations >= policy.max_iterations ?
                      (:matvec_budget, :iteration_budget) : (:matvec_budget,)
            return budget(:matvec_budget, iterations, matvecs,
                          (deflations=deflations,
                           reached_limits=reached,
                           primary_reason=:matvec_budget))
        end
        iterations >= policy.max_iterations &&
            return budget(:iteration_budget, iterations, matvecs,
                          (deflations=deflations,
                           reached_limits=(:iteration_budget,),
                           primary_reason=:iteration_budget))
        basis.columns >= n && break
    end
    Q = Matrix{T}(_res_columns(basis))
    # Recompute the projected matrix with one original-operator action per
    # retained basis block.  This is still matrix-free; only Q' A Q is stored.
    required_bytes = _res_bytes(A, n, size(Q, 2), size(B, 2), T, policy;
                                workspace_columns=size(Q, 2))
    required_bytes <= policy.max_bytes ||
        return budget(:memory_budget, iterations, matvecs,
                      (required_bytes=required_bytes,
                       max_bytes=policy.max_bytes,
                       deflations=deflations,
                       reached_limits=(:memory_budget,),
                       primary_reason=:memory_budget))
    size(Q, 2) <= policy.max_matvecs - matvecs ||
        return budget(:matvec_budget, iterations, matvecs,
                      (deflations=deflations,
                       reached_limits=(:matvec_budget,),
                       primary_reason=:matvec_budget))
    AQ = _res_action(A, Q)
    matvecs += size(Q, 2)
    all(isfinite, real.(AQ)) && all(isfinite, imag.(complex.(AQ))) ||
        return _res_termination(:nonfinite, T, n, declared_norms, rank0,
                                iterations, matvecs,
                                (deflations=deflations,
                                 reached_limits=_res_reached_limits(
                                     :nonfinite, iterations, matvecs, policy),
                                 primary_reason=:nonfinite);
                                basis=Q)
    projected = Matrix(Q' * AQ)
    tridiagonal = _res_band_from_projected(projected, copy(basis.widths))
    recurrence_error = norm(projected - tridiagonal, 2)
    recurrence_tolerance = (policy.orthogonality_atol + policy.orthogonality_rtol) *
                           max(1.0, norm(projected, 2))
    recurrence_error <= recurrence_tolerance ||
        return _res_termination(:recurrence_failure, T, n, declared_norms, rank0,
                                iterations, matvecs,
                                (deflations=deflations,
                                 recurrence_error=recurrence_error,
                                 recurrence_tolerance=recurrence_tolerance,
                                 reached_limits=_res_reached_limits(
                                     :recurrence_failure, iterations, matvecs, policy),
                                 primary_reason=:recurrence_failure);
                                basis=Q, projected_matrix=projected,
                                tridiagonal=tridiagonal)
    # The returned pole representation is obtained from the banded
    # eigendecomposition; projected_matrix is retained as an audit diagnostic.
    poles = _res_poles(tridiagonal, R, size(B, 2))
    diagnostics = (operator_identity=identity, deflations=deflations, source_rank=rank0,
                   basis_columns=size(Q, 2), projected_dimension=size(projected, 1),
                   tridiagonal_dimension=size(tridiagonal, 1),
                   recurrence_error=recurrence_error,
                   recurrence_tolerance=recurrence_tolerance,
                   reorthogonalization=policy.reorthogonalization,
                   reached_limits=(), primary_reason=terminal_status)
    result = ResolventSuccess{T,typeof(Q)}(terminal_status, poles, declared_norms,
                                           rank0, iterations, matvecs, Q,
                                           projected, tridiagonal, diagnostics)
    grid === nothing ? result : evaluate_resolvent(result, grid)
end

"""
Compute a matrix-free block band-Lanczos resolvent from source block `B`.

A `ResolventSuccess` is returned when the Krylov space closes and the projected
matrix passes its audit.  A run that stops at the iteration, matvec, or memory
budget returns a `ResolventTermination` whose `tridiagonal` and `poles` are the
block Lanczos matrix of the completed iterations and its Ritz poles; other
terminations carry no poles.
"""
function band_lanczos_resolvent(A::AbstractHermitianLinearMap{T},
                                B::AbstractMatrix{T};
                                policy::ResolventPolicy=ResolventPolicy(),
                                source_norms=nothing, grid=nothing,
                                broadening=nothing) where {T<:Number}
    broadening === nothing || throw(ResolventPreflightError(:unsupported_broadening,
                                                            "implicit broadening is not part of the v1 resolvent contract"))
    _resolve_backend(A, B, policy; source_norms=source_norms, grid=grid)
end

band_lanczos_resolvent(A::AbstractHermitianLinearMap{T}, b::AbstractVector{T};
                       kwargs...) where {T<:Number} =
    band_lanczos_resolvent(A, reshape(b, :, 1); kwargs...)

function band_lanczos_resolvent(A::AbstractHermitianLinearMap{T},
                                B::AbstractMatrix{S}; kwargs...) where {T<:Number,S<:Number}
    converted = try
        Matrix{T}(B)
    catch
        throw(ResolventPreflightError(:scalar_type,
                                      "source scalar type cannot be represented by map eltype"))
    end
    band_lanczos_resolvent(A, converted; kwargs...)
end

band_lanczos_resolvent(A::AbstractHermitianLinearMap{T}, b::AbstractVector{S};
                       kwargs...) where {T<:Number,S<:Number} =
    band_lanczos_resolvent(A, reshape(b, :, 1); kwargs...)

band_lanczos_resolvent(A::AbstractHermitianLinearMap, B::AbstractMatrix;
                       policy::SubspaceIterationPolicy, kwargs...) =
    band_lanczos_resolvent(A, B; policy=ResolventPolicy(policy), kwargs...)

const hermitian_resolvent = band_lanczos_resolvent
const resolve = band_lanczos_resolvent
const block_lanczos_resolvent = band_lanczos_resolvent

function _res_validate_grid(zgrid)
    zgrid isa AbstractVector || throw(ResolventPreflightError(:grid,
                                                              "z-grid must be a vector"))
    isempty(zgrid) && throw(ResolventPreflightError(:grid,
                                                    "z-grid must be nonempty"))
    z = ComplexF64.(zgrid)
    all(isfinite, real.(z)) && all(isfinite, imag.(z)) ||
        throw(ResolventPreflightError(:grid_nonfinite,
                                      "z-grid entries must be finite"))
    for i in 2:length(z)
        previous, current = z[i - 1], z[i]
        ordered = real(previous) < real(current) ||
                  (real(previous) == real(current) &&
                   imag(previous) < imag(current))
        ordered || throw(ResolventPreflightError(:grid_order,
                                                 "z-grid must be ordered by real then imaginary part"))
    end
    z
end

"""Evaluate explicit poles on a finite ordered complex grid, without broadening."""
function evaluate_resolvent(result::AbstractResolventResult, zgrid;
                            broadening=nothing, sign::Symbol=:minus)
    broadening === nothing || throw(ResolventPreflightError(:unsupported_broadening,
                                                            "implicit broadening is not part of the v1 resolvent contract"))
    sign in (:minus, :plus) || throw(ResolventPreflightError(:sign,
                                                             "resolvent sign must be :minus or :plus"))
    z = _res_validate_grid(zgrid)
    poles = result isa ResolventSuccess ? result.poles :
            result isa ResolventTermination ? result.poles :
            result isa ResolventGridResult ? result.poles : ResolventPole{ComplexF64}[]
    m = isempty(poles) ? length(result.source_norms) : size(first(poles).residue, 1)
    values = zeros(ComplexF64, m, m, length(z))
    for pole in poles
        denominator = sign === :minus ? z .- pole.energy : z .+ pole.energy
        any(iszero, denominator) &&
            throw(ResolventPreflightError(:grid_pole,
                                          "z-grid contains an exact pole; choose an explicit off-pole grid"))
        for iz in eachindex(z)
            values[:, :, iz] .+= ComplexF64.(pole.residue) ./ denominator[iz]
        end
    end
    status = result isa ResolventSuccess ? result.status :
             result isa ResolventTermination ? result.reason : result.status
    diagnostics = (pole_count=length(poles), sign=sign,
                   broadening=nothing, reached_limits=())
    grid_poles = ResolventPole{ComplexF64}[ResolventPole(pole.energy,
                                                        ComplexF64.(pole.residue))
                                          for pole in poles]
    ResolventGridResult{ComplexF64}(status, grid_poles, z, values,
                                    copy(result.source_norms), diagnostics)
end
