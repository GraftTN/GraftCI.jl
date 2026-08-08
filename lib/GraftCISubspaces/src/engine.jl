import KrylovKit
import SHA

"""Matrix-free Hermitian block Rayleigh--Ritz engine.

The implementation deliberately uses only the `AbstractHermitianLinearMap`
protocol for operator actions.  Dense matrices are not materialized by this
path; the matrix overload below is a convenience reference solve.
"""

struct SubspacePreflightError <: Exception
    reason::Symbol
    message::String
end
Base.showerror(io::IO, e::SubspacePreflightError) = print(io, e.message)

struct UnsupportedCapability <: Exception
    capability::Symbol
    message::String
end
Base.showerror(io::IO, e::UnsupportedCapability) = print(io, e.message)

struct InvalidInitialSubspace <: Exception
    message::String
end
Base.showerror(io::IO, e::InvalidInitialSubspace) = print(io, e.message)
struct BackendNonfinite <: Exception end

abstract type AbstractSubspaceBackend end
struct NativeSubspaceBackend <: AbstractSubspaceBackend end
struct KrylovKitBackend <: AbstractSubspaceBackend end
struct SubspaceCapabilities
    name::Symbol
    locking_policies::Tuple
    ordering_requirements::Tuple
    expansions::Tuple
    budgets::Bool
    reproducibility::Tuple
end
capabilities(::NativeSubspaceBackend=NativeSubspaceBackend()) =
    SubspaceCapabilities(:native, (SoftClusterLock, HardReturnedClusterLock),
        (AllowUncertified, RequireIndependentStartStability),
        (DavidsonExpansion, BlockKrylovExpansion), true,
        (SameRecordedEnvironment, InvariantSpan))
capabilities(::KrylovKitBackend) =
    SubspaceCapabilities(:krylovkit, (SoftClusterLock,), (AllowUncertified,),
        (BlockKrylovExpansion,), true, (InvariantSpan,))

"Stable, process-independent seed for deterministic complement streams."
function _stream_seed(policy::SubspaceIterationPolicy, A, purpose::Symbol, salt::Integer=0;
                      target::Tuple=(0, 0))
    r = policy.complement_rng_policy
    frame(tag, payload) = UInt8[tag; intbytes(length(payload))...; payload...]
    intbytes(x::Integer) = [UInt8((UInt64(x) >> (8i)) & 0xff) for i in 0:7]
    canonical(x::Symbol) = frame(0x01, UInt8[codeunits(String(x))...])
    canonical(x::AbstractString) = frame(0x02, UInt8[codeunits(x)...])
    canonical(x::Integer) = UInt8[0x03; intbytes(x)...]
    canonical(x::AbstractFloat) = UInt8[0x06; intbytes(reinterpret(UInt64, [Float64(x)])[1])...]
    canonical(x::Complex) = UInt8[0x07; canonical(real(x))...; canonical(imag(x))...]
    function canonical(x::Tuple)
        b = UInt8[0x04]
        append!(b, intbytes(length(x)))
        for y in x
            append!(b, canonical(y))
        end
        b
    end
    function canonical(x::NamedTuple)
        b = UInt8[]
        append!(b, intbytes(length(keys(x))))
        for k in keys(x)
            append!(b, canonical(k)); append!(b, canonical(getfield(x, k)))
        end
        frame(0x05, b)
    end
    canonical(x) = throw(UnsupportedCapability(:deterministic_identity, "unsupported identity type for complement stream"))
    payload = UInt8[]
    for value in (r.base_seed, operator_identity(A), target, purpose, salt,
                  (policy.block_size, policy.max_subspace, policy.restart_keep,
                   r.stream_scheme_version))
        append!(payload, canonical(value))
    end
    digest = SHA.sha256(payload)
    x = sum(UInt64(digest[i]) << (8 * (i - 1)) for i in 1:8)
    x == 0 ? UInt64(0x6a09e667f3bcc909) : x
end

_finite(x) = all(isfinite, x)

function _checked_bytes(policy, n::Int, k::Int, T; locked::Int=0, candidate::Int=0)
    # Logical owned storage: active/locked vectors, AQ, fresh AX, residual and
    # correction blocks, projected matrices, and declared work buffers.
    satadd(a::Int128, b::Int128) = a > typemax(Int128) - b ? typemax(Int128) : a + b
    satmul(a::Int128, b::Int128) = (a == 0 || b == 0) ? Int128(0) :
        (a > typemax(Int128) ÷ b ? typemax(Int128) : a * b)
    columns = max(Int128(k) + Int128(locked) + Int128(candidate), Int128(1))
    vector_bytes = satmul(satmul(Int128(sizeof(T)), Int128(n)), satmul(columns, Int128(8)))
    matrix_bytes = satmul(satmul(Int128(sizeof(T)), satmul(Int128(max(k, 1)), Int128(max(k, 1)))), Int128(6))
    satadd(vector_bytes, matrix_bytes)
end

function _workspace_bytes(A, columns::Integer)
    columns > 0 || throw(ArgumentError("workspace width must be positive"))
    raw = action_workspace_bytes(A, columns)
    raw isa Integer && raw >= 0 || throw(UnsupportedCapability(:workspace_bytes,
        "action_workspace_bytes must return a nonnegative integer"))
    try
        Int128(raw)
    catch
        throw(UnsupportedCapability(:workspace_bytes, "action_workspace_bytes exceeds Int128 accounting range"))
    end
end

function _orthonormalize(X::AbstractMatrix{T}, policy::SubspaceIterationPolicy) where {T}
    n, k = size(X)
    k == 0 && return Matrix{T}(undef, n, 0)
    _finite(X) || throw(InvalidInitialSubspace("initial/candidate block contains nonfinite values"))
    # Cholesky-QR is used only when its declared condition guard succeeds;
    # every accepted block is still post-checked and falls back to the
    # declared rank-reveal method on failure.
    if policy.cholqr_condition_limit > 1 && size(X,2) > 0
        G = Hermitian(X' * X)
        κ = try cond(Matrix(G)) catch; Inf end
        if isfinite(κ) && κ <= policy.cholqr_condition_limit
            C = try cholesky(G) catch; nothing end
            if C !== nothing
                Qc = try Matrix(X / C.U) catch; nothing end
                if Qc !== nothing && norm(Qc' * Qc - I(size(Qc,2))) <=
                   policy.orthogonality_atol + policy.orthogonality_rtol
                    return Qc
                end
            end
        end
    end
    Y = if policy.rank_reveal_method isa PivotedQRWithSVDCheck
        Fq = qr(X, ColumnNorm())
        Matrix(X[:, Fq.p])
    else
        Matrix(X)
    end
    F = svd(Y; full=false)
    σ = F.S
    σmax = isempty(σ) ? zero(real(T)) : maximum(σ)
    threshold = policy.orthogonality_atol + policy.orthogonality_rtol * σmax
    r = count(>(threshold), σ)
    r == 0 && return Matrix{T}(undef, n, 0)
    # SVD gives a matrix-oriented rank reveal and is stable as a span even
    # when phases/pivot choices differ between BLAS implementations.
    Matrix(F.U[:, 1:r])
end

function _append_orthogonal(Q::AbstractMatrix{T}, B::AbstractMatrix{T}, policy) where {T}
    size(B, 2) == 0 && return Matrix{T}(Q)
    C = Matrix{T}(B)
    if size(Q, 2) > 0
        C .-= Q * (Q' * C)
        C .-= Q * (Q' * C)
    end
    U = _orthonormalize(C, policy)
    size(U, 2) == 0 ? Matrix{T}(Q) : hcat(Q, U)
end

function _complement_block(A, Q::AbstractMatrix{T}, need::Int, policy, salt::Int;
                           target::Tuple=(0, 0)) where {T}
    n = size(A, 1)
    need <= 0 && return Matrix{T}(undef, n, 0)
    rng = Xoshiro(_stream_seed(policy, A, :complement, salt; target=target))
    B = T <: Real ? randn(rng, T, n, need) : randn(rng, Complex{real(T)}, n, need)
    _append_orthogonal(Q, B, policy)[:, size(Q, 2)+1:end]
end

function _map_action(A::AbstractHermitianLinearMap, X::AbstractMatrix{T}, ws) where {T}
    Y = zeros(T, size(A, 1), size(X, 2))
    LinearAlgebra.mul!(Y, A, X, one(T), zero(T), ws)
    Y
end

function _residual_tolerance(policy, θ, axnorm)
    policy.residual_atol + policy.residual_rtol * max(1.0, abs(θ), axnorm)
end

function _clusters(values::AbstractVector, residuals::AbstractVector, policy)
    n = length(values)
    parent = collect(1:n)
    findroot(i) = parent[i] == i ? i : (parent[i] = findroot(parent[i]))
    for i in 1:n, j in i+1:n
        τ = policy.degeneracy_atol + policy.degeneracy_rtol * max(1, abs(values[i]), abs(values[j]))
        li, ui = values[i] - residuals[i], values[i] + residuals[i]
        lj, uj = values[j] - residuals[j], values[j] + residuals[j]
        gap = max(0.0, max(li, lj) - min(ui, uj))
        if gap <= τ
            ri, rj = findroot(i), findroot(j)
            ri == rj || (parent[rj] = ri)
        end
    end
    groups = Dict{Int,Vector{Int}}()
    for i in 1:n
        push!(get!(groups, findroot(i), Int[]), i)
    end
    sort!(collect(Base.values(groups)); by=first)
end

function _guard_separated(clusters, nev::Int, guard_roots::Int, total::Int)
    guard_roots == 0 && return true
    total >= nev + guard_roots || return false
    boundary = findfirst(cluster -> nev in cluster, clusters)
    boundary === nothing && return false
    boundary_cluster = clusters[boundary]
    all(index -> index <= nev, boundary_cluster) || return false
    any(any(index -> index > nev, cluster) for cluster in clusters[(boundary + 1):end])
end

function _termination(reason, diag; values=Float64[], vectors=nothing, residuals=Float64[],
                      iterations=0, matvecs=0, T=Float64, statuses=(:failed,:uncertified,:ambiguous,:not_requested))
    diag = hasproperty(diag, :reached_limits) ? diag : merge(diag, (reached_limits=(reason,), primary_reason=reason))
    V = vectors === nothing ? Matrix{T}(undef, size(vectors === nothing ? zeros(T, 0, 0) : vectors, 1), 0) : vectors
    SubspaceTermination{T}(reason, diag, collect(Float64, values), V, collect(Float64, residuals),
                           iterations, matvecs, statuses...)
end

function _success(values, vectors, residuals, iterations, matvecs, diag;
                  invariance=:certified, ordering=:uncertified, boundary=:ambiguous, crosscheck=:not_requested)
    SubspaceSuccess(values, vectors, residuals, iterations, matvecs,
                    invariance, ordering, boundary, crosscheck, diag)
end

function _allow_crosscheck_policy(p::SubspaceIterationPolicy, seed_offset::Integer=0)
    SubspaceIterationPolicy(; block_size=p.block_size, max_subspace=p.max_subspace,
        restart_keep=p.restart_keep, max_iterations=p.max_iterations,
        max_matvecs=p.max_matvecs, max_bytes=p.max_bytes,
        residual_atol=p.residual_atol, residual_rtol=p.residual_rtol,
        orthogonality_atol=p.orthogonality_atol,
        orthogonality_rtol=p.orthogonality_rtol,
        degeneracy_atol=p.degeneracy_atol, degeneracy_rtol=p.degeneracy_rtol,
        locking_policy=p.locking_policy, stagnation_window=p.stagnation_window,
        min_residual_improvement=p.min_residual_improvement,
        ordering_requirement=AllowUncertified(), crosscheck_starts=1,
        rank_reveal_method=p.rank_reveal_method,
        cholqr_condition_limit=p.cholqr_condition_limit,
        complement_rng_policy=ComplementRNGPolicy(p.complement_rng_policy.algorithm,
            UInt64(p.complement_rng_policy.base_seed) + UInt64(seed_offset),
            p.complement_rng_policy.stream_scheme_version),
        factorization_reproducibility=p.factorization_reproducibility,
        expansion=p.expansion)
end

function _span_angle(X::AbstractMatrix, Y::AbstractMatrix)
    size(X,2) == size(Y,2) || return Inf
    s = svdvals(qr(X).Q[:,1:size(X,2)]' * qr(Y).Q[:,1:size(Y,2)])
    isempty(s) ? Inf : acos(clamp(minimum(s), -1, 1))
end

function _solve_krylovkit(A::AbstractHermitianLinearMap{T}; nev::Int, policy,
                          initial_subspace=nothing, guard_roots::Int=0) where {T<:Number}
    n = size(A, 1)
    policy.expansion isa BlockKrylovExpansion ||
        throw(UnsupportedCapability(:krylovkit_expansion, "KrylovKit adapter requires block-Krylov policy"))
    target_key = (Int(nev), Int(guard_roots))
    policy.locking_policy isa SoftClusterLock ||
        throw(UnsupportedCapability(:krylovkit_locking, "KrylovKit adapter supports soft locking only"))
    policy.ordering_requirement isa AllowUncertified ||
        throw(UnsupportedCapability(:krylovkit_ordering, "KrylovKit adapter cannot provide requested ordering contract"))
    policy.factorization_reproducibility isa InvariantSpan ||
        throw(UnsupportedCapability(:krylovkit_reproducibility, "KrylovKit adapter cannot record the requested factorization environment"))
    policy.max_subspace >= n ||
        throw(UnsupportedCapability(:krylovkit_restart, "KrylovKit adapter cannot honor a restricted native restart subspace"))
    required = _checked_bytes(policy, n, min(policy.max_subspace,n), T) +
               _workspace_bytes(A, min(policy.max_subspace,n))
    required <= policy.max_bytes || throw(UnsupportedCapability(:krylovkit_memory_budget, "KrylovKit cannot honor max_bytes before allocation"))
    engine_ws = action_workspace(A, min(policy.max_subspace, n))
    policy.ordering_requirement isa RequireCertified &&
        throw(UnsupportedCapability(:certified_ordering, "KrylovKit cannot certify global ordering"))
    rng = Xoshiro(_stream_seed(policy, A, :krylovkit, nev + 17guard_roots; target=target_key))
    x0 = if initial_subspace === nothing
        T <: Real ? randn(rng, T, n) : randn(rng, Complex{real(T)}, n)
    else
        X0 = Matrix{T}(initial_subspace)
        size(X0, 1) == n || throw(InvalidInitialSubspace("initial subspace row dimension mismatch"))
        size(X0, 2) == 1 || throw(UnsupportedCapability(:krylovkit_initial_block,
            "KrylovKit adapter accepts one initial vector only"))
        X0[:, 1]
    end
    ops = Ref(0)
    f = function (x)
        ops[] >= policy.max_matvecs && throw(UnsupportedCapability(:krylovkit_matvec_budget, "KrylovKit reached max_matvecs"))
        ops[] += 1
        X = reshape(x, n, 1)
        Y = _map_action(A, X, engine_ws)
        _finite(Y) || throw(BackendNonfinite())
        Y[:, 1]
    end
    vals, vecs, info = try KrylovKit.eigsolve(f, x0, min(nev + guard_roots, n), :SR;
                                           tol=max(policy.residual_atol, policy.residual_rtol),
                                           maxiter=policy.max_iterations)
    catch e
        e isa BackendNonfinite && return _termination(:nonfinite,
            (backend=:krylovkit,
             reached_limits=(ops[] >= policy.max_matvecs ? (:nonfinite, :matvec_budget) : (:nonfinite,)),
             primary_reason=:nonfinite, numops=ops[]);
            T=T, iterations=0, matvecs=ops[])
        e isa UnsupportedCapability && return _termination(:matvec_budget,
            (backend=:krylovkit, reached_limits=(:matvec_budget,), numops=ops[]);
            T=T, iterations=0, matvecs=ops[])
        rethrow()
    end
    info_diag = (converged=Int(info.converged),
                 normres=Float64.(info.normres), numiter=Int(info.numiter),
                 numops=Int(info.numops))
    V = hcat(vecs...)
    θ = collect(Float64, real.(vals))
    order = sortperm(θ); θ = θ[order]; V = V[:, order]
    take = min(nev + guard_roots, length(θ))
    ops[] + take <= policy.max_matvecs ||
        return _termination(:matvec_budget,
            (backend=:krylovkit, reached_limits=(:matvec_budget,), numops=ops[]);
            values=θ, vectors=V[:,1:take], residuals=Float64[],
            iterations=info_diag.numiter, matvecs=ops[], T=T)
    AX = _map_action(A, V[:,1:take], engine_ws)
    ops[] += take
    _finite(AX) || return _termination(:nonfinite,
        (backend=:krylovkit,
         reached_limits=(ops[] >= policy.max_matvecs ? (:nonfinite, :matvec_budget) : (:nonfinite,)),
         primary_reason=:nonfinite, numops=ops[]);
        values=θ, vectors=V[:,1:take], residuals=Float64[],
        iterations=info_diag.numiter, matvecs=ops[], T=T)
    rs = [norm(AX[:,j] - θ[j] * V[:,j]) for j in 1:take]
    kk_clusters = _clusters(θ[1:take], rs, policy)
    guard_ok = _guard_separated(kk_clusters, nev, guard_roots, take)
    guard_ok || return _termination(:ambiguous_returned_boundary,
        (backend=:krylovkit, clusters=kk_clusters, info=info_diag);
        values=θ, vectors=V[:,1:take], residuals=rs,
        iterations=info_diag.numiter, matvecs=ops[], T=T)
    all(rs .<= [_residual_tolerance(policy, θ[j], norm(AX[:,j])) for j in 1:take]) ||
        return _termination(:stagnation, (backend=:krylovkit, info=info_diag, reached_limits=(:stagnation,));
                            values=θ, vectors=V[:,1:take], residuals=rs,
                            iterations=policy.max_iterations, matvecs=ops[], T=T)
    _success(θ[1:nev], V[:,1:nev], rs[1:nev], info_diag.numiter, ops[],
             (backend=:krylovkit, info=info_diag, reached_limits=(),
              all_values=θ[1:take], all_vectors=V[:,1:take], all_residuals=rs),
             boundary=(guard_roots > 0 ? :closed : :ambiguous))
end

"Native matrix-free Davidson/block-Krylov solve."
function solve_subspace(A::AbstractHermitianLinearMap{T}; nev::Integer=1,
                        policy::SubspaceIterationPolicy=SubspaceIterationPolicy(),
                        initial_subspace=nothing, guard_roots::Integer=0,
                        backend=NativeSubspaceBackend(), target=nothing,
                        fill_missing_rank::Union{Nothing,Bool}=nothing) where {T<:Number}
    n = size(A, 1)
    if target isa CompleteManifold
        throw(UnsupportedCapability(:complete_manifold, "zero-diagonalization manifold projector is owned by GraftCIEnsembles"))
    elseif target isa Below
        throw(UnsupportedCapability(:below_target, "energy-window target is owned by GraftCIEnsembles"))
    end
    if target isa Lowest
        nev = target.roots; guard_roots = target.guard_roots
    elseif target isa Below
        nev = target.max_returned_roots; guard_roots = target.guard_roots
    end
    target_key = target isa Lowest ? (1, target.roots, target.guard_roots) :
                 target isa Below ? (2, target.cutoff, target.max_returned_roots, target.guard_roots, target.coordinate, target.chemical_potential) :
                 target isa CompleteManifold ? (3,) : (0, Int(nev), Int(guard_roots))
    size(A, 2) == n || throw(SubspacePreflightError(:dimension, "Hermitian map must be square"))
    nev > 0 || throw(SubspacePreflightError(:invalid_target, "nev must be positive"))
    guard_roots >= 0 || throw(SubspacePreflightError(:invalid_target, "guard_roots must be nonnegative"))
    initial_subspace === nothing || fill_missing_rank !== false ||
        size(initial_subspace, 2) >= nev + guard_roots ||
        throw(InvalidInitialSubspace("initial subspace does not cover requested roots and guards"))
    nev + guard_roots <= n || return _termination(:requested_roots_unavailable,
        (requested=Int(nev), available=n); T=T)
    if policy.locking_policy isa SoftClusterLock && policy.restart_keep < nev + guard_roots
        throw(SubspacePreflightError(:restart_capacity, "soft locking requires restart_keep >= roots plus guards"))
    elseif policy.locking_policy isa HardReturnedClusterLock && policy.restart_keep < policy.block_size + guard_roots
        throw(SubspacePreflightError(:restart_capacity, "hard locking requires restart_keep >= block_size plus guards"))
    end
    backend isa NativeSubspaceBackend || backend isa KrylovKitBackend || backend == :native || backend == :krylovkit ||
        throw(UnsupportedCapability(backend isa Symbol ? backend : :unknown,
            "unsupported subspace backend"))
    hermiticity_certificate(A) || throw(SubspacePreflightError(:nonhermitian, "Hermitian certification failed"))
    (backend isa KrylovKitBackend || backend == :krylovkit) &&
        return _solve_krylovkit(A; nev=Int(nev), policy=policy,
                                initial_subspace=initial_subspace, guard_roots=Int(guard_roots))
    policy.ordering_requirement isa RequireCertified &&
        throw(UnsupportedCapability(:certified_ordering, "native iterative backend cannot certify global lowest ordering"))
    policy.ordering_requirement isa RequireIndependentStartStability && policy.crosscheck_starts < 2 &&
        throw(SubspacePreflightError(:crosscheck_starts, "independent-start stability requires at least two starts"))
    required_bytes = _checked_bytes(policy, n, min(policy.max_subspace, n), T)
    workspace_columns = max(policy.block_size, min(policy.max_subspace, n), nev + guard_roots)
    workspace_bytes = try _workspace_bytes(A, workspace_columns) catch e
        throw(UnsupportedCapability(:workspace_bytes, "map does not provide action_workspace_bytes: $(typeof(e))"))
    end
    required_bytes += workspace_bytes
    required_bytes > policy.max_bytes && return _termination(:memory_budget,
        (required_bytes=required_bytes, max_bytes=policy.max_bytes, workspace_bytes=workspace_bytes,
         reached_limits=(:memory_budget,)); T=T)
    hermiticity_certificate(A) || throw(SubspacePreflightError(:nonhermitian, "Hermitian certification failed"))
    engine_ws = action_workspace(A, workspace_columns)
    dws = engine_ws
    d = zeros(Float64, n)
    diagonal!(d, A, dws)
    _finite(d) || throw(SubspacePreflightError(:nonfinite, "nonfinite diagonal"))

    rank_deficient_start = false
    Q = if initial_subspace === nothing
        rng = Xoshiro(_stream_seed(policy, A, :initial, 0; target=target_key))
        B = T <: Real ? randn(rng, T, n, min(policy.block_size, n)) : randn(rng, Complex{real(T)}, n, min(policy.block_size, n))
        _orthonormalize(B, policy)
    else
        X0 = Matrix{T}(initial_subspace)
        size(X0, 1) == n || throw(InvalidInitialSubspace("initial subspace row dimension mismatch"))
        Q0 = _orthonormalize(X0, policy)
        rank_deficient_start = size(Q0, 2) < size(X0, 2)
        Q0
    end
    size(Q, 2) > 0 || return _termination(:rank_collapse, (rank=0,); T=T)
    rank_deficient_start && fill_missing_rank === false &&
        throw(InvalidInitialSubspace("initial subspace is rank deficient"))
    required_start_rank = min(n, nev + guard_roots)
    if initial_subspace === nothing || (rank_deficient_start && fill_missing_rank !== false) ||
       (fill_missing_rank === true && size(Q, 2) < required_start_rank)
        requested = initial_subspace === nothing ? policy.block_size :
            max(policy.block_size, required_start_rank - size(Q, 2))
        need = min(requested, n - size(Q, 2))
        Q = _append_orthogonal(Q, _complement_block(A, Q, need, policy, 1; target=target_key), policy)
    end
    Q = Q[:, 1:min(size(Q,2), policy.max_subspace)]
    iterations = 0; matvecs = 0; restarts = 0; denominator_clamps = 0; rank_losses = 0
    stagnation = 0; previous_eta = Inf
    last_values = Float64[]; last_vectors = Matrix{T}(undef, n, 0); last_residuals = Float64[]
    frontier = Q
    locked = Matrix{T}(undef, n, 0)
    locked_residuals = Float64[]
    locked_values = Float64[]
    while iterations < policy.max_iterations
        iterations += 1
        kq = size(Q, 2)
        if _checked_bytes(policy, n, kq, T; locked=size(locked,2), candidate=policy.block_size) > policy.max_bytes
            diag=(matvecs=matvecs, iterations=iterations-1, restarts=restarts,
                  denominator_clamps=denominator_clamps, rank_losses=rank_losses)
            return _termination(:memory_budget, diag; values=last_values, vectors=last_vectors,
                                residuals=last_residuals, iterations=iterations-1,
                                matvecs=matvecs, T=T)
        end
        if matvecs + kq > policy.max_matvecs
            limits = iterations >= policy.max_iterations ? (:matvec_budget, :iteration_budget) : (:matvec_budget,)
            diag = (matvecs=matvecs, iterations=iterations-1, restarts=restarts,
                    denominator_clamps=denominator_clamps, reached_limits=limits,
                    primary_reason=:matvec_budget, rank_losses=rank_losses)
            return _termination(:matvec_budget, diag; values=last_values, vectors=last_vectors, residuals=last_residuals, iterations=iterations-1, matvecs=matvecs, T=T)
        end
        # Workspaces are sized to the current active frontier; restart can
        # change the block width after the initial allocation.
        AQ = _map_action(A, Q, engine_ws); matvecs += kq
        _finite(AQ) || begin
            limits = matvecs >= policy.max_matvecs ? (:nonfinite, :matvec_budget) : (:nonfinite,)
            diag=(matvecs=matvecs, iterations=iterations, restarts=restarts,
                  denominator_clamps=denominator_clamps,
                  reached_limits=limits, primary_reason=:nonfinite)
            return _termination(:nonfinite, diag; values=last_values, vectors=last_vectors, residuals=last_residuals, iterations=iterations, matvecs=matvecs, T=T)
        end
        if size(locked, 2) > 0
            if matvecs + size(locked,2) > policy.max_matvecs
                return _termination(:matvec_budget,
                    (matvecs=matvecs, iterations=iterations, restarts=restarts,
                     reached_limits=(:matvec_budget,)); values=last_values,
                    vectors=last_vectors, residuals=last_residuals, iterations=iterations,
                    matvecs=matvecs, T=T)
            end
            LA = _map_action(A, locked, engine_ws)
            matvecs += size(locked,2)
            _finite(LA) || return _termination(:nonfinite,
                (matvecs=matvecs, iterations=iterations, restarts=restarts,
                 reached_limits=(matvecs >= policy.max_matvecs ? (:nonfinite, :matvec_budget) : (:nonfinite,)),
                 primary_reason=:nonfinite);
                values=last_values, vectors=last_vectors, residuals=last_residuals,
                iterations=iterations, matvecs=matvecs, T=T)
            locked_residuals = [norm(LA[:,j] - locked_values[j] * locked[:,j])
                                for j in 1:size(locked,2)]
            any(locked_residuals[j] > _residual_tolerance(policy, locked_values[j], norm(LA[:,j]))
                for j in eachindex(locked_residuals)) &&
                return _termination(:lock_recheck_failure,
                    (matvecs=matvecs, iterations=iterations, restarts=restarts,
                     locked_residuals=locked_residuals); values=last_values,
                    vectors=last_vectors, residuals=last_residuals,
                    iterations=iterations, matvecs=matvecs, T=T)
        end
        F = eigen(Hermitian((Q' * AQ + (Q' * AQ)') / 2))
        θall = collect(Float64, F.values)
        Uall = F.vectors
        Xall = Q * Uall
        AXall = AQ * Uall
        order = sortperm(θall)
        θall = θall[order]; Xall = Xall[:,order]; AXall = AXall[:,order]
        take = min(nev + guard_roots, length(θall))
        if _checked_bytes(policy, n, kq, T; locked=size(locked,2), candidate=take) > policy.max_bytes
            diag=(matvecs=matvecs, iterations=iterations, restarts=restarts,
                  denominator_clamps=denominator_clamps, rank_losses=rank_losses)
            return _termination(:memory_budget, diag; values=last_values, vectors=last_vectors,
                                residuals=last_residuals, iterations=iterations,
                                matvecs=matvecs, T=T)
        end
        if matvecs + take > policy.max_matvecs
            limits = iterations >= policy.max_iterations ? (:matvec_budget, :iteration_budget) : (:matvec_budget,)
            diag=(matvecs=matvecs, iterations=iterations, restarts=restarts,
                  denominator_clamps=denominator_clamps, rank_losses=rank_losses,
                  reached_limits=limits)
            return _termination(:matvec_budget, diag; values=last_values, vectors=last_vectors,
                                residuals=last_residuals, iterations=iterations, matvecs=matvecs, T=T)
        end
        # Reapply the original map to the Ritz vectors.  This deliberately
        # avoids accepting residuals reconstructed solely from a cached AQ.
        AXfresh = _map_action(A, Xall[:, 1:take], engine_ws)
        matvecs += take
        _finite(AXfresh) || begin
            limits = matvecs >= policy.max_matvecs ? (:nonfinite, :matvec_budget) : (:nonfinite,)
            diag=(matvecs=matvecs, iterations=iterations, restarts=restarts,
                  denominator_clamps=denominator_clamps,
                  reached_limits=limits, primary_reason=:nonfinite)
            return _termination(:nonfinite, diag; values=last_values, vectors=last_vectors,
                                residuals=last_residuals, iterations=iterations, matvecs=matvecs, T=T)
        end
        AXall[:, 1:take] .= AXfresh
        rall = [norm(AXall[:,j] - θall[j] * Xall[:,j]) for j in eachindex(θall)]
        last_values = θall[1:take]; last_vectors = Xall[:,1:take]; last_residuals = rall[1:take]
        converged = [rall[j] <= _residual_tolerance(policy, θall[j], norm(AXall[:,j])) for j in 1:length(θall)]
        newly_locked_indices = Int[]
        if policy.locking_policy isa HardReturnedClusterLock && take > nev
            lock_clusters = _clusters(θall[1:take], rall[1:take], policy)
            lock_indices = (length(lock_clusters) > 1 && all(i <= nev for i in lock_clusters[1])) ?
                           [i for i in lock_clusters[1] if converged[i]] : Int[]
            if !isempty(lock_indices)
                newly_locked_indices = lock_indices
                old_locked = size(locked, 2)
                locked = _append_orthogonal(locked, Xall[:, lock_indices], policy)
                added = size(locked, 2) - old_locked
                if added > 0
                    append!(locked_residuals, rall[lock_indices[1:min(added,length(lock_indices))]])
                    append!(locked_values, θall[lock_indices[1:min(added,length(lock_indices))]])
                end
                remain = setdiff(1:size(Xall,2), lock_indices)
                if !isempty(remain)
                    projected = _append_orthogonal(locked, Xall[:, remain], policy)
                    Q = projected[:, size(locked,2)+1:end]
                    frontier = Q
                else
                    Q = Matrix{T}(undef, n, 0)
                    frontier = Q
                end
            end
        end
        if take >= nev + guard_roots && all(converged[1:take])
            active_indices = setdiff(1:take, newly_locked_indices)
            combined_values = vcat(locked_values, θall[active_indices])
            combined_vectors = hcat(locked, Xall[:,active_indices])
            combined_residuals = vcat(locked_residuals, rall[active_indices])
            combined_order = sortperm(combined_values)
            combined_values = combined_values[combined_order]
            combined_vectors = combined_vectors[:, combined_order]
            combined_residuals = combined_residuals[combined_order]
            clusters = _clusters(combined_values, combined_residuals, policy)
            guard_separated = _guard_separated(clusters, nev, guard_roots,
                                               length(combined_values))
            if guard_roots > 0 && !guard_separated
                diag=(restarts=restarts, denominator_clamps=denominator_clamps,
                      rank_losses=rank_losses, clusters=clusters, matvecs=matvecs,
                      iterations=iterations)
                return _termination(:ambiguous_returned_boundary, diag;
                                    values=last_values, vectors=last_vectors,
                                    residuals=last_residuals, iterations=iterations,
                                    matvecs=matvecs, T=T,
                                    statuses=(:certified, :uncertified, :ambiguous,
                                              :not_requested))
            end
            vals = combined_values[1:nev]; vecs = combined_vectors[:,1:nev]; rs = combined_residuals[1:nev]
            boundary = guard_roots > 0 ? :closed : :ambiguous
            cross = :not_requested
            if policy.ordering_requirement isa RequireIndependentStartStability
                stable = true
                for start_index in 1:(policy.crosscheck_starts - 1)
                    cp = _allow_crosscheck_policy(policy, start_index)
                    second = solve_subspace(A; nev=nev, policy=cp, initial_subspace=nothing,
                                            guard_roots=guard_roots)
                    stable &= second isa SubspaceSuccess &&
                              length(second.values) == length(vals) &&
                              all(abs.(second.values .- vals) .<=
                                  policy.degeneracy_atol .+ policy.degeneracy_rtol .* max.(1, abs.(vals))) &&
                              _span_angle(vecs, second.vectors) <=
                                  max(policy.orthogonality_atol, policy.orthogonality_rtol)
                end
                stable || return _termination(:crosscheck_failure,
                    (restarts=restarts, denominator_clamps=denominator_clamps,
                     rank_losses=rank_losses, crosscheck_starts=policy.crosscheck_starts);
                    values=last_values, vectors=last_vectors, residuals=last_residuals,
                    iterations=iterations, matvecs=matvecs, T=T)
                cross = :stable
            end
            diag=(restarts=restarts, denominator_clamps=denominator_clamps, rank_losses=rank_losses,
                  locks=size(locked,2), locked_values=locked_values,
                  locked_vectors=locked,
                  locked_residuals=locked_residuals,
                  clusters=clusters, matvecs=matvecs, iterations=iterations,
                  all_values=combined_values, all_vectors=combined_vectors,
                  all_residuals=combined_residuals)
            return _success(vals, vecs, rs, iterations, matvecs, diag; boundary=boundary, crosscheck=cross)
        end
        η = isempty(rall[1:min(take, length(rall))]) ? Inf : maximum(rall[1:min(take, length(rall))])
        if η >= previous_eta * (1 - policy.min_residual_improvement) && take > 0
            stagnation += 1
        else
            stagnation = 0
        end
        previous_eta = η
        stagnation >= policy.stagnation_window && begin
            diag=(restarts=restarts, denominator_clamps=denominator_clamps, rank_losses=rank_losses, stagnation_window=policy.stagnation_window)
            return _termination(:stagnation, diag; values=last_values, vectors=last_vectors, residuals=last_residuals, iterations=iterations, matvecs=matvecs, T=T)
        end
        # Build a block correction from unconverged requested roots.
        candidates = Matrix{T}(undef, n, 0)
        if policy.expansion isa BlockKrylovExpansion
            # One frontier action per expansion, independent of the number of
            # unconverged roots. Projection/rank reveal is performed once by
            # the common append path below.
            if size(frontier, 2) > 0
                if _checked_bytes(policy, n, kq, T; locked=size(locked,2), candidate=size(frontier,2)) > policy.max_bytes
                    diag=(matvecs=matvecs, iterations=iterations, restarts=restarts,
                          denominator_clamps=denominator_clamps, rank_losses=rank_losses)
                    return _termination(:memory_budget, diag; values=last_values, vectors=last_vectors,
                                        residuals=last_residuals, iterations=iterations,
                                        matvecs=matvecs, T=T)
                end
                if matvecs + size(frontier, 2) > policy.max_matvecs
                    diag=(matvecs=matvecs, iterations=iterations, restarts=restarts,
                          denominator_clamps=denominator_clamps, rank_losses=rank_losses)
                    return _termination(:matvec_budget, diag; values=last_values, vectors=last_vectors,
                                        residuals=last_residuals, iterations=iterations,
                                        matvecs=matvecs, T=T)
                end
                candidates = _map_action(A, frontier, engine_ws)
                matvecs += size(frontier, 2)
                _finite(candidates) || return _termination(:nonfinite,
                    (matvecs=matvecs, iterations=iterations, restarts=restarts,
                     reached_limits=(matvecs >= policy.max_matvecs ? (:nonfinite, :matvec_budget) : (:nonfinite,)),
                     primary_reason=:nonfinite); values=last_values,
                    vectors=last_vectors, residuals=last_residuals, iterations=iterations, matvecs=matvecs, T=T)
                candidates = candidates[:, 1:min(size(candidates,2), policy.block_size)]
            end
        else
            for j in 1:min(take, length(rall))
                converged[j] && continue
                rvec = AXall[:,j] - θall[j] * Xall[:,j]
                denom = θall[j] .- d
                ηd = policy.expansion.denominator_atol + policy.expansion.denominator_rtol * max(1, abs(θall[j]), maximum(abs, d))
                for i in eachindex(denom)
                    if abs(denom[i]) < ηd
                        denominator_clamps += 1
                        denom[i] = copysign(ηd, denom[i] == 0 ? 1.0 : denom[i])
                    end
                end
                candidates = hcat(candidates, rvec ./ denom)
                size(candidates, 2) >= policy.block_size && break
            end
        end
        if size(candidates, 2) == 0
            # An explicitly supplied one-column exact invariant start has no
            # residual frontier from which to expand.  Without a declared
            # rank-deficient block to complete, report stagnation rather than
            # silently inventing a missing root.
            if initial_subspace !== nothing && !rank_deficient_start &&
               take > 0 && all(converged[1:take]) && size(Q, 2) < nev + guard_roots
                diag=(restarts=restarts, denominator_clamps=denominator_clamps,
                      rank_losses=rank_losses, stagnation_window=policy.stagnation_window)
                return _termination(:stagnation, diag; values=last_values, vectors=last_vectors,
                                    residuals=last_residuals, iterations=iterations,
                                    matvecs=matvecs, T=T)
            end
            need = min(policy.block_size, n - size(Q, 2))
            if need > 0
                candidates = _complement_block(A, hcat(locked, Q), need, policy, iterations; target=target_key)
            else
                return _termination(:rank_collapse, (restarts=restarts, denominator_clamps=denominator_clamps, rank_losses=rank_losses); values=last_values, vectors=last_vectors, residuals=last_residuals, iterations=iterations, matvecs=matvecs, T=T)
            end
        end
        oldk = size(Q, 2)
        if _checked_bytes(policy, n, oldk, T; locked=size(locked,2), candidate=size(candidates,2)) > policy.max_bytes
            diag=(matvecs=matvecs, iterations=iterations, restarts=restarts,
                  denominator_clamps=denominator_clamps, rank_losses=rank_losses)
            return _termination(:memory_budget, diag; values=last_values, vectors=last_vectors,
                                residuals=last_residuals, iterations=iterations,
                                matvecs=matvecs, T=T)
        end
        Qnew = _append_orthogonal(hcat(locked, Q), candidates, policy)
        # The active basis excludes separately hard-locked columns.  For the
        # native returned-root path locks are retained and rechecked below.
        if size(locked, 2) > 0
            Qnew = Qnew[:, size(locked,2)+1:end]
        end
        rank_losses += max(0, size(candidates, 2) - (size(Qnew, 2) - oldk))
        if size(Qnew, 2) == oldk
            fill = _complement_block(A, hcat(locked, Q), min(policy.block_size, n-oldk), policy, iterations + 1000; target=target_key)
            Qnew = _append_orthogonal(Q, fill, policy)
        end
        if size(Qnew, 2) > policy.max_subspace
            keep = min(policy.restart_keep, size(Xall, 2))
            retained = _append_orthogonal(locked, Xall[:, 1:keep], policy)
            Q = retained[:, size(locked,2)+1:end]
            frontier = Q
            restarts += 1
        else
            Q = Qnew
            frontier = size(Qnew,2) > oldk ? Qnew[:, oldk+1:end] : Qnew
        end
        if size(Q, 2) >= n && take >= nev + guard_roots && all(converged[1:take])
            continue
        end
    end
    limits = matvecs >= policy.max_matvecs ? (:iteration_budget, :matvec_budget) : (:iteration_budget,)
    diag=(restarts=restarts, denominator_clamps=denominator_clamps, rank_losses=rank_losses,
          reached_limits=limits, primary_reason=(matvecs >= policy.max_matvecs ? :matvec_budget : :iteration_budget))
    primary = matvecs >= policy.max_matvecs ? :matvec_budget : :iteration_budget
    _termination(primary, diag; values=last_values, vectors=last_vectors, residuals=last_residuals, iterations=iterations, matvecs=matvecs, T=T)
end

function solve_subspace(A::AbstractMatrix{T}; nev::Integer=1,
                        policy=nothing, initial_subspace=nothing,
                        guard_roots::Integer=0,
                        backend=NativeSubspaceBackend()) where {T<:Number}
    # The matrix overload is an explicit reference convenience, not a fallback
    # used by the matrix-free AbstractHermitianLinearMap engine.
    backend isa NativeSubspaceBackend || backend == :native ||
        throw(UnsupportedCapability(:matrix_backend, "matrix reference solve supports only native backend"))
    nev > 0 || throw(SubspacePreflightError(:invalid_target, "nev must be positive"))
    ishermitian(A) && all(isfinite, A) ||
        throw(SubspacePreflightError(:nonhermitian, "matrix reference requires finite exact Hermitian input"))
    F = eigen(Hermitian(Matrix(A))); k = min(Int(nev), length(F.values))
    vals, vecs = F.values[1:k], F.vectors[:,1:k]
    rs = [norm(A * vecs[:,j] - vals[j] * vecs[:,j]) for j in 1:k]
    SubspaceSuccess(vals, vecs, rs, 1, 1, :certified, :certified, :closed, :not_requested,
                    (restarts=0, denominator_clamps=0, rank_losses=0))
end

hermitian_eigensolve(A::AbstractHermitianLinearMap) = solve_subspace(A)
hermitian_eigensolve(A::AbstractMatrix; nev::Int=1) = solve_subspace(A; nev=nev)
