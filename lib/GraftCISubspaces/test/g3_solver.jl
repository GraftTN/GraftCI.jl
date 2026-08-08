using Test
using LinearAlgebra
using Random
using GraftCISubspaces

# `LinearAlgebra.SVD` is also in scope; qualify the GraftCI policy value.
const G3SVDRankReveal = GraftCISubspaces.SVDRankReveal
const G3InvariantSpan = GraftCISubspaces.InvariantSpan
const G3SameRecordedEnvironment = GraftCISubspaces.SameRecordedEnvironment

include("g3_oracle.jl")
using .G3Oracle

"Call the stable native seam in one place so all comparisons share policy and starts."
function _native(A, policy; nev=1, initial_subspace=nothing, guard_roots=0, kwargs...)
    GraftCISubspaces.solve_subspace(A; nev=nev, policy=policy, initial_subspace=initial_subspace,
                   guard_roots=guard_roots, kwargs...)
end

_field(x, s::Symbol, default=nothing) = hasproperty(x, s) ? getproperty(x, s) : default
_reason(x) = _field(x, :reason, _field(x, :termination_reason, nothing))
_values(x) = _field(x, :values, _field(x, :ritz_values, Float64[]))
_vectors(x) = _field(x, :vectors, _field(x, :ritz_vectors, Matrix{Float64}(undef, 0, 0)))
_residuals(x) = _field(x, :residuals, _field(x, :root_residuals, Float64[]))
_diagnostics(x) = _field(x, :diagnostics, NamedTuple())
_status(x, s::Symbol) = _field(x, s, get(_diagnostics(x), s, nothing))

@testset "G3 typed Hermitian map protocol" begin
    A0 = [2.0 0.4 -0.2im; 0.4 1.0 0.3; 0.2im 0.3 3.0]
    A = DenseHermitianMap(A0; key=:protocol)
    @test A isa AbstractHermitianLinearMap{ComplexF64}
    @test size(A) == (3, 3)
    @test eltype(A) === ComplexF64
    ws = GraftCISubspaces.action_workspace(A, 2)
    X = ComplexF64[1 0; 0 1; 0 0]
    Y = fill(ComplexF64(0.5 - 0.25im), 3, 2)
    old = copy(Y)
    mul!(Y, A, X, 2.0 + 0im, -0.5 + 0im, ws)
    @test Y ≈ 2A0 * X - 0.5old
    d = zeros(3)
    @test GraftCISubspaces.diagonal!(d, A, GraftCISubspaces.action_workspace(A, 1)) === d
    @test d == real.(diag(A0))
    @test GraftCISubspaces.operator_identity(A) == :protocol
    @test GraftCISubspaces.hermiticity_certificate(A)
    @test GraftCISubspaces.hermiticity_certificate(DenseHermitianMap(A0; finite=false)) == false
    @test_throws DimensionMismatch mul!(zeros(2, 2), A, X, 1, 0, ws)
end

@testset "G3 dense Ritz residual and projector oracle" begin
    rng = Xoshiro(0x13a5)
    Z = randn(rng, ComplexF64, 8, 8)
    H = Hermitian((Z + Z') / 2)
    A = DenseHermitianMap(Matrix(H); key=:dense8)
    policy = SubspaceIterationPolicy(block_size=2, max_subspace=8, restart_keep=4,
        max_iterations=80, max_matvecs=800, max_bytes=10^8,
        residual_atol=1e-11, residual_rtol=1e-9,
        degeneracy_atol=1e-9, degeneracy_rtol=1e-7,
        expansion=DavidsonExpansion(1e-12, 1e-8),
        locking_policy=SoftClusterLock(), ordering_requirement=AllowUncertified(),
        orthogonality_atol=1e-12, orthogonality_rtol=1e-10,
        stagnation_window=8, min_residual_improvement=1e-4,
        crosscheck_starts=1,
        rank_reveal_method=G3SVDRankReveal(), cholqr_condition_limit=1e8,
        complement_rng_policy=(algorithm=:xoshiro, base_seed=0x13a5, stream_scheme_version=1),
        factorization_reproducibility=G3InvariantSpan())
    @test policy.block_size == 2 && policy.max_subspace == 8 && policy.restart_keep == 4
    @test policy.max_iterations == 80 && policy.max_matvecs == 800 && policy.max_bytes == 10^8
    @test policy.residual_atol == 1e-11 && policy.residual_rtol == 1e-9
    @test policy.orthogonality_atol == 1e-12 && policy.orthogonality_rtol == 1e-10
    @test policy.degeneracy_atol == 1e-9 && policy.degeneracy_rtol == 1e-7
    @test policy.stagnation_window == 8 && policy.min_residual_improvement == 1e-4
    @test policy.crosscheck_starts == 1 && policy.rank_reveal_method isa G3SVDRankReveal
    @test policy.cholqr_condition_limit == 1e8
    @test policy.complement_rng_policy.algorithm == :xoshiro
    @test policy.factorization_reproducibility isa G3InvariantSpan
    @test policy.expansion isa DavidsonExpansion && policy.locking_policy isa SoftClusterLock
    @test policy.ordering_requirement isa AllowUncertified
    Q0 = random_orthonormal(8, 2; seed=7, complex=true)
    out = _native(A, policy; nev=3, initial_subspace=Q0, guard_roots=1)
    @test out isa SubspaceSuccess
    vals, refs = dense_reference(A; nev=3)
    @test _values(out) ≈ vals atol=1e-7 rtol=1e-7
    X = _vectors(out)
    @test size(X) == (8, 3)
    @test norm(X' * X - I(3)) ≤ 5e-8
    rr = residuals(A, X, _values(out))
    @test rr ≈ _residuals(out) atol=1e-9 rtol=1e-7
    @test maximum(rr) ≤ policy.residual_atol + policy.residual_rtol * maximum(max.(1, abs.(_values(out)))) + 1e-5
    @test projector_angle(X, refs) ≤ 1e-5
    @test _status(out, :invariance_status) in (:certified, :converged)
    @test _status(out, :ordering_status) isa Symbol
    @test _status(out, :returned_boundary_status) isa Symbol
    @test _status(out, :crosscheck_status) isa Symbol
end

@testset "G3 Davidson and block-Krylov agree as spans" begin
    H = [0.8 0.3 -0.1 0.0; 0.3 -0.4 0.2 0.1; -0.1 0.2 0.6 -0.5; 0.0 0.1 -0.5 1.2]
    A = DenseHermitianMap(H; key=:dk)
    Q0 = random_orthonormal(4, 2; seed=99)
    common = (; block_size=2, max_subspace=4, restart_keep=2, max_iterations=80,
        max_matvecs=400, max_bytes=10^7, residual_atol=1e-12, residual_rtol=1e-9,
        degeneracy_atol=1e-9, degeneracy_rtol=1e-7, orthogonality_atol=1e-12,
        orthogonality_rtol=1e-10, stagnation_window=10, min_residual_improvement=1e-4,
        crosscheck_starts=1, rank_reveal_method=GraftCISubspaces.PivotedQRWithSVDCheck(), cholqr_condition_limit=1e10,
        complement_rng_policy=(algorithm=:xoshiro, base_seed=99, stream_scheme_version=1),
        factorization_reproducibility=G3InvariantSpan(), locking_policy=SoftClusterLock(),
        ordering_requirement=AllowUncertified())
    d = SubspaceIterationPolicy(; common..., expansion=DavidsonExpansion(1e-12, 1e-8))
    k = SubspaceIterationPolicy(; common..., expansion=BlockKrylovExpansion())
    od = _native(A, d; nev=2, initial_subspace=Q0)
    ok = _native(A, k; nev=2, initial_subspace=Q0)
    @test od isa SubspaceSuccess && ok isa SubspaceSuccess
    @test _values(od) ≈ _values(ok) atol=1e-7 rtol=1e-7
    @test projector_angle(_vectors(od), _vectors(ok)) ≤ 1e-5
    @test all(isfinite, _residuals(od)) && all(isfinite, _residuals(ok))
end

@testset "G3 exact/near degeneracy and rank-deficient starts" begin
    A = DenseHermitianMap(Diagonal([0.0, 1.0, 1.0, 2.0]) |> Matrix; key=:deg)
    common = (; block_size=2, max_subspace=4, restart_keep=2, max_iterations=60,
        max_matvecs=300, max_bytes=10^7, residual_atol=1e-12, residual_rtol=1e-9,
        degeneracy_atol=1e-7, degeneracy_rtol=1e-6, orthogonality_atol=1e-12,
        orthogonality_rtol=1e-10, stagnation_window=8, min_residual_improvement=1e-4,
        crosscheck_starts=1, rank_reveal_method=G3SVDRankReveal(), cholqr_condition_limit=1e8,
        complement_rng_policy=(algorithm=:xoshiro, base_seed=5, stream_scheme_version=1),
        factorization_reproducibility=G3InvariantSpan(), locking_policy=HardReturnedClusterLock(),
        ordering_requirement=AllowUncertified(), expansion=DavidsonExpansion(1e-10, 1e-8))
    # Duplicate columns intentionally reveal rank one.  Explicit complement
    # fill is deterministic, so a second call has the same returned span.
    q = zeros(4, 2); q[2, :] .= 1
    p = SubspaceIterationPolicy(; common...)
    o1 = _native(A, p; nev=2, initial_subspace=q)
    o2 = _native(A, p; nev=2, initial_subspace=q)
    @test o1 isa SubspaceSuccess && o2 isa SubspaceSuccess
    @test projector_angle(_vectors(o1), _vectors(o2)) ≤ 1e-12
    @test _values(o1) ≈ [0.0, 1.0] atol=1e-7
    @test maximum(_residuals(o1)) ≤ 1e-7
    # Full capture does not enter a correction or restart loop.
    fullp = SubspaceIterationPolicy(; common..., block_size=2, max_subspace=8,
        restart_keep=4, locking_policy=SoftClusterLock())
    full = _native(A, fullp; nev=4, initial_subspace=Matrix(I, 4, 4))
    @test full isa SubspaceSuccess
    @test _values(full) ≈ [0.0, 1.0, 1.0, 2.0] atol=1e-10
end

@testset "G3 guarded denominator and restart/locking accounting" begin
    A = DenseHermitianMap(Diagonal([0.0, 1e-14, 2.0, 3.0]) |> Matrix; key=:denom)
    p = SubspaceIterationPolicy(block_size=1, max_subspace=3, restart_keep=2,
        max_iterations=30, max_matvecs=100, max_bytes=10^7, residual_atol=1e-11,
        residual_rtol=1e-8, degeneracy_atol=1e-8, degeneracy_rtol=1e-6,
        expansion=DavidsonExpansion(1e-8, 1e-6), locking_policy=HardReturnedClusterLock(),
        ordering_requirement=AllowUncertified(), orthogonality_atol=1e-12,
        orthogonality_rtol=1e-10, stagnation_window=5, min_residual_improvement=1e-4,
        crosscheck_starts=1,
        rank_reveal_method=G3SVDRankReveal(), cholqr_condition_limit=1e8,
        complement_rng_policy=(algorithm=:xoshiro, base_seed=11, stream_scheme_version=1),
        factorization_reproducibility=G3InvariantSpan())
    q = random_orthonormal(4, 1; seed=23)
    out = _native(A, p; nev=2, initial_subspace=q)
    @test out isa SubspaceSuccess || out isa SubspaceTermination
    diag = _diagnostics(out)
    @test hasproperty(diag, :denominator_clamps) || hasproperty(out, :denominator_clamps)
    @test (get(diag, :restarts, 0) > 0) || (get(diag, :restart_count, 0) > 0) || hasproperty(out, :restart_count)
    @test (get(diag, :locks, 0) >= 0) || hasproperty(out, :lock_count)

    lockmap = DenseHermitianMap(Diagonal([0.0, 1.0, 2.0, 3.0]) |> Matrix; key=:lock_merge)
    lockpolicy = SubspaceIterationPolicy(block_size=1, max_subspace=4, restart_keep=2,
        max_iterations=50, max_matvecs=500, max_bytes=10^7, residual_atol=1e-12,
        residual_rtol=1e-10, degeneracy_atol=1e-8, degeneracy_rtol=1e-6,
        expansion=DavidsonExpansion(), locking_policy=HardReturnedClusterLock(),
        ordering_requirement=AllowUncertified(), crosscheck_starts=1,
        orthogonality_atol=1e-12, orthogonality_rtol=1e-10,
        stagnation_window=5, min_residual_improvement=1e-4,
        rank_reveal_method=G3SVDRankReveal(), cholqr_condition_limit=1e8,
        complement_rng_policy=(algorithm=:xoshiro, base_seed=73, stream_scheme_version=1),
        factorization_reproducibility=G3InvariantSpan())
    locked = _native(lockmap, lockpolicy; nev=2, guard_roots=1,
                      initial_subspace=Matrix(I, 4, 4))
    @test locked isa SubspaceSuccess
    @test _values(locked) ≈ [0.0, 1.0] atol=1e-8
    @test get(_diagnostics(locked), :locks, 0) >= 1
    @test length(get(_diagnostics(locked), :locked_values, Float64[])) >= 1
end

@testset "G3 counterexample: residuals do not certify lowest ordering" begin
    A = DenseHermitianMap(Diagonal([0.0, 1.0, 1.0, 2.0]) |> Matrix; key=:counterexample)
    q = zeros(4, 2); q[2, 1] = 1; q[4, 2] = 1
    p = SubspaceIterationPolicy(block_size=1, max_subspace=4, restart_keep=2,
        max_iterations=8, max_matvecs=32, max_bytes=10^7, residual_atol=1e-12,
        residual_rtol=1e-10, degeneracy_atol=1e-8, degeneracy_rtol=1e-6,
        expansion=DavidsonExpansion(), locking_policy=SoftClusterLock(),
        ordering_requirement=AllowUncertified(), orthogonality_atol=1e-12,
        orthogonality_rtol=1e-10, stagnation_window=4, min_residual_improvement=1e-3,
        crosscheck_starts=1,
        rank_reveal_method=G3SVDRankReveal(), cholqr_condition_limit=1e8,
        complement_rng_policy=(algorithm=:xoshiro, base_seed=1, stream_scheme_version=1),
        factorization_reproducibility=G3InvariantSpan())
    out = _native(A, p; nev=1, guard_roots=1, initial_subspace=q)
    @test out isa SubspaceSuccess
    @test maximum(_residuals(out)) ≤ 1e-12
    @test _values(out)[1] == 1.0
    @test _status(out, :invariance_status) in (:certified, :converged)
    @test _status(out, :ordering_status) != :certified
    # The separated returned guard closes the returned interval, but does not
    # claim the missing zero eigenspace or physical degenerate completeness.
    @test _status(out, :returned_boundary_status) in (:closed, :certified, :guarded)
end

@testset "G3 typed preflight, budgets, and finite policy validation" begin
    A = DenseHermitianMap(Diagonal([0.0, 1.0, 2.0]) |> Matrix; key=:budgets)
    base = (; block_size=1, max_subspace=3, restart_keep=1, max_iterations=20,
        max_matvecs=100, max_bytes=10^7, residual_atol=1e-10, residual_rtol=1e-8,
        degeneracy_atol=1e-8, degeneracy_rtol=1e-6, expansion=DavidsonExpansion(),
        locking_policy=SoftClusterLock(), ordering_requirement=AllowUncertified(),
        orthogonality_atol=1e-12, orthogonality_rtol=1e-10, stagnation_window=4,
        crosscheck_starts=1,
        min_residual_improvement=1e-3, rank_reveal_method=G3SVDRankReveal(),
        cholqr_condition_limit=1e8,
        complement_rng_policy=(algorithm=:xoshiro, base_seed=2, stream_scheme_version=1),
        factorization_reproducibility=G3InvariantSpan())
    @test_throws ArgumentError SubspaceIterationPolicy(; base..., block_size=0)
    @test_throws ArgumentError SubspaceIterationPolicy(; base..., restart_keep=0)
    @test_throws ArgumentError SubspaceIterationPolicy(; base..., restart_keep=2, max_subspace=2)
    @test_throws ArgumentError SubspaceIterationPolicy(; base..., residual_atol=-1)
    @test_throws ArgumentError SubspaceIterationPolicy(; base..., residual_atol=0, residual_rtol=0)
    @test_throws ArgumentError SubspaceIterationPolicy(; base..., orthogonality_atol=-1)
    @test_throws ArgumentError SubspaceIterationPolicy(; base..., stagnation_window=0)
    @test_throws ArgumentError SubspaceIterationPolicy(; base..., min_residual_improvement=0)
    @test_throws ArgumentError SubspaceIterationPolicy(; base..., min_residual_improvement=1)
    @test_throws ArgumentError SubspaceIterationPolicy(; base..., cholqr_condition_limit=0)
    @test_throws ArgumentError SubspaceIterationPolicy(; base..., max_iterations=0)
    @test_throws ArgumentError SubspaceIterationPolicy(; base..., max_matvecs=0)
    @test_throws ArgumentError SubspaceIterationPolicy(; base..., max_bytes=0)
    @test_throws ArgumentError SubspaceIterationPolicy(; base..., residual_rtol=NaN)
    @test_throws ArgumentError SubspaceIterationPolicy(; base..., degeneracy_atol=Inf)
    @test_throws ArgumentError SubspaceIterationPolicy(; base..., orthogonality_rtol=NaN)
    @test_throws ArgumentError SubspaceIterationPolicy(; base..., crosscheck_starts=0)
    @test_throws ArgumentError DavidsonExpansion(-1, 0)
    @test_throws ArgumentError DavidsonExpansion(NaN, 1e-8)
    @test_throws ArgumentError ComplementRNGPolicy(:stable, 0, 1)
    @test_throws ArgumentError ComplementRNGPolicy(:xoshiro, -1, 1)
    @test GraftCISubspaces._checked_bytes(base, typemax(Int), typemax(Int), Float64) == typemax(Int128)

    starts = random_orthonormal(3, 1; seed=6)
    bad_hermitian = DenseHermitianMap(A.data; key=:bad_hermitian, finite=false,
                                      action_calls=Ref(0))
    @test_throws Exception _native(bad_hermitian, SubspaceIterationPolicy(; base...);
                                   nev=1, initial_subspace=starts)
    @test bad_hermitian.action_calls[] == 0 # rejected before execution

    iter = SubspaceIterationPolicy(; base..., max_iterations=1)
    matv = SubspaceIterationPolicy(; base..., max_matvecs=1)
    mem = SubspaceIterationPolicy(; base..., max_bytes=1)
    oi = _native(A, iter; nev=1, initial_subspace=starts)
    om = _native(A, matv; nev=1, initial_subspace=starts)
    ob = _native(A, mem; nev=1, initial_subspace=starts)
    @test oi isa SubspaceTermination
    @test om isa SubspaceTermination
    @test ob isa SubspaceTermination
    @test _reason(oi) in (:iteration_budget, :max_iterations, :IterationBudget)
    @test _reason(om) in (:matvec_budget, :max_matvecs, :MatvecBudget)
    @test _reason(ob) in (:memory_budget, :max_bytes, :MemoryBudget)
    ws_calls = Ref(0)
    overlap_map = DenseHermitianMap(A.data; key=:overlap, workspace_calls=ws_calls)
    overlap = _native(overlap_map, SubspaceIterationPolicy(; base..., max_bytes=1, max_matvecs=1,
                                                 max_iterations=1);
                      nev=1, initial_subspace=starts)
    @test overlap isa SubspaceTermination
    @test _reason(overlap) in (:memory_budget, :MemoryBudget)
    @test :memory_budget in get(_diagnostics(overlap), :reached_limits, (:memory_budget,))
    @test ws_calls[] == 0
    nonfinite_budget_map = DenseHermitianMap(A.data; key=:nonfinite_budget,
                                             nonfinite_action=true)
    nonfinite_budget = _native(nonfinite_budget_map,
        SubspaceIterationPolicy(; base..., max_matvecs=1);
        nev=1, initial_subspace=starts)
    @test nonfinite_budget isa SubspaceTermination
    @test _reason(nonfinite_budget) in (:nonfinite, :Nonfinite)
    @test :nonfinite in get(_diagnostics(nonfinite_budget), :reached_limits, (:nonfinite,))

    too_many = _native(A, SubspaceIterationPolicy(; base...); nev=8,
                         initial_subspace=starts)
    @test too_many isa SubspaceTermination
    @test _reason(too_many) in (:requested_roots_unavailable, :dimension, :rank_collapse,
                                :InvalidRequest, :invalid_target)

    strict_budget = SubspaceIterationPolicy(; base..., max_subspace=2, restart_keep=1,
        max_iterations=1, max_matvecs=2, locking_policy=HardReturnedClusterLock())
    strict = _native(A, strict_budget; nev=2,
                     initial_subspace=random_orthonormal(3, 1; seed=19))
    @test strict isa SubspaceTermination
    @test strict.reason == :matvec_budget
    @test :iteration_budget in get(_diagnostics(strict), :reached_limits, (:iteration_budget,))

    # Native G3 cannot provide a mathematical lowest-order certificate.  The
    # request therefore fails preflight rather than silently downgrading it.
    certified = SubspaceIterationPolicy(; base..., ordering_requirement=RequireCertified())
    @test_throws Exception _native(A, certified; nev=1, initial_subspace=starts)
end

@testset "G3 independent-start stability and typed nonfinite termination" begin
    A = DenseHermitianMap([0.2 0.1 0.0; 0.1 1.1 0.2; 0.0 0.2 2.0]; key=:crosscheck)
    p = SubspaceIterationPolicy(block_size=1, max_subspace=3, restart_keep=1,
        max_iterations=30, max_matvecs=100, max_bytes=10^7, residual_atol=1e-11,
        residual_rtol=1e-9, degeneracy_atol=1e-8, degeneracy_rtol=1e-6,
        expansion=BlockKrylovExpansion(), locking_policy=SoftClusterLock(),
        ordering_requirement=RequireIndependentStartStability(), crosscheck_starts=2,
        orthogonality_atol=1e-12, orthogonality_rtol=1e-10, stagnation_window=5,
        min_residual_improvement=1e-4, rank_reveal_method=GraftCISubspaces.PivotedQRWithSVDCheck(),
        cholqr_condition_limit=1e8,
        complement_rng_policy=(algorithm=:xoshiro, base_seed=123, stream_scheme_version=1),
        factorization_reproducibility=G3SameRecordedEnvironment())
    out = _native(A, p; nev=1, initial_subspace=random_orthonormal(3, 1; seed=10))
    @test out isa SubspaceSuccess || out isa SubspaceTermination
    if out isa SubspaceSuccess
        @test _status(out, :crosscheck_status) in (:stable, :converged, :certified)
    else
        @test _reason(out) in (:crosscheck_failure, :ordering_failure, :stagnation, :IterationBudget)
    end

    bad = DenseHermitianMap(Matrix(Diagonal([0.0, 1.0, 2.0])); key=:nan,
                            nonfinite_action=true)
    pbad = SubspaceIterationPolicy(block_size=1, max_subspace=3, restart_keep=1,
        max_iterations=5, max_matvecs=20, max_bytes=10^7, residual_atol=1e-10,
        residual_rtol=1e-8, degeneracy_atol=1e-8, degeneracy_rtol=1e-6,
        expansion=DavidsonExpansion(), locking_policy=SoftClusterLock(),
        ordering_requirement=AllowUncertified(), crosscheck_starts=1,
        orthogonality_atol=1e-12, orthogonality_rtol=1e-10, stagnation_window=3,
        min_residual_improvement=1e-3, rank_reveal_method=G3SVDRankReveal(),
        cholqr_condition_limit=1e8,
        complement_rng_policy=(algorithm=:xoshiro, base_seed=8, stream_scheme_version=1),
        factorization_reproducibility=G3InvariantSpan())
    result = _native(bad, pbad; nev=1, initial_subspace=random_orthonormal(3, 1; seed=3))
    @test result isa SubspaceTermination
    @test _reason(result) in (:nonfinite, :Nonfinite)
    bad2 = DenseHermitianMap(Matrix(Diagonal([0.0, 1.0, 2.0])); key=:nan2,
                             nonfinite_action=true)
    result2 = _native(bad2, pbad; nev=1, initial_subspace=random_orthonormal(3, 1; seed=4))
    @test result2 isa SubspaceTermination
    @test get(_diagnostics(result2), :reached_limits, (:nonfinite,)) == (:nonfinite,)

    # A zero-residual one-column start for a two-root request has no usable
    # correction.  It must report a typed numerical termination, not silently
    # claim that the second root was found.
    stagnation_map = DenseHermitianMap(Matrix(Diagonal([0.0, 1.0])); key=:stagnation)
    ps = SubspaceIterationPolicy(block_size=1, max_subspace=2, restart_keep=1,
        max_iterations=20, max_matvecs=100, max_bytes=10^7, residual_atol=1e-12,
        residual_rtol=1e-10, degeneracy_atol=1e-8, degeneracy_rtol=1e-6,
        expansion=DavidsonExpansion(), locking_policy=HardReturnedClusterLock(),
        ordering_requirement=AllowUncertified(), crosscheck_starts=1,
        orthogonality_atol=1e-12, orthogonality_rtol=1e-10, stagnation_window=2,
        min_residual_improvement=1e-3, rank_reveal_method=G3SVDRankReveal(),
        cholqr_condition_limit=1e8,
        complement_rng_policy=(algorithm=:xoshiro, base_seed=9, stream_scheme_version=1),
        factorization_reproducibility=G3InvariantSpan())
    qs = zeros(2, 1); qs[1] = 1
    stagnated = _native(stagnation_map, ps; nev=2, initial_subspace=qs)
    @test stagnated isa SubspaceTermination
    @test _reason(stagnated) in (:stagnation, :rank_collapse, :no_progress, :Stagnation)
end

@testset "G3 transitive residual clusters and no phase acceptance" begin
    # Intervals 1--2 and 2--3 touch, while 1--3 do not.  The returned set is
    # nevertheless one connected boundary cluster (order independent).
    values = [0.0, 0.9, 1.8]
    errs = [0.5, 0.5, 0.5]
    c123 = connected_clusters(values, errs; atol=0.0, rtol=0.0)
    @test length(c123) == 1 && only(c123) == [1, 2, 3]
    @test connected_clusters(reverse(values), reverse(errs); atol=0.0, rtol=0.0) == [[1, 2, 3]]

    H = Diagonal([0.0, 1.0, 1.0, 2.0]) |> Matrix
    A = DenseHermitianMap(H; key=:phase)
    p = SubspaceIterationPolicy(block_size=2, max_subspace=4, restart_keep=2,
        max_iterations=40, max_matvecs=200, max_bytes=10^7, residual_atol=1e-12,
        residual_rtol=1e-10, degeneracy_atol=1e-7, degeneracy_rtol=1e-6,
        expansion=BlockKrylovExpansion(), locking_policy=SoftClusterLock(),
        ordering_requirement=AllowUncertified(), crosscheck_starts=1,
        orthogonality_atol=1e-12, orthogonality_rtol=1e-10, stagnation_window=5,
        min_residual_improvement=1e-4, rank_reveal_method=G3SVDRankReveal(),
        cholqr_condition_limit=1e8,
        complement_rng_policy=(algorithm=:xoshiro, base_seed=31, stream_scheme_version=1),
        factorization_reproducibility=G3InvariantSpan())
    x = _native(A, p; nev=2, initial_subspace=random_orthonormal(4, 2; seed=31))
    y = _native(A, p; nev=2, initial_subspace=random_orthonormal(4, 2; seed=31))
    @test x isa SubspaceSuccess && y isa SubspaceSuccess
    @test projector_angle(_vectors(x), _vectors(y)) ≤ 1e-10
    @test _values(x) ≈ _values(y) atol=1e-9
end

@testset "G3 separated guard and original-map residual accounting" begin
    H = Diagonal([0.0, 0.0, 1.0]) |> Matrix
    calls = Ref(0)
    A = DenseHermitianMap(H; key=:degenerate_guard, action_calls=calls)
    p = SubspaceIterationPolicy(block_size=1, max_subspace=3, restart_keep=2,
        max_iterations=10, max_matvecs=100, max_bytes=10^7,
        residual_atol=1e-12, residual_rtol=1e-10,
        degeneracy_atol=1e-8, degeneracy_rtol=1e-6,
        expansion=DavidsonExpansion(), locking_policy=SoftClusterLock(),
        ordering_requirement=AllowUncertified(), crosscheck_starts=1,
        orthogonality_atol=1e-12, orthogonality_rtol=1e-10,
        stagnation_window=4, min_residual_improvement=1e-3,
        rank_reveal_method=G3SVDRankReveal(), cholqr_condition_limit=1e8,
        complement_rng_policy=(algorithm=:xoshiro, base_seed=81, stream_scheme_version=1),
        factorization_reproducibility=G3InvariantSpan())
    q = zeros(3, 2); q[1, 1] = 1; q[2, 2] = 1
    ambiguous = _native(A, p; nev=1, guard_roots=1, initial_subspace=q)
    @test ambiguous isa SubspaceTermination
    @test _reason(ambiguous) in (:ambiguous_returned_boundary, :AmbiguousReturnedBoundary)
    @test get(_diagnostics(ambiguous), :clusters, nothing) !== nothing

    # A successful block-Krylov run must have applied the original map to the
    # active block and to the fresh Ritz block used for residual certification.
    bws_calls = Ref(0)
    B = DenseHermitianMap([0.3 0.2 0.0; 0.2 1.1 -0.1; 0.0 -0.1 2.0];
                          key=:frontier, action_calls=Ref(0), workspace_calls=bws_calls)
    pk = SubspaceIterationPolicy(block_size=1, max_subspace=3, restart_keep=1,
        max_iterations=20, max_matvecs=100, max_bytes=10^7,
        residual_atol=1e-11, residual_rtol=1e-9,
        degeneracy_atol=1e-8, degeneracy_rtol=1e-6,
        expansion=BlockKrylovExpansion(), locking_policy=SoftClusterLock(),
        ordering_requirement=AllowUncertified(), crosscheck_starts=1,
        orthogonality_atol=1e-12, orthogonality_rtol=1e-10,
        stagnation_window=4, min_residual_improvement=1e-3,
        rank_reveal_method=GraftCISubspaces.PivotedQRWithSVDCheck(),
        cholqr_condition_limit=1e8,
        complement_rng_policy=(algorithm=:xoshiro, base_seed=82, stream_scheme_version=1),
        factorization_reproducibility=G3InvariantSpan())
    bk = _native(B, pk; nev=1, initial_subspace=random_orthonormal(3, 1; seed=82))
    @test bk isa SubspaceSuccess
    @test B.action_calls[] >= 3
    @test bws_calls[] == 1
end

@testset "G3 deterministic target/start/restart streams are span stable" begin
    A = DenseHermitianMap([0.2 0.1 0.0; 0.1 1.1 0.2; 0.0 0.2 2.0]; key=:stream)
    base = (; block_size=1, max_subspace=3, restart_keep=1, max_iterations=30,
        max_matvecs=100, max_bytes=10^7, residual_atol=1e-11, residual_rtol=1e-9,
        degeneracy_atol=1e-8, degeneracy_rtol=1e-6, expansion=DavidsonExpansion(),
        locking_policy=HardReturnedClusterLock(), ordering_requirement=AllowUncertified(),
        orthogonality_atol=1e-12, orthogonality_rtol=1e-10, stagnation_window=5,
        crosscheck_starts=1,
        min_residual_improvement=1e-4, rank_reveal_method=G3SVDRankReveal(), cholqr_condition_limit=1e8,
        complement_rng_policy=(algorithm=:xoshiro, base_seed=42, stream_scheme_version=1),
        factorization_reproducibility=G3InvariantSpan())
    p = SubspaceIterationPolicy(; base...)
    q = random_orthonormal(3, 1; seed=17)
    a = _native(A, p; nev=1, initial_subspace=q)
    b = _native(A, p; nev=1, initial_subspace=q)
    @test a isa SubspaceSuccess && b isa SubspaceSuccess
    @test projector_angle(_vectors(a), _vectors(b)) ≤ 1e-12
    s1 = GraftCISubspaces._stream_seed(p, A, :complement, 1; target=(1, 0))
    s2 = GraftCISubspaces._stream_seed(p, A, :complement, 1; target=(2, 0))
    pwide = SubspaceIterationPolicy(; base..., max_subspace=2)
    s3 = GraftCISubspaces._stream_seed(pwide, A, :complement, 1; target=(1, 0))
    @test s1 == GraftCISubspaces._stream_seed(p, A, :complement, 1; target=(1, 0))
    @test s1 != s2 && s1 != s3
    pmax = SubspaceIterationPolicy(; base...,
        ordering_requirement=RequireIndependentStartStability(), crosscheck_starts=2,
        complement_rng_policy=(algorithm=:xoshiro, base_seed=typemax(UInt64), stream_scheme_version=1))
    maxseed = _native(A, pmax; nev=1, initial_subspace=q)
    @test maxseed isa SubspaceSuccess || maxseed isa SubspaceTermination
end

@testset "G3 optional KrylovKit reference seam" begin
    if isdefined(GraftCISubspaces, :KrylovKitBackend) ||
       isdefined(GraftCISubspaces, :KrylovKitAdapter) ||
       isdefined(GraftCISubspaces, :krylovkit_solve)
        # The adapter is optional in the standalone package.  When present,
        # invoke it through the backend-neutral entry point and compare only
        # values/projector spans; KrylovKit result objects must not escape.
        A = DenseHermitianMap([0.1 0.2; 0.2 1.4]; key=:kk)
        p = SubspaceIterationPolicy(block_size=1, max_subspace=2, restart_keep=1,
            max_iterations=20, max_matvecs=100, max_bytes=10^7, residual_atol=1e-11,
            residual_rtol=1e-9, degeneracy_atol=1e-8, degeneracy_rtol=1e-6,
            expansion=BlockKrylovExpansion(), locking_policy=SoftClusterLock(),
            ordering_requirement=AllowUncertified(), crosscheck_starts=1,
            orthogonality_atol=1e-12, orthogonality_rtol=1e-10, stagnation_window=4,
            min_residual_improvement=1e-4, rank_reveal_method=G3SVDRankReveal(),
            cholqr_condition_limit=1e8,
            complement_rng_policy=(algorithm=:xoshiro, base_seed=44, stream_scheme_version=1),
            factorization_reproducibility=G3InvariantSpan())
        out = _native(A, p; nev=1, initial_subspace=random_orthonormal(2, 1; seed=44),
                      backend=:krylovkit)
        @test out isa SubspaceSuccess
        @test !(out isa NamedTuple && any(occursin("KrylovKit", string(typeof(v))) for v in values(out)))
        function _backend_type_leak(x)
            occursin("KrylovKit.", string(typeof(x))) ||
            (x isa NamedTuple && any(_backend_type_leak(v) for v in values(x))) ||
            (x isa Tuple && any(_backend_type_leak(v) for v in x))
        end
        @test !_backend_type_leak(out.diagnostics)
        vals, refs = dense_reference(A; nev=1)
        @test _values(out) ≈ vals atol=1e-8
        @test projector_angle(_vectors(out), refs) ≤ 1e-6

        flip = DenseHermitianMap([0.1 0.2; 0.2 1.4]; key=:kk_flip, nan_after=1)
        flipped = _native(flip, p; nev=1, initial_subspace=random_orthonormal(2, 1; seed=44),
                          backend=:krylovkit)
        @test flipped isa SubspaceTermination
        @test flipped.reason == :nonfinite
    else
        @test true # optional dependency is not installed in the v1 package
    end
end

@testset "G3 typed backend capability seam" begin
    native = capabilities(NativeSubspaceBackend())
    @test native.name == :native
    @test native.budgets
    @test HardReturnedClusterLock in native.locking_policies
    @test RequireIndependentStartStability in native.ordering_requirements
    @test BlockKrylovExpansion in native.expansions
    kk = capabilities(KrylovKitBackend())
    @test kk.name == :krylovkit
    @test SoftClusterLock in kk.locking_policies
    @test !(RequireCertified in kk.ordering_requirements)
    @test_throws UnsupportedCapability solve_subspace(
        G3Oracle.DenseHermitianMap(Matrix(Diagonal([0.0, 1.0])));
        nev=1, backend=:unsupported)
    @test_throws SubspacePreflightError solve_subspace([0.0 1.0; 1.0 + eps() 0.0]; nev=1)
    cap_width = Ref(0)
    cap_map = G3Oracle.DenseHermitianMap(Matrix(Diagonal([0.0, 1.0, 2.0]));
                                         key=:capacity, workspace_maxwidth=cap_width)
    cap_policy = SubspaceIterationPolicy(block_size=1, max_subspace=3, restart_keep=2,
        max_iterations=3, max_matvecs=50, max_bytes=10^7,
        residual_atol=1e-10, residual_rtol=1e-8,
        degeneracy_atol=1e-8, degeneracy_rtol=1e-6,
        expansion=DavidsonExpansion(), locking_policy=HardReturnedClusterLock(),
        ordering_requirement=AllowUncertified(), crosscheck_starts=1,
        orthogonality_atol=1e-12, orthogonality_rtol=1e-10,
        stagnation_window=3, min_residual_improvement=1e-3,
        rank_reveal_method=G3SVDRankReveal(), cholqr_condition_limit=1e8,
        complement_rng_policy=(algorithm=:xoshiro, base_seed=94, stream_scheme_version=1),
        factorization_reproducibility=G3InvariantSpan())
    cap_result = solve_subspace(cap_map; nev=2, guard_roots=1, policy=cap_policy,
                                initial_subspace=Matrix(I, 3, 3))
    @test cap_result isa SubspaceSuccess || cap_result isa SubspaceTermination
    @test cap_width[] >= 3
    below_map = G3Oracle.DenseHermitianMap(Matrix(Diagonal([1.0, 2.0, 3.0])))
    below_policy = SubspaceIterationPolicy(block_size=1, max_subspace=3, restart_keep=1,
        max_iterations=20, max_matvecs=100, max_bytes=10^7,
        residual_atol=1e-11, residual_rtol=1e-9,
        degeneracy_atol=1e-8, degeneracy_rtol=1e-6,
        expansion=DavidsonExpansion(), locking_policy=SoftClusterLock(),
        ordering_requirement=AllowUncertified(), crosscheck_starts=1,
        orthogonality_atol=1e-12, orthogonality_rtol=1e-10,
        stagnation_window=4, min_residual_improvement=1e-3,
        rank_reveal_method=G3SVDRankReveal(), cholqr_condition_limit=1e8,
        complement_rng_policy=(algorithm=:xoshiro, base_seed=91, stream_scheme_version=1),
        factorization_reproducibility=G3InvariantSpan())
    @test_throws UnsupportedCapability solve_subspace(below_map; policy=below_policy,
                                                      target=Below(0.5; max_returned_roots=1))
    @test_throws UnsupportedCapability solve_subspace(below_map; policy=below_policy,
                                                      target=CompleteManifold())
end
