GraftCISubspaces.action_workspace_bytes(::G3Oracle.DenseHermitianMap,
                                        columns::Integer) =
    Int128(sizeof(ComplexF64)) * Int128(2) * Int128(columns)

# Capability-negative wrappers deliberately route every protocol operation
# through the independent dense fixture except one named method.  The
# resolver must reject each incomplete map with a typed preflight outcome,
# before allocating a workspace or invoking an operator action.
struct G6CapabilityMap{A} <: AbstractHermitianLinearMap{ComplexF64}
    inner::A
    missing::Symbol
end
Base.size(A::G6CapabilityMap) = size(A.inner)
Base.size(A::G6CapabilityMap, d::Integer) = size(A.inner, d)
Base.eltype(::G6CapabilityMap) = ComplexF64

function GraftCISubspaces.action_workspace(A::G6CapabilityMap, columns::Integer)
    A.missing === :action_workspace && throw(MethodError(action_workspace, (A, columns)))
    action_workspace(A.inner, columns)
end
function GraftCISubspaces.action_workspace_bytes(A::G6CapabilityMap, columns::Integer)
    A.missing === :workspace_bytes && throw(MethodError(action_workspace_bytes, (A, columns)))
    action_workspace_bytes(A.inner, columns)
end
function LinearAlgebra.mul!(Y::AbstractMatrix, A::G6CapabilityMap,
                           X::AbstractMatrix, α::Number, β::Number, ws)
    A.missing === :block_mul && throw(MethodError(mul!, (Y, A, X, α, β, ws)))
    mul!(Y, A.inner, X, α, β, ws)
end
function LinearAlgebra.mul!(Y::AbstractVector, A::G6CapabilityMap,
                           X::AbstractVector, α::Number, β::Number, ws)
    mul!(Y, A.inner, X, α, β, ws)
end
function GraftCISubspaces.diagonal!(d::AbstractVector, A::G6CapabilityMap, ws)
    A.missing === :diagonal && throw(MethodError(diagonal!, (d, A, ws)))
    A.missing === :bad_diagonal && (fill!(d, NaN); return d)
    A.missing === :throwing_diagonal && throw(DimensionMismatch("bad diagonal shape"))
    A.missing === :bad_diagonal_shape && return d[1:max(0, length(d) - 1)]
    diagonal!(d, A.inner, ws)
end
function GraftCISubspaces.operator_identity(A::G6CapabilityMap)
    A.missing === :operator_identity && throw(MethodError(operator_identity, (A,)))
    operator_identity(A.inner)
end
GraftCISubspaces.hermiticity_certificate(A::G6CapabilityMap) =
    hermiticity_certificate(A.inner)

@testset "G6 matrix-free block resolvent and dense spectral oracle" begin
    # The map applies blocks through mul! only; the dense matrix is retained
    # solely as an independent test oracle.
    H = ComplexF64[1 0; 0 3]
    calls = Ref(0); ws_calls = Ref(0); maxwidth = Ref(0)
    A = G3Oracle.DenseHermitianMap(H; key=:g6_diag,
        action_calls=calls, workspace_calls=ws_calls,
        workspace_maxwidth=maxwidth)
    B = ComplexF64[1 0; 0 1]
    policy = ResolventPolicy(max_iterations=8, max_matvecs=32,
                             max_bytes=10^6, rank_reveal_atol=1e-12,
                             rank_reveal_rtol=1e-12)
    result = band_lanczos_resolvent(A, B; policy)
    @test result isa ResolventSuccess
    @test result.source_norms ≈ [1.0, 1.0]
    @test result.source_rank == 2
    @test result.status in (:converged, :deflated)
    @test calls[] > 0
    @test maxwidth[] <= size(B, 2) || maxwidth[] <= size(H, 1)
    @test all(pole.residue ≈ pole.residue' for pole in result.poles)
    @test all(minimum(eigvals(Hermitian(pole.residue))) >= -1e-10
              for pole in result.poles)

    # Independent dense projected-resolvent oracle, including exact pole
    # order and source-block residue matrices.
    @test sort([pole.energy for pole in result.poles]) ≈ [1.0, 3.0]
    zgrid = ComplexF64[0.2 + 0.3im, 2.2 + 0.5im]
    grid = evaluate_resolvent(result, zgrid)
    expected = zeros(ComplexF64, 2, 2, length(zgrid))
    for (k, z) in enumerate(zgrid)
        expected[:, :, k] .= B' * ((z * I(2) - H) \ B)
    end
    @test grid isa ResolventGridResult
    @test grid.values ≈ expected atol=1e-10
    @test grid.source_norms == result.source_norms
    @test_throws ResolventPreflightError evaluate_resolvent(result,
                                                            ComplexF64[NaN + 0im])
    @test_throws ResolventPreflightError evaluate_resolvent(result, zgrid;
                                                            broadening=0.1)
    @test_throws ResolventPreflightError evaluate_resolvent(result, zgrid;
                                                            sign=:bad)
    @test_throws ResolventPreflightError evaluate_resolvent(
        result, ComplexF64[2.0 + 0.1im, 1.0 + 0.2im])
    @test_throws ResolventPreflightError evaluate_resolvent(
        result, ComplexF64[1.0 + 0.1im, 1.0 + 0.1im])
end

@testset "G6 source rank revelation, exact zeros, and deflation" begin
    H = ComplexF64[1 0; 0 3]
    A = G3Oracle.DenseHermitianMap(H; key=:g6_rank)
    dependent = ComplexF64[1 1; 0 0]
    result = resolve(A, dependent;
                     policy=ResolventPolicy(max_iterations=8,
                                            max_matvecs=32,
                                            max_bytes=10^6))
    @test result isa ResolventSuccess
    @test result.source_rank == 1
    @test result.source_norms ≈ [1.0, 1.0]
    @test all(abs(pole.residue[1, 1] - pole.residue[1, 2]) ≤ 1e-10 &&
              abs(pole.residue[2, 2] - pole.residue[1, 1]) ≤ 1e-10
              for pole in result.poles)

    zero_column = ComplexF64[1 0; 0 0]
    zero_result = resolve(A, zero_column;
                          policy=ResolventPolicy(max_iterations=8,
                                                 max_matvecs=32,
                                                 max_bytes=10^6))
    @test zero_result isa ResolventSuccess
    @test zero_result.source_norms == [1.0, 0.0]
    @test all(abs(pole.residue[2, 2]) ≤ 1e-10 for pole in zero_result.poles)

    # A scalar eigenspace has an exact Krylov breakdown/deflation after one
    # source action and must remain a typed successful result.
    scalar = G3Oracle.DenseHermitianMap(ComplexF64[2 0; 0 2]; key=:g6_scalar)
    scalar_result = resolve(scalar, reshape(ComplexF64[1; 0], :, 1);
                            policy=ResolventPolicy(max_iterations=8,
                                                   max_matvecs=32,
                                                   max_bytes=10^6))
    @test scalar_result isa ResolventSuccess
    @test scalar_result.status == :deflated
    @test scalar_result.source_rank == 1
    @test scalar_result.poles[1].energy ≈ 2.0
end

@testset "G6 resolvent typed budgets, nonfinite maps, and validation" begin
    H = ComplexF64[1 0; 0 3]
    B = ComplexF64[1 0; 0 1]
    bytes_map = G3Oracle.DenseHermitianMap(H; key=:g6_bytes)
    tiny = resolve(bytes_map, B;
                   policy=ResolventPolicy(max_iterations=8,
                                          max_matvecs=32, max_bytes=1))
    @test tiny isa ResolventTermination
    @test tiny.reason == :memory_budget
    @test tiny.matvecs == 0
    @test tiny.source_norms ≈ [1.0, 1.0]
    @test tiny.diagnostics.primary_reason == :memory_budget

    calls = Ref(0)
    budget_map = G3Oracle.DenseHermitianMap(H; key=:g6_matvec,
                                            action_calls=calls)
    limited = resolve(budget_map, B;
                      policy=ResolventPolicy(max_iterations=8,
                                             max_matvecs=1,
                                             max_bytes=10^6))
    @test limited isa ResolventTermination
    @test limited.reason == :matvec_budget
    @test limited.matvecs <= 1
    @test limited.diagnostics.primary_reason == :matvec_budget

    bad_map = G3Oracle.DenseHermitianMap(H; key=:g6_bad, finite=false)
    @test_throws ResolventPreflightError resolve(bad_map, B;
                                                 policy=ResolventPolicy())
    nonfinite = resolve(
        G3Oracle.DenseHermitianMap(H; key=:g6_nan, nonfinite_action=true), B;
        policy=ResolventPolicy(max_iterations=8, max_matvecs=32,
                               max_bytes=10^6))
    @test nonfinite isa ResolventTermination
    @test nonfinite.reason == :nonfinite
    @test :nonfinite in nonfinite.diagnostics.reached_limits
    simultaneous = resolve(
        G3Oracle.DenseHermitianMap(H; key=:g6_nan_all_limits,
                                   nonfinite_action=true), B;
        policy=ResolventPolicy(max_iterations=1, max_matvecs=2,
                               max_bytes=10^6))
    @test simultaneous isa ResolventTermination
    @test simultaneous.reason == :nonfinite
    @test all(limit -> limit in simultaneous.diagnostics.reached_limits,
              (:nonfinite, :matvec_budget, :iteration_budget))
    @test simultaneous.diagnostics.primary_reason == :nonfinite
    @test_throws ResolventPreflightError resolve(budget_map, B;
                                                 source_norms=[1.0])
    @test_throws ResolventPreflightError resolve(budget_map,
                                                 ComplexF64[1 NaN; 0 1];
                                                 policy=ResolventPolicy())
    @test_throws ResolventPreflightError resolve(budget_map, B;
                                                 policy=ResolventPolicy(),
                                                 broadening=0.2)

    zero = resolve(budget_map, zeros(ComplexF64, 2, 1);
                   policy=ResolventPolicy(max_iterations=8,
                                          max_matvecs=32, max_bytes=10^6))
    @test zero isa ResolventTermination
    @test zero.reason == :zero_source
    @test zero.source_norms == [0.0]
    @test zero.matvecs == 0

    iterative_map = G3Oracle.DenseHermitianMap(ComplexF64[1 0 0; 0 2 0; 0 0 3];
                                               key=:g6_iter)
    iterative_source = ComplexF64[1, 1, 1] / sqrt(3)
    limited_iterations = resolve(iterative_map, reshape(iterative_source, :, 1);
                                 policy=ResolventPolicy(max_iterations=1,
                                                        max_matvecs=32,
                                                        max_bytes=10^6))
    @test limited_iterations isa ResolventTermination
    @test limited_iterations.reason == :iteration_budget
    @test limited_iterations.diagnostics.primary_reason == :iteration_budget

    @test_throws ResolventPreflightError evaluate_resolvent(
        resolve(budget_map, B; policy=ResolventPolicy(max_iterations=8,
                                                      max_matvecs=32,
                                                      max_bytes=10^6)),
        ComplexF64[1.0 + 0im])
    @test_throws ArgumentError ResolventPole(1.0, ComplexF64[0 1; 0 0])
    @test_throws ArgumentError ResolventPole(1.0, ComplexF64[1 0; 0 -1])
end

@testset "G6 resolvent rejects incomplete map capabilities before action" begin
    H = ComplexF64[1 0; 0 3]
    B = ComplexF64[1 0; 0 1]
    for capability in (:operator_identity, :diagonal, :action_workspace,
                       :workspace_bytes, :block_mul)
        action_calls = Ref(0)
        workspace_calls = Ref(0)
        maxwidth = Ref(0)
        dense = G3Oracle.DenseHermitianMap(H; key=Symbol(:g6_cap_, capability),
                                           action_calls, workspace_calls,
                                           workspace_maxwidth=maxwidth)
        map = G6CapabilityMap(dense, capability)
        outcome = try
            resolve(map, B; policy=ResolventPolicy(max_iterations=4,
                                                   max_matvecs=8,
                                                   max_bytes=10^6))
        catch exception
            exception
        end
        @test outcome isa ResolventPreflightError
        @test outcome.reason == :unsupported_capability
        @test action_calls[] == 0
    end

    # A protocol implementation that returns a malformed diagonal must be
    # rejected as a typed preflight error rather than allowing NaNs or a raw
    # assignment error to escape.
    for capability in (:bad_diagonal, :bad_diagonal_shape, :throwing_diagonal)
        dense = G3Oracle.DenseHermitianMap(H; key=Symbol(:g6_bad_diag_, capability))
        outcome = try
            resolve(G6CapabilityMap(dense, capability), B;
                    policy=ResolventPolicy(max_iterations=4,
                                           max_matvecs=8, max_bytes=10^6))
        catch exception
            exception
        end
        @test outcome isa ResolventPreflightError
        @test outcome.reason in (:nonfinite, :dimension, :unsupported_capability)
    end
end

@testset "G6 budget terminations report the Krylov truncation they completed" begin
    # k block Lanczos steps reproduce the source moments B' H^m B exactly for
    # m <= 2k - 1; that identity checks the reported poles against the dense
    # matrix without repeating the recurrence.
    rng = Xoshiro(20261203)
    n, steps = 48, 6
    raw = randn(rng, ComplexF64, n, n)
    H = Matrix(Hermitian(raw + raw')) / (4 * sqrt(n))
    for B in (randn(rng, ComplexF64, n, 1), randn(rng, ComplexF64, n, 2))
        ws_calls = Ref(0)
        A = G3Oracle.DenseHermitianMap(H; key=Symbol(:g6_budget_, size(B, 2)), workspace_calls=ws_calls)
        result = resolve(A, B; policy=ResolventPolicy(max_iterations=steps, max_matvecs=10^4,
                                                      max_bytes=10^8))
        @test result isa ResolventTermination
        @test result.reason == :iteration_budget
        @test result.diagnostics.primary_reason == :iteration_budget
        @test result.diagnostics.pole_source == :truncated_krylov
        @test result.iterations == steps
        @test result.matvecs == steps * size(B, 2)
        @test size(result.tridiagonal) == (steps * size(B, 2), steps * size(B, 2))
        @test length(result.poles) == steps * size(B, 2)
        @test result.tridiagonal ≈ result.tridiagonal'
        # The frontier block is part of the basis; the first `steps` blocks carry the Lanczos matrix.
        Q = result.basis
        @test size(Q, 2) == (steps + 1) * size(B, 2)
        @test norm(Q' * Q - I) <= 1e-10
        Qk = Q[:, 1:size(result.tridiagonal, 1)]
        @test Qk' * H * Qk ≈ result.tridiagonal atol=1e-10
        for m in 0:(2 * steps - 1)
            moment = sum(pole.residue * pole.energy^m for pole in result.poles)
            @test moment ≈ B' * H^m * B atol=1e-10
        end
        zgrid = ComplexF64[-0.3 + 0.2im, 0.1 + 0.4im]
        grid = evaluate_resolvent(result, zgrid)
        @test grid.status == :iteration_budget
        @test grid.values[:, :, 2] ≈ sum(pole.residue / (zgrid[2] - pole.energy) for pole in result.poles)
        # One workspace serves the whole run.
        @test ws_calls[] == 1
    end

    # The matvec budget stops at the same kind of truncation.
    A = G3Oracle.DenseHermitianMap(H; key=:g6_budget_matvec)
    b = randn(rng, ComplexF64, n, 1)
    limited = resolve(A, b; policy=ResolventPolicy(max_iterations=100, max_matvecs=9, max_bytes=10^8))
    @test limited isa ResolventTermination
    @test limited.reason == :matvec_budget
    @test limited.diagnostics.pole_source == :truncated_krylov
    @test length(limited.poles) == limited.iterations
    @test sum(real(pole.residue[1, 1]) for pole in limited.poles) ≈ real(dot(b, b))

    # Stopped before the first action there is nothing to report.
    starved = resolve(A, b; policy=ResolventPolicy(max_iterations=100, max_matvecs=1, max_bytes=10^8))
    @test starved isa ResolventTermination
    @test isempty(starved.poles) || length(starved.poles) == starved.iterations
end

@testset "G6 deflation is judged against the norm of the operator action" begin
    # e1 is invariant up to a coupling of 1e-6 on a scale of 1e6.  Relative to
    # the action that residual is 1e-12, below the rank-reveal tolerance, so
    # the Krylov space is closed after one step.
    H = ComplexF64[1e6 0 1e-6; 0 2e6 0; 1e-6 0 3e6]
    A = G3Oracle.DenseHermitianMap(H; key=:g6_relative_deflation)
    result = resolve(A, reshape(ComplexF64[1, 0, 0], :, 1);
                     policy=ResolventPolicy(max_iterations=8, max_matvecs=64, max_bytes=10^6))
    @test result isa ResolventSuccess
    @test result.status == :deflated
    @test length(result.poles) == 1
    @test result.poles[1].energy ≈ 1e6

    # The same coupling on a unit scale is far above the tolerance and is resolved.
    unit = G3Oracle.DenseHermitianMap(ComplexF64[1 0 1e-6; 0 2 0; 1e-6 0 3]; key=:g6_unit_scale)
    resolved = resolve(unit, reshape(ComplexF64[1, 0, 0], :, 1);
                       policy=ResolventPolicy(max_iterations=8, max_matvecs=64, max_bytes=10^6))
    @test resolved isa ResolventSuccess
    @test length(resolved.poles) == 2
end
