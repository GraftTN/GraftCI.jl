module GraftCISubspaces
using LinearAlgebra
using Random
include("policy.jl")
include("engine.jl")
export AbstractHermitianLinearMap, SubspaceSuccess, SubspaceTermination,
    SubspaceIterationPolicy, DavidsonExpansion, BlockKrylovExpansion,
    SoftClusterLock, HardReturnedClusterLock, AllowUncertified,
    RequireIndependentStartStability, RequireCertified,
    PivotedQRWithSVDCheck, SVDRankReveal, SameRecordedEnvironment,
    InvariantSpan, ComplementRNGPolicy, Lowest, Below, CompleteManifold,
    AbstractSubspaceBackend, NativeSubspaceBackend, KrylovKitBackend, SubspaceCapabilities,
    capabilities, SubspacePreflightError, UnsupportedCapability, InvalidInitialSubspace,
    solve_subspace, hermitian_eigensolve, hermiticity_certificate,
    action_workspace, action_workspace_bytes, diagonal!, operator_identity
end
