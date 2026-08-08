module GraftCIOperators
using LinearAlgebra
using Base.Threads
using GraftCIBasis
include("terms.jl")
include("compiler.jl")
include("partition.jl")
export Create, Annihilate, NormalizedFermionMonomial, normalize_monomials,
    CompiledHamiltonian, compile_hamiltonian, ActionPolicy, SerialRows,
    ThreadedRows, StaticContiguousRows, CanonicalKernelOrder, mul!, diagonal!,
    hermiticity_certificate, action_workspace, OperatorRoutingClass,
    DisabledLocalPartition, ExactLocalConnectivity, DiagnosticThresholdConnectivity,
    LocalHilbertPartitionReport
end
