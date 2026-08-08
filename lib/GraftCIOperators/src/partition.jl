struct DisabledLocalPartition end
struct ExactLocalConnectivity
    max_local_fock_dim::Int
    function ExactLocalConnectivity(max_local_fock_dim::Integer)
        max_local_fock_dim > 0 || throw(ArgumentError("max_local_fock_dim must be positive"))
        new(Int(max_local_fock_dim))
    end
end
struct DiagnosticThresholdConnectivity
    atol::Float64
    rtol::Float64
    function DiagnosticThresholdConnectivity(atol::Real, rtol::Real)
        a, r = Float64(atol), Float64(rtol); a >= 0 && r >= 0 && isfinite(a) && isfinite(r) || throw(ArgumentError("invalid tolerances")); new(a, r)
    end
end
struct LocalHilbertPartitionReport
    hamiltonian_components::Vector{Vector{Int}}
    routing_blocks::Vector{Vector{Int}}
    execution_eligible::Bool
    named_quantum_numbers::Nothing
    physical_sector::Bool
end
struct OperatorRoutingClass
    signature::Tuple
end
