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
struct OperatorRoutingClass
    signature::Tuple
end
struct LocalHilbertPartitionReport
    hamiltonian_components::Vector{Vector{Int}}
    routing_blocks::Vector{Vector{Int}}
    execution_eligible::Bool
    named_quantum_numbers::Nothing
    physical_sector::Bool
    hamiltonian_adjacency::Vector{Tuple{Int,Int,ComplexF64}}
    merge_witness::Vector{Tuple{Int,Int,Symbol}}
    diagnostic_edges::Vector{NamedTuple}
    routing_tables::Dict{Tuple{Symbol,Int},Dict{Int,Int}}
    routing_classes::Vector{OperatorRoutingClass}
end

function local_partition_report(terms::AbstractVector{<:NormalizedFermionMonomial}, n_modes::Integer,
                                policy::Union{DisabledLocalPartition,ExactLocalConnectivity,DiagnosticThresholdConnectivity})
    n = Int(n_modes); n >= 0 || throw(ArgumentError("n_modes must be nonnegative"))
    terms = normalize_monomials(terms)
    all(all(1 <= f.index <= n for f in m.factors) for m in terms) || throw(ArgumentError("operator mode outside local partition"))
    policy isa DisabledLocalPartition && return LocalHilbertPartitionReport(Vector{Vector{Int}}(), Vector{Vector{Int}}(), false, nothing, false, Tuple{Int,Int,ComplexF64}[], Tuple{Int,Int,Symbol}[], NamedTuple[], Dict{Tuple{Symbol,Int},Dict{Int,Int}}(), OperatorRoutingClass[])
    # Prove the exponent is representable before constructing a BigInt or any
    # local state/edge storage.  The public policy budget is an Int, so the
    # representable local Fock dimension must also fit Int.
    n <= 8 * sizeof(Int) - 2 || throw(OverflowError("local Fock dimension exceeds Int"))
    dim_int = Int(1) << n
    policy isa ExactLocalConnectivity && (dim_int <= policy.max_local_fock_dim || throw(OverflowError("local Fock dimension exceeds budget")))
    parent = collect(0:dim_int-1)
    findroot(x) = begin
        while parent[x+1] != x
            parent[x+1] = parent[parent[x+1]+1]; x = parent[x+1]
        end
        x
    end
    union!(a,b) = begin ra, rb = findroot(a), findroot(b); ra == rb || (parent[rb+1] = ra); nothing end
    edges = Dict{Tuple{Int,Int},ComplexF64}()
    for source in 0:dim_int-1
        for term in terms
            result = _apply_term(BigInt(source), term.factors); result === nothing && continue
            dest, amplitude = result; amplitude == 0 && continue
            edges[(source, Int(dest))] = get(edges, (source, Int(dest)), 0.0 + 0im) + ComplexF64(term.coefficient) * amplitude
        end
    end
    adjacency = Tuple{Int,Int,ComplexF64}[(s, d, edges[(s, d)]) for (s, d) in sort(collect(keys(edges))) if edges[(s, d)] != 0]
    diagnostic = NamedTuple[]
    for (s, d, c) in adjacency
        keep = true
        if policy isa DiagnosticThresholdConnectivity
            reverse = get(edges, (d, s), 0.0 + 0im)
            scale = policy.atol + policy.rtol * max(1.0, abs(c), abs(reverse))
            keep = max(abs(c), abs(reverse)) >= scale
            !keep && push!(diagnostic, (source=s + 1, destination=d + 1, coefficient=c, threshold=scale, removed=true))
            keep && max(abs(c), abs(reverse)) < 2scale && push!(diagnostic, (source=s + 1, destination=d + 1, coefficient=c, threshold=scale, removed=false))
        end
        keep && union!(s, d)
    end
    groups = Dict{Int,Vector{Int}}()
    for x in 0:dim_int-1
        push!(get!(groups, findroot(x), Int[]), x + 1)
    end
    components = sort!(collect(values(groups)), by=first)
    routing_parent = collect(0:dim_int-1)
    merge_witness = Tuple{Int,Int,Symbol}[]
    function rfind(x)
        while routing_parent[x+1] != x
            routing_parent[x+1] = routing_parent[routing_parent[x+1]+1]; x = routing_parent[x+1]
        end
        x
    end
    runion(a,b; witness::Bool=true) = begin
        ra, rb = rfind(a), rfind(b)
        if ra != rb
            routing_parent[rb+1] = ra
            witness && push!(merge_witness, (ra + 1, rb + 1, :zigzag))
            true
        else
            false
        end
    end
    for component in components
        for state in component[2:end]
            runion(component[1] - 1, state - 1; witness=false)
        end
    end
    # TRIQS-style zig-zag closure over the exact Phase-I components.  Each
    # pass freezes the current roots and consumes each alternating route edge
    # at most once. No direct destination union is permitted: only the
    # fixed-anchor alternating traversal may create a Phase-II merge.
    has_fundamental = !isempty(terms)
    changed = has_fundamental
    while changed
        changed = false
        for mode in 1:n
            # Freeze roots once for this ordered mode pass. Route keys and
            # targets are never re-keyed while unions are being consumed.
            roots = [rfind(source) for source in 0:dim_int-1]
            create_edges = Dict{Int,Vector{Int}}()
            annihilate_edges = Dict{Int,Vector{Int}}()
            for source in 0:dim_int-1
                source_root = roots[source + 1]
                for (factor, target_map) in ((Create(mode), create_edges), (Annihilate(mode), annihilate_edges))
                    result = _apply_term(BigInt(source), (factor,)); result === nothing && continue
                    push!(get!(target_map, source_root, Int[]), roots[Int(result[1]) + 1])
                end
            end
            for target_map in (create_edges, annihilate_edges), (source, destinations) in target_map
                target_map[source] = sort(unique(destinations))
            end
            seeds = sort([(source, destination) for (source, destinations) in create_edges for destination in destinations])
            remaining_create = deepcopy(create_edges)
            remaining_annihilate = deepcopy(annihilate_edges)
            for (anchor_lower, anchor_upper) in seeds
                anchor_upper in get(remaining_create, anchor_lower, Int[]) || continue
                queue = Tuple{Int,Bool}[(anchor_lower, true)]
                while !isempty(queue)
                    node, up = popfirst!(queue)
                    route_map = up ? remaining_create : remaining_annihilate
                    destinations = pop!(route_map, node, Int[])
                    for destination in destinations
                        if up
                            changed |= runion(anchor_upper, destination)
                            push!(queue, (destination, false))
                        else
                            changed |= runion(anchor_lower, destination)
                            push!(queue, (destination, true))
                        end
                    end
                end
            end
        end
    end
    routing_groups = Dict{Int,Vector{Int}}()
    for x in 0:dim_int-1
        push!(get!(routing_groups, rfind(x), Int[]), x + 1)
    end
    routing = sort!(collect(values(routing_groups)), by=first)
    block_of = Dict{Int,Int}()
    for (id, block) in enumerate(routing), state in block
        block_of[state - 1] = id
    end
    routing_tables = Dict{Tuple{Symbol,Int},Dict{Int,Int}}()
    for mode in 1:n, kind in (:create, :annihilate)
        routes = Dict{Int,Int}()
        f = kind === :create ? Create(mode) : Annihilate(mode)
        for (source_id, block) in enumerate(routing)
            targets = Int[]
            for source in block
                result = _apply_term(BigInt(source - 1), (f,)); result === nothing && continue
                push!(targets, block_of[Int(result[1])])
            end
            unique_targets = unique(targets)
            routes[source_id] = isempty(unique_targets) ? 0 : (length(unique_targets) == 1 ? unique_targets[1] : -1)
        end
        routing_tables[(kind, mode)] = routes
    end
    signatures = Dict{Tuple,OperatorRoutingClass}()
    classes = OperatorRoutingClass[]
    target_dimension(target::Int) = target > 0 ? length(routing[target]) : 0
    for mode in 1:n
        signature = Tuple((routing_tables[(:annihilate, mode)][id], routing_tables[(:create, mode)][id], length(routing[id]),
                           target_dimension(routing_tables[(:annihilate, mode)][id]),
                           target_dimension(routing_tables[(:create, mode)][id])) for id in eachindex(routing))
        haskey(signatures, signature) || (signatures[signature] = OperatorRoutingClass(signature); push!(classes, signatures[signature]))
    end
    LocalHilbertPartitionReport(components, routing, policy isa ExactLocalConnectivity, nothing, false, adjacency, merge_witness, diagnostic, routing_tables, classes)
end
