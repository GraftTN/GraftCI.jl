struct SerialRows end
struct ThreadedRows end
struct StaticContiguousRows end
struct CanonicalKernelOrder end
struct ActionPolicy{E,R,T,P}
    execution_mode::E
    thread_count::Int
    row_partition::R
    term_order::T
    reproducibility::P
    function ActionPolicy(mode=SerialRows(), threads::Integer=1,
                          partition=StaticContiguousRows(), order=CanonicalKernelOrder(),
                          reproducibility=:bitwise)
        mode isa Union{SerialRows,ThreadedRows} || throw(ArgumentError("unsupported execution mode"))
        partition isa StaticContiguousRows || throw(ArgumentError("unsupported row partition"))
        order isa CanonicalKernelOrder || throw(ArgumentError("unsupported term order"))
        Symbol(reproducibility) === :bitwise || throw(ArgumentError("unsupported reproducibility contract"))
        threads > 0 || throw(ArgumentError("thread_count must be positive"))
        threads <= Base.Threads.nthreads() || throw(ArgumentError("thread_count exceeds live Julia thread pool"))
        new{typeof(mode),typeof(partition),typeof(order),Symbol}(mode, Int(threads), partition, order, :bitwise)
    end
end
mutable struct ActionWorkspace{T}
    scratch::Vector{T}
    policy::ActionPolicy
    operator::Any
    owner::Union{Nothing,Task}
    gate::ReentrantLock
end
struct CompiledHamiltonian{T,S}
    terms::Vector{NormalizedFermionMonomial{T}}
    space::S
    incoming::Vector{Vector{Tuple{Int,T}}}
end
Base.size(A::CompiledHamiltonian) = (length(A.incoming), length(A.incoming))
Base.size(A::CompiledHamiltonian, d::Integer) = size(A)[d]

"""Matrix-free projected one-particle transition between adjacent spaces."""
struct CompiledTransition{T,S,D}
    factors::Tuple
    source::S
    destination::D
    incoming::Vector{Vector{Tuple{Int,T}}}
end

Base.size(A::CompiledTransition) = (length(A.destination), length(A.source))
Base.size(A::CompiledTransition, d::Integer) = size(A)[d]
Base.eltype(::CompiledTransition{T}) where {T} = T

"""Allocate a reusable destination-owned workspace for a cross-sector action."""
function action_workspace(A::CompiledTransition{T}, block_columns::Integer=1;
                          policy=ActionPolicy()) where {T}
    block_columns > 0 || throw(ArgumentError("block_columns must be positive"))
    capacity = big(size(A, 1)) * big(block_columns)
    capacity <= typemax(Int) || throw(OverflowError("transition workspace capacity exceeds Int"))
    ActionWorkspace(zeros(T, Int(capacity)), policy, A, nothing, ReentrantLock())
end

function compile_transition(source::ConfigSpace, destination::ConfigSpace,
                            factors::Tuple)
    all(factor -> factor isa Union{Create,Annihilate}, factors) ||
        throw(ArgumentError("transition factors must be fermion create/annihilate operators"))
    nbits = source.n_impurity + source.n_bath
    destination.n_impurity + destination.n_bath == nbits ||
        throw(ArgumentError("adjacent transition spaces must share global mode order"))
    all(1 <= factor.index <= nbits for factor in factors) ||
        throw(ArgumentError("transition factor index outside global mode order"))
    delta = sum(factor isa Create ? 1 : -1 for factor in factors)
    delta == destination.target_charge - source.target_charge ||
        throw(ArgumentError("transition factors do not connect the requested charge sectors"))
    source.n_impurity == destination.n_impurity && source.n_bath == destination.n_bath &&
        source.reference == destination.reference ||
        throw(ArgumentError("transition spaces must share bath reference and global orbital order"))
    rows = [Dict{Int,Float64}() for _ in 1:length(destination)]
    for (j, state) in enumerate(source.states)
        output = _apply_term(configuration_bitpattern(state), factors)
        output === nothing && continue
        destination_state = configuration_from_bits(output[1], nbits)
        i = GraftCIBasis.rank(destination, destination_state)
        i == 0 && continue
        rows[i][j] = get(rows[i], j, 0.0) + output[2]
    end
    incoming = [Tuple{Int,Float64}[(j, coefficient) for (j, coefficient) in sort(collect(row), by=first)
                                    if coefficient != 0] for row in rows]
    CompiledTransition{Float64,typeof(source),typeof(destination)}(factors, source,
                                                                    destination, incoming)
end

function LinearAlgebra.mul!(y::AbstractVector, A::CompiledTransition,
                            x::AbstractVector, α::Number=1, β::Number=0,
                            workspace=nothing)
    length(y) == size(A, 1) && length(x) == size(A, 2) || throw(DimensionMismatch("transition vector shape"))
    Base.mightalias(y, x) && throw(ArgumentError("transition source and destination vectors overlap"))
    isfinite(real(α)) && isfinite(imag(complex(α))) &&
        isfinite(real(β)) && isfinite(imag(complex(β))) ||
        throw(ArgumentError("transition alpha and beta must be finite"))
    if workspace isa ActionWorkspace
        workspace.operator === A || throw(ArgumentError("action workspace belongs to a different transition"))
        Base.trylock(workspace.gate) || throw(ArgumentError("action workspace is busy"))
        workspace.owner === nothing || (Base.unlock(workspace.gate); throw(ArgumentError("action workspace is busy")))
        workspace.owner = current_task()
    elseif workspace !== nothing
        throw(ArgumentError("workspace must be nothing or ActionWorkspace"))
    end
    try
      policy = workspace isa ActionWorkspace ? workspace.policy : ActionPolicy()
      if policy.execution_mode isa ThreadedRows && policy.thread_count > 1
        n = length(y); futures = Task[]
        for tid in 1:policy.thread_count
            lo = fld((tid - 1) * n, policy.thread_count) + 1
            hi = fld(tid * n, policy.thread_count); lo > hi && continue
            push!(futures, Base.Threads.@spawn begin
                for i in lo:hi
                    value = sum(coefficient * x[j] for (j, coefficient) in A.incoming[i]; init=zero(eltype(y)))
                    y[i] = iszero(β) ? α * value : α * value + β * y[i]
                end
            end)
        end
        foreach(wait, futures)
      else
        for i in eachindex(y)
            value = sum(coefficient * x[j] for (j, coefficient) in A.incoming[i]; init=zero(eltype(y)))
            y[i] = iszero(β) ? α * value : α * value + β * y[i]
        end
      end
    finally
      if workspace isa ActionWorkspace
        workspace.owner = nothing
        Base.unlock(workspace.gate)
      end
    end
    y
end

function LinearAlgebra.mul!(Y::AbstractMatrix, A::CompiledTransition,
                            X::AbstractMatrix, α::Number=1, β::Number=0,
                            workspace=nothing)
    size(Y) == (size(A, 1), size(X, 2)) && size(X, 1) == size(A, 2) ||
        throw(DimensionMismatch("transition block shape"))
    Base.mightalias(Y, X) && throw(ArgumentError("transition source and destination blocks overlap"))
    if workspace isa ActionWorkspace
        workspace.operator === A || throw(ArgumentError("action workspace belongs to a different transition"))
        size(workspace.scratch, 1) >= size(A, 1) * size(X, 2) ||
            throw(DimensionMismatch("transition workspace has insufficient block capacity"))
    elseif workspace !== nothing
        throw(ArgumentError("workspace must be nothing or ActionWorkspace"))
    end
    for column in axes(X, 2)
        LinearAlgebra.mul!(view(Y, :, column), A, view(X, :, column), α, β, workspace)
    end
    Y
end

transition_workspace_bytes(A::CompiledTransition, columns::Integer=1) = begin
    columns > 0 || throw(ArgumentError("transition workspace columns must be positive"))
    BigInt(sizeof(ComplexF64)) * BigInt(size(A, 1)) * BigInt(columns)
end
transition_identity(A::CompiledTransition) =
    (source=GraftCIBasis.config_identity(A.source), destination=GraftCIBasis.config_identity(A.destination),
     factors=A.factors, version=:projected_transition_v1)

function transition_source_norms(A::CompiledTransition, X::AbstractMatrix)
    size(X, 1) == size(A, 2) || throw(DimensionMismatch("transition source block shape"))
    norms = Float64[]
    for j in axes(X, 2)
        y = zeros(ComplexF64, size(A, 1))
        LinearAlgebra.mul!(y, A, view(X, :, j))
        push!(norms, norm(y))
    end
    norms
end
function action_workspace(A::CompiledHamiltonian{T}, block_columns::Integer=1; policy=ActionPolicy()) where {T}
    block_columns > 0 || throw(ArgumentError("block_columns must be positive"))
    capacity_big = big(length(A.incoming)) * big(block_columns)
    capacity_big <= typemax(Int) || throw(OverflowError("workspace capacity exceeds Int"))
    capacity = Int(capacity_big)
    ActionWorkspace(zeros(T, capacity), policy, A, nothing, ReentrantLock())
end
function compile_hamiltonian(space::ConfigSpace, terms::AbstractVector{<:NormalizedFermionMonomial})
    ms = normalize_monomials(terms)
    for m in ms
        all(f -> 1 <= f.index <= space.n_bath + space.n_impurity, m.factors) || throw(ArgumentError("operator mode outside configuration space"))
    end
    T = isempty(ms) ? Float64 : typeof(ms[1].coefficient)
    rows = [Dict{Int,T}() for _ in 1:length(space)]
    for (j, source) in enumerate(space.states)
        sbits = configuration_bitpattern(source)
        for m in ms
            out = _apply_term(sbits, m.factors)
            out === nothing && continue
            dest = configuration_from_bits(out[1], length(source))
            i = GraftCIBasis.rank(space, dest); i == 0 && continue
            rows[i][j] = get(rows[i], j, zero(T)) + m.coefficient * out[2]
        end
    end
    incoming = [Tuple{Int,T}[(j, c) for (j, c) in sort(collect(row), by=first) if c != 0] for row in rows]
    CompiledHamiltonian(ms, space, incoming)
end
function _apply_term(bits::BigInt, factors::Tuple)
    state = bits; phase = 1.0
    for f in factors
        b = big(1) << (f.index - 1); parity = isodd(count_ones(state & (b - 1))) ? -1.0 : 1.0; phase *= parity
        if f isa Create
            state & b != 0 && return nothing; state |= b
        else
            state & b == 0 && return nothing; state &= ~b
        end
    end
    state, phase
end
function _gather!(y::AbstractVector, A::CompiledHamiltonian, x::AbstractVector, α::Number, β::Number, policy::ActionPolicy)
    rows = eachindex(y)
    if policy.execution_mode isa ThreadedRows && policy.thread_count > 1
        futures = Task[]; n = length(y); threads = policy.thread_count
        for tid in 1:threads
            lo = fld((tid - 1) * n, threads) + 1; hi = fld(tid * n, threads)
            lo > hi && continue
            push!(futures, Base.Threads.@spawn begin
                for i in lo:hi
                    value = zero(eltype(y)); for (j, coefficient) in A.incoming[i]; value += coefficient * x[j]; end
                    y[i] = iszero(β) ? α * value : α * value + β * y[i]
                end
            end)
        end
        foreach(wait, futures)
    elseif policy.execution_mode isa ThreadedRows
        for i in rows
            value = zero(eltype(y)); for (j, coefficient) in A.incoming[i]; value += coefficient * x[j]; end
            y[i] = iszero(β) ? α * value : α * value + β * y[i]
        end
    else
        for i in rows
            value = zero(eltype(y)); for (j, coefficient) in A.incoming[i]; value += coefficient * x[j]; end
                    y[i] = iszero(β) ? α * value : α * value + β * y[i]
        end
    end
    y
end
function LinearAlgebra.mul!(y::AbstractVector, A::CompiledHamiltonian, x::AbstractVector, α::Number=1, β::Number=0, workspace=nothing)
    isfinite(real(α)) && isfinite(imag(complex(α))) && isfinite(real(β)) && isfinite(imag(complex(β))) || throw(ArgumentError("alpha and beta must be finite"))
    length(y) == length(A.incoming) && length(x) == length(A.incoming) || throw(DimensionMismatch())
    Base.mightalias(y, x) && throw(ArgumentError("x and y overlap"))
    (workspace === nothing || workspace isa ActionWorkspace) || throw(ArgumentError("workspace must be nothing or ActionWorkspace"))
    if workspace isa ActionWorkspace
        workspace.operator === A || throw(ArgumentError("action workspace belongs to a different operator"))
        Base.trylock(workspace.gate) || throw(ArgumentError("action workspace is busy"))
        owner = current_task()
        try
            workspace.owner === nothing || throw(ArgumentError("action workspace is busy"))
            workspace.owner = owner
            _gather!(y, A, x, α, β, workspace.policy)
        finally
            workspace.owner = nothing
            Base.unlock(workspace.gate)
        end
    else
        _gather!(y, A, x, α, β, ActionPolicy())
    end
end
function diagonal!(d::AbstractVector, A::CompiledHamiltonian, workspace=nothing)
    length(d) == length(A.incoming) || throw(DimensionMismatch())
    for i in eachindex(d)
        d[i] = real(sum(c for (j, c) in A.incoming[i] if j == i; init=zero(eltype(d))))
    end
    d
end
function hermiticity_certificate(A::CompiledHamiltonian)
    keys = Dict{Tuple,Number}()
    for m in A.terms
        structural = _canonical_structural(m.factors); structural === nothing && return false
        factors, sign = structural; keys[factors] = get(keys, factors, zero(m.coefficient)) + sign * m.coefficient
    end
    for (factors, coefficient) in keys
        adj = Tuple((f isa Create ? Annihilate(f.index) : Create(f.index)) for f in reverse(factors))
        structural = _canonical_structural(adj); structural === nothing && return false
        adj_factors, sign = structural
        get(keys, adj_factors, nothing) == sign * conj(coefficient) || return false
    end
    true
end

function one_body_terms(matrix::AbstractMatrix{<:Number}; offset::Integer=0)
    all(isfinite, real.(matrix)) && all(isfinite, imag.(complex.(matrix))) || throw(ArgumentError("one-body matrix must be finite"))
    out = NormalizedFermionMonomial[]
    for a in axes(matrix, 1), b in axes(matrix, 2)
        c = matrix[a,b]; c == 0 && continue
        push!(out, NormalizedFermionMonomial(c, (Annihilate(Int(b)+offset), Create(Int(a)+offset))))
    end
    out
end
function density_density_terms(U::AbstractMatrix{<:Real}; offset::Integer=0)
    size(U,1) == size(U,2) || throw(DimensionMismatch("density matrix must be square"))
    all(isfinite, U) || throw(ArgumentError("density matrix must be finite"))
    all(U[a,b] == U[b,a] for a in axes(U,1), b in axes(U,2)) || throw(ArgumentError("density matrix must be exactly symmetric"))
    out = NormalizedFermionMonomial[]; n = size(U,1)
    for a in 1:n
        U[a,a] != 0 && push!(out, NormalizedFermionMonomial(U[a,a], (Annihilate(a+offset), Create(a+offset))))
        for b in a+1:n
            U[a,b] != 0 && push!(out, NormalizedFermionMonomial(U[a,b], (Annihilate(b+offset), Create(b+offset), Annihilate(a+offset), Create(a+offset))))
        end
    end
    out
end
function kanamori_terms(U::Real, Uprime::Real, J::Real, pairs::AbstractVector{<:Tuple}; offset::Integer=0, spin_flip::Bool=true, pair_hopping::Bool=true)
    all(isfinite, (U, Uprime, J)) && min(U,Uprime,J) >= 0 || throw(ArgumentError("Kanamori parameters invalid"))
    out = NormalizedFermionMonomial[]
    for (up, down) in pairs
        push!(out, NormalizedFermionMonomial(U, (Annihilate(down+offset), Create(down+offset), Annihilate(up+offset), Create(up+offset))))
    end
    for i in 1:length(pairs)-1, j in i+1:length(pairs)
        up, down = pairs[i]; up2, down2 = pairs[j]
        for (a,b,c) in ((up,up2,Uprime-J),(down,down2,Uprime-J),(up,down2,Uprime),(down,up2,Uprime))
            push!(out, NormalizedFermionMonomial(c, (Annihilate(b+offset), Create(b+offset), Annihilate(a+offset), Create(a+offset))))
        end
        if spin_flip
            push!(out, NormalizedFermionMonomial(-J, (Annihilate(up2+offset), Create(down2+offset), Annihilate(down+offset), Create(up+offset))))
            push!(out, NormalizedFermionMonomial(-J, (Annihilate(up+offset), Create(down+offset), Annihilate(down2+offset), Create(up2+offset))))
        end
        if pair_hopping
            push!(out, NormalizedFermionMonomial(J, (Annihilate(up2+offset), Annihilate(down2+offset), Create(down+offset), Create(up+offset))))
            push!(out, NormalizedFermionMonomial(J, (Annihilate(up+offset), Annihilate(down+offset), Create(down2+offset), Create(up2+offset))))
        end
    end
    out
end
function coulomb_terms(U::AbstractArray{<:Number,4}, convention::AbstractCoulombConvention; offset::Integer=0)
    all(isfinite, real.(U)) && all(isfinite, imag.(complex.(U))) || throw(ArgumentError("Coulomb tensor must be finite"))
    for a in axes(U,1), b in axes(U,2), c in axes(U,3), d in axes(U,4)
        U[a,b,c,d] == conj(U[c,d,a,b]) || throw(ArgumentError("Coulomb tensor violates exact adjoint pairing"))
        if convention isa AntisymmetrizedVertex
            U[a,b,c,d] == -U[b,a,c,d] || throw(ArgumentError("antisymmetrized tensor creation indices are not exact"))
            U[a,b,c,d] == -U[a,b,d,c] || throw(ArgumentError("antisymmetrized tensor annihilation indices are not exact"))
        end
    end
    pref = convention isa BareCoulombTensor ? 0.5 : convention isa AntisymmetrizedVertex ? 0.25 : throw(ArgumentError("unknown Coulomb convention"))
    scalar_type = eltype(U) <: Complex ? ComplexF64 : Float64
    sums = Dict{Tuple,scalar_type}()
    for a in axes(U,1), b in axes(U,2), c in axes(U,3), d in axes(U,4)
        U[a,b,c,d] == 0 && continue
        raw = (Annihilate(c+offset), Annihilate(d+offset), Create(b+offset), Create(a+offset))
        structural = _canonical_structural(raw); structural === nothing && continue
        key, sign = structural
        sums[key] = get(sums, key, zero(scalar_type)) + scalar_type(sign * pref * U[a,b,c,d])
    end
    # Pair canonical orientations deterministically and assign the partner
    # coefficient from the exact conjugate of one orientation.  This avoids
    # order-dependent roundoff while never repairing an invalid input tensor.
    for key in collect(keys(sums))
        adj = Tuple((f isa Create ? Annihilate(f.index) : Create(f.index)) for f in reverse(key))
        structural = _canonical_structural(adj); structural === nothing && throw(ArgumentError("Coulomb adjoint requires unsupported CAR expansion"))
        adjkey, sign = structural
        if adjkey == key
            sums[key] == conj(sums[key]) || throw(ArgumentError("self-adjoint Coulomb canonical coefficient is not exactly real"))
        elseif string(key) < string(adjkey)
            sums[adjkey] = sign * conj(sums[key])
        end
    end
    out = NormalizedFermionMonomial[]
    for key in sort(collect(keys(sums)), by=string)
        c = sums[key]; c == 0 && continue
        lowered = NormalizedFermionMonomial(c, key)
        canonical = _normal_form(lowered)
        canonical !== nothing && canonical.factors == key && canonical.coefficient == c || throw(AssertionError("Coulomb lowering emitted a noncanonical monomial"))
        push!(out, lowered)
    end
    out
end
