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

abstract type AbstractCITransition end

"""Projected one-particle transition between adjacent spaces."""
struct CompiledTransition{T,S,D} <: AbstractCITransition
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
    capacity = _workspace_capacity(size(A, 1), block_columns, "transition workspace capacity exceeds Int")
    ActionWorkspace(zeros(T, capacity), policy, A, nothing, ReentrantLock())
end

"Checked `rows * block_columns` for a workspace allocation."
function _workspace_capacity(rows::Int, block_columns::Integer, message::String)
    block_columns <= typemax(Int) || throw(OverflowError(message))
    capacity, overflow = Base.Checked.mul_with_overflow(rows, Int(block_columns))
    overflow && throw(OverflowError(message))
    capacity
end

const DeterminantSpace = Union{ConfigSpace,SpinZSpace}

function compile_transition(source::DeterminantSpace, destination::DeterminantSpace,
                            factors::Tuple; threads::Integer=Base.Threads.nthreads())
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
    table = _WordTermTable{Float64}(Float64[], _WordTerm[], _WordFactor[])
    _push_word_term!(table, 1.0, factors)
    incoming = _compile_incoming(source, destination, table, _compile_threads(threads))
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
transition_identity(A::AbstractCITransition) =
    (source=GraftCIBasis.config_identity(A.source), destination=GraftCIBasis.config_identity(A.destination),
     factors=A.factors, version=:projected_transition_v1)

function transition_source_norms(A::AbstractCITransition, X::AbstractMatrix)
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
    capacity = _workspace_capacity(length(A.incoming), block_columns, "workspace capacity exceeds Int")
    ActionWorkspace(zeros(T, capacity), policy, A, nothing, ReentrantLock())
end
"""
    compile_hamiltonian(space, terms; threads=Threads.nthreads())

Project the normalized monomials onto `space` and store the result by
destination row.  Source configurations are processed in contiguous chunks on
`threads` tasks; every matrix element is still summed in canonical term order,
so the compiled operator does not depend on the thread count.
"""
function compile_hamiltonian(space::DeterminantSpace, terms::AbstractVector{<:NormalizedFermionMonomial};
                             threads::Integer=Base.Threads.nthreads())
    ms = normalize_monomials(terms)
    for m in ms
        all(f -> 1 <= f.index <= space.n_bath + space.n_impurity, m.factors) || throw(ArgumentError("operator mode outside configuration space"))
    end
    T = fieldtype(eltype(ms), :coefficient)
    table = _WordTermTable{T}(T[], _WordTerm[], _WordFactor[])
    for m in ms
        _push_word_term!(table, m.coefficient, m.factors)
    end
    CompiledHamiltonian(ms, space, _compile_incoming(space, space, table, _compile_threads(threads)))
end

# Word-level form of one rightmost-first factor string.  Applying factor `i`
# to a configuration that already went through factors `1:i-1` is decided
# from the *source* words alone: every earlier factor toggled exactly one
# mode, so the occupation it meets is the source occupation flipped once per
# earlier factor on the same mode, and the fermion sign is the source parity
# below the mode flipped once per earlier factor on a lower mode.  Both
# corrections are fixed per term and folded into `required` and `negative`.
struct _WordFactor
    word::Int          # word holding the mode
    bit::UInt64        # the mode's bit inside that word
    below::UInt64      # lower modes inside the same word
    required::Bool     # source occupation this factor needs
end
struct _WordTerm
    first::Int         # range of this term in the flat factor list
    last::Int
    negative::Bool     # exchange sign that does not depend on the source
    diagonal::Bool     # every mode is toggled an even number of times
end
struct _WordTermTable{T}
    coefficients::Vector{T}
    terms::Vector{_WordTerm}
    factors::Vector{_WordFactor}
end

function _push_word_term!(table::_WordTermTable{T}, coefficient, factors::Tuple) where {T}
    first = length(table.factors) + 1
    negative = false; diagonal = true
    for (i, f) in enumerate(factors)
        f isa Union{Create,Annihilate} || throw(ArgumentError("invalid fermion factor"))
        same = false; lower = false; toggles = 0
        for (j, g) in enumerate(factors)
            g.index == f.index && (toggles += 1)
            j < i || continue
            g.index == f.index && (same = !same)
            g.index < f.index && (lower = !lower)
        end
        negative ⊻= lower
        diagonal &= iseven(toggles)
        bit = UInt64(1) << ((f.index - 1) & 63)
        push!(table.factors, _WordFactor(((f.index - 1) >>> 6) + 1, bit, bit - UInt64(1),
                                         (f isa Annihilate) ⊻ same))
    end
    push!(table.coefficients, convert(T, coefficient))
    push!(table.terms, _WordTerm(first, length(table.factors), negative, diagonal))
    table
end

function _compile_threads(threads::Integer)
    threads > 0 || throw(ArgumentError("threads must be positive"))
    threads <= Base.Threads.nthreads() || throw(ArgumentError("threads exceeds live Julia thread pool"))
    Int(threads)
end

"""
Apply every term of `table` to the source configurations `range` (columns of
`words`) and return, per source in order, the destination ranks and summed
coefficients with exact zeros removed.
"""
function _compile_columns(words::Matrix{UInt64}, table::_WordTermTable{T}, ranker,
                          same_space::Bool, range::UnitRange{Int}) where {T}
    nwords = size(words, 1)
    terms, factors, coefficients = table.terms, table.factors, table.coefficients
    parity_below = Vector{Bool}(undef, nwords)       # parity of all lower words
    destination = Vector{UInt64}(undef, nwords)
    counts = zeros(Int, length(range))
    rows = Int[]; values = T[]
    slot = Dict{Int,Int}()                           # destination rank -> entry of the open column
    for (column, j) in enumerate(range)
        offset = (j - 1) * nwords
        parity = false
        @inbounds for w in 1:nwords
            parity_below[w] = parity
            parity ⊻= isodd(count_ones(words[offset + w]))
        end
        start = length(rows)
        isempty(slot) || empty!(slot)
        diagonal = zero(T); diagonal_hit = false
        @inbounds for t in eachindex(terms)
            term = terms[t]
            applies = true
            for k in term.first:term.last
                f = factors[k]
                if ((words[offset + f.word] & f.bit) != 0) != f.required
                    applies = false
                    break
                end
            end
            applies || continue
            negative = term.negative
            for k in term.first:term.last
                f = factors[k]
                negative ⊻= parity_below[f.word] ⊻ isodd(count_ones(words[offset + f.word] & f.below))
            end
            value = coefficients[t] * (negative ? -1.0 : 1.0)
            if same_space && term.diagonal
                diagonal += value; diagonal_hit = true
                continue
            end
            for w in 1:nwords
                destination[w] = words[offset + w]
            end
            for k in term.first:term.last
                f = factors[k]
                destination[f.word] ⊻= f.bit
            end
            i = rank_words(ranker, destination)
            i == 0 && continue
            entry = get(slot, i, 0)
            if entry == 0
                push!(rows, i); push!(values, zero(T) + value); slot[i] = length(rows)
            else
                values[entry] += value
            end
        end
        diagonal_hit && (push!(rows, j); push!(values, diagonal))
        kept = start
        @inbounds for entry in (start + 1):length(rows)
            values[entry] == 0 && continue
            kept += 1
            rows[kept] = rows[entry]; values[kept] = values[entry]
        end
        resize!(rows, kept); resize!(values, kept)
        counts[column] = kept - start
    end
    counts, rows, values
end

function _compile_incoming(source::DeterminantSpace, destination::DeterminantSpace,
                           table::_WordTermTable{T}, threads::Int) where {T}
    words = configuration_words(source)
    ranker = ProductCombinadicRanker(destination)
    same_space = source === destination
    nsource = length(source)
    # One task per chunk of sources; work too small to repay a task stays serial.
    nchunks = max(1, min(threads, nsource, (nsource * length(table.terms)) ÷ 65_536))
    ranges = [(fld((c - 1) * nsource, nchunks) + 1):fld(c * nsource, nchunks) for c in 1:nchunks]
    chunks = if nchunks == 1
        [_compile_columns(words, table, ranker, same_space, ranges[1])]
    else
        tasks = [Base.Threads.@spawn _compile_columns(words, table, ranker, same_space, range) for range in ranges]
        [fetch(task) for task in tasks]
    end
    row_counts = zeros(Int, length(destination))
    for (_, rows, _) in chunks, i in rows
        row_counts[i] += 1
    end
    incoming = [Vector{Tuple{Int,T}}(undef, row_counts[i]) for i in eachindex(row_counts)]
    fill!(row_counts, 0)
    # Chunks and sources are visited in increasing order, so every row comes
    # out sorted by source index.
    for (range, (counts, rows, values)) in zip(ranges, chunks)
        entry = 0
        for (column, j) in enumerate(range), _ in 1:counts[column]
            entry += 1
            i = rows[entry]; row_counts[i] += 1
            incoming[i][row_counts[i]] = (j, values[entry])
        end
    end
    incoming
end

"Apply rightmost-first `factors` to a configuration of at most 64 modes."
function _apply_term(bits::UInt64, factors::Tuple)
    state = bits; negative = false
    for f in factors
        f.index <= 64 || throw(ArgumentError("mode index outside a one-word configuration"))
        b = UInt64(1) << (f.index - 1)
        negative ⊻= isodd(count_ones(state & (b - UInt64(1))))
        if f isa Create
            state & b != 0 && return nothing; state |= b
        else
            state & b == 0 && return nothing; state &= ~b
        end
    end
    state, negative ? -1.0 : 1.0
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
hermiticity_certificate(A::CompiledHamiltonian) = hermiticity_certificate(A.terms)
function hermiticity_certificate(terms::AbstractVector{<:NormalizedFermionMonomial})
    keys = Dict{Tuple,Number}()
    for m in terms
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
