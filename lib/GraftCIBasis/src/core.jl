abstract type AbstractFiniteFactorSpace end
abstract type AbstractFiniteFactorOperator end

factor_dimension(space::AbstractFiniteFactorSpace) = throw(MethodError(factor_dimension, (space,)))
factor_identity(space::AbstractFiniteFactorSpace) = throw(MethodError(factor_identity, (space,)))
factor_contains(space::AbstractFiniteFactorSpace, state) = throw(MethodError(factor_contains, (space, state)))
factor_rank(space::AbstractFiniteFactorSpace, state)::Int = throw(MethodError(factor_rank, (space, state)))
factor_unrank(space::AbstractFiniteFactorSpace, rank::Int) = throw(MethodError(factor_unrank, (space, rank)))
factor_source(op::AbstractFiniteFactorOperator) = throw(MethodError(factor_source, (op,)))
factor_destination(op::AbstractFiniteFactorOperator) = throw(MethodError(factor_destination, (op,)))
incoming_transitions(op::AbstractFiniteFactorOperator, destination_state) = throw(MethodError(incoming_transitions, (op, destination_state)))

struct FermionConfiguration{W<:Unsigned}
    words::Tuple{Vararg{W}}
    nbits::Int
    function FermionConfiguration(words::AbstractVector{W}, nbits::Integer) where {W<:Unsigned}
        nbits >= 0 || throw(ArgumentError("nbits must be nonnegative"))
        nwords = cld(nbits, sizeof(W) * 8)
        length(words) == nwords || throw(ArgumentError("wrong word count"))
        if nwords > 0 && nbits % (sizeof(W) * 8) != 0
            used = nbits % (sizeof(W) * 8)
            words[end] < (one(W) << used) || throw(ArgumentError("unused high bits set"))
        end
        new{W}(Tuple(words), Int(nbits))
    end
end

"Canonical, process-independent encoding for persistent identities."
canonical_bytes(x::Nothing) = UInt8[0]
canonical_bytes(x::Bool) = UInt8[1, x ? 1 : 0]
canonical_bytes(x::Integer) = Vector{UInt8}(codeunits(string(x, base=10)))
canonical_bytes(x::AbstractFloat) = Vector{UInt8}(codeunits(string(reinterpret(UInt64, Float64(x)), base=16, pad=16)))
canonical_bytes(x::Symbol) = canonical_bytes(String(x))
canonical_bytes(x::AbstractString) = collect(codeunits(x))
canonical_bytes(x::Tuple) = reduce(vcat, (canonical_bytes(y) for y in x); init=UInt8[])
canonical_bytes(x::AbstractVector) = reduce(vcat, (canonical_bytes(y) for y in x); init=UInt8[])
canonical_bytes(x) = canonical_bytes(string(x))
canonical_digest(x) = bytes2hex(sha256(canonical_bytes(x)))

Base.:(==)(a::FermionConfiguration, b::FermionConfiguration) = a.nbits == b.nbits && a.words == b.words
Base.hash(a::FermionConfiguration, h::UInt) = hash((a.words, a.nbits), h)
Base.length(a::FermionConfiguration) = a.nbits
function Base.getindex(a::FermionConfiguration, i::Int)
    1 <= i <= a.nbits || throw(BoundsError(a, i))
    width = sizeof(eltype(a.words)) * 8
    ((a.words[cld(i, width)] >> ((i - 1) % width)) & one(eltype(a.words))) == one(eltype(a.words))
end

function _config_from_bits(bits::Integer, nbits::Int)
    nbits >= 0 || throw(ArgumentError("negative nbits"))
    bits >= 0 || throw(ArgumentError("negative bits"))
    W = UInt64
    nwords = cld(nbits, sizeof(W) * 8)
    mask = (big(1) << 64) - 1
    vals = [W((bits >> (64 * (j - 1))) & mask) for j in 1:nwords]
    FermionConfiguration(vals, nbits)
end

function _bits(c::FermionConfiguration)
    out = big(0)
    width = sizeof(eltype(c.words)) * 8
    for (j, word) in enumerate(c.words)
        out |= big(word) << (width * (j - 1))
    end
    out
end
