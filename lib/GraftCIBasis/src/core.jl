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

"Canonical, process-independent, tagged and length-delimited encoding."
function _frame(tag::UInt8, payload::Vector{UInt8})
    n = UInt64(length(payload)); [tag; [UInt8((n >> (8i)) & 0xff) for i in 0:7]; payload]
end
canonical_bytes(x::Nothing) = _frame(0x00, UInt8[])
canonical_bytes(x::Bool) = _frame(0x01, UInt8[x ? 1 : 0])
canonical_bytes(x::Integer) = _frame(0x02, collect(codeunits(string(x, base=10))))
canonical_bytes(x::AbstractFloat) = _frame(0x03, [UInt8((reinterpret(UInt64, Float64(x)) >> (8i)) & 0xff) for i in 0:7])
canonical_bytes(x::Complex) = _frame(0x08, vcat(canonical_bytes(real(x)), canonical_bytes(imag(x))))
canonical_bytes(x::Symbol) = _frame(0x04, canonical_bytes(String(x)))
canonical_bytes(x::AbstractString) = _frame(0x05, collect(codeunits(x)))
canonical_bytes(x::Tuple) = _frame(0x06, reduce(vcat, (canonical_bytes(y) for y in x); init=UInt8[]))
canonical_bytes(x::AbstractVector) = _frame(0x07, reduce(vcat, (canonical_bytes(y) for y in x); init=UInt8[]))
canonical_bytes(x) = throw(ArgumentError("unsupported value in canonical identity encoding: $(typeof(x))"))
canonical_digest(x) = bytes2hex(sha256(canonical_bytes(x)))

Base.:(==)(a::FermionConfiguration, b::FermionConfiguration) = a.nbits == b.nbits && a.words == b.words
Base.hash(a::FermionConfiguration, h::UInt) = hash((a.words, a.nbits), h)
Base.length(a::FermionConfiguration) = a.nbits
function Base.getindex(a::FermionConfiguration, i::Int)
    1 <= i <= a.nbits || throw(BoundsError(a, i))
    width = sizeof(eltype(a.words)) * 8
    ((a.words[cld(i, width)] >> ((i - 1) % width)) & one(eltype(a.words))) == one(eltype(a.words))
end

# Configurations are stored as 64-bit words; mode `i` is bit `(i - 1) % 64` of
# word `(i - 1) ÷ 64 + 1`.  Kernels work on these words directly; the
# arbitrary-precision bit pattern below is only a boundary representation.
@inline _word_of(i::Int) = ((i - 1) >>> 6) + 1
@inline _bit_of(i::Int) = UInt64(1) << ((i - 1) & 63)

function _config_from_bits(bits::Integer, nbits::Int)
    nbits >= 0 || throw(ArgumentError("negative nbits"))
    bits >= 0 || throw(ArgumentError("negative bits"))
    nbits <= 0 && bits != 0 && throw(ArgumentError("bits set for zero-mode configuration"))
    nbits > 0 && (bits >> nbits) != 0 && throw(ArgumentError("bits above nbits set"))
    W = UInt64
    nwords = cld(nbits, sizeof(W) * 8)
    mask = (big(1) << 64) - 1
    vals = [W((bits >> (64 * (j - 1))) & mask) for j in 1:nwords]
    FermionConfiguration(vals, nbits)
end

"Build a checked immutable configuration from a nonnegative bit pattern."
configuration_from_bits(bits::Integer, nbits::Integer) = _config_from_bits(bits, Int(nbits))

function _bits(c::FermionConfiguration)
    isempty(c.words) && return big(0)
    out = big(0)
    width = sizeof(eltype(c.words)) * 8
    for (j, word) in enumerate(c.words)
        out |= big(word) << (width * (j - 1))
    end
    out
end

"Return the exact multiword bit pattern of a configuration."
configuration_bitpattern(c::FermionConfiguration) = _bits(c)
