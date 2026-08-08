"""
Independent tiny-Fock oracle for GraftCIOperators tests.

This module intentionally does not call the production bit conversion, rank,
normalization, sign, or matrix assembly helpers.  Factor tuples are consumed
in the order supplied: the first factor is the rightmost operator acting on a
ket.
"""
module G2Oracle

using GraftCIBasis
using ..GraftCIOperators: Create, Annihilate

export configuration_key, configuration_bits, apply_rightmost_first,
       projected_dense

"""A stable key made only from the public configuration words and bit length."""
configuration_key(c::FermionConfiguration) = (c.nbits, c.words)

"""Encode a configuration without using GraftCIBasis._bits."""
function configuration_bits(c::FermionConfiguration)
    width = sizeof(eltype(c.words)) * 8
    bits = big(0)
    for (word, value) in enumerate(c.words)
        bits |= BigInt(value) << (width * (word - 1))
    end
    bits
end

"""Build a configuration key directly from a nonnegative integer bit mask."""
function _key_from_bits(bits::Integer, nbits::Int)
    bits >= 0 || throw(ArgumentError("negative Fock bits"))
    nwords = cld(nbits, 64)
    words = ntuple(j -> UInt64((BigInt(bits) >> (64 * (j - 1))) & ((big(1) << 64) - 1)), nwords)
    (nbits, words)
end

"""Apply factors in rightmost-first order, returning (bits, sign) or nothing."""
function apply_rightmost_first(bits::Integer, factors::Tuple)
    state = BigInt(bits)
    phase = 1.0
    for factor in factors
        i = getproperty(factor, :index)
        i > 0 || throw(ArgumentError("mode index must be positive"))
        mask = big(1) << (i - 1)
        phase *= isodd(count_ones(state & (mask - 1))) ? -1.0 : 1.0
        occupied = (state & mask) != 0
        if factor isa Create
            occupied && return nothing
            state |= mask
        elseif factor isa Annihilate
            occupied || return nothing
            state &= ~mask
        else
            throw(ArgumentError("unsupported factor $(typeof(factor))"))
        end
    end
    (state, phase)
end

"""Assemble P K P from full Fock action, independently of production ranking."""
function projected_dense(space::ConfigSpace, terms)
    n = length(space)
    nbits = space.n_bath + space.n_impurity
    key_to_column = Dict{Any,Int}()
    for (column, state) in enumerate(space.states)
        key_to_column[configuration_key(state)] = column
    end
    coefficient_types = [typeof(term.coefficient) for term in terms]
    scalar = isempty(coefficient_types) ? Float64 : promote_type(coefficient_types...)
    dense = zeros(scalar, n, n)
    for (column, source) in enumerate(space.states)
        source_bits = configuration_bits(source)
        for term in terms
            result = apply_rightmost_first(source_bits, term.factors)
            result === nothing && continue
            destination_bits, sign = result
            destination_key = _key_from_bits(destination_bits, nbits)
            destination = get(key_to_column, destination_key, 0)
            destination == 0 && continue
            dense[destination, column] += term.coefficient * sign
        end
    end
    dense
end

end # module G2Oracle
