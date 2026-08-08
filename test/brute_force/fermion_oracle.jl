"""Independent tiny-Fock oracle used by package tests; production code never imports it."""
function oracle_apply(bits::UInt64, ops::Vector{Tuple{Symbol,Int}})
    state = bits
    phase = 1.0
    for (kind, i) in Iterators.reverse(ops)
        bit = UInt64(1) << (i - 1)
        occupied = (state & bit) != 0
        phase *= isodd(count_ones(state & (bit - 1))) ? -1 : 1
        if kind === :create
            occupied && return nothing
            state |= bit
        elseif kind === :annihilate
            occupied || return nothing
            state &= ~bit
        else
            throw(ArgumentError("unknown oracle operator"))
        end
    end
    return state, phase
end
