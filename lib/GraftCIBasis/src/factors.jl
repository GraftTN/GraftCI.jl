struct RadixFactorSpace <: AbstractFiniteFactorSpace
    maximum::Int
    identity::Tuple
    function RadixFactorSpace(maximum::Int)
        maximum >= 0 || throw(ArgumentError("maximum must be nonnegative"))
        new(maximum, (:radix, maximum))
    end
end
factor_dimension(s::RadixFactorSpace) = s.maximum + 1
factor_identity(s::RadixFactorSpace) = s.identity
factor_contains(s::RadixFactorSpace, state::Int) = 0 <= state <= s.maximum
factor_rank(s::RadixFactorSpace, state::Int) = factor_contains(s, state) ? state : throw(BoundsError())
factor_unrank(s::RadixFactorSpace, rank::Int) = 0 <= rank < factor_dimension(s) ? rank : throw(BoundsError())

struct DenseFactorOperator{S,D,M} <: AbstractFiniteFactorOperator
    source::S
    destination::D
    matrix::M
end
factor_source(o::DenseFactorOperator) = o.source
factor_destination(o::DenseFactorOperator) = o.destination
function incoming_transitions(o::DenseFactorOperator, destination_state::Int)
    factor_contains(o.destination, destination_state) || throw(BoundsError())
    ((s - 1, o.matrix[destination_state + 1, s]) for s in 1:size(o.matrix, 2) if o.matrix[destination_state + 1, s] != 0)
end
