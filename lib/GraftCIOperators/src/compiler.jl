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
        threads > 0 || throw(ArgumentError("thread_count must be positive"))
        new{typeof(mode),typeof(partition),typeof(order),Symbol}(mode, Int(threads), partition, order, Symbol(reproducibility))
    end
end
struct CompiledHamiltonian{T,S}
    terms::Vector{NormalizedFermionMonomial{T}}
    space::S
    matrix::Matrix{T}
end
action_workspace(A::CompiledHamiltonian, block_columns::Integer=1) = zeros(eltype(A.matrix), size(A.matrix, 1), block_columns)
function compile_hamiltonian(space::ConfigSpace, terms::AbstractVector{<:NormalizedFermionMonomial}; kwargs...)
    ms = normalize_monomials(terms)
    T = isempty(ms) ? Float64 : eltype(ms[1].coefficient)
    H = zeros(T, length(space), length(space))
    for (j, source) in enumerate(space.states)
        sbits = _bits(source)
        for m in ms
            out = _apply_term(sbits, m.factors)
            out === nothing && continue
            dest = _config_from_bits(out[1], length(source))
            i = rank(space, dest); i == 0 && continue
            H[i, j] += m.coefficient * out[2]
        end
    end
    CompiledHamiltonian(ms, space, H)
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
function LinearAlgebra.mul!(y::AbstractVector, A::CompiledHamiltonian, x::AbstractVector, α::Number=true, β::Number=false, workspace=nothing)
    length(y) == size(A.matrix, 1) && length(x) == size(A.matrix, 2) || throw(DimensionMismatch())
    Base.mightalias(y, x) && throw(ArgumentError("x and y overlap"))
    y .= α .* (A.matrix * x) .+ β .* y; y
end
diagonal!(d::AbstractVector, A::CompiledHamiltonian, workspace=nothing) = (length(d) == size(A.matrix, 1) || throw(DimensionMismatch()); d .= real.(diag(A.matrix)); d)
hermiticity_certificate(A::CompiledHamiltonian) = ishermitian(A.matrix)
