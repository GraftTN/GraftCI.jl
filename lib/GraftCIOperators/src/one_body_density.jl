"""
    one_body_density(space, vectors, weights)

Reduce the state columns of `vectors` with real statistical `weights` to
`D[i,j] = sum_s weights[s] * ⟨s|c†_j c_i|s⟩`. The weights are used as supplied.
Only the endpoints of the one-body product are projected onto `space`.
Determinant spaces return the full matrix in global mode order. `CSFSpace`
and `GUGASpace` return the spin trace divided by two in `space.pairs` order.
"""
function one_body_density(space::Union{DeterminantSpace,CSFSpace,GUGASpace},
                          vectors::AbstractMatrix, weights::AbstractVector{<:Real})
    Base.require_one_based_indexing(vectors, weights)
    size(vectors) == (length(space), length(weights)) ||
        throw(DimensionMismatch("one-body density state block shape"))
    T = promote_type(Float64, eltype(vectors), eltype(weights))
    D = _one_body_upper(space, vectors, weights, T)
    for j in axes(D, 2), i in 1:(j - 1)
        D[j, i] = conj(D[i, j])
    end
    D
end

@inline function _density_overlap(vectors, weights, a, b, ::Type{T}) where {T}
    value = zero(T)
    @inbounds for s in eachindex(weights)
        value += conj(vectors[b, s]) * vectors[a, s] * weights[s]
    end
    value
end

function _one_body_upper(space::DeterminantSpace, vectors, weights, ::Type{T}) where {T}
    n = space.n_impurity + space.n_bath
    D = zeros(T, n, n)
    ranker = ProductCombinadicRanker(space)
    destination = Vector{UInt64}(undef, cld(n, 64))
    occupied = Vector{Bool}(undef, n)
    odd_below = similar(occupied)
    @inbounds for (a, state) in enumerate(configurations(space))
        copyto!(destination, state.words)
        odd = false
        for i in 1:n
            odd_below[i] = odd
            occupied[i] = (destination[GraftCIBasis._word_of(i)] & GraftCIBasis._bit_of(i)) != 0
            odd ⊻= occupied[i]
        end
        diagonal = real(_density_overlap(vectors, weights, a, a, T))
        for i in 1:n
            occupied[i] || continue
            D[i, i] += diagonal
            wi, bi = GraftCIBasis._word_of(i), GraftCIBasis._bit_of(i)
            destination[wi] ⊻= bi
            for j in (i + 1):n
                occupied[j] && continue
                wj, bj = GraftCIBasis._word_of(j), GraftCIBasis._bit_of(j)
                destination[wj] ⊻= bj
                b = rank_words(ranker, destination)
                destination[wj] ⊻= bj
                b == 0 && continue
                # i < j, so annihilating i flips the creation parity at j.
                sign = odd_below[i] == odd_below[j] ? -1 : 1
                D[i, j] += sign * _density_overlap(vectors, weights, a, b, T)
            end
            destination[wi] ⊻= bi
        end
    end
    D
end

function _one_body_upper(space::CSFSpace, vectors, weights, ::Type{T}) where {T}
    expanded = zeros(T, length(space.determinants), length(weights))
    for a in eachindex(space.expansion), (b, coefficient) in space.expansion[a]
        _add_row!(expanded, vectors, b, a, coefficient)
    end
    spin_density = Hermitian(_one_body_upper(space.determinants, expanded, weights, T), :U)
    n = length(space.pairs)
    D = zeros(T, n, n)
    for j in 1:n, i in 1:j
        up_i, down_i = space.pairs[i]
        up_j, down_j = space.pairs[j]
        D[i, j] = (spin_density[up_i, up_j] + spin_density[down_i, down_j]) / 2
    end
    D
end

function _one_body_upper(space::GUGASpace, vectors, weights, ::Type{T}) where {T}
    n = length(space.pairs)
    D = zeros(T, n, n)
    segments = _segment_table(n)
    neighbor = Vector{UInt8}(undef, n)
    @inbounds for a in axes(space.occupations, 2)
        occ = view(space.occupations, :, a)
        rows = _walks(space, a)
        copyto!(neighbor, occ)
        diagonal = sum(i -> real(_density_overlap(vectors, weights, i, i, T)), rows;
                       init=zero(real(T))) / 2
        for q in 1:n
            iszero(occ[q]) && continue
            D[q, q] += occ[q] * diagonal
            for p in (q + 1):n
                _hop!(neighbor, p, q) || continue
                b = guga_pattern(space, neighbor)
                neighbor[p], neighbor[q] = occ[p], occ[q]
                b == 0 && continue
                phase = (space.phases[a] * space.phases[b]) / 2
                for i in rows, j in _walks(space, b)
                    ket, bra = view(space.spins, :, i), view(space.spins, :, j)
                    factor = _single_walk(segments, occ, ket, bra, p, q)
                    iszero(factor) && continue
                    D[q, p] += (phase * factor) * _density_overlap(vectors, weights, i, j, T)
                end
            end
        end
    end
    D
end
