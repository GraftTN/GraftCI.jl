"""
    certify_spin_symmetry(terms, pairs; su2)

Check normalized full-AIM monomials before projecting onto a spin sector.
Each global mode belongs to one explicit (up, down) pair. For a Hermitian H,
checking Sz and S+ also establishes [S-, H] = 0.
"""
function certify_spin_symmetry(terms::AbstractVector{<:NormalizedFermionMonomial},
                               pairs::Tuple; su2::Bool)
    spin = zeros(Int, 2 * length(pairs))
    partner = similar(spin)
    for (up, down) in pairs
        1 <= up <= length(spin) && 1 <= down <= length(spin) &&
            up != down && spin[up] == spin[down] == 0 ||
            throw(ArgumentError("spin pairs must cover each global mode once"))
        spin[up], spin[down] = 1, -1
        partner[up], partner[down] = down, up
    end
    # Each entry carries the commutator coefficient, its local absolute
    # scale and the number of summands. Normalization uses Float64/ComplexF64.
    commutator = Dict{Tuple,Tuple{ComplexF64,Float64,Int}}()
    for (index, term) in enumerate(terms)
        delta = sum(f isa Create ? spin[f.index] : -spin[f.index] for f in term.factors)
        iszero(delta) || throw(ArgumentError("AIM term $index changes 2Sz by $delta"))
        su2 || continue
        # [S+, c†↓] = c†↑ and [S+, c↑] = -c↓. Apply the ordinary
        # Leibniz rule; repeated identical factors vanish by Pauli exclusion.
        for (i, factor) in enumerate(term.factors)
            sign = factor isa Create ? 1 : -1
            spin[factor.index] == -sign || continue
            replacement = typeof(factor)(partner[factor.index])
            canonical = _canonical_structural(Base.setindex(term.factors, replacement, i))
            canonical === nothing && continue
            key, parity = canonical
            value, scale, n = get(commutator, key, (0.0 + 0.0im, 0.0, 0))
            commutator[key] = (value + sign * parity * term.coefficient,
                               scale + abs(term.coefficient), n + 1)
        end
    end
    for (key, (value, scale, n)) in commutator
        iszero(value) && continue
        # E.g. (U'-J) - U' + J. Do not forgive a Zeeman splitting or
        # unequal hybridization, even at very small energy scales.
        length(key) > 2 && n > 2 && abs(value) <= n * eps(Float64) * scale && continue
        throw(ArgumentError("nonzero SU(2) commutator [S+, H] at $key: $value"))
    end
    nothing
end
