# r = s = 0 denotes E_pq. Otherwise the term is the normal-ordered
# generator e_pqrs = E_pq E_rs - δ_qr E_ps.
struct _GUGATerm{T<:Number}
    coefficient::T
    p::Int
    q::Int
    r::Int
    s::Int
end

"Lower the complete normalized, spin-certified Hamiltonian to spatial generators."
function _guga_terms(ms::Vector{NormalizedFermionMonomial{T}}, pairs::Tuple) where {T}
    spatial = Vector{Int}(undef, 2 * length(pairs))
    isup = BitVector(undef, length(spatial))
    for (i, (up, down)) in enumerate(pairs)
        spatial[up] = spatial[down] = i
        isup[up] = true
        isup[down] = false
    end

    terms = _GUGATerm{T}[]
    for (i, m) in enumerate(ms)
        fs = m.factors
        if length(fs) == 2 && fs[1] isa Annihilate && fs[2] isa Create
            qmode, pmode = fs[1].index, fs[2].index
            isup[pmode] || continue
            push!(terms, _GUGATerm{T}(m.coefficient, spatial[pmode], spatial[qmode], 0, 0))
        elseif length(fs) == 4 && fs[1] isa Annihilate && fs[2] isa Annihilate &&
               fs[3] isa Create && fs[4] isa Create
            a, b, c, d = fs[1].index, fs[2].index, fs[3].index, fs[4].index
            # The mixed-spin coefficients determine the same-spin block by SU(2).
            isup[a] != isup[b] || continue
            qmode, smode = isup[a] ? (a, b) : (b, a)
            pmode, rmode = isup[c] ? (c, d) : (d, c)
            p, q, r, s = spatial[pmode], spatial[qmode], spatial[rmode], spatial[smode]

            # e_pqrs = e_rspq. Keep one mixed-spin representative of each
            # generator; identical transitions already contain it twice.
            isless((r, s), (p, q)) && continue
            swapped = xor(qmode > smode, rmode > pmode)
            coefficient = swapped ? -m.coefficient : m.coefficient
            p == r && q == s && (coefficient /= 2)
            push!(terms, _GUGATerm{T}(coefficient, p, q, r, s))
        else
            throw(ArgumentError("GUGA term $i is not a number-conserving one- or two-body monomial"))
        end
    end
    sort!(terms; by=m -> (m.p, m.q, m.r, m.s))
end
