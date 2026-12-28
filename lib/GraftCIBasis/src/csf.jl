"""
    CSFSpace(n_bath, n_impurity, reference, charge, policy, pairs, two_s)

Highest-weight (`2M = 2S = two_s`) spin-adapted basis. Each spatial occupation
pattern has one configuration state function per sequential spin-coupling path
through its singly occupied orbitals, in the order given by `pairs`.
`expansion` maps each basis vector to its sparse determinant coefficients;
`couplings` stores the transpose for operator projection.
"""
struct CSFSpace
    n_bath::Int
    n_impurity::Int
    reference::BathReference
    target_charge::Int
    policy::Union{StrictChargeTransfer,RectangularChargeTransfer}
    pairs::Tuple{Vararg{NTuple{2,Int}}}
    two_s::Int
    identity::ConfigurationSpaceIdentity
    determinants::SpinZSpace
    expansion::Vector{Vector{Tuple{Int,Float64}}}
    couplings::Vector{Vector{Tuple{Int,Float64}}}
end

function _csf_layout(nb::Integer, ni::Integer, reference::BathReference, N::Integer,
                     policy, pairs::Tuple, two_s::Int)
    two_s >= 0 || throw(ArgumentError("2S must be nonnegative"))
    layout = _spin_z_layout(nb, ni, reference, N, policy, pairs)
    for (up, down) in layout.pairs
        up <= layout.ni && continue
        reference.occupied[up - layout.ni] == reference.occupied[down - layout.ni] ||
            throw(ArgumentError("spin-adapted spaces require a paired bath reference"))
    end
    layout
end

"""Compute the number of spin-`S` multiplets without building the basis."""
function csf_dimension(nb::Integer, ni::Integer, reference::BathReference, N::Integer,
                       policy, pairs::Tuple, two_s::Int)::BigInt
    layout = _csf_layout(nb, ni, reference, N, policy, pairs, two_s)
    sizes = map(length, layout.groups)
    d = _spin_z_dimension(sizes, layout.N, two_s, layout.policy)
    iszero(d) && return d
    d - _spin_z_dimension(sizes, layout.N, two_s + 2, layout.policy)
end

# Counts of singly occupied orbitals, with the number of occupation patterns
# for each count. The same counts apply to electrons in an empty reference
# and holes in a filled reference.
function _csf_pattern_counts(orbitals::Int, charge::Int)
    [(charge - 2d, binomial(big(orbitals), d) * binomial(big(orbitals - d), charge - 2d))
     for d in max(0, charge - orbitals):fld(charge, 2)]
end

"""
    csf_storage_bound(n_bath, n_impurity, reference, charge, policy, pairs, two_s)

Upper bounds on the number of nonzeros in one sparse basis transform and on
the number in any determinant row. Counts use only allowed charge-transfer
patterns; neither determinants nor configuration state functions are built.
"""
function csf_storage_bound(nb::Integer, ni::Integer, reference::BathReference, N::Integer,
                            policy, pairs::Tuple, two_s::Int)
    layout = _csf_layout(nb, ni, reference, N, policy, pairs, two_s)
    filled = count(reference.occupied) ÷ 2
    empty = layout.nb ÷ 2 - filled
    impurity = layout.ni ÷ 2
    cap = layout.policy
    max_h = min(2filled, cap isa StrictChargeTransfer ? cap.max_order : cap.max_holes)
    max_p = min(2empty, cap isa StrictChargeTransfer ? cap.max_order : cap.max_particles)
    max_transfer = cap isa StrictChargeTransfer ? min(max_h + max_p, cap.max_order) : max_h + max_p
    max_singles = min(layout.N, layout.nb + layout.ni - layout.N, impurity + max_transfer)
    if two_s > max_singles || isodd(layout.N - two_s)
        return (expansion=big(0), per_determinant=big(0))
    end
    holes = [_csf_pattern_counts(filled, h) for h in 0:max_h]
    particles = [_csf_pattern_counts(empty, p) for p in 0:max_p]
    local_counts = [_csf_pattern_counts(impurity, n) for n in 0:2impurity]
    spin_counts = map(0:max_singles) do k
        if k < two_s || isodd(k - two_s)
            return (big(0), big(0))
        end
        r = (k - two_s) ÷ 2
        determinants = binomial(big(k), r)
        multiplets = r == 0 ? determinants : determinants - binomial(big(k), r - 1)
        determinants, multiplets
    end
    expansion, per_determinant = big(0), big(0)
    for h in 0:max_h, p in 0:min(max_p, max_transfer - h)
        n = layout.N - 2filled + h - p
        0 <= n <= 2impurity || continue
        for (kh, wh) in holes[h + 1], (kp, wp) in particles[p + 1], (kn, wn) in local_counts[n + 1]
            determinants, multiplets = spin_counts[kh + kp + kn + 1]
            expansion += wh * wp * wn * determinants * multiplets
            per_determinant = max(per_determinant, multiplets)
        end
    end
    (; expansion, per_determinant)
end

# The tensor product of local spins puts doubly occupied orbitals first
# (their modes in increasing order), then singles in pair order. Placing
# singles in reverse order lets the fermion sign use the occupied modes below
# the current mode. Doubles are already to its left, but their total is even,
# so their counts above and below it have identical parity.
function _csf_expand!(column::Vector{Tuple{Int,Float64}}, determinants::SpinZSpace,
                      singles::Vector{Tuple{Int,Int}}, path::Vector{Int},
                      words::Vector{UInt64}, k::Int, m::Int, weight::Float64)
    if k == 0
        j = rank_words(determinants, words)
        j > 0 || throw(AssertionError("CSF determinant is outside the spin-projection space"))
        push!(column, (j, weight))
        return
    end
    previous, current = path[k], path[k + 1]
    up, down = singles[k]
    for (σ, mode) in ((1, up), (-1, down))
        prev_m = m - σ
        abs(prev_m) <= previous || continue
        # Condon–Shortley coefficients for coupling j with a spin one-half.
        grows = current > previous
        numerator = grows ? previous + σ * prev_m + 2 : previous - σ * prev_m
        iszero(numerator) && continue
        cg = sqrt(numerator / (2 * (previous + 1)))
        w, bit = _word_of(mode), _bit_of(mode)
        odd = isodd(count_ones(words[w] & (bit - UInt64(1))))
        for i in 1:(w - 1)
            odd ⊻= isodd(count_ones(words[i]))
        end
        negative = odd ⊻ (!grows && σ == 1)
        words[w] |= bit
        _csf_expand!(column, determinants, singles, path, words, k - 1, prev_m,
                     weight * (negative ? -cg : cg))
        words[w] &= ~bit
    end
    nothing
end

function _csf_paths!(expansion::Vector{Vector{Tuple{Int,Float64}}}, determinants::SpinZSpace,
                     singles::Vector{Tuple{Int,Int}}, path::Vector{Int},
                     words::Vector{UInt64}, k::Int, two_s::Int)
    if k > length(singles)
        column = Tuple{Int,Float64}[]
        _csf_expand!(column, determinants, singles, path, words, length(singles), two_s, 1.0)
        push!(expansion, sort!(column; by=first))
        return
    end
    for next in (path[k] + 1, path[k] - 1)
        next >= 0 && abs(next - two_s) <= length(singles) - k || continue
        path[k + 1] = next
        _csf_paths!(expansion, determinants, singles, path, words, k + 1, two_s)
    end
    nothing
end

function CSFSpace(nb::Integer, ni::Integer, reference::BathReference, N::Integer,
                  policy, pairs::Tuple, two_s::Int)
    layout = _csf_layout(nb, ni, reference, N, policy, pairs, two_s)
    determinants = SpinZSpace(layout.nb, layout.ni, reference, layout.N, layout.policy, layout.pairs, two_s)
    multiplets = length(determinants)
    if multiplets > 0
        multiplets -= Int(_spin_z_dimension(determinants.sizes, layout.N, two_s + 2, layout.policy))
    end
    expansion = Vector{Vector{Tuple{Int,Float64}}}()
    sizehint!(expansion, multiplets)
    singles = Tuple{Int,Int}[]
    words = zeros(UInt64, cld(layout.nb + layout.ni, 64))
    path = zeros(Int, length(layout.pairs) + 1)
    for determinant in configurations(determinants)
        # The determinant with all up singles before all down singles is
        # the unique representative of each spatial occupation pattern.
        empty!(singles)
        fill!(words, 0)
        canonical, seen_down = true, false
        for (up, down) in layout.pairs
            has_up, has_down = determinant[up], determinant[down]
            if has_up && has_down
                words[_word_of(up)] |= _bit_of(up)
                words[_word_of(down)] |= _bit_of(down)
            elseif has_up || has_down
                if has_up && seen_down
                    canonical = false
                    break
                end
                seen_down |= has_down
                push!(singles, (up, down))
            end
        end
        canonical && length(singles) >= two_s &&
            _csf_paths!(expansion, determinants, singles, path, words, 1, two_s)
    end
    length(expansion) == multiplets ||
        throw(AssertionError("CSF count differs from the spin multiplicity"))
    couplings = [Tuple{Int,Float64}[] for _ in configurations(determinants)]
    for (i, column) in enumerate(expansion), (j, weight) in column
        push!(couplings[j], (i, weight))
    end
    det_identity = config_identity(determinants)
    identity = ConfigurationSpaceIdentity(layout.nb, layout.ni, det_identity.reference, layout.N,
        (:spin_adapted, det_identity.policy), :sequential_cg_one_based)
    CSFSpace(layout.nb, layout.ni, reference, layout.N, determinants.policy, layout.pairs, two_s,
             identity, determinants, expansion, couplings)
end

dimension(space::CSFSpace) = length(space.expansion)
Base.length(space::CSFSpace) = dimension(space)
config_identity(space::CSFSpace) = space.identity
