"""
    GUGASpace(n_bath, n_impurity, reference, charge, policy, pairs, two_s)

Direct spin-adapted basis in the same column order as `CSFSpace`. Each column
of `occupations` is one pattern in pair order. Its CSFs occupy the range
`offsets[p]:offsets[p + 1]-1`. Row `k + 1` of `spins` stores the doubled spin
after coupling the first `k` orbitals. `phases[p]` converts from pair-ordered
doubles to globally sorted double modes, as used in `CSFSpace`.
"""
struct GUGASpace
    n_bath::Int
    n_impurity::Int
    reference::BathReference
    target_charge::Int
    policy::Union{StrictChargeTransfer,RectangularChargeTransfer}
    pairs::Tuple{Vararg{NTuple{2,Int}}}
    two_s::Int
    identity::ConfigurationSpaceIdentity
    occupations::Matrix{UInt8}
    offsets::Vector{Int}
    spins::Matrix{Int}
    phases::Vector{Int}
    slots::Vector{Int}
end

dimension(space::GUGASpace) = size(space.spins, 2)
Base.length(space::GUGASpace) = dimension(space)
config_identity(space::GUGASpace) = space.identity

"""
    guga_storage_bytes(n_bath, n_impurity, reference, charge, policy, pairs, two_s)

Conservative byte estimate for direct basis arrays and construction scratch,
excluding allocator overhead. The multiplet count bounds the pattern count;
this estimate does not enumerate either patterns or paths.
"""
function guga_storage_bytes(nb::Integer, ni::Integer, reference::BathReference, N::Integer,
                            policy, pairs::Tuple, two_s::Int)::BigInt
    dim = csf_dimension(nb, ni, reference, N, policy, pairs, two_s)
    n = length(pairs)
    3n * dim + sizeof(Int) * ((n + 1) * dim + 20dim + 24 * big(n) + 3)
end

@inline _guga_mode(occ, orbital, is_up, cutoff) =
    occ[orbital] == 0x02 || (occ[orbital] == 0x01 && is_up == (orbital <= cutoff))

function _guga_key(occ, groups, singles, two_s)
    up_left, cutoff = (singles + two_s) ÷ 2, 0
    while up_left > 0
        cutoff += 1
        up_left -= occ[cutoff] == 0x01
    end
    counts = ntuple(Val(4)) do g
        count(k -> _guga_mode(occ, k, isodd(g), cutoff) != (g <= 2), groups[g])
    end
    (counts..., cutoff)
end

# Subset colex order is determined by the largest differing mode. Comparing
# factors in reverse order gives the canonical determinant's rank order
# without constructing that determinant or computing its absolute rank.
function _guga_before(a, b, occupations, keys, groups)
    ka, kb = keys[a], keys[b]
    for g in 1:4
        ka[g] == kb[g] || return ka[g] < kb[g]
    end
    oa, ob = view(occupations, :, a), view(occupations, :, b)
    @inbounds for g in 6:-1:1, k in Iterators.reverse(groups[g])
        ma = _guga_mode(oa, k, isodd(g), ka[5])
        mb = _guga_mode(ob, k, isodd(g), kb[5])
        ma == mb || return ma == (g <= 2)
    end
    false
end

function _guga_patterns!(patterns, keys, occ, k, charge, hcap, pcap, transfer, singles,
                         two_s, kinds, suffix, groups)
    filled, empty, impurity = suffix[k]
    holes = min(hcap, transfer, 2filled)
    particles = min(pcap, transfer, 2empty)
    2filled - holes <= charge <= 2(filled + impurity) + particles || return
    max_singles = min(charge, 2(filled + empty + impurity) - charge,
                      impurity + min(transfer, min(filled, holes) + min(empty, particles)))
    singles + max_singles >= two_s || return
    if k > length(occ)
        append!(patterns, occ)
        push!(keys, _guga_key(occ, groups, singles, two_s))
        return
    end
    kind = kinds[k]
    lo = kind == 0x01 ? 2 - min(holes, 2) : 0
    hi = kind == 0x02 ? min(particles, 2) : 2
    for n in lo:hi
        occ[k] = UInt8(n)
        h = kind == 0x01 ? 2 - n : 0
        p = kind == 0x02 ? n : 0
        _guga_patterns!(patterns, keys, occ, k + 1, charge - n, hcap - h, pcap - p,
                        transfer - h - p, singles + (n == 1), two_s, kinds, suffix, groups)
    end
    nothing
end

function _guga_paths!(spins, i, path, occ, k, singles_left, two_s)
    if k > length(occ)
        copyto!(spins, (i - 1) * length(path) + 1, path, 1, length(path))
        return i + 1
    end
    if occ[k] != 0x01
        path[k + 1] = path[k]
        return _guga_paths!(spins, i, path, occ, k + 1, singles_left, two_s)
    end
    for next in (path[k] + 1, path[k] - 1)
        next >= 0 && abs(next - two_s) < singles_left || continue
        path[k + 1] = next
        i = _guga_paths!(spins, i, path, occ, k + 1, singles_left - 1, two_s)
    end
    i
end

# Rank doubled modes in global order, then find the parity of the permutation
# that sorts the local (up, down) pairs by those ranks.
function _guga_phase!(mode_rank, perm, occ, orbital_of_mode, pairs)
    n = 0
    for (m, k) in enumerate(orbital_of_mode)
        occ[k] == 0x02 || continue
        n += 1
        mode_rank[m] = n
    end
    j = 0
    for (k, (up, down)) in enumerate(pairs)
        occ[k] == 0x02 || continue
        perm[j + 1], perm[j + 2] = mode_rank[up], mode_rank[down]
        j += 2
    end
    phase = 1
    for i in 1:n
        while perm[i] != i
            j = perm[i]
            perm[i], perm[j] = perm[j], j
            phase = -phase
        end
    end
    phase
end

@inline function _guga_slot(occ, mask)
    h = UInt64(0xcbf29ce484222325)
    for n in occ
        0 <= n <= 2 || return 0
        h = (h ⊻ UInt64(n)) * UInt64(0x100000001b3)
    end
    Int((h ⊻ (h >>> 32)) & UInt64(mask)) + 1
end

"""Return the pattern index of a spatial occupation vector, or zero if absent."""
function guga_pattern(space::GUGASpace, occupation::AbstractVector{<:Integer})
    length(occupation) == size(space.occupations, 1) || return 0
    mask = length(space.slots) - 1
    i = _guga_slot(occupation, mask)
    i == 0 && return 0
    @inbounds while (p = space.slots[i]) != 0
        same = true
        for (k, n) in enumerate(occupation)
            if n != space.occupations[k, p]
                same = false
                break
            end
        end
        same && return p
        i = (i & mask) + 1
    end
    0
end

function GUGASpace(nb::Integer, ni::Integer, reference::BathReference, N::Integer,
                   policy, pairs::Tuple, two_s::Int)
    layout = _csf_layout(nb, ni, reference, N, policy, pairs, two_s)
    nb, ni, N, cap, pairs = layout.nb, layout.ni, layout.N, layout.policy, layout.pairs
    sizes = map(length, layout.groups)
    d = _spin_z_dimension(sizes, N, two_s, cap)
    dim = iszero(d) ? d : d - _spin_z_dimension(sizes, N, two_s + 2, cap)
    dim < typemax(Int) || throw(OverflowError("GUGA dimension exceeds Int indexing capacity"))
    dim = Int(dim)

    norb = length(pairs)
    orbital_of_mode = Vector{Int}(undef, nb + ni)
    kinds = Vector{UInt8}(undef, norb)
    for (k, (up, down)) in enumerate(pairs)
        orbital_of_mode[up] = orbital_of_mode[down] = k
        kinds[k] = up <= ni ? 0x00 : reference.occupied[up - ni] ? 0x01 : 0x02
    end
    groups = map(group -> [orbital_of_mode[i] for i in group], layout.groups)
    suffix = Vector{NTuple{3,Int}}(undef, norb + 1)
    suffix[end] = (0, 0, 0)
    for k in norb:-1:1
        f, e, i = suffix[k + 1]
        kind = kinds[k]
        suffix[k] = (f + (kind == 0x01), e + (kind == 0x02), i + (kind == 0x00))
    end
    hcap, pcap, transfer = cap isa StrictChargeTransfer ?
        (cap.max_order, cap.max_order, cap.max_order) :
        (cap.max_holes, cap.max_particles, cap.max_holes + cap.max_particles)

    patterns = UInt8[]
    keys = NTuple{5,Int}[]
    if dim > 0
        _guga_patterns!(patterns, keys, Vector{UInt8}(undef, norb), 1, N, hcap, pcap,
                        transfer, 0, two_s, kinds, suffix, groups)
    end
    npatterns = length(keys)
    raw = reshape(patterns, norb, npatterns)
    order = sortperm(1:npatterns; lt=(a, b) -> _guga_before(a, b, raw, keys, groups))
    occupations = raw[:, order]
    offsets = Vector{Int}(undef, npatterns + 1)
    spins = Matrix{Int}(undef, norb + 1, dim)
    phases = Vector{Int}(undef, npatterns)
    slots = zeros(Int, nextpow(2, max(1, Base.Checked.checked_mul(2, npatterns))))
    mask = length(slots) - 1
    path = zeros(Int, norb + 1)
    mode_rank, perm = similar(orbital_of_mode), similar(orbital_of_mode)
    i = 1
    for p in 1:npatterns
        occ = view(occupations, :, p)
        offsets[p] = i
        i = _guga_paths!(spins, i, path, occ, 1, count(==(0x01), occ), two_s)
        phases[p] = _guga_phase!(mode_rank, perm, occ, orbital_of_mode, pairs)
        j = _guga_slot(occ, mask)
        while slots[j] != 0
            j = (j & mask) + 1
        end
        slots[j] = p
    end
    offsets[end] = i
    i == dim + 1 || throw(AssertionError("GUGA path count differs from the spin multiplicity"))
    policy_key = cap isa StrictChargeTransfer ? (:strict, cap.max_order) :
        (:rectangular, cap.max_holes, cap.max_particles)
    ref_key = (reference.occupied, reference.mu_ref, reference.atol, reference.rtol,
               reference.tie_policy, reference.tie_occupations)
    identity = ConfigurationSpaceIdentity(nb, ni, ref_key, N, (policy_key..., :guga, pairs, two_s),
                                          :guga_paths_one_based)
    GUGASpace(nb, ni, reference, N, cap, pairs, two_s, identity, occupations, offsets,
              spins, phases, slots)
end
