struct _SpinZBlock
    dimensions::NTuple{6,Int}
    offset::Int
end

"""
    SpinZSpace(n_bath, n_impurity, reference, target_charge, policy, pairs, two_sz)

Charge-transfer determinants at fixed charge and `two_sz = N↑ - N↓`.
`pairs` lists global `(up, down)` mode indices. It must cover every mode
once, and each pair must lie entirely in the impurity or bath.

Blocks are ordered by `(holes↑, holes↓, particles↑, particles↓)`.
Within each block, six colex subsets run in that order followed by
`impurity↑` and `impurity↓`, with the first factor varying fastest.
"""
struct SpinZSpace
    n_bath::Int
    n_impurity::Int
    reference::BathReference
    target_charge::Int
    policy::Union{StrictChargeTransfer,RectangularChargeTransfer}
    pairs::Tuple{Vararg{NTuple{2,Int}}}
    two_sz::Int
    sizes::NTuple{6,Int}
    masks::NTuple{6,Vector{UInt64}}
    position::Vector{Int}
    binomial::Matrix{Int}
    blocks::Dict{NTuple{6,Int},_SpinZBlock}
    states::Vector{FermionConfiguration{UInt64}}
    identity::ConfigurationSpaceIdentity
end

function _spin_z_layout(n_bath::Integer, n_impurity::Integer, reference::BathReference,
                        target_charge::Integer, policy::Union{StrictChargeTransfer,RectangularChargeTransfer},
                        pairs::Tuple)
    nb, ni, N = Int(n_bath), Int(n_impurity), Int(target_charge)
    nb == length(reference.occupied) || throw(ArgumentError("BathReference length mismatch"))
    nb >= 0 && ni >= 0 || throw(ArgumentError("mode counts must be nonnegative"))
    nb <= typemax(Int) - ni || throw(OverflowError("mode count addition exceeds Int"))
    nbits = nb + ni
    0 <= N <= nbits || throw(ArgumentError("target charge outside physical range"))
    iseven(nbits) && length(pairs) == nbits ÷ 2 || throw(ArgumentError("spin pairs must cover every mode"))
    spin = zeros(Int, nbits)
    ordered = Vector{NTuple{2,Int}}(undef, length(pairs))
    for (j, pair) in enumerate(pairs)
        pair isa Tuple{Integer,Integer} || throw(ArgumentError("a spin pair must be an (up, down) tuple of mode indices"))
        up, down = pair
        1 <= up <= nbits && 1 <= down <= nbits || throw(ArgumentError("spin pair mode outside physical range"))
        (up <= ni) == (down <= ni) || throw(ArgumentError("spin pair crosses the impurity-bath boundary"))
        up != down && spin[up] == spin[down] == 0 || throw(ArgumentError("spin pairs must be disjoint"))
        spin[up] = 1
        spin[down] = 2
        ordered[j] = (Int(up), Int(down))
    end
    groups = ntuple(_ -> Int[], Val(6))
    for mode in eachindex(spin)
        first = mode <= ni ? 4 : reference.occupied[mode - ni] ? 0 : 2
        push!(groups[first + spin[mode]], mode)
    end
    lv = length(groups[1]) + length(groups[2])
    effective = policy isa StrictChargeTransfer ? StrictChargeTransfer(min(policy.max_order, nb)) :
        RectangularChargeTransfer(min(policy.max_holes, lv), min(policy.max_particles, nb - lv))
    (nb=nb, ni=ni, N=N, policy=effective, pairs=Tuple(ordered), groups=groups)
end

function _foreach_spin_z_block(f, sizes::NTuple{6,Int}, N::Int, two_sz::Int, policy)
    vu, vd, cu, cd, iu, id = sizes
    sz_limit = min(N, sum(sizes) - N)
    -sz_limit <= two_sz <= sz_limit && iseven(N + two_sz) || return
    nu = (N + two_sz) ÷ 2
    du, dd = nu - vu, N - nu - vd
    if policy isa StrictChargeTransfer
        hcap = pcap = totalcap = policy.max_order
    else
        hcap, pcap = policy.max_holes, policy.max_particles
        totalcap = hcap + pcap
    end
    for hu in max(0, -du):min(vu, hcap, iu + cu - du),
        hd in max(0, -dd):min(vd, hcap - hu, id + cd - dd)
        pc = min(pcap, totalcap - hu - hd)
        for pu in max(0, du + hu - iu):min(cu, du + hu, pc),
            pd in max(0, dd + hd - id):min(cd, dd + hd, pc - pu)
            f((hu, hd, pu, pd, du + hu - pu, dd + hd - pd))
        end
    end
    nothing
end

function _spin_z_dimension(sizes::NTuple{6,Int}, N::Int, two_sz::Int, policy)
    dim = big(0)
    _foreach_spin_z_block(sizes, N, two_sz, policy) do counts
        dim += prod(binomial(big(sizes[g]), counts[g]) for g in 1:6)
    end
    dim
end

"""Exact number of determinants in the given spin sector, without enumerating states."""
function spin_z_dimension(n_bath::Integer, n_impurity::Integer, reference::BathReference,
                          target_charge::Integer, policy::Union{StrictChargeTransfer,RectangularChargeTransfer},
                          pairs::Tuple, two_sz::Int)::BigInt
    layout = _spin_z_layout(n_bath, n_impurity, reference, target_charge, policy, pairs)
    _spin_z_dimension(map(length, layout.groups), layout.N, two_sz, layout.policy)
end

function SpinZSpace(n_bath::Integer, n_impurity::Integer, reference::BathReference,
                    target_charge::Integer, policy::Union{StrictChargeTransfer,RectangularChargeTransfer},
                    pairs::Tuple, two_sz::Int)
    nb, ni, N, effective, ordered_pairs, groups = _spin_z_layout(n_bath, n_impurity, reference, target_charge, policy, pairs)
    sizes = map(length, groups)
    dim = _spin_z_dimension(sizes, N, two_sz, effective)
    dim <= typemax(Int) || throw(OverflowError("spin-sector dimension exceeds Int"))
    states = FermionConfiguration{UInt64}[]
    sizehint!(states, Int(dim))
    blocks = Dict{NTuple{6,Int},_SpinZBlock}()
    nbits = nb + ni
    nwords = cld(nbits, 64)
    masks = ntuple(_ -> zeros(UInt64, nwords), Val(6))
    position = zeros(Int, nbits)
    for g in 1:6, (i, mode) in enumerate(groups[g])
        masks[g][_word_of(mode)] |= _bit_of(mode)
        position[mode] = i
    end
    reference_words = masks[1] .| masks[2]
    words = similar(reference_words)
    kmax = 0
    _foreach_spin_z_block(sizes, N, two_sz, effective) do counts
        dimensions = ntuple(g -> _checked_binom(sizes[g], counts[g]), Val(6))
        blocks[counts] = _SpinZBlock(dimensions, length(states))
        for g in 1:6
            kmax = max(kmax, min(counts[g], sizes[g] - counts[g]))
        end
        subsets = ntuple(g -> _subset_combinations(sizes[g], counts[g]), Val(6))
        for selected in Iterators.product(subsets...)
            copyto!(words, reference_words)
            for g in 1:6, i in selected[g]
                mode = groups[g][i]
                words[_word_of(mode)] ⊻= _bit_of(mode)
            end
            push!(states, FermionConfiguration(words, nbits))
        end
    end
    policy_key = effective isa StrictChargeTransfer ? (:strict, effective.max_order) :
        (:rectangular, effective.max_holes, effective.max_particles)
    ref_key = (reference.occupied, reference.mu_ref, reference.atol, reference.rtol,
               reference.tie_policy, reference.tie_occupations)
    identity = ConfigurationSpaceIdentity(nb, ni, ref_key, N, (policy_key..., :spin_z, ordered_pairs, two_sz),
                                          :spin_z_colex_product_one_based)
    SpinZSpace(nb, ni, reference, N, effective, ordered_pairs, two_sz, sizes, masks, position,
               _rank_binomial_table(maximum(sizes), kmax), blocks, states, identity)
end

struct _SpinZCombinadicRanker
    space::SpinZSpace
end

ProductCombinadicRanker(space::SpinZSpace) = _SpinZCombinadicRanker(space)

dimension(space::SpinZSpace) = length(space.states)
configurations(space::SpinZSpace) = space.states
config_identity(space::SpinZSpace) = space.identity
Base.length(space::SpinZSpace) = dimension(space)
Base.getindex(space::SpinZSpace, i::Int) = space.states[i]
unrank(space::SpinZSpace, i::Int) = space[i]
dimension(r::_SpinZCombinadicRanker) = dimension(r.space)
config_identity(r::_SpinZCombinadicRanker) = config_identity(r.space)
unrank(r::_SpinZCombinadicRanker, i::Int) = unrank(r.space, i)

"""
    configuration_words(space) -> Matrix{UInt64}

Occupation words of every configuration of `space`, one column per state in
rank order. Word-level kernels read this dense table instead of converting
each configuration to an arbitrary-precision bit pattern.
"""
function configuration_words(space::Union{ConfigSpace,SpinZSpace})
    nwords = cld(space.n_impurity + space.n_bath, 64)
    states = configurations(space)
    table = Matrix{UInt64}(undef, nwords, length(states))
    for (j, state) in enumerate(states)
        words = state.words
        for w in 1:nwords
            table[w, j] = words[w]
        end
    end
    table
end

@inline _spin_z_bits(x::UInt64, mask::UInt64, hole::Bool) = (hole ? ~x : x) & mask

function _spin_z_count(words, mask::Vector{UInt64}, hole::Bool)
    count = 0
    @inbounds for w in eachindex(mask)
        count += count_ones(_spin_z_bits(words[w], mask[w], hole))
    end
    count
end

function _spin_z_colex(words, mask::Vector{UInt64}, hole::Bool, position::Vector{Int}, binomial::Matrix{Int})
    k = 0; r = 0
    @inbounds for w in eachindex(mask)
        bits = _spin_z_bits(words[w], mask[w], hole)
        base = (w - 1) << 6
        while bits != 0
            k += 1
            r += binomial[position[base + trailing_zeros(bits) + 1], k + 1]
            bits &= bits - 1
        end
    end
    r
end

function rank_words(r::_SpinZCombinadicRanker, words)
    space = r.space
    nwords = length(space.masks[1])
    length(words) == nwords || return 0
    used = (space.n_impurity + space.n_bath) & 63
    used != 0 && (words[nwords] >> used) != 0 && return 0
    counts = ntuple(g -> _spin_z_count(words, space.masks[g], g <= 2), Val(6))
    block = get(space.blocks, counts, nothing)
    block === nothing && return 0
    i = 0
    for g in 6:-1:1
        dim = block.dimensions[g]
        i *= dim
        dim == 1 && continue
        # Set complementation reverses colex rank. Rank the smaller subset
        # so the binomial table needs at most min(k, n-k) columns per factor.
        complement = counts[g] > space.sizes[g] - counts[g]
        ri = _spin_z_colex(words, space.masks[g], (g <= 2) ⊻ complement, space.position, space.binomial)
        i += complement ? dim - 1 - ri : ri
    end
    block.offset + i + 1
end

rank_words(space::SpinZSpace, words) = rank_words(ProductCombinadicRanker(space), words)

function rank(r::_SpinZCombinadicRanker, state::FermionConfiguration)
    state.nbits == r.space.n_impurity + r.space.n_bath || return 0
    state isa FermionConfiguration{UInt64} && return rank_words(r, state.words)
    rank_words(r, _config_from_bits(_bits(state), state.nbits).words)
end
rank(r::_SpinZCombinadicRanker, bits::Integer) = rank(r, _config_from_bits(bits, r.space.n_bath + r.space.n_impurity))
rank(space::SpinZSpace, state::Union{FermionConfiguration,Integer}) = rank(ProductCombinadicRanker(space), state)
tryrank(r::Union{SpinZSpace,_SpinZCombinadicRanker}, state) = begin
    i = rank(r, state)
    i == 0 ? nothing : i
end
