struct EnergyConvention
    included_mu::Float64
    function EnergyConvention(included_mu::Real)
        μ = Float64(included_mu)
        isfinite(μ) || throw(ArgumentError("included_mu must be finite"))
        new(μ)
    end
end

struct BathReference
    occupied::Tuple{Vararg{Bool}}
    mu_ref::Union{Nothing,Float64}
    atol::Float64
    rtol::Float64
    tie_policy::Symbol
    tie_occupations::Union{Nothing,Tuple{Vararg{Bool}}}
    function BathReference(occupied::AbstractVector{Bool}; mu_ref=nothing,
                           reference_atol::Real=0, reference_rtol::Real=0,
                           tie_policy::Symbol=:explicit, tie_occupations=nothing)
        a, r = Float64(reference_atol), Float64(reference_rtol)
        a >= 0 && r >= 0 && isfinite(a) && isfinite(r) || throw(ArgumentError("invalid reference tolerances"))
        mu = mu_ref === nothing ? nothing : Float64(mu_ref)
        mu === nothing || isfinite(mu) || throw(ArgumentError("mu_ref must be finite"))
        tie_policy in (:explicit, :reject) || throw(ArgumentError("tie_policy must be :explicit or :reject"))
        ties = tie_occupations === nothing ? nothing : Tuple(Bool.(tie_occupations))
        ties === nothing || length(ties) == length(occupied) || throw(ArgumentError("tie occupation length mismatch"))
        new(Tuple(Bool.(occupied)), mu, a, r, tie_policy, ties)
    end
end
canonical_bytes(x::BathReference) = canonical_bytes((:BathReference, x.occupied, x.mu_ref, x.atol, x.rtol, x.tie_policy, x.tie_occupations))

struct RejectTie end
struct ExplicitTieOccupations
    occupations::BitVector
    function ExplicitTieOccupations(values::AbstractVector{Bool})
        new(BitVector(values))
    end
end

function fermi_reference(epsilon::AbstractVector{<:Real}, convention::EnergyConvention,
                         mu_ref::Real; reference_atol::Real=0,
                         reference_rtol::Real=0, tie_policy=RejectTie())
    μr = Float64(mu_ref); isfinite(μr) || throw(ArgumentError("mu_ref must be finite"))
    a, r = Float64(reference_atol), Float64(reference_rtol)
    a >= 0 && r >= 0 && isfinite(a) && isfinite(r) || throw(ArgumentError("invalid reference tolerance"))
    occ = falses(length(epsilon)); tied = Int[]
    for q in eachindex(epsilon)
        e = Float64(epsilon[q]) + convention.included_mu
        isfinite(e) || throw(ArgumentError("nonfinite bath energy"))
        tol = a + r * max(1.0, abs(e), abs(μr))
        if e < μr - tol
            occ[q] = true
        elseif e > μr + tol
            occ[q] = false
        else
            push!(tied, q)
        end
    end
    if !isempty(tied)
        tie_policy isa ExplicitTieOccupations || throw(ArgumentError("bath reference tie requires explicit occupations"))
        length(tie_policy.occupations) == length(epsilon) || throw(ArgumentError("tie occupation length mismatch"))
        for q in tied
            occ[q] = tie_policy.occupations[q]
        end
    end
    ties = tie_policy isa ExplicitTieOccupations ? tie_policy.occupations : nothing
    BathReference(occ; mu_ref=μr, reference_atol=a, reference_rtol=r,
                  tie_policy=isempty(tied) ? :explicit : :explicit,
                  tie_occupations=ties)
end

struct StrictChargeTransfer
    max_order::Int
    function StrictChargeTransfer(max_order::Integer)
        max_order >= 0 || throw(ArgumentError("max_order must be nonnegative"))
        new(Int(max_order))
    end
end
struct RectangularChargeTransfer
    max_holes::Int
    max_particles::Int
    function RectangularChargeTransfer(max_holes::Integer, max_particles::Integer)
        max_holes >= 0 && max_particles >= 0 || throw(ArgumentError("charge-transfer caps must be nonnegative"))
        new(Int(max_holes), Int(max_particles))
    end
end

struct ConfigurationSpaceIdentity
    n_bath::Int
    n_impurity::Int
    reference::Tuple
    target_charge::Int
    policy::Tuple
    rank_convention::Symbol
end
canonical_bytes(x::ConfigurationSpaceIdentity) = canonical_bytes((:ConfigurationSpaceIdentity, x.n_bath, x.n_impurity, x.reference, x.target_charge, x.policy, x.rank_convention))
Base.:(==)(a::ConfigurationSpaceIdentity, b::ConfigurationSpaceIdentity) = a.n_bath == b.n_bath && a.n_impurity == b.n_impurity && a.reference == b.reference && a.target_charge == b.target_charge && a.policy == b.policy && a.rank_convention == b.rank_convention
Base.hash(a::ConfigurationSpaceIdentity, h::UInt) = hash((a.n_bath, a.n_impurity, a.reference, a.target_charge, a.policy, a.rank_convention), h)

struct BlockInfo
    nh::Int
    np::Int
    nf::Int
    hole_dim::Int
    particle_dim::Int
    impurity_dim::Int
    offset::Int
end

struct ConfigSpace
    n_bath::Int
    n_impurity::Int
    reference::BathReference
    target_charge::Int
    policy::Union{StrictChargeTransfer,RectangularChargeTransfer}
    blocks::Vector{BlockInfo}
    states::Vector{FermionConfiguration{UInt64}}
    index::Dict{FermionConfiguration{UInt64},Int}
    identity::ConfigurationSpaceIdentity
end

# Both helpers keep the running value below `typemax(Int)` and multiply it by
# one `Int`, so the exact intermediate always fits in `Int128`.
function _checked_binom(n::Int, k::Int)
    0 <= k <= n || return 0
    k = min(k, n-k); value = Int128(1)
    for i in 1:k
        value = (value * (n-k+i)) ÷ i
        value > typemax(Int) && throw(OverflowError("binomial dimension exceeds Int"))
    end
    Int(value)
end
function _checked_product(xs::Int...)
    p = Int128(1)
    for x in xs
        x >= 0 || throw(ArgumentError("negative factor")); p *= x
        p > typemax(Int) && throw(OverflowError("configuration dimension exceeds Int"))
    end
    Int(p)
end

"All `k`-subsets of `1:n` in colex order, i.e. by increasing `_colex_rank`."
function _subset_combinations(n::Int, k::Int)
    out = Vector{Vector{Int}}()
    (k < 0 || k > n) && return out
    sizehint!(out, _checked_binom(n, k))
    current = collect(1:k)
    while true
        push!(out, copy(current))
        # Colex successor: advance the lowest element that can move up by one
        # and reset everything below it.
        j = 1
        while j <= k && current[j] + 1 == (j == k ? n + 1 : current[j + 1])
            j += 1
        end
        j > k && break
        current[j] += 1
        for i in 1:j-1
            current[i] = i
        end
    end
    out
end
_colex_rank(s::Vector{Int}) = sum((_checked_binom(x - 1, j) for (j, x) in enumerate(s)); init=0)

function ConfigSpace(n_bath::Integer, n_impurity::Integer, reference::BathReference,
                     target_charge::Integer, policy::Union{StrictChargeTransfer,RectangularChargeTransfer})
    nb, ni, N = Int(n_bath), Int(n_impurity), Int(target_charge)
    nb == length(reference.occupied) || throw(ArgumentError("BathReference length mismatch"))
    nb >= 0 && ni >= 0 || throw(ArgumentError("mode counts must be nonnegative"))
    nb <= typemax(Int) - ni || throw(OverflowError("mode count addition exceeds Int"))
    0 <= N <= nb + ni || throw(ArgumentError("target charge outside physical range"))
    effective = policy isa StrictChargeTransfer ? StrictChargeTransfer(min(policy.max_order, nb)) : RectangularChargeTransfer(min(policy.max_holes, nb), min(policy.max_particles, nb))
    occinds = findall(reference.occupied); empinds = findall(!, reference.occupied)
    lv, lc = length(occinds), length(empinds)
    effective = effective isa StrictChargeTransfer ? StrictChargeTransfer(min(effective.max_order, lv + lc)) : RectangularChargeTransfer(min(effective.max_holes, lv), min(effective.max_particles, lc))
    blocks = BlockInfo[]; states = FermionConfiguration{UInt64}[]; index = Dict{FermionConfiguration{UInt64},Int}(); offset = 0
    nbits = ni + nb
    reference_words = zeros(UInt64, cld(nbits, 64))
    for q in 1:nb
        reference.occupied[q] && (reference_words[_word_of(ni + q)] |= _bit_of(ni + q))
    end
    bath_words = similar(reference_words); words = similar(reference_words)
    for nh in 0:lv, np in 0:lc
        allowed = effective isa StrictChargeTransfer ? nh + np <= effective.max_order : nh <= effective.max_holes && np <= effective.max_particles
        allowed || continue
        nf = N - lv + nh - np
        0 <= nf <= ni || continue
        hd, pd, fd = _checked_binom(lv, nh), _checked_binom(lc, np), _checked_binom(ni, nf)
        dim = _checked_product(hd, pd, fd)
        block = BlockInfo(nh, np, nf, hd, pd, fd, offset)
        push!(blocks, block)
        hs, ps, fs = _subset_combinations(lv, nh), _subset_combinations(lc, np), _subset_combinations(ni, nf)
        sizehint!(states, length(states) + dim); sizehint!(index, length(states) + dim)
        for h in hs, p in ps
            copyto!(bath_words, reference_words)
            for x in h
                mode = ni + occinds[x]; bath_words[_word_of(mode)] &= ~_bit_of(mode)
            end
            for x in p
                mode = ni + empinds[x]; bath_words[_word_of(mode)] |= _bit_of(mode)
            end
            for f in fs
                copyto!(words, bath_words)
                for a in f
                    words[_word_of(a)] |= _bit_of(a)
                end
                c = FermionConfiguration(words, nbits)
                push!(states, c); index[c] = length(states)
            end
        end
        offset += dim
    end
    ident = ConfigurationSpaceIdentity(nb, ni, (Tuple(reference.occupied), reference.mu_ref, reference.atol, reference.rtol, reference.tie_policy, reference.tie_occupations), N,
        effective isa StrictChargeTransfer ? (:strict, effective.max_order) : (:rectangular, effective.max_holes, effective.max_particles), :colex_product_one_based)
    ConfigSpace(nb, ni, reference, N, effective, blocks, states, index, ident)
end

ConfigSpace(n_bath::Integer, n_impurity::Integer, occupied::AbstractVector{Bool}, target_charge::Integer, policy) = ConfigSpace(n_bath, n_impurity, BathReference(occupied), target_charge, policy)
dimension(space::ConfigSpace) = length(space.states)
configurations(space::ConfigSpace) = space.states
config_identity(space::ConfigSpace) = space.identity
block_infos(space::ConfigSpace) = space.blocks
Base.length(space::ConfigSpace) = dimension(space)
Base.getindex(space::ConfigSpace, i::Int) = space.states[i]

function rank(space::ConfigSpace, state::FermionConfiguration)
    get(space.index, state, 0)
end
function rank(space::ConfigSpace, bits::Integer)
    rank(space, _config_from_bits(bits, space.n_bath + space.n_impurity))
end
tryrank(space::ConfigSpace, state) = begin r = rank(space, state); r == 0 ? nothing : r end
function unrank(space::ConfigSpace, i::Int)
    1 <= i <= length(space) || throw(BoundsError(space, i)); space.states[i]
end

struct SortedRanker{S<:ConfigSpace}
    space::S
end

"""
    ProductCombinadicRanker(space)

Closed-form ranker for the `:colex_product_one_based` convention.  The rank of
a configuration is computed from its 64-bit words with population counts and
a binomial table, without a dictionary lookup and without allocating.
"""
struct ProductCombinadicRanker{S<:ConfigSpace}
    space::S
    impurity_mask::Vector{UInt64}
    hole_mask::Vector{UInt64}        # bath modes occupied in the reference
    particle_mask::Vector{UInt64}    # bath modes empty in the reference
    position::Vector{Int}            # mode -> one-based position inside its class
    binomial::Matrix{Int}            # binomial[n + 1, k + 1]; -1 where it exceeds Int
    block_of::Matrix{Int}            # block_of[nh + 1, np + 1]; 0 where no block exists
end

function ProductCombinadicRanker(space::S) where {S<:ConfigSpace}
    ni, nb = space.n_impurity, space.n_bath
    nwords = cld(ni + nb, 64)
    impurity_mask, hole_mask, particle_mask = zeros(UInt64, nwords), zeros(UInt64, nwords), zeros(UInt64, nwords)
    position = zeros(Int, ni + nb)
    for a in 1:ni
        impurity_mask[_word_of(a)] |= _bit_of(a); position[a] = a
    end
    lv = 0; lc = 0
    for q in 1:nb
        mode = ni + q
        if space.reference.occupied[q]
            lv += 1; hole_mask[_word_of(mode)] |= _bit_of(mode); position[mode] = lv
        else
            lc += 1; particle_mask[_word_of(mode)] |= _bit_of(mode); position[mode] = lc
        end
    end
    max_nh = maximum((b.nh for b in space.blocks); init=0)
    max_np = maximum((b.np for b in space.blocks); init=0)
    max_nf = maximum((b.nf for b in space.blocks); init=0)
    block_of = zeros(Int, max_nh + 1, max_np + 1)
    for (id, b) in enumerate(space.blocks)
        block_of[b.nh + 1, b.np + 1] = id
    end
    # Pascal's triangle up to the largest class and the largest subset any
    # block uses.  Entries beyond Int are marked -1; a configuration inside
    # the space only ever reads entries bounded by its block dimensions.
    nmax, kmax = max(ni, lv, lc), max(max_nh, max_np, max_nf)
    binomial = zeros(Int, nmax + 1, kmax + 1)
    for n in 0:nmax
        binomial[n + 1, 1] = 1
        for k in 1:min(n, kmax)
            a, b = binomial[n, k], binomial[n, k + 1]
            value, overflow = Base.Checked.add_with_overflow(a, b)
            binomial[n + 1, k + 1] = (a < 0 || b < 0 || overflow) ? -1 : value
        end
    end
    ProductCombinadicRanker{S}(space, impurity_mask, hole_mask, particle_mask, position, binomial, block_of)
end
dimension(r::Union{SortedRanker,ProductCombinadicRanker}) = dimension(r.space)
config_identity(r::Union{SortedRanker,ProductCombinadicRanker}) = config_identity(r.space)
unrank(r::Union{SortedRanker,ProductCombinadicRanker}, i::Int) = unrank(r.space, i)
function rank(r::SortedRanker, state::FermionConfiguration)
    state.nbits == r.space.n_bath + r.space.n_impurity || return 0
    for (i, candidate) in enumerate(r.space.states)
        candidate == state && return i
    end
    0
end
rank(r::SortedRanker, bits::Integer) = rank(r, _config_from_bits(bits, r.space.n_bath + r.space.n_impurity))

"""
    rank_words(ranker, words) -> Int

One-based rank of the configuration whose occupation bits are held in the
64-bit `words` (any indexable collection with one entry per word of the
space), or `0` when the configuration lies outside the space.  This is the
allocation-free kernel behind `rank(::ProductCombinadicRanker, state)`; bits
above the last mode must be clear.
"""
function rank_words(r::ProductCombinadicRanker, words)
    nwords = length(r.impurity_mask)
    nh = 0; np = 0; nf = 0
    @inbounds for w in 1:nwords
        x = words[w]
        nf += count_ones(x & r.impurity_mask[w])
        nh += count_ones(~x & r.hole_mask[w])
        np += count_ones(x & r.particle_mask[w])
    end
    (nh < size(r.block_of, 1) && np < size(r.block_of, 2)) || return 0
    id = @inbounds r.block_of[nh + 1, np + 1]
    id == 0 && return 0
    block = @inbounds r.space.blocks[id]
    block.nf == nf || return 0
    # Colex rank of each occupied set: sum of binomial(position - 1, k) over
    # its members in increasing order, k counting from one.
    rh = 0; rp = 0; rf = 0; kh = 0; kp = 0; kf = 0
    @inbounds for w in 1:nwords
        x = words[w]; base = (w - 1) << 6
        bits = x & r.impurity_mask[w]
        while bits != 0
            kf += 1; rf += r.binomial[r.position[base + trailing_zeros(bits) + 1], kf + 1]
            bits &= bits - 1
        end
        bits = ~x & r.hole_mask[w]
        while bits != 0
            kh += 1; rh += r.binomial[r.position[base + trailing_zeros(bits) + 1], kh + 1]
            bits &= bits - 1
        end
        bits = x & r.particle_mask[w]
        while bits != 0
            kp += 1; rp += r.binomial[r.position[base + trailing_zeros(bits) + 1], kp + 1]
            bits &= bits - 1
        end
    end
    block.offset + rh * block.particle_dim * block.impurity_dim + rp * block.impurity_dim + rf + 1
end

"""
    configuration_words(space) -> Matrix{UInt64}

Occupation words of every configuration of `space`, one column per state in
rank order.  Word-level kernels read this dense table instead of converting
each configuration to an arbitrary-precision bit pattern.
"""
function configuration_words(space::ConfigSpace)
    nwords = cld(space.n_impurity + space.n_bath, 64)
    table = Matrix{UInt64}(undef, nwords, length(space.states))
    for (j, state) in enumerate(space.states)
        words = state.words
        for w in 1:nwords
            table[w, j] = words[w]
        end
    end
    table
end

function _product_rank(r::ProductCombinadicRanker, state::FermionConfiguration)
    state.nbits == r.space.n_impurity + r.space.n_bath || return 0
    state isa FermionConfiguration{UInt64} && return rank_words(r, state.words)
    rank_words(r, _config_from_bits(_bits(state), state.nbits).words)
end
rank(r::ProductCombinadicRanker, state::FermionConfiguration) = _product_rank(r, state)
rank(r::ProductCombinadicRanker, bits::Integer) = rank(r, _config_from_bits(bits, r.space.n_bath + r.space.n_impurity))
tryrank(r::Union{SortedRanker,ProductCombinadicRanker}, state) = begin x = rank(r, state); x == 0 ? nothing : x end

struct ProductAdditiveRanker
    weights::Vector{Int}
    counts::Dict{Tuple{Int,Int},Int}
    function ProductAdditiveRanker(weights::AbstractVector{<:Integer})
        ws = Int.(weights); isempty(ws) && throw(ArgumentError("weights cannot be empty"))
        d = Dict{Tuple{Int,Int},Int}((0, 0) => 1)
        for w in ws
            next = copy(d)
            for ((k, q), value) in d
                updated, overflow = Base.Checked.add_with_overflow(get(next, (k + 1, q + w), 0), value)
                overflow && throw(OverflowError("additive count exceeds Int"))
                next[(k + 1, q + w)] = updated
            end
            d = next
        end
        new(ws, d)
    end
end
ProductAdditiveRanker(weights::AbstractVector{<:AbstractFloat}) = throw(ArgumentError("additive action weights must be exact integers"))
charge_dimension(r::ProductAdditiveRanker, k::Integer, q::Integer) = get(r.counts, (Int(k), Int(q)), 0)
function charge_rank(r::ProductAdditiveRanker, subset::AbstractVector{<:Integer})
    inds = sort(Int.(subset)); k = length(inds)
    all(1 <= i <= length(r.weights) for i in inds) && allunique(inds) || throw(ArgumentError("subset contains invalid or duplicate indices"))
    q = sum(r.weights[inds]); charge_dimension(r, k, q) == 0 && throw(ArgumentError("subset charge is not represented"))
    rank = 0
    for i in 1:length(r.weights)
        i in inds && continue
        # Count lexicographically earlier choices using the exact suffix DP.
    end
    # Canonical colex order among fixed (k,q) subsets is obtained by filtering
    # the independent combination enumeration; it is intentionally simple.
    candidates = [s for s in _subset_combinations(length(r.weights), k) if sum(r.weights[s]) == q]
    pos = findfirst(==(inds), candidates); pos === nothing ? throw(ArgumentError("invalid subset")) : pos - 1
end
charge_unrank(r::ProductAdditiveRanker, k::Integer, q::Integer, zero_rank::Integer) = begin
    c = [s for s in _subset_combinations(length(r.weights), Int(k)) if sum(r.weights[s]) == q]
    0 <= zero_rank < length(c) || throw(BoundsError()); c[Int(zero_rank) + 1]
end

function full_fock_configuration(nbits::Int, occupied::AbstractVector{<:Integer})
    nbits >= 0 || throw(ArgumentError("negative nbits"))
    words = zeros(UInt64, cld(nbits, 64))
    for i in occupied
        1 <= i <= nbits || throw(ArgumentError("occupied orbital outside nbits"))
        words[_word_of(Int(i))] |= _bit_of(Int(i))
    end
    FermionConfiguration(words, nbits)
end
