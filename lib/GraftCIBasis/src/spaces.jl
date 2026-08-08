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

function _checked_binom(n::Int, k::Int)
    0 <= k <= n || return 0
    k = min(k, n-k); value = big(1)
    for i in 1:k
        value = (value * (n-k+i)) ÷ i
        value > typemax(Int) && throw(OverflowError("binomial dimension exceeds Int"))
    end
    Int(value)
end
function _checked_product(xs::Int...)
    p = big(1)
    for x in xs
        x >= 0 || throw(ArgumentError("negative factor")); p *= x
        p > typemax(Int) && throw(OverflowError("configuration dimension exceeds Int"))
    end
    Int(p)
end

function _subset_combinations(n::Int, k::Int)
    (k < 0 || k > n) && return Vector{Vector{Int}}()
    out = Vector{Vector{Int}}()
    function rec(start::Int, left::Int, cur::Vector{Int})
        if left == 0
            push!(out, copy(cur)); return
        end
        for x in start:(n-left+1)
            push!(cur, x); rec(x+1, left-1, cur); pop!(cur)
        end
    end
    rec(1, k, Int[])
    sort!(out, by=s -> _colex_rank(s))
    out
end
_colex_rank(s::Vector{Int}) = sum(_checked_binom(x - 1, j) for (j, x) in enumerate(s))

function _setbit!(bits::BigInt, i::Int)
    bits | (big(1) << (i - 1))
end
function _state_from_parts(nimp::Int, ref, holes::Vector{Int}, particles::Vector{Int}, impurity::Vector{Int})
    bits = big(0)
    for q in eachindex(ref)
        ref[q] && (bits = _setbit!(bits, nimp + q))
    end
    for q in holes
        bits &= ~(big(1) << (nimp + q - 1))
    end
    for q in particles
        bits = _setbit!(bits, nimp + q)
    end
    for a in impurity
        bits = _setbit!(bits, a)
    end
    bits
end

function ConfigSpace(n_bath::Integer, n_impurity::Integer, reference::BathReference,
                     target_charge::Integer, policy::Union{StrictChargeTransfer,RectangularChargeTransfer})
    nb, ni, N = Int(n_bath), Int(n_impurity), Int(target_charge)
    nb == length(reference.occupied) || throw(ArgumentError("BathReference length mismatch"))
    nb >= 0 && ni >= 0 || throw(ArgumentError("mode counts must be nonnegative"))
    0 <= N <= nb + ni || throw(ArgumentError("target charge outside physical range"))
    effective = policy isa StrictChargeTransfer ? StrictChargeTransfer(min(policy.max_order, nb)) : RectangularChargeTransfer(min(policy.max_holes, nb), min(policy.max_particles, nb))
    occinds = findall(reference.occupied); empinds = findall(!, reference.occupied)
    lv, lc = length(occinds), length(empinds)
    effective = effective isa StrictChargeTransfer ? StrictChargeTransfer(min(effective.max_order, lv + lc)) : RectangularChargeTransfer(min(effective.max_holes, lv), min(effective.max_particles, lc))
    blocks = BlockInfo[]; states = FermionConfiguration{UInt64}[]; index = Dict{FermionConfiguration{UInt64},Int}(); offset = 0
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
        for h in hs, p in ps, f in fs
            hole_modes = [occinds[x] for x in h]; particle_modes = [empinds[x] for x in p]
            c = _config_from_bits(_state_from_parts(ni, reference.occupied, hole_modes, particle_modes, f), ni + nb)
            push!(states, c); index[c] = length(states)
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

const SortedRanker = ConfigSpace
const ProductCombinadicRanker = ConfigSpace

function full_fock_configuration(nbits::Int, occupied::AbstractVector{<:Integer})
    bits = big(0)
    for i in occupied
        bits |= big(1) << (i - 1)
    end
    _config_from_bits(bits, nbits)
end
