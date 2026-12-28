"""Spin-free generators and a Davidson diagonal; no determinant or CSF edge list."""
struct GUGAHamiltonian{T<:Number}
    terms::Vector{NormalizedFermionMonomial{T}}
    space::GUGASpace
    generators::Vector{_GUGATerm{T}}
    diagonal::Vector{Float64}
    segments::Array{Float64,5}
end

"""A single spinor component between two highest-weight sectors."""
struct GUGATransition{F<:Union{Create,Annihilate}} <: AbstractCITransition
    factors::Tuple{F}
    source::GUGASpace
    destination::GUGASpace
    orbital::Int
    allowed::Bool
    segments::Array{Float64,5}
end

const GUGAOperator = Union{GUGAHamiltonian,GUGATransition}
Base.size(H::GUGAHamiltonian) = (length(H.space), length(H.space))
Base.size(A::GUGATransition) = (length(A.destination), length(A.source))
Base.size(A::GUGAOperator, d::Integer) = size(A)[d]
Base.eltype(::GUGAHamiltonian{T}) where {T} = T
Base.eltype(::GUGATransition) = Float64
hermiticity_certificate(H::GUGAHamiltonian) = hermiticity_certificate(H.terms)
function diagonal!(d::AbstractVector, H::GUGAHamiltonian, workspace=nothing)
    length(d) == length(H.space) || throw(DimensionMismatch("GUGA diagonal length"))
    copyto!(d, H.diagonal)
end

@inline _walks(space, a) = space.offsets[a]:(space.offsets[a+1] - 1)

function _guga_hamiltonian(space, ms::Vector{NormalizedFermionMonomial{T}}) where {T}
    w = _segment_table(length(space.pairs))
    generators = _GUGATerm{T}[]
    diagonal = zeros(Float64, length(space))
    # Split off the normal-ordering contraction before testing whether
    # the product itself can act. E_rs can be blocked even when E_ps isn't.
    for term in _guga_terms(ms, space.pairs)
        p, q, r, s = term.p, term.q, term.r, term.s
        h = term.coefficient
        if q == r && p != s
            push!(generators, _GUGATerm(-h, p, s, 0, 0))
        end
        density = p == q && r == s
        exchange = p == s && q == r
        density || push!(generators, term)
        density || exchange || continue
        for a in axes(space.occupations, 2)
            occ = view(space.occupations, :, a)
            for i in _walks(space, a)
                if density
                    value = Int(occ[p]) * (r == 0 ? 1 : Int(occ[r]))
                else
                    walk = view(space.spins, :, i)
                    value = _double_walk(w, occ, walk, walk, p, q, r, s)
                end
                exchange && (value -= occ[p])
                diagonal[i] += real(h) * value
            end
        end
    end
    GUGAHamiltonian(ms, space, generators, diagonal, w)
end

function compile_hamiltonian(space::GUGASpace, terms::AbstractVector{<:NormalizedFermionMonomial};
                             threads::Integer=Threads.nthreads())
    _compile_threads(threads)
    ms = normalize_monomials(terms)
    hermiticity_certificate(ms) || throw(ArgumentError("GUGA requires a Hermitian Hamiltonian"))
    certify_spin_symmetry(ms, space.pairs; su2=true)
    _guga_hamiltonian(space, ms)
end

function compile_transition(source::GUGASpace, destination::GUGASpace,
                            factors::Tuple; threads::Integer=Threads.nthreads())
    _compile_threads(threads)
    length(factors) == 1 && first(factors) isa Union{Create,Annihilate} ||
        throw(ArgumentError("GUGA transitions require a single creation or annihilation operator"))
    source.pairs == destination.pairs && source.n_impurity == destination.n_impurity &&
        source.reference == destination.reference ||
        throw(ArgumentError("GUGA transition spaces must share mode order, spin pairs and reference"))
    f = only(factors)
    change = f isa Create ? 1 : -1
    destination.target_charge == source.target_charge + change ||
        throw(ArgumentError("fermion operator does not connect the requested charges"))
    orbital = findfirst(pair -> f.index in pair, source.pairs)
    orbital === nothing && throw(ArgumentError("mode outside GUGA space"))
    spin = source.pairs[orbital][1] == f.index ? 1 : -1
    allowed = destination.two_s == source.two_s + change * spin
    GUGATransition(factors, source, destination, orbital, allowed, _segment_table(length(source.pairs)))
end

_output_space(A::GUGAHamiltonian) = A.space
_output_space(A::GUGATransition) = A.destination

function action_workspace(A::GUGAOperator, block_columns::Integer=1; policy=ActionPolicy())
    block_columns > 0 || throw(ArgumentError("block_columns must be positive"))
    # One occupation pattern per task. The entire input block shares a walk.
    ActionWorkspace(zeros(UInt8, length(_output_space(A).pairs) * policy.thread_count),
                    policy, A, nothing, ReentrantLock())
end
transition_workspace_bytes(A::GUGATransition, columns::Integer=1) =
    big(length(A.destination.pairs))

@inline function _hop!(occ, p, q)
    occ[q] == 0 && return false
    p == q && return true
    occ[p] == 2 && return false
    occ[q] -= 0x01
    occ[p] += 0x01
    true
end

@inline function _add_row!(Y, X, i, j, h)
    @inbounds for k in axes(X, 2)
        Y[i, k] += h * X[j, k]
    end
end

# Gather by output occupation pattern. Generate the column of H at that
# pattern and conjugate it; Hermiticity then gives the desired row.
function _guga_rows!(Y, H::GUGAHamiltonian, X, α, β, neighbor, patterns)
    space = H.space
    @inbounds for a in patterns
        occ = view(space.occupations, :, a)
        rows = _walks(space, a)
        for i in rows, k in axes(X, 2)
            y = α * H.diagonal[i] * X[i, k]
            Y[i, k] = iszero(β) ? y : y + β * Y[i, k]
        end
        copyto!(neighbor, occ)
        for term in H.generators
            p, q, r, s = term.p, term.q, term.r, term.s
            p == s && q == r && length(rows) == 1 && continue
            r != 0 && !_hop!(neighbor, r, s) && continue
            b = _hop!(neighbor, p, q) ? guga_pattern(space, neighbor) : 0
            neighbor[p], neighbor[q] = occ[p], occ[q]
            if r != 0
                neighbor[r], neighbor[s] = occ[r], occ[s]
            end
            b == 0 && continue
            h = α * conj(term.coefficient) * (space.phases[a] * space.phases[b])
            for i in rows, j in _walks(space, b)
                i == j && continue # already in the Davidson diagonal
                ket, bra = view(space.spins, :, i), view(space.spins, :, j)
                weight = r == 0 ? _single_walk(H.segments, occ, ket, bra, p, q) :
                                  _double_walk(H.segments, occ, ket, bra, p, q, r, s)
                iszero(weight) || _add_row!(Y, X, i, j, h * weight)
            end
        end
    end
end

function _guga_rows!(Y, A::GUGATransition, X, α, β, neighbor, patterns)
    src, dst = A.source, A.destination
    # Gather with the adjoint spinor. An open walk carries parity from
    # the site to the right boundary; convert it to left-string parity.
    create = only(A.factors) isa Annihilate
    far = length(neighbor) + 1
    p, q = create ? (A.orbital, far) : (far, A.orbital)
    sign = isodd(dst.target_charge) ⊻ !create ? -1 : 1
    @inbounds for a in patterns
        rows = _walks(dst, a)
        for i in rows, k in axes(X, 2)
            Y[i, k] = iszero(β) ? zero(eltype(Y)) : β * Y[i, k]
        end
        A.allowed || continue
        occ = view(dst.occupations, :, a)
        n = Int(occ[A.orbital]) + (create ? 1 : -1)
        0 <= n <= 2 || continue
        copyto!(neighbor, occ)
        neighbor[A.orbital] = n
        b = guga_pattern(src, neighbor)
        b == 0 && continue
        h = α * (sign * dst.phases[a] * src.phases[b])
        for i in rows, j in _walks(src, b)
            weight = _single_walk(A.segments, occ, view(dst.spins, :, i),
                                  view(src.spins, :, j), p, q)
            iszero(weight) || _add_row!(Y, X, i, j, h * weight)
        end
    end
end

function LinearAlgebra.mul!(Y::AbstractVecOrMat, A::GUGAOperator, X::AbstractVecOrMat,
                            α::Number=1, β::Number=0, ws=action_workspace(A))
    size(Y, 1) == size(A, 1) && size(X, 1) == size(A, 2) && size(X, 2) == size(Y, 2) ||
        throw(DimensionMismatch("GUGA action shape"))
    Base.mightalias(Y, X) && throw(ArgumentError("GUGA input and output overlap"))
    isfinite(α) && isfinite(β) || throw(ArgumentError("GUGA action coefficients must be finite"))
    ws.operator === A || throw(ArgumentError("action workspace belongs to a different GUGA operator"))
    Base.trylock(ws.gate) || throw(ArgumentError("action workspace is busy"))
    try
        policy = ws.policy
        space = _output_space(A)
        n, npatterns = size(space.occupations)
        if policy.execution_mode isa ThreadedRows && policy.thread_count > 1
            nt = min(policy.thread_count, npatterns)
            @sync for tid in 1:nt
                part = (fld((tid-1)*npatterns, nt)+1):fld(tid*npatterns, nt)
                scratch = view(ws.scratch, (tid-1)*n+1:tid*n)
                Threads.@spawn _guga_rows!(Y, A, X, α, β, scratch, part)
            end
        else
            _guga_rows!(Y, A, X, α, β, view(ws.scratch, 1:n), 1:npatterns)
        end
    finally
        Base.unlock(ws.gate)
    end
    Y
end
