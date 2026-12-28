"""A Hartree–Fock matrix and unbroadened poles of the dynamical self-energy."""
struct DiscreteSelfEnergy
    hartree_fock::Matrix{ComplexF64}
    poles::Vector{LehmannPole{ComplexF64}}
end

struct DiscreteSelfEnergyBudgetError{B<:Integer} <: Exception
    required_bytes::Int128
    max_bytes::B
end

Base.showerror(io::IO, err::DiscreteSelfEnergyBudgetError) =
    print(io, "discrete self-energy needs an estimated ", err.required_bytes,
          " bytes, exceeding max_bytes=", err.max_bytes)

# R = B†B. Equilibrate by the diagonal of each residue before revealing rank,
# so neither Boltzmann suppression nor a weak independent q channel sets the cutoff.
function _joint_pole_factor(R::AbstractMatrix)
    d = size(R, 1)
    scale = sqrt.(max.(0.0, real.(diag(R))))
    normalized = zeros(ComplexF64, d, d)
    for j in 1:d, i in 1:j
        if scale[i] > 0 && scale[j] > 0
            normalized[i, j] = ComplexF64(R[i, j]) / scale[i] / scale[j]
        end
    end
    values, vectors = LinearAlgebra.LAPACK.syev!('V', 'U', normalized)
    tol = d * eps(Float64) * last(values)
    first(values) >= -8tol || throw(ArgumentError("joint Lehmann residue is not positive semidefinite"))
    active = findall(>(tol), values)
    [sqrt(values[i]) * conj(vectors[j, i]) * scale[j] for i in active, j in 1:d]
end

"""
    symmetric_improved_estimator(poles; max_bytes, indices=nothing)

Compute the symmetric improved estimator (SIE) from thermally weighted joint
Lehmann residues for `[a; q]`, with `q = [a, H_int]`. The full `a` block must
satisfy the canonical anticommutator sum rule. `indices` selects and orders
the output principal submatrix; all `a` channels are eliminated regardless.

Factors of the residues give the joint response `[A Q]†(z - Ω)⁻¹[A Q]`.
With `U` an orthonormal complement to `A`, its Schur complement in the `a`
block is `(U†Q)†(z - U†ΩU)⁻¹(U†Q)`. This is the symmetric estimator without
inverting the joint response or assuming it has full rank.
"""
function symmetric_improved_estimator(poles::AbstractVector{<:LehmannPole}; max_bytes::Integer,
                                      indices::Union{Nothing,AbstractVector{<:Integer},Tuple{Vararg{Integer}}}=nothing)
    isempty(poles) && throw(ArgumentError("joint Lehmann poles cannot be empty"))
    d = size(first(poles).residue, 1)
    iseven(d) || throw(DimensionMismatch("joint Lehmann residues must have equal a and q blocks"))
    n = d ÷ 2
    selected = indices === nothing ? Base.OneTo(n) : collect(indices)
    k = length(selected)
    k > 0 && all(i -> 1 <= i <= n, selected) && allunique(selected) ||
        throw(ArgumentError("indices must be a nonempty selection of distinct impurity indices"))

    # Factor storage, A and Q, and small matrix/linear workspaces. Bound the
    # growing list as we go, before allocating the dense pole-space problem.
    complex_bytes = sizeof(ComplexF64)
    linear_bytes = 8 * complex_bytes * Int128(n)^2
    linear_bytes <= max_bytes || throw(DiscreteSelfEnergyBudgetError(linear_bytes, max_bytes))
    factors = Matrix{ComplexF64}[]
    m = 0
    for pole in poles
        size(pole.residue) == (d, d) || throw(DimensionMismatch("inconsistent joint Lehmann residue dimensions"))
        factor = _joint_pole_factor(pole.residue)
        m += size(factor, 1)
        linear_bytes += complex_bytes * Int128(size(factor, 1)) * (4n + 1)
        linear_bytes <= max_bytes || throw(DiscreteSelfEnergyBudgetError(linear_bytes, max_bytes))
        push!(factors, factor)
    end
    m >= n || throw(ArgumentError("joint a block does not satisfy the canonical sum rule"))

    A = Matrix{ComplexF64}(undef, m, n)
    Q = similar(A)
    energies = Vector{Float64}(undef, m)
    offset = 0
    for (pole, factor) in zip(poles, factors)
        rows = (offset + 1):(offset + size(factor, 1))
        @views A[rows, :] .= factor[:, 1:n]
        @views Q[rows, :] .= factor[:, (n + 1):d]
        energies[rows] .= pole.energy
        offset += size(factor, 1)
    end
    empty!(factors)
    isapprox(A' * A, I; atol=1e-7, rtol=0) ||
        throw(ArgumentError("joint a block does not satisfy the canonical sum rule"))
    static = Q' * A
    isapprox(static, static'; atol=1e-7, rtol=0) ||
        throw(ArgumentError("Hartree–Fock moment of joint Lehmann poles is not Hermitian"))
    hf = (static[selected, selected] + static[selected, selected]') / 2
    result = DiscreteSelfEnergy(hf, LehmannPole{ComplexF64}[])
    (m == n || all(iszero, view(Q, :, selected))) && return result

    r = m - n
    # An in-place Hermitian eigensolve needs no second square pole-space array.
    # Account for reflector and LAPACK workspace, and the retained residue payload.
    required_bytes = linear_bytes + complex_bytes *
        (Int128(m)^2 + Int128(r) * Int128(k)^2 + Int128(m) * (min(n, 36) + 128))
    required_bytes <= max_bytes || throw(DiscreteSelfEnergyBudgetError(required_bytes, max_bytes))
    basis = qr!(A).Q
    Ω = Matrix(Diagonal(ComplexF64.(energies)))
    lmul!(basis', Ω)
    rmul!(Ω, basis)
    complement = (n + 1):m
    values, _ = LinearAlgebra.LAPACK.syev!('V', 'U', view(Ω, complement, complement))

    # Reuse the same matrix to lift the eigenvectors into the original pole
    # space. This permits a local cancellation test for each coupling.
    modes = view(Ω, :, complement)
    view(modes, 1:n, :) .= 0
    lmul!(basis, modes)
    weight = Vector{ComplexF64}(undef, k)
    roundoff = (2m + 8n) * eps(Float64)
    for (i, energy) in enumerate(values)
        visible = false
        for (j, orbital) in enumerate(selected)
            coupling = 0.0 + 0.0im
            scale = 0.0
            for row in 1:m
                term = conj(Q[row, orbital]) * modes[row, i]
                coupling += term
                scale += abs(term)
            end
            weight[j] = coupling
            visible |= abs(coupling) > roundoff * scale
        end
        visible && push!(result.poles, LehmannPole(energy, weight * weight'))
    end
    result
end

"""Evaluate a discrete self-energy on a finite real or complex grid, excluding exact poles."""
function evaluate_self_energy(self_energy::DiscreteSelfEnergy, zgrid::AbstractVector{<:Number})
    n = size(self_energy.hartree_fock, 1)
    values = Array{ComplexF64,3}(undef, n, n, length(zgrid))
    for (i, z) in enumerate(zgrid)
        z64 = ComplexF64(z)
        isfinite(z64) || throw(ArgumentError("zgrid must contain only finite values"))
        block = view(values, :, :, i)
        block .= self_energy.hartree_fock
        for pole in self_energy.poles
            denominator = z64 - pole.energy
            iszero(denominator) && throw(ArgumentError("zgrid contains a self-energy pole at $(pole.energy)"))
            block .+= pole.residue ./ denominator
        end
    end
    values
end
