"""
    CIBathFrame(problem, reference, W; spin_pairing=nothing)

Freeze a supplied bath rotation, `b = W * b_rot`. Columns keep the occupied
slots of the supplied star reference. With a SpinPairing, W is spatial in
bath-pair order; otherwise it is in full BathOrbitals order. The stored
`rotation`, `h`, and `V` are always full spin-mode matrices. Treat these
arrays as read-only. Pass the frame in place of a reference to CISolver.
"""
struct CIBathFrame
    rotation::Matrix{ComplexF64}
    h::Matrix{ComplexF64}
    V::Matrix{ComplexF64}
    reference::BathReference
    bath_id::String
    provenance::NamedTuple
    diagnostics::NamedTuple
end

function _bath_matrices(problem, ::Nothing)
    layout = GraftImpurityProblems.problem_layout(problem)
    partition = GraftImpurityProblems.problem_partition(problem)
    names = GraftImpurityFoundations.block_names(partition)
    orbitals = GraftImpurityBaths.bath_orbitals(problem.bath)
    V = zeros(ComplexF64, length(GraftImpurityFoundations.flavors(layout)), length(orbitals))
    for q in eachindex(orbitals.energies)
        flavors = GraftImpurityFoundations.block_flavors(partition, names[orbitals.block_indices[q]])
        for (i, flavor) in enumerate(flavors)
            V[GraftImpurityFoundations.flavor_index(layout, flavor), q] = orbitals.couplings[q][i]
        end
    end
    (; h=Diagonal(orbitals.energies), V)
end

function _bath_matrices(problem, frame::CIBathFrame)
    frame.bath_id == canonical_identity(problem.bath) ||
        throw(ArgumentError("bath frame belongs to a different star"))
    (; frame.h, frame.V)
end

function _frame_digest(bath_id, occupied, W, h, V, provenance)
    # Avoid encoding dense matrices as long nested tuples for every preflight.
    digests = map(A -> bytes2hex(sha256(reinterpret(UInt8, vec(A)))), (W, h, V))
    canonical_identity((:ci_bath_v1, bath_id, occupied, digests, provenance))
end

function _check_frame(frame::CIBathFrame)
    _frame_digest(frame.bath_id, frame.reference.occupied, frame.rotation, frame.h,
                  frame.V, frame.provenance) == frame.reference.frame_id ||
        throw(ArgumentError("frozen bath frame has been modified"))
end

# Independent additive charges declared on the AIM constrain both the input
# and the output slots. Partition names alone are not conserved quantities.
function _bath_labels(problem, n)
    labels = fill((), n)
    for action in GraftImpurityProblems.symmetry_action_identities(problem.symmetry)
        GraftImpurityProblems.action_semantics(action) isa GraftImpurityProblems.FlavorU1ActionSemantics ||
            continue
        lift = bath_lift_report(problem, action)
        lift.covariance_certified ||
            throw(ArgumentError("unresolved bath symmetry labels: $(lift.status)"))
        labels = [(labels[i]..., lift.bath_weights[i]) for i in 1:n]
    end
    labels
end

function _frame_coordinates(problem, reference, pairing)
    reference.frame_id === nothing || throw(ArgumentError("a frame requires the original star reference"))
    star = _bath_matrices(problem, nothing)
    ni, nb = size(star.V)
    length(reference.occupied) == nb || throw(DimensionMismatch("bath reference length"))
    labels = _bath_labels(problem, nb)
    if pairing === nothing
        return (; star, slots=(collect(1:nb),), labels)
    end
    _validate_spin_pairing_counts(pairing, ni, nb)
    certify_spin_symmetry(_impurity_terms(problem), _spin_global_pairs(pairing, ni); su2=true)
    up, down = (Int[p[σ] for p in pairing.bath_pairs] for σ in 1:2)
    all(reference.occupied[i] == reference.occupied[j] for (i, j) in pairing.bath_pairs) ||
        throw(ArgumentError("paired rotation requires a spin-closed bath reference"))
    (; star, slots=(up, down), labels=collect(zip(labels[up], labels[down])))
end

function _freeze_bath(problem, reference, coordinates, W, h, provenance, diagnostics)
    (; star, slots, labels) = coordinates
    n = length(labels)
    size(W) == (n, n) || throw(DimensionMismatch("bath rotation size"))
    maximum(abs, W' * W - I; init=0.0) <= 1e-10 ||
        throw(ArgumentError("bath rotation must be unitary"))
    all(labels[i] == labels[j] || iszero(W[i, j]) for i in 1:n, j in 1:n) ||
        throw(ArgumentError("bath rotation mixes conserved labels"))
    nb = length(reference.occupied)
    rotation = zeros(ComplexF64, nb, nb)
    hb = zeros(ComplexF64, nb, nb)
    V = similar(star.V)
    for indices in slots
        rotation[indices, indices] = W
        hb[indices, indices] = h
        V[:, indices] = star.V[:, indices] * W
    end
    bath_id = canonical_identity(problem.bath)
    provenance = deepcopy(provenance)
    frame_id = _frame_digest(bath_id, reference.occupied, rotation, hb, V, provenance)
    tagged = BathReference(collect(reference.occupied); mu_ref=reference.mu_ref,
        reference_atol=reference.atol, reference_rtol=reference.rtol,
        tie_policy=reference.tie_policy, tie_occupations=reference.tie_occupations, frame_id)
    CIBathFrame(rotation, hb, V, tagged, bath_id, provenance, diagnostics)
end

function CIBathFrame(problem, reference::BathReference, W::AbstractMatrix;
                     spin_pairing::Union{Nothing,SpinPairing}=nothing)
    coordinates = _frame_coordinates(problem, reference, spin_pairing)
    energies = coordinates.star.h.diag[first(coordinates.slots)]
    U = Matrix{ComplexF64}(W)
    h = Hermitian(U' * Diagonal(energies) * U)
    _freeze_bath(problem, reference, coordinates, U, h, (; source=:supplied, spin_pairing), (;))
end

# Sort each side by energy and fix the phase at its largest component. The
# eigenvalues, not a threshold applied to W' h W, give the two diagonal blocks.
function _natural_block!(W, h, D, energies, occupied, block, tie_atol)
    occ = filter(i -> occupied[i], block)
    virt = filter(i -> !occupied[i], block)
    r = length(occ)
    eig = eigen(Hermitian(D[block, block]); sortby = -)
    occupations = eig.values
    minimum(occupations) >= -1e-10 && maximum(occupations) <= 1 + 1e-10 ||
        throw(ArgumentError("bath occupations outside [0,1]"))
    gap = isempty(occ) || isempty(virt) ? Inf : occupations[r] - occupations[r+1]
    gap > tie_atol || throw(ArgumentError(
        "unresolved occupation tie at rank $r in bath block $block; supply an explicit CIBathFrame"))
    H = Diagonal(energies[block])
    for (slots, cols) in ((occ, 1:r), (virt, (r+1):length(block)))
        isempty(slots) && continue
        U = eig.vectors[:, cols]
        side = eigen(Hermitian(U' * H * U))
        A = U * side.vectors
        for v in eachcol(A)
            v .*= conj(sign(v[argmax(abs.(v))]))
        end
        W[block, slots] = A
        h[slots, slots] = Diagonal(side.values)
    end
    h[occ, virt] = W[block, occ]' * H * W[block, virt]
    h[virt, occ] = h[occ, virt]'
    (; slots=block, rank=r, occupations, gap)
end

"""
    natural_bath_frame(problem, reference, D; spin_pairing=nothing, labels=nothing, tie_atol=1e-10)

Select the largest occupations at fixed rank in each conserved block of the
original star. D is per spin in pair order for a paired rotation, otherwise
in full bath order. Additional equal `labels` specify allowed mixing blocks.
A tie spanning a cut is unresolved, never split by the eigensolver's gauge.
"""
function natural_bath_frame(problem, reference::BathReference, D::AbstractMatrix;
                            spin_pairing::Union{Nothing,SpinPairing}=nothing,
                            labels=nothing, tie_atol::Real=1e-10, provenance=(; source=:density))
    coordinates = _frame_coordinates(problem, reference, spin_pairing)
    indices = first(coordinates.slots)
    n = length(indices)
    size(D) == (n, n) || throw(DimensionMismatch("bath density size"))
    maximum(abs, D - D'; init=0.0) <= 1e-10 || throw(ArgumentError("non-Hermitian bath density"))
    isfinite(tie_atol) && tie_atol >= 0 || throw(ArgumentError("invalid occupation tie tolerance"))
    labels === nothing || length(labels) == n || throw(DimensionMismatch("bath symmetry labels"))
    keys = labels === nothing ? coordinates.labels : collect(zip(coordinates.labels, labels))
    occupied = collect(reference.occupied)[indices]
    energies = coordinates.star.h.diag[indices]
    W = zeros(ComplexF64, n, n)
    h = zeros(ComplexF64, n, n)
    blocks = [_natural_block!(W, h, D, energies, occupied, findall(==(key), keys), tie_atol)
              for key in unique(keys)]
    projector = W[:, occupied] * W[:, occupied]'
    base = count(occupied) + real(tr(D))
    cost_before = base - 2real(tr(D[occupied, occupied]))
    cost_after = base - 2real(dot(projector, D))
    diagnostics = (; blocks, projector, cost_before, cost_after)
    _freeze_bath(problem, reference, coordinates, W, h,
                 (; provenance..., spin_pairing, labels, tie_atol), diagnostics)
end
