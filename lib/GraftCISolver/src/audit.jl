"""Immutable diagnostic for extending an impurity action to canonical bath modes."""
struct BathLiftReport
    status::Symbol
    execution_status::Symbol
    certified::Bool
    covariance_certified::Bool
    impurity_weights::Tuple
    bath_weights::Tuple
    weights::Tuple
    support::Tuple
    support_weights::Tuple
    mixed_support::Tuple
    dark_modes::Tuple
    explicit_bath_weight_modes::Tuple
    gauge_diagnostics::Tuple
    diagnostics::NamedTuple
end

"""Complete normalized-AIM covariance audit for one additive action."""
struct FullAIMActionAudit
    status::Symbol
    execution_status::Symbol
    certified::Bool
    covariance_certified::Bool
    impurity_weights::Tuple
    bath_weights::Tuple
    weights::Tuple
    bath_lift::BathLiftReport
    one_body_covariance::NamedTuple
    monomial_deltas::Tuple
    monomial_indices::Tuple
    invalid_monomial_indices::Tuple
    diagnostics::NamedTuple
end

_audit_action_identity(action::GraftImpurityProblems.SymmetryActionIdentity) = action
_audit_action_identity(action) = GraftImpurityProblems.action_identity(action)

function _audit_integer_weights(values, n::Int)
    length(values) == n || return nothing
    converted = Int[]
    for value in values
        value isa Real && isfinite(value) && isinteger(value) || return nothing
        converted_value = try
            Int(value)
        catch
            return nothing
        end
        converted_value == value || return nothing
        push!(converted, converted_value)
    end
    Tuple(converted)
end

function _audit_impurity_weights(identity, nimp::Int)
    semantics = GraftImpurityProblems.action_semantics(identity)
    if semantics isa GraftImpurityProblems.ChargeU1ActionSemantics
        generator = semantics.generator
        length(generator) == nimp || return nothing, false, :anonymous_only
        all(value -> value == 1, generator) || return nothing, false, :broken
        return ntuple(_ -> 1, nimp), true, :certified
    elseif semantics isa GraftImpurityProblems.FlavorU1ActionSemantics
        weights = _audit_integer_weights(semantics.generator, nimp)
        weights === nothing && return nothing, false, :broken
        return weights, false, :certified
    elseif semantics isa GraftImpurityProblems.SU2ActionSemantics
        return nothing, false, :anonymous_only
    end
    return nothing, false, :anonymous_only
end

function _audit_coupling_support(V::AbstractMatrix)
    support = Tuple{Vararg{Int}}[]
    for mode in axes(V, 2)
        push!(support, Tuple(flavor for flavor in axes(V, 1)
                             if !iszero(V[flavor, mode])))
    end
    Tuple(support)
end

function _audit_bath_hopping_support(h)
    support = Tuple{Int,Int}[]
    for left in 1:(size(h, 1) - 1), right in (left + 1):size(h, 2)
        (!iszero(h[left, right]) || !iszero(h[right, left])) &&
            push!(support, (left, right))
    end
    Tuple(support)
end

function _audit_bad_gauge(orbitals, bath_weights::Tuple, support::Tuple,
                          charge_action::Bool)
    charge_action && return ()
    diagnostics = Symbol[]
    mode_count = length(orbitals.energies)
    for left in 1:max(mode_count - 1, 0)
        for right in (left + 1):mode_count
            orbitals.energies[left] == orbitals.energies[right] || continue
            wl = bath_weights[left]
            wr = bath_weights[right]
            (wl === nothing || wr === nothing || wl == wr) ||
                push!(diagnostics, :degenerate_conflicting_weights)
            isempty(support[left]) && isempty(support[right]) &&
                push!(diagnostics, :dark_degenerate_gauge)
        end
    end
    Tuple(unique(diagnostics))
end

function _audit_bath_weights(problem, impurity_weights::Tuple,
                             charge_action::Bool, explicit_bath_weights, frame)
    matrices = _bath_matrices(problem, frame)
    h, V = matrices.h, matrices.V
    support = _audit_coupling_support(V)
    orbitals = GraftImpurityBaths.bath_orbitals(problem.bath)
    mixed = Int[]
    incompatible = Int[]
    dark = Int[]
    support_weights = Tuple{Vararg{Int}}[]
    inferred = Union{Int,Nothing}[]
    for mode in eachindex(support)
        values = Tuple(unique(impurity_weights[index] for index in support[mode]))
        push!(support_weights, values)
        if length(values) > 1
            push!(mixed, mode)
            push!(inferred, nothing)
        elseif isempty(values)
            push!(dark, mode)
            push!(inferred, charge_action ? 1 : nothing)
        else
            push!(inferred, first(values))
        end
    end
    explicit_modes = Int[]
    explicit = nothing
    explicit_bath_weights === nothing || begin
        length(explicit_bath_weights) == length(support) ||
            throw(DimensionMismatch("explicit bath weights must cover every bath mode"))
        explicit_values = Union{Int,Nothing}[]
        for (mode, value) in enumerate(explicit_bath_weights)
            if value === nothing
                push!(explicit_values, nothing)
            elseif value isa Integer
                push!(explicit_values, Int(value))
                push!(explicit_modes, mode)
            else
                throw(ArgumentError("bath action weights must be exact integers or nothing"))
            end
        end
        explicit = explicit_values
    end
    if charge_action
        bath_weights = Tuple(ntuple(_ -> 1, length(support)))
    elseif explicit !== nothing
        for mode in eachindex(inferred)
            value = explicit[mode]
            value === nothing && continue
            inferred[mode] === nothing || inferred[mode] == value || push!(incompatible, mode)
            inferred[mode] = value
        end
        bath_weights = Tuple(inferred)
    else
        bath_weights = Tuple(inferred)
    end
    hopping_support = _audit_bath_hopping_support(h)
    hopping_violations = Tuple((left, right) for (left, right) in hopping_support
                               if bath_weights[left] !== nothing &&
                                  bath_weights[right] !== nothing &&
                                  bath_weights[left] != bath_weights[right])
    # Diagonal entries of a rotated bath Hamiltonian are not its eigenvalues.
    # Keep the legacy degeneracy diagnostic only in the original star frame.
    gauge = frame === nothing ?
        _audit_bad_gauge(orbitals, bath_weights, support, charge_action) : ()
    (support=support, support_weights=Tuple(support_weights),
     bath_weights=bath_weights, mixed=Tuple(unique(mixed)),
     incompatible=Tuple(unique(incompatible)), dark=Tuple(dark),
     explicit_modes=Tuple(explicit_modes), hopping_support=hopping_support,
     hopping_violations=hopping_violations, gauge=gauge)
end

function _audit_bath_status(data, charge_action::Bool)
    isempty(data.mixed) || return :broken
    isempty(data.incompatible) || return :no_invariant_extension
    isempty(data.hopping_violations) || return :broken
    if !charge_action && !isempty(data.dark) &&
       any(data.bath_weights[mode] === nothing for mode in data.dark)
        return :missing_bath_weights
    end
    isempty(data.gauge) || return :gauge_underdetermined
    :certified
end

"""Build the exact hybridization-support bath-lift diagnostic."""
function bath_lift_report(problem::GraftImpurityProblems.ImpurityProblem,
                          action_or_identity;
                          frame=nothing,
                          explicit_bath_weights=nothing,
                          atol::Real=0.0, rtol::Real=0.0)
    isfinite(Float64(atol)) && atol >= 0 ||
        throw(ArgumentError("atol must be finite and nonnegative"))
    isfinite(Float64(rtol)) && rtol >= 0 ||
        throw(ArgumentError("rtol must be finite and nonnegative"))
    identity = _audit_action_identity(action_or_identity)
    layout = GraftImpurityProblems.problem_layout(problem)
    GraftImpurityProblems.action_layout(identity) == layout ||
        throw(ArgumentError("action identity FlavorLayout does not match the impurity problem"))
    nimp = length(GraftImpurityFoundations.flavors(layout))
    impurity_weights, charge_action, initial_status =
        _audit_impurity_weights(identity, nimp)
    if impurity_weights === nothing
        return BathLiftReport(initial_status, :audit_only, false, false,
            (), (), (), (), (), (), (), (), (),
            (; invalid_action=true, atol=Float64(atol), rtol=Float64(rtol)))
    end
    data = _audit_bath_weights(problem, impurity_weights, charge_action,
                               explicit_bath_weights, frame)
    status = _audit_bath_status(data, charge_action)
    covariance = status == :certified
    execution = charge_action && covariance ? :certified : :audit_only
    certified = charge_action && covariance
    weights = (impurity_weights..., data.bath_weights...)
    diagnostics = (; charge_action, exact_support=true,
                   tolerance_diagnostic=(atol != 0 || rtol != 0),
                   atol=Float64(atol), rtol=Float64(rtol),
                   incompatible_bath_weight_modes=data.incompatible,
                   bath_hopping_support=data.hopping_support,
                   bath_hopping_weight_violations=data.hopping_violations,
                   rotated_frame_gauge_diagnostic_skipped=(frame !== nothing),
                   anonymous_blocks_do_not_supply_weights=true)
    BathLiftReport(status, execution, certified, covariance, impurity_weights,
        data.bath_weights, weights, data.support, data.support_weights,
        data.mixed, data.dark, data.explicit_modes, data.gauge, diagnostics)
end

function _audit_one_body(problem, impurity_weights::Tuple,
                         bath_weights::Tuple, support::Tuple, bath_violations::Tuple)
    hloc = problem.h_loc.matrix
    nflavor = length(impurity_weights)
    local_violations = Tuple{Int,Int}[]
    size(hloc) == (nflavor, nflavor) || push!(local_violations, (0, 0))
    if size(hloc) == (nflavor, nflavor)
        for a in 1:nflavor, b in 1:nflavor
            iszero(hloc[a, b]) || impurity_weights[a] == impurity_weights[b] ||
                push!(local_violations, (a, b))
        end
    end
    hybridization_violations = Tuple{Int,Int}[]
    for mode in eachindex(support)
        bath_weight = bath_weights[mode]
        bath_weight === nothing && begin
            isempty(support[mode]) || push!(hybridization_violations,
                (first(support[mode]), mode))
            continue
        end
        for flavor in support[mode]
            impurity_weights[flavor] == bath_weight ||
                push!(hybridization_violations, (flavor, mode))
        end
    end
    (; passed=isempty(local_violations) && isempty(bath_violations) &&
              isempty(hybridization_violations),
      local_violations=Tuple(local_violations), bath_violations=Tuple(bath_violations),
      hybridization_violations=Tuple(hybridization_violations))
end

function _audit_monomials(terms, weights::Tuple)
    deltas = Int[]
    indices = Int[]
    invalid = Int[]
    total = length(weights)
    for (term_index, term) in enumerate(terms)
        term isa GraftCIOperators.NormalizedFermionMonomial ||
            (push!(invalid, term_index); continue)
        delta = 0
        valid = true
        for factor in term.factors
            factor isa Union{GraftCIOperators.Create,GraftCIOperators.Annihilate} ||
                (valid = false; break)
            index = factor.index
            1 <= index <= total || (valid = false; break)
            delta += factor isa GraftCIOperators.Create ? weights[index] : -weights[index]
        end
        valid || (push!(invalid, term_index); continue)
        push!(indices, term_index)
        push!(deltas, delta)
    end
    (deltas=Tuple(deltas), indices=Tuple(indices), invalid=Tuple(invalid))
end

"""Audit all normalized AIM monomials and exact one-body covariance."""
function full_aim_action_audit(problem::GraftImpurityProblems.ImpurityProblem,
                               action_or_identity, terms;
                               frame=nothing,
                               explicit_bath_weights=nothing,
                               atol::Real=0.0, rtol::Real=0.0)
    bath = bath_lift_report(problem, action_or_identity;
                            frame=frame,
                            explicit_bath_weights=explicit_bath_weights,
                            atol=atol, rtol=rtol)
    if isempty(bath.impurity_weights)
        return FullAIMActionAudit(bath.status, :audit_only, false, false,
            (), (), (), bath,
            (; passed=false, local_violations=(), bath_violations=(),
              hybridization_violations=()), (), (), Tuple(eachindex(terms)),
              (; invalid_action=true))
    end
    one_body = _audit_one_body(problem, bath.impurity_weights, bath.bath_weights,
                               bath.support, bath.diagnostics.bath_hopping_weight_violations)
    if bath.status in (:broken, :no_invariant_extension, :gauge_underdetermined)
        return FullAIMActionAudit(bath.status, :audit_only, false, false,
            bath.impurity_weights, bath.bath_weights, bath.weights, bath,
            one_body, (), (), Tuple(eachindex(terms)),
            (; invalid_bath_lift=true, exact_normalized_audit=true))
    end
    if any(weight -> weight === nothing, bath.weights)
        return FullAIMActionAudit(:missing_bath_weights, :audit_only, false, false,
            bath.impurity_weights, bath.bath_weights, bath.weights, bath,
            one_body, (), (), Tuple(eachindex(terms)),
            (; missing_bath_weights=true, exact_normalized_audit=true))
    end
    monomials = _audit_monomials(terms, bath.weights)
    monomial_ok = isempty(monomials.invalid) && all(iszero, monomials.deltas)
    covariance = bath.covariance_certified && one_body.passed && monomial_ok
    status = covariance ? bath.status : (isempty(bath.gauge_diagnostics) ? :broken : bath.status)
    certified = bath.certified && covariance
    diagnostics = (; one_body_passed=one_body.passed,
                   monomial_passed=monomial_ok,
                   invalid_monomials=monomials.invalid,
                   exact_normalized_audit=true,
                   no_local_block_weight_inference=true,
                   atol=Float64(atol), rtol=Float64(rtol))
    FullAIMActionAudit(status, bath.execution_status, certified, covariance,
        bath.impurity_weights, bath.bath_weights, bath.weights, bath,
        one_body, monomials.deltas, monomials.indices, monomials.invalid,
        diagnostics)
end

audit_impurity_action(problem::GraftImpurityProblems.ImpurityProblem,
                      action_or_identity, terms; kwargs...) =
    full_aim_action_audit(problem, action_or_identity, terms; kwargs...)

"""The named physical certificate is the complete AIM audit value."""
const AIMSymmetryCertificate = FullAIMActionAudit

audit_aim_symmetry(problem::GraftImpurityProblems.ImpurityProblem,
                   action_or_identity, terms; kwargs...) =
    full_aim_action_audit(problem, action_or_identity, terms; kwargs...)

"""Explicit impurity/bath spin-up and spin-down partner pairs.

Impurity indices use the exact `FlavorLayout` order. Bath indices use the
canonical `BathOrbitals` order (and are therefore local to the bath in this
value). No labels, owners, energies, or degeneracies are inspected.
"""
struct SpinPairing
    impurity_pairs::Tuple
    bath_pairs::Tuple
    function SpinPairing(impurity_pairs::Tuple, bath_pairs::Tuple)
        _spin_pair_tuple(impurity_pairs, :impurity)
        _spin_pair_tuple(bath_pairs, :bath)
        new(impurity_pairs, bath_pairs)
    end
end

function _spin_pair_tuple(pairs, name::Symbol)
    for pair in pairs
        pair isa Tuple && length(pair) == 2 ||
            throw(ArgumentError("$name SpinPairing entries must be `(up, down)` tuples"))
        up, down = pair
        up isa Integer && down isa Integer && up > 0 && down > 0 && up != down ||
            throw(ArgumentError("$name SpinPairing indices must be distinct positive integers"))
    end
    allunique(Tuple(index for pair in pairs for index in pair)) ||
        throw(ArgumentError("$name SpinPairing entries may not overlap"))
    nothing
end

SpinPairing(impurity_pairs, bath_pairs) =
    SpinPairing(Tuple(Tuple(Int(index) for index in pair) for pair in impurity_pairs),
                Tuple(Tuple(Int(index) for index in pair) for pair in bath_pairs))

function SpinPairing(; impurity_pairs=(), bath_pairs=())
    SpinPairing(impurity_pairs, bath_pairs)
end

function _validate_spin_pairing_counts(pairing::SpinPairing, nimp::Int, nbath::Int)
    all(1 <= index <= nimp for pair in pairing.impurity_pairs for index in pair) ||
        throw(ArgumentError("impurity SpinPairing index is outside FlavorLayout order"))
    all(1 <= index <= nbath for pair in pairing.bath_pairs for index in pair) ||
        throw(ArgumentError("bath SpinPairing index is outside BathOrbitals order"))
    length(pairing.impurity_pairs) * 2 == nimp ||
        throw(ArgumentError("SpinPairing must cover every impurity mode exactly once"))
    length(pairing.bath_pairs) * 2 == nbath ||
        throw(ArgumentError("SpinPairing must cover every bath mode exactly once"))
    nothing
end

function _spin_global_pairs(pairing::SpinPairing, nimp::Int)
    impurity = pairing.impurity_pairs
    bath = Tuple((nimp + pair[1], nimp + pair[2])
                 for pair in pairing.bath_pairs)
    (impurity..., bath...)
end

function _spin_compiled_maps(space::GraftCIBasis.ConfigSpace, pairs)
    raising_terms = NormalizedFermionMonomial[
        NormalizedFermionMonomial(1.0, (Annihilate(down), Create(up)))
        for (up, down) in pairs]
    lowering_terms = NormalizedFermionMonomial[
        NormalizedFermionMonomial(1.0, (Annihilate(up), Create(down)))
        for (up, down) in pairs]
    sz_terms = NormalizedFermionMonomial[]
    for (up, down) in pairs
        push!(sz_terms, NormalizedFermionMonomial(0.5, (Annihilate(up), Create(up))))
        push!(sz_terms, NormalizedFermionMonomial(-0.5, (Annihilate(down), Create(down))))
    end
    (GraftCIOperators.compile_hamiltonian(space, raising_terms),
     GraftCIOperators.compile_hamiltonian(space, lowering_terms),
     GraftCIOperators.compile_hamiltonian(space, sz_terms))
end

"""Compute projected `S²` expectations and variances for normalized vectors."""
function spin_diagnostic(pairing::SpinPairing, space::GraftCIBasis.ConfigSpace,
                         vectors::AbstractMatrix;
                         tolerance::Real=1e-8,
                         action_policy=GraftCIOperators.ActionPolicy())
    isfinite(Float64(tolerance)) && tolerance >= 0 ||
        throw(ArgumentError("spin diagnostic tolerance must be finite and nonnegative"))
    _validate_spin_pairing_counts(pairing, space.n_impurity, space.n_bath)
    size(vectors, 1) == length(space) ||
        throw(DimensionMismatch("spin diagnostic vectors must match configuration-space dimension"))
    all(value -> isfinite(real(value)) && isfinite(imag(complex(value))), vectors) ||
        throw(ArgumentError("spin diagnostic vectors must be finite"))
    pairs = _spin_global_pairs(pairing, space.n_impurity)
    raising, lowering, sz_map = _spin_compiled_maps(space, pairs)
    action_policy isa GraftCIOperators.ActionPolicy ||
        throw(ArgumentError("spin diagnostic action_policy must be an ActionPolicy"))
    raising_workspace = GraftCIOperators.action_workspace(raising, 1; policy=action_policy)
    lowering_workspace = GraftCIOperators.action_workspace(lowering, 1; policy=action_policy)
    sz_workspace = GraftCIOperators.action_workspace(sz_map, 1; policy=action_policy)
    expectations = Float64[]
    variances = Float64[]
    for column in axes(vectors, 2)
        vector = ComplexF64.(view(vectors, :, column))
        raised = zeros(ComplexF64, length(space))
        lowered = zeros(ComplexF64, length(space))
        sz_vector = zeros(ComplexF64, length(space))
        sz2_vector = zeros(ComplexF64, length(space))
        GraftCIOperators.mul!(raised, raising, vector, 1.0 + 0im, 0.0 + 0im, raising_workspace)
        GraftCIOperators.mul!(lowered, lowering, raised, 1.0 + 0im, 0.0 + 0im, lowering_workspace)
        GraftCIOperators.mul!(sz_vector, sz_map, vector, 1.0 + 0im, 0.0 + 0im, sz_workspace)
        GraftCIOperators.mul!(sz2_vector, sz_map, sz_vector, 1.0 + 0im, 0.0 + 0im, sz_workspace)
        action = lowered .+ sz2_vector .+ sz_vector
        expectation = real(dot(vector, action))
        variance = real(dot(action, action)) - expectation^2
        push!(expectations, expectation)
        push!(variances, max(0.0, variance))
    end
    # Bath reference closure is the exact structural invariant predicate for
    # these charge-transfer spaces.  Impurity occupations span the full local
    # Fock factor and hence cannot break closure themselves.
    reference = space.reference.occupied
    reference_closed = all(reference[up] == reference[down]
                           for (up, down) in pairing.bath_pairs)
    total_particles = space.target_charge
    labels = Union{Nothing,Float64}[]
    incomplete = Bool[]
    max_two_s = length(pairs)
    parity = mod(total_particles, 2)
    for value in expectations
        candidates = collect(parity:2:max_two_s)
        isempty(candidates) && (candidates = [parity])
        two_s = candidates[argmin(abs.(0.25 .* candidates .* (candidates .+ 2.0) .- value))]
        estimate = 0.25 * two_s * (two_s + 2.0)
        label = abs(estimate - value) <= Float64(tolerance) ? 0.5 * two_s : nothing
        push!(labels, label)
        # A non-singlet is not intrinsically incomplete.  Completeness is a
        # cluster property: the solver augments this diagnostic with the
        # number of returned members carrying each spin label.  At this
        # point we only mark vectors whose S² value is not spin-pure.
        push!(incomplete, reference_closed && label === nothing)
    end
    (; status=:diagnostic, spin_invariant=reference_closed,
      expectations=Tuple(expectations), variances=Tuple(variances),
      spin_labels=Tuple(labels), multiplet_incomplete=Tuple(incomplete),
      multiplet_counting_applicable=reference_closed,
      parity_constraint=parity, tolerance=Float64(tolerance))
end

spin_diagnostic(space::GraftCIBasis.ConfigSpace, vectors::AbstractMatrix,
                pairing::SpinPairing; kwargs...) =
    spin_diagnostic(pairing, space, vectors; kwargs...)
