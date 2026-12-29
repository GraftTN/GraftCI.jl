"""A selected finite-temperature trace, including the solved source sectors for response."""
struct CIThermalEnsemble
    sectors::Tuple
    spin_pairing::Union{Nothing,SpinPairing}
    weights::Vector{Float64}
    partition::Float64
    minimum_energy::Float64
    impurity_density::Matrix{ComplexF64}
    bath_density::Matrix{ComplexF64}
    frame::Union{Nothing,CIBathFrame}
    provenance::NamedTuple
    diagnostics::NamedTuple
end

function _thermal_plan(solver, problem, request, relative_cutoff)
    solver.frame === nothing || _check_frame(solver.frame)
    terms = _impurity_terms(problem, solver.frame)
    ni = size(problem.h_loc.matrix, 1)
    nb = length(solver.reference.occupied)
    spin = last(_sector_key(first(request.sectors)))
    pairs = _spin_pairs(request.spin_pairing, spin, ni, nb, terms, solver.frame)
    bytes = _problem_snapshot_bytes(problem, solver.frame) + 3sizeof(ComplexF64) * big(ni + nb)^2
    scratch = big(0)
    plans = NamedTuple[]
    for (i, start) in enumerate(request.sectors)
        N, label = _sector_key(start)
        selected = request.source_state_sets[i]
        selected == 1:length(selected) ||
            throw(ArgumentError("thermal candidates must be a contiguous prefix 1:k"))
        estimate = _sector_estimate(solver, nb, ni, length(terms), N, label, pairs)
        estimate.dim > 0 || throw(CIPreflightError(:empty_space, "empty thermal sector $((N, label))"))
        capacity = length(selected)
        relative_cutoff === nothing && capacity > estimate.dim &&
            throw(CIPreflightError(:requested_roots_unavailable, "thermal sector $((N, label)) has too few roots"))
        # A guard certifies the selected boundary, not the top of an unused
        # search window. For a Boltzmann cut retain the guard until Kmin is known.
        k = min(capacity, Int(estimate.dim))
        guard = Int(k < estimate.dim)
        target = relative_cutoff === nothing ? Lowest(k; guard_roots=guard) : Lowest(k + guard)
        _validate_target_capacity(target, solver.subspace_policy)
        bytes += estimate.bytes + 3sizeof(ComplexF64) * estimate.dim * (k + guard)
        if label isa TotalSpin
            scratch = max(scratch, solver.spin_basis === GUGASpace ?
                GraftCIOperators.guga_segment_bytes(length(pairs)) :
                sizeof(ComplexF64) * estimate.det * k)
        end
        push!(plans, (; N, spin=label, target, capacity=k, dimension=Int(estimate.dim)))
    end
    bytes += scratch
    budget = _policy_with_max_bytes(solver.subspace_policy, Int(max(0, solver.max_bytes - bytes)))
    (; plans, budget, preflight_bytes=Int(bytes))
end

function _thermal_count(plan, result, K, cut, policy)
    cut === nothing && return plan.capacity
    # A threshold through a residual interval or a degenerate cluster is
    # not a certified selection. A saturated cap needs a first excluded root.
    inside = K .+ result.residuals .<= cut.lower
    outside = K .- result.residuals .> cut.upper
    all(inside .| outside) || throw(CIPreflightError(:ambiguous_returned_boundary,
        "thermal cutoff overlaps a Ritz interval in $((plan.N, plan.spin))"))
    n = count(inside)
    n <= plan.capacity || throw(CIPreflightError(:root_capacity,
        "thermal window exceeds the supplied root capacity in $((plan.N, plan.spin))"))
    if 0 < n < length(K)
        E = result.values
        gap = E[n+1] - result.residuals[n+1] - (E[n] + result.residuals[n])
        gap > policy.degeneracy_atol + policy.degeneracy_rtol * max(1, abs(E[n]), abs(E[n+1])) ||
            throw(CIPreflightError(:ambiguous_returned_boundary, "thermal cutoff splits a cluster"))
    end
    n
end

"""
    thermal_ensemble(solver, problem, starts; beta, mu, spin_pairing=nothing,
                     relative_cutoff=nothing)

Solve each candidate charge/spin sector afresh. Each CIGreensStart specifies
roots 1:k (an integer charge means k=1). With a relative cutoff, k is a
capacity and selection uses a global, per-state Boltzmann threshold *before*
multiplicities. Without one, keep exactly the requested prefix. Require a
separated guard or exhaustion; do not infer coverage outside the supplied set.
"""
function thermal_ensemble(solver::CISolver, problem::GraftImpurityProblems.ImpurityProblem,
                          starts::Tuple; beta, mu::Real, spin_pairing=nothing,
                          relative_cutoff::Union{Nothing,Real}=nothing)
    all(x -> x isa Union{Integer,CIGreensStart}, starts) ||
        throw(ArgumentError("thermal_ensemble requires candidate sectors, not precomputed eigenpairs"))
    relative_cutoff === nothing || 0 < relative_cutoff < 1 ||
        throw(ArgumentError("relative_cutoff must lie strictly between zero and one"))
    included_mu = solver.energy_convention.included_mu
    request = CIGreensRequest(starts; beta, mu, included_mu, spin_pairing)
    action = _greens_charge_action(problem)
    (; plans, budget, preflight_bytes) = _thermal_plan(solver, problem, request, relative_cutoff)
    solved = NamedTuple[]
    for plan in plans
        manifold = TargetIrrep(action, U1Irrep(plan.N))
        req = CISolveRequest(manifold, plan.target; spin_pairing, spin_sector=plan.spin)
        lane = _build_lane(solver, problem, manifold; request_target=plan.target, request_identity=req)
        result = _execute_lane(solver, merge(lane, (; subspace_policy=budget)), req)
        result isa CIRitzSolveResult || throw(CIPreflightError(result.reason,
            "thermal solve failed in $((plan.N, plan.spin)): $(result.reason)"))
        length(result.values) == plan.target.roots ||
            throw(CIPreflightError(:requested_roots_unavailable, "thermal solve returned too few roots"))
        K = result.values .- (request.mu - included_mu) * plan.N
        push!(solved, (; plan, result, K, lane.hamiltonian))
    end
    cut = if relative_cutoff !== nothing
        window = -log(Float64(relative_cutoff)) / request.beta
        (; lower=minimum(s -> s.K[1] - s.result.residuals[1], solved) + window,
           upper=minimum(s -> s.K[1] + s.result.residuals[1], solved) + window)
    end
    sectors = CIGreensSector[]
    energies = Float64[]
    multiplicities = Int[]
    selection = NamedTuple[]
    matvecs = 0
    for (; plan, result, K, hamiltonian) in solved
        n = _thermal_count(plan, result, K, cut, budget)
        multiplicity = _multiplicity(plan.spin)
        all_E = result.diagnostics.all_values
        first_excluded = n < length(all_E) ? all_E[n+1] : nothing
        push!(selection, (; charge=plan.N, plan.spin, plan.capacity, plan.dimension, selected=n,
            multiplicity, first_excluded, result.ordering_status, result.crosscheck_status,
            energies=result.values[1:n], residuals=result.residuals[1:n]))
        matvecs += result.diagnostics.matvecs
        iszero(n) && continue
        append!(energies, view(K, 1:n))
        append!(multiplicities, fill(multiplicity, n))
        push!(sectors, CIGreensSector(plan.N, view(result.values, 1:n),
            view(result.vectors, :, 1:n), hamiltonian.space, hamiltonian;
            identity=RequestIdentity((result.identities.request, n))))
    end
    stats = thermal_statistics(energies, request.beta, multiplicities)
    ni, nb = first(sectors).space.n_impurity, first(sectors).space.n_bath
    paired = first(plans).spin isa TotalSpin
    ρ = zeros(ComplexF64, ni + nb, ni + nb)
    offset = 0
    for s in sectors
        n = length(s.energies)
        D = one_body_density(s.space, s.vectors, view(stats.weights, (offset+1):(offset+n)))
        if paired
            for σ in 1:2
                indices = [p[σ] for p in s.space.pairs]
                ρ[indices, indices] .+= D
            end
        else
            ρ .+= D
        end
        offset += n
    end
    represented = sum(multiplicities; init=big(0))
    coverage = represented == big(1) << (ni + nb) ? :complete : :partial
    provenance = (; source=:thermal, problem_id=canonical_identity(problem), solver.reference,
        solver.truncation, spin_pairing, request.beta, request.mu, included_mu, relative_cutoff,
        selection, stats.weights, coverage)
    CIThermalEnsemble(Tuple(sectors), spin_pairing, stats.weights, stats.partition,
        stats.minimum_energy, ρ[1:ni, 1:ni], ρ[ni+1:end, ni+1:end], solver.frame, provenance,
        (; matvecs, preflight_bytes, represented))
end

"""Return the spin-mode bath 1-RDM in the original star coordinates."""
function bath_density(ensemble::CIThermalEnsemble)
    ensemble.frame === nothing && return copy(ensemble.bath_density)
    W = ensemble.frame.rotation
    W * ensemble.bath_density * W'
end

"""Build a single frame from a star pilot. TotalSpin uses one spin-traced spatial projector."""
function natural_bath_frame(problem, pilot::CIThermalEnsemble; tie_atol::Real=1e-10)
    pilot.frame === nothing || throw(ArgumentError("natural-orbital pilot must use the original star"))
    p = pilot.provenance
    p.problem_id == canonical_identity(problem) || throw(ArgumentError("pilot belongs to a different problem"))
    spin = _spin_sector(first(pilot.sectors).space)
    D = pilot.bath_density
    pairing = pilot.spin_pairing
    labels = nothing
    if spin isa TotalSpin
        up, down = ([pair[σ] for pair in pairing.bath_pairs] for σ in 1:2)
        D = (D[up, up] + D[down, down]) / 2
    elseif spin isa SpinZ
        labels = zeros(Int, size(D, 1))
        for (i, j) in pairing.bath_pairs
            labels[i], labels[j] = 1, -1
        end
    end
    natural_bath_frame(problem, p.reference, D; spin_pairing=spin isa TotalSpin ? pairing : nothing,
                       tie_atol, labels, provenance=p)
end

"""Reuse only the selected eigenpairs of this solve, in their original physical frame."""
function CIGreensRequest(ensemble::CIThermalEnsemble; indices=nothing, zgrid=nothing,
                         self_energy=false, addition::Bool=true, removal::Bool=true)
    p = ensemble.provenance
    CIGreensRequest(ensemble.sectors; spin_pairing=ensemble.spin_pairing, indices, zgrid,
        self_energy, addition, removal, beta=p.beta, mu=p.mu, included_mu=p.included_mu,
        coverage_status=:complete, coverage_certified=true)
end
