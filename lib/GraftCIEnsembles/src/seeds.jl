struct RitzSubspaceSeed{T,S,I}
    coefficients::Matrix{T}
    values::Vector{Float64}
    space::S
    identity::I
    weights::Union{Nothing,Matrix{ComplexF64}}
    function RitzSubspaceSeed(coefficients::AbstractMatrix{T}, values::AbstractVector{<:Real},
                              space, identity, weights=nothing) where {T<:Number}
        C = Matrix{T}(coefficients); θ = Float64.(values)
        isempty(C) && throw(ArgumentError("RitzSubspaceSeed coefficients cannot be empty"))
        size(C, 2) == length(θ) || throw(ArgumentError("Ritz values must match coefficient columns"))
        all(isfinite, real.(C)) && all(isfinite, imag.(complex.(C))) && all(isfinite, θ) ||
            throw(ArgumentError("RitzSubspaceSeed values and coefficients must be finite"))
        isapprox(C' * C, I(size(C, 2)); atol=1e-10, rtol=1e-10) ||
            throw(ArgumentError("RitzSubspaceSeed coefficients must be orthonormal"))
        W = if weights === nothing
            nothing
        else
            L = Matrix{ComplexF64}(weights)
            size(L, 1) == size(C, 2) && size(L, 2) > 0 ||
                throw(DimensionMismatch("Ritz weight factor rows must match coefficient rank"))
            normalized_weight(L)
        end
        new{T,typeof(space),typeof(identity)}(C, θ, space, identity, W)
    end
end
struct ManifoldProjectorSeed{S,I}
    space::S
    identity::I
    dimension::Int
    function ManifoldProjectorSeed(space, identity, dimension::Integer)
        dimension > 0 || throw(ArgumentError("manifold projector dimension must be positive"))
        new{typeof(space),typeof(identity)}(space, identity, Int(dimension))
    end
end
function normalized_weight(L::AbstractMatrix)
    size(L, 1) > 0 && size(L, 2) > 0 || throw(ArgumentError("weight factor must be nonempty"))
    all(isfinite, real.(L)) && all(isfinite, imag.(complex.(L))) || throw(ArgumentError("weight factor must be finite"))
    W = ComplexF64.(L) * ComplexF64.(L)'
    trW = real(tr(W)); trW > 0 || throw(ArgumentError("weight factor is zero"))
    W ./ trW
end
"""Normalized trace and partition function relative to the minimum supplied (grand) energy."""
function thermal_statistics(energies::AbstractVector{<:Real}, β::Real, multiplicities::AbstractVector{<:Integer})
    β > 0 && isfinite(β) || throw(ArgumentError("β must be finite positive"))
    length(energies) == length(multiplicities) && all(>(0), multiplicities) ||
        throw(ArgumentError("one positive multiplicity is required per energy"))
    minimum_energy = Float64(minimum(energies))
    weights = multiplicities .* exp.(-Float64(β) .* (Float64.(energies) .- minimum_energy))
    partition = sum(weights)
    weights ./= partition
    (; minimum_energy, partition, weights)
end
canonical_weights(values::AbstractVector{<:Real}, β::Real) =
    thermal_statistics(values, β, ones(Int, length(values))).weights
grand_canonical_weights(values::AbstractVector{<:Real}, charges::AbstractVector{<:Integer}, β::Real, μ::Real) = begin κ = Float64.(values) .- (Float64(μ) .* Float64.(charges)); canonical_weights(κ, β) end
struct LehmannPole{T}
    energy::Float64
    residue::Matrix{T}
    function LehmannPole(energy::Real, residue::AbstractMatrix{T}) where {T<:Number}
        ε = Float64(energy)
        isfinite(ε) || throw(ArgumentError("Lehmann pole energy must be finite"))
        R = Matrix{T}(residue)
        size(R, 1) == size(R, 2) && size(R, 1) > 0 ||
            throw(DimensionMismatch("Lehmann residue must be nonempty and square"))
        all(value -> isfinite(real(value)) && isfinite(imag(complex(value))), R) ||
            throw(ArgumentError("Lehmann residue must be finite"))
        scale = max(1.0, norm(R, Inf))
        norm(R - R', Inf) <= 1e-12 * scale ||
            throw(ArgumentError("Lehmann residue must be exactly Hermitian"))
        R = (R + R') / 2
        minimum(eigvals(Hermitian(ComplexF64.(R)))) >= -1e-12 * scale ||
            throw(ArgumentError("Lehmann residue must be positive semidefinite"))
        new{T}(ε, R)
    end
end
struct LehmannResult{T}
    poles::Vector{LehmannPole{T}}
    values::Union{Nothing,Array{ComplexF64,3}}
    coverage_status::Symbol
    diagnostics::NamedTuple
end
LehmannResult(poles::Vector{LehmannPole{T}}, values, coverage_status::Symbol) where {T} =
    LehmannResult{T}(poles, values, coverage_status, (;))

"""A certified source-to-source transition used for Lehmann accumulation."""
struct LehmannTransition
    source_charge::Int
    source_energy::Float64
    target_charge::Int
    target_energy::Float64
    residue::Matrix{ComplexF64}
    addition::Bool
    source_state::Tuple{Int,Int}
    source_identity_explicit::Bool
    function LehmannTransition(source_charge::Integer, source_energy::Real,
                               target_charge::Integer, target_energy::Real,
                               residue::AbstractMatrix{<:Number}, addition::Bool;
                               source_state=nothing)
        source_state === nothing &&
            throw(ArgumentError("LehmannTransition requires an explicit integer source_state identity"))
        source_charge >= 0 && target_charge >= 0 ||
            throw(ArgumentError("transition charges must be nonnegative"))
        isfinite(Float64(source_energy)) && isfinite(Float64(target_energy)) ||
            throw(ArgumentError("transition energies must be finite"))
        ((addition && target_charge == source_charge + 1) ||
         (!addition && target_charge == source_charge - 1)) ||
            throw(ArgumentError("transition charge does not match addition/removal"))
        R = Matrix{ComplexF64}(residue)
        LehmannPole(0.0, R) # validate residue shape, finiteness and PSD
        state_id = if source_state isa Integer
            Int(source_state)
        else
            throw(ArgumentError("source_state must be an integer identity (not a tuple)"))
        end
        new(Int(source_charge), Float64(source_energy), Int(target_charge),
            Float64(target_energy), R, addition,
            (Int(source_charge), state_id), source_state !== nothing)
    end
end

function _transition_weights(transitions::AbstractVector{<:LehmannTransition};
                             beta, mu, included_mu, zero_temperature::Bool,
                             source_states=nothing)
    isempty(transitions) && source_states === nothing &&
        throw(ArgumentError("Lehmann transition set cannot be empty"))
    source_groups = Dict{Any,Tuple{Int,Float64,Int}}()
    for transition in transitions
        source_groups[transition.source_state] =
            (transition.source_charge, transition.source_energy, 1)
    end
    if zero_temperature && source_states === nothing
        implicit = [(transition.source_charge, transition.source_energy) for transition in transitions
                    if !transition.source_identity_explicit]
        length(unique(implicit)) == length(implicit) ||
            throw(ArgumentError("zero-temperature degenerate sources require explicit source_state identities"))
    end
    if source_states !== nothing
        source_states isa AbstractVector || throw(ArgumentError("source_states must be a vector"))
        seen_ids = Set{Any}()
        for entry in source_states
            if entry isa NamedTuple && hasproperty(entry, :id) &&
               hasproperty(entry, :charge) && hasproperty(entry, :energy)
                charge = Int(entry.charge); energy = Float64(entry.energy)
                charge >= 0 && isfinite(energy) || throw(ArgumentError("invalid source-state catalog entry"))
                entry.id in seen_ids && throw(ArgumentError("duplicate source-state identity"))
                push!(seen_ids, entry.id)
                multiplicity = get(entry, :multiplicity, 1)
                multiplicity isa Integer && multiplicity > 0 ||
                    throw(ArgumentError("source multiplicity must be a positive integer"))
                source_groups[entry.id] = (charge, energy, Int(multiplicity))
            elseif entry isa Tuple && length(entry) == 3
                charge = Int(entry[2]); energy = Float64(entry[3])
                charge >= 0 && isfinite(energy) || throw(ArgumentError("invalid source-state catalog entry"))
                entry[1] in seen_ids && throw(ArgumentError("duplicate source-state identity"))
                push!(seen_ids, entry[1])
                source_groups[entry[1]] = (charge, energy, 1)
            elseif entry isa Tuple && length(entry) == 2
                charge = Int(entry[1]); energy = Float64(entry[2])
                charge >= 0 && isfinite(energy) || throw(ArgumentError("invalid source-state catalog entry"))
                entry in seen_ids && throw(ArgumentError("duplicate source-state identity"))
                push!(seen_ids, entry)
                source_groups[entry] = (charge, energy, 1)
            else
                throw(ArgumentError("source_states entries must be (id,charge,energy) or (charge,energy)"))
            end
        end
    end
    group_keys = collect(keys(source_groups))
    group_κ = [let (charge, energy, _) = source_groups[key]
        energy - (Float64(mu) - Float64(included_mu)) * charge
    end for key in group_keys]
    multiplicities = [source_groups[key][3] for key in group_keys]
    group_weights = zeros(Float64, length(group_keys))
    ensemble_status = :finite_temperature
    if zero_temperature
        beta === nothing || throw(ArgumentError("zero-temperature ensemble must not use beta"))
        minimum_κ = minimum(group_κ)
        active = findall(value -> value == minimum_κ, group_κ)
        group_weights[active] .= multiplicities[active]
        group_weights ./= sum(group_weights)
        ensemble_status = :zero_temperature_degenerate
    else
        beta isa Real || throw(ArgumentError("finite-temperature beta must be finite and positive"))
        β = Float64(beta); isfinite(β) && β > 0 ||
            throw(ArgumentError("finite-temperature beta must be finite and positive"))
        μ = Float64(mu); μin = Float64(included_mu)
        isfinite(μ) && isfinite(μin) || throw(ArgumentError("requested and included chemical potentials must be finite"))
        group_weights = thermal_statistics(group_κ, β, multiplicities).weights
    end
    weights_by_state = Dict(zip(group_keys, group_weights))
    weights = [weights_by_state[t.source_state] for t in transitions]
    weights, ensemble_status
end

"""Accumulate explicit Lehmann poles from certified adjacent-sector transitions."""
function accumulate_lehmann_poles(transitions::AbstractVector{<:LehmannTransition};
                                  beta=nothing, mu::Real=0.0, included_mu::Real=0.0,
                                  zero_temperature::Bool=false,
                                  coverage_status::Symbol=:complete,
                                  source_states=nothing)
    coverage_status in (:complete, :partial, :unknown) ||
        throw(ArgumentError("coverage_status must be :complete, :partial, or :unknown"))
    μ = Float64(mu); μin = Float64(included_mu)
    isfinite(μ) && isfinite(μin) || throw(ArgumentError("requested and included chemical potentials must be finite"))
    weights, ensemble_status = _transition_weights(transitions; beta, mu,
                                                   included_mu, zero_temperature,
                                                   source_states)
    poles = LehmannPole{ComplexF64}[]
    zero_source_count = 0
    for (transition, weight) in zip(transitions, weights)
        source_κ = transition.source_energy - (Float64(mu) - Float64(included_mu)) * transition.source_charge
        target_κ = transition.target_energy - (Float64(mu) - Float64(included_mu)) * transition.target_charge
        energy = transition.addition ? target_κ - source_κ : source_κ - target_κ
        residue = weight .* transition.residue
        all(iszero, residue) && (zero_source_count += 1; continue)
        push!(poles, LehmannPole(energy, residue))
    end
    sort!(poles, by=p -> p.energy)
    LehmannResult(poles, nothing, coverage_status,
                  (; ensemble_status, beta, mu=Float64(mu), included_mu=Float64(included_mu),
                     transition_count=length(transitions), source_state_count=(source_states === nothing ?
                         length(unique(t.source_state for t in transitions)) : length(source_states)),
                     zero_source_count,
                     omitted_sectors=(coverage_status == :complete ? 0 : 1)))
end

"""Evaluate explicit Lehmann poles on a caller-supplied finite complex grid."""
function evaluate_lehmann(result::LehmannResult, zgrid::AbstractVector{<:Complex})
    isempty(zgrid) && throw(ArgumentError("zgrid must be nonempty"))
    all(value -> isfinite(real(value)) && isfinite(imag(value)), zgrid) ||
        throw(ArgumentError("zgrid must contain only finite complex values"))
    all(k -> (real(zgrid[k]), imag(zgrid[k])) < (real(zgrid[k+1]), imag(zgrid[k+1])),
        1:max(0, length(zgrid)-1)) || throw(ArgumentError("zgrid must be strictly ordered"))
    n = isempty(result.poles) ? 0 : size(first(result.poles).residue, 1)
    n > 0 || throw(ArgumentError("cannot evaluate a Lehmann result with no poles"))
    values = zeros(ComplexF64, n, n, length(zgrid))
    for (index, z) in enumerate(zgrid)
        for pole in result.poles
            denominator = ComplexF64(z - pole.energy)
            denominator == 0 && throw(ArgumentError("zgrid contains a pole"))
            values[:, :, index] .+= pole.residue ./ denominator
        end
    end
    LehmannResult(result.poles, values, result.coverage_status,
                  merge(result.diagnostics, (; grid_points=length(zgrid))))
end
