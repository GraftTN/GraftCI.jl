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
canonical_weights(values::AbstractVector{<:Real}, β::Real) = begin β > 0 && isfinite(β) || throw(ArgumentError("β must be finite positive")); z = -Float64(β) .* Float64.(values); p = exp.(z .- maximum(z)); p ./ sum(p) end
grand_canonical_weights(values::AbstractVector{<:Real}, charges::AbstractVector{<:Integer}, β::Real, μ::Real) = begin κ = Float64.(values) .- (Float64(μ) .* Float64.(charges)); canonical_weights(κ, β) end
struct LehmannPole{T}
    energy::Float64
    residue::Matrix{T}
end
struct LehmannResult{T}
    poles::Vector{LehmannPole{T}}
    values::Union{Nothing,Array{ComplexF64,3}}
    coverage_status::Symbol
end
