struct RitzSubspaceSeed{T,S,I}
    coefficients::Matrix{T}
    values::Vector{Float64}
    space::S
    identity::I
    weights::Union{Nothing,Matrix{Float64}}
end
struct ManifoldProjectorSeed{S,I}
    space::S
    identity::I
    dimension::Int
end
normalized_weight(L::AbstractMatrix) = begin W = Matrix(L * L'); trW = real(tr(W)); trW > 0 || throw(ArgumentError("weight factor is zero")); W ./ trW end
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
