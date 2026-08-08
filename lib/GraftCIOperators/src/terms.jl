abstract type AbstractCoulombConvention end
struct BareCoulombTensor <: AbstractCoulombConvention end
struct AntisymmetrizedVertex <: AbstractCoulombConvention end

struct Create
    index::Int
    function Create(index::Integer)
        index > 0 || throw(ArgumentError("mode index must be positive")); new(Int(index))
    end
end
struct Annihilate
    index::Int
    function Annihilate(index::Integer)
        index > 0 || throw(ArgumentError("mode index must be positive")); new(Int(index))
    end
end
struct NormalizedFermionMonomial{T<:Number}
    coefficient::T
    factors::Tuple
    function NormalizedFermionMonomial(coefficient::T, factors::Tuple) where {T<:Number}
        isfinite(real(coefficient)) && isfinite(imag(complex(coefficient))) || throw(ArgumentError("coefficient must be finite"))
        new{T}(coefficient, factors)
    end
end
NormalizedFermionMonomial(c::Number, factors::AbstractVector) = NormalizedFermionMonomial(c, Tuple(factors))

"Canonical structural key and exchange sign for disjoint normal-ordering moves."
function _canonical_structural(factors::Tuple)
    fs = collect(factors); sign = 1.0
    for i in eachindex(fs), j in i+1:length(fs)
        fs[i].index == fs[j].index && fs[i] isa Create && fs[j] isa Annihilate && return nothing
        fs[i].index == fs[j].index && typeof(fs[i]) == typeof(fs[j]) && return nothing
    end
    key(x) = (x isa Annihilate ? 0 : 1, x.index)
    for i in 1:length(fs)-1, j in 1:length(fs)-i
        if key(fs[j]) > key(fs[j+1])
            fs[j], fs[j+1] = fs[j+1], fs[j]; sign = -sign
        end
    end
    Tuple(fs), sign
end

function _normal_form(m::NormalizedFermionMonomial)
    # Factors are rightmost-first.  We canonicalize disjoint fermion factors
    # into annihilator-then-creator normal order while accumulating the exact
    # exchange sign.  A same-mode creator/annihilator inversion would require
    # the CAR identity term (1-n), so that unsupported input fails closed.
    fs = collect(m.factors); sign = one(m.coefficient)
    for i in eachindex(fs)
        fs[i] isa Union{Create,Annihilate} || throw(ArgumentError("invalid fermion factor"))
    end
    for i in eachindex(fs), j in i+1:length(fs)
        fs[i].index == fs[j].index && fs[i] isa Create && fs[j] isa Annihilate && throw(ArgumentError("same-mode creator/annihilator inversion requires CAR expansion"))
    end
    structural = _canonical_structural(Tuple(fs)); structural === nothing && return nothing
    factors, sign = structural
    NormalizedFermionMonomial(m.coefficient * sign, factors)
end

function normalize_monomials(ms::AbstractVector{<:NormalizedFermionMonomial})
    sums = Dict{Tuple,Number}()
    saw_complex = any(m -> m.coefficient isa Complex, ms)
    for m in ms
        n = _normal_form(m); n === nothing && continue
        sums[n.factors] = get(sums, n.factors, zero(n.coefficient)) + n.coefficient
    end
    allreal = all(iszero(imag(complex(c))) for c in values(sums))
    out = allreal && !saw_complex ? NormalizedFermionMonomial{Float64}[] : NormalizedFermionMonomial{ComplexF64}[]
    for (f, c) in sort(collect(sums), by=x -> string(x[1]))
        if c != 0
            converted = allreal && !saw_complex ? Float64(real(c)) : ComplexF64(c)
            push!(out, NormalizedFermionMonomial(converted, f))
        end
    end
    out
end
