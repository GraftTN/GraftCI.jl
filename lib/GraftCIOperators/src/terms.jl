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

function _normal_form(m::NormalizedFermionMonomial)
    # Factors are rightmost-first.  Adjacent equal fermion operators vanish;
    # bubble sorting is independent of the caller's input ordering.
    fs = collect(m.factors); sign = one(m.coefficient)
    for i in eachindex(fs)
        fs[i] isa Union{Create,Annihilate} || throw(ArgumentError("invalid fermion factor"))
    end
    for i in 1:length(fs)-1
        for j in 1:length(fs)-i
            a, b = fs[j], fs[j+1]
            key(x) = (x.index, x isa Annihilate ? 0 : 1)
            if key(a) > key(b)
                fs[j], fs[j+1] = b, a; sign = -sign
            end
        end
    end
    for i in 1:length(fs)-1
        fs[i].index == fs[i+1].index && typeof(fs[i]) == typeof(fs[i+1]) && return nothing
    end
    NormalizedFermionMonomial(m.coefficient * sign, Tuple(fs))
end

function normalize_monomials(ms::AbstractVector{<:NormalizedFermionMonomial})
    sums = Dict{Tuple,ComplexF64}()
    for m in ms
        n = _normal_form(m); n === nothing && continue
        sums[n.factors] = get(sums, n.factors, 0.0 + 0im) + complex(n.coefficient)
    end
    out = NormalizedFermionMonomial{ComplexF64}[]
    for (f, c) in sort(collect(sums), by=x -> string(x[1]))
        c != 0 && push!(out, NormalizedFermionMonomial(c, f))
    end
    out
end
