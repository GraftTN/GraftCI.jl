# Project only sparse determinant edges. The outer loop owns one reduced
# row, so parallel compilation leaves all accumulation orders unchanged.
function _project_csf_rows!(rows::Vector{Vector{Tuple{Int,T}}},
                            source::CSFSpace, destination::CSFSpace,
                            determinant_rows::Vector{Vector{Tuple{Int,T}}},
                            hermitian::Bool, indices::UnitRange{Int}) where {T}
    row = Dict{Int,T}()
    for i in indices
        empty!(row)
        for (di, left) in destination.expansion[i], (dj, value) in determinant_rows[di],
            (j, right) in source.couplings[dj]
            hermitian && j < i && continue
            row[j] = get(row, j, zero(T)) + left * value * right
        end
        if hermitian && haskey(row, i)
            row[i] = real(row[i])
        end
        rows[i] = [(j, row[j]) for j in sort!(collect(keys(row))) if !iszero(row[j])]
    end
    nothing
end

function _project_csf(source::CSFSpace, destination::CSFSpace,
                      determinant_rows::Vector{Vector{Tuple{Int,T}}},
                      threads::Int; hermitian::Bool=false) where {T}
    n = length(destination)
    rows = Vector{Vector{Tuple{Int,T}}}(undef, n)
    chunks = min(threads, cld(n, 64))
    if chunks <= 1
        _project_csf_rows!(rows, source, destination, determinant_rows, hermitian, 1:n)
    else
        ranges = [(fld((c - 1) * n, chunks) + 1):fld(c * n, chunks) for c in 1:chunks]
        tasks = [Base.Threads.@spawn _project_csf_rows!(
                     rows, source, destination, determinant_rows, hermitian, range) for range in ranges]
        foreach(fetch, tasks)
    end
    if hermitian
        # Fill the other triangle from the first to preserve exact conjugacy.
        for i in eachindex(rows), (j, coefficient) in rows[i]
            j > i && push!(rows[j], (i, conj(coefficient)))
        end
        foreach(row -> sort!(row; by=first), rows)
    end
    rows
end

function compile_hamiltonian(space::CSFSpace, terms::AbstractVector{<:NormalizedFermionMonomial};
                             threads::Integer=Base.Threads.nthreads())
    determinant = compile_hamiltonian(space.determinants, terms; threads)
    rows = _project_csf(space, space, determinant.incoming, Int(threads);
                        hermitian=hermiticity_certificate(determinant))
    CompiledHamiltonian(determinant.terms, space, rows)
end

function compile_transition(source::CSFSpace, destination::CSFSpace, factors::Tuple;
                            threads::Integer=Base.Threads.nthreads())
    determinant = compile_transition(source.determinants, destination.determinants, factors; threads)
    rows = _project_csf(source, destination, determinant.incoming, Int(threads))
    CompiledTransition{eltype(determinant),CSFSpace,CSFSpace}(factors, source, destination, rows)
end
