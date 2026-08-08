using LinearAlgebra
using GraftCIBasis
using GraftCIOperators
using GraftImpurityFoundations
using GraftImpurityBaths
using GraftImpurityInteractions
using GraftImpurityProblems

"""Small, immutable spinful AIM fixture used by the independent G4 tests."""
function g4_fixture(; statistics::Symbol=:fermion,
                     bath_energies::AbstractVector{<:Real}=[-0.6, 0.9],
                     couplings::AbstractVector{<:AbstractVector}=
                         [[0.42 + 0.11im, -0.08 + 0.17im],
                          [0.13 - 0.19im, 0.31 + 0.04im]],
                     h_loc::AbstractMatrix=[-0.2 0.07 + 0.03im;
                                            0.07 - 0.03im 0.25],
                     U::AbstractMatrix=zeros(2, 2))
    layout = FlavorLayout([:up, :down],
                           Dict(:up => :impurity, :down => :impurity),
                           Dict(:impurity => [:up, :down]);
                           basis=:g4_fixture)
    partition = Partition(:normal => [:up, :down])
    orbitals = BathOrbitals(bath_energies, couplings,
                            collect(1:length(bath_energies)),
                            ones(Int, length(bath_energies)),
                            fill(:up, length(bath_energies));
                            layout, partition)
    bath = DiscreteBath(layout, partition, orbitals; statistics)
    local_term = ImpurityOneBody(h_loc, layout)
    interaction = DensityDensityInteraction(U, layout)
    symmetry = ImpuritySymmetryDeclaration(ChargeU1(layout))
    problem = ImpurityProblem(bath, local_term, interaction, symmetry)
    reference = BathReference([e < 0 for e in bath_energies]; mu_ref=0.0)
    (; layout, partition, orbitals, bath, local_term, interaction, symmetry,
       problem, reference)
end

"""Apply one normal-ordered fermion factor string to a Fock bit pattern.

This intentionally does not call GraftCI's compiler/ranker and is the dense
oracle used to check the lowered AIM Hamiltonian.
"""
function g4_apply(bits::UInt64, factors::Tuple, nbits::Int)
    state = bits
    phase = 1.0 + 0.0im
    # GraftCI's normalized monomial tuple is stored in rightmost-first
    # execution order: the first factor acts on the ket.
    for factor in factors
        index = factor.index
        1 <= index <= nbits || return nothing
        mask = UInt64(1) << (index - 1)
        below = index == 1 ? 0 : count_ones(state & (mask - UInt64(1)))
        phase *= isodd(below) ? -1 : 1
        if factor isa Annihilate
            state & mask == 0 && return nothing
            state &= ~mask
        else
            state & mask != 0 && return nothing
            state |= mask
        end
    end
    return state, phase
end

"""Independent dense AIM matrix in global impurity-then-bath mode order."""
function g4_dense_aim(fixture)
    nimp, nbath = length(fixture.layout.flavors), length(fixture.orbitals)
    n = nimp + nbath
    H = zeros(ComplexF64, 1 << n, 1 << n)
    add_term!(factors, coefficient) = begin
        for ket in UInt64(0):(UInt64(1) << n) - UInt64(1)
            result = g4_apply(ket, factors, n)
            result === nothing && continue
            bra, phase = result
            H[Int(bra) + 1, Int(ket) + 1] += coefficient * phase
        end
    end
    for a in 1:nimp, b in 1:nimp
        add_term!((Annihilate(b), Create(a)), fixture.local_term.matrix[a, b])
    end
    for q in 1:nbath
        mode = nimp + q
        add_term!((Annihilate(mode), Create(mode)), fixture.orbitals.energies[q])
        for p in 1:nimp
            V = fixture.orbitals.couplings[q][p]
            iszero(V) && continue
            add_term!((Annihilate(mode), Create(p)), V)
            add_term!((Annihilate(p), Create(mode)), conj(V))
        end
    end
    for a in 1:nimp, b in a:nimp
        U = fixture.interaction.U[a, b]
        iszero(U) && continue
        if a == b
            add_term!((Annihilate(a), Create(a)), U)
        else
            add_term!((Annihilate(a), Create(a), Annihilate(b), Create(b)), U)
        end
    end
    H
end

"""Restrict a dense matrix to the fixed total-particle-number sector."""
function g4_sector_dense(H::AbstractMatrix, nbits::Int, charge::Int)
    states = UInt64[i for i in UInt64(0):(UInt64(1) << nbits) - UInt64(1)
                    if count_ones(i) == charge]
    H[Integer.(states) .+ 1, Integer.(states) .+ 1], states
end
