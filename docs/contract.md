# GraftCI contract baseline

This repository implements the accepted `graft-ci` plan as a clean-room Julia
workspace.  The five package UUIDs and dependency direction are fixed in the
package manifests.  Version 1 uses the global impurity-then-bath fermion order,
the `(c†)^n|0>` convention, one-based public ranks, and explicit
`EnergyConvention(included_mu)`.  Only finite, normal, number-conserving
fermionic problems are execution eligible. General additive actions and
anonymous local routing remain non-executable.

## Fixed charge and spin

The manifold binds the declared `ChargeU1` action. To reduce it further, pass
an explicit `SpinPairing` and **one** doubled spin label: `SpinZ(2M)` selects
determinants with `N↑ - N↓ = 2M`; `TotalSpin(2S)` selects one highest-weight
configuration state function (CSF) per spin multiplet. Labels are integers.
Without a spin label, `spin_pairing` still requests only the original spin
diagnostic. Neither flavor names nor a bare `SU2Reduce` declaration define
the bath partners.

```julia
using GraftCISolver, GraftCIBasis
using GraftImpurityProblems: ChargeU1, problem_layout

# One impurity orbital (up, down), one bath orbital (down, up).
# Each subsystem's indices are local to its own canonical ordering.
pairing = SpinPairing(((1, 2),), ((2, 1),))
target = TargetIrrep(ChargeU1(problem_layout(problem)), U1Irrep(2))
request = CISolveRequest(target, Lowest(1); spin_pairing=pairing, spin_sector=TotalSpin(0))
singlet = solve!(CIWorkspace(), solver, problem, request)
```

The full impurity, bath and hybridization terms must conserve `Sz`. SU(2)
also requires a vanishing spin-raising commutator and a bath reference with
both partners equally occupied. The latter makes the charge-transfer
truncation spin invariant. One-body checks are exact; cancellation of three
or more interaction contributions uses a machine-precision bound local to
that commutator coefficient. Symmetry failures abort before workspace commit.

`SpinZSpace` enumerates spin-resolved hole, particle and impurity subsets.
For `TotalSpin`, the solver selects one of two implementations:

```julia
options = (; truncation=StrictChargeTransfer(2), energy_convention=EnergyConvention(0.0))
solver = CISolver(reference; options..., spin_basis=GUGASpace)  # default
oracle = CISolver(reference; options..., spin_basis=CSFSpace)   # determinant projection
```

Both use the same path order and phases. They have distinct identities, so
changing the backend does not reuse cached sectors or seeds. `CSFSpace`
retains the sparse Clebsch–Gordan expansion in `M=S` determinants and
compiles projected rows. This is the numerical reference.

### Direct GUGA action

`GUGASpace` enumerates charge-transfer-allowed spatial occupations and
Shavitt walks of intermediate spins, not determinants. A segment table
recouples a single orbital with the spin of its prefix. A spin-free
one-body generator `E_pq = Σσ c†_pσ c_qσ` carries a spinor between its two
endpoints. A normal-ordered two-body generator is
`e_pqrs = E_pq E_rs - δ_qr E_ps`. For overlapping intervals, the kernel
sums over at most two intermediate spins at each cut. The charge-transfer
projection acts only on the two external walks, not between generators.
This covers SU(2)-scalar one- and two-body terms, including Kanamori and
spin-independent Coulomb interactions. Higher-body operators are not lowered.

Leaving the spinor open at the right boundary gives the highest-weight
single-fermion transition used by the Green function. Davidson and band
Lanczos use the same matrix-free block action. The Hamiltonian stores its
diagonal, generator coefficients and segment table, not a list of matrix
elements. This trades repeated path evaluation for lower storage of edges;
it does not reduce the number of CSFs or remove Krylov-vector storage.
See [Dobrautz, Smart & Alavi, Sec. III](https://arxiv.org/abs/1905.01346)
for the graphical unitary group formulation.

Run the [bounded benchmark](../benchmark/guga_benchmark.jl) from the root:

```sh
OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=. --threads=1 benchmark/guga_benchmark.jl
```

The [recorded run](../benchmark/guga_results.tsv) used Julia 1.12.6 on
Apple M4, one Julia thread and **10 BLAS threads as reported by Julia**.
It compares two lowest singlet roots of four interacting impurity orbitals
with four or eight spatial bath orbitals, strict transfer order 2, using the
same starting vectors. Times are medians of three samples after warm-up.
Build includes basis construction and Hamiltonian compilation. Operator
size is `Base.summarysize(H)`, including the basis, not peak process memory.
Action times exclude compilation. Lanczos uses a normalized vector in the
smaller singlet sector and measures a resolvent, not an entire thermal trace.

On these two cases GUGA used 7.5–10.0 times less operator storage and built
2.1–3.8 times faster, but individual matrix-vector products were 15–18 times
slower. Davidson took 1.26–1.80 times as long. When projected rows fit and
are reused many times, the projection backend can be preferable.

## Finite-temperature Green functions

Specify every desired source sector and its **one-based** state indices.
For example, the following lists the full trace for the four modes above
with unrestricted transfer. For a partial trace, list just the selected
states. The solver's restart capacity must accommodate the roots requested
in each sector.

```julia
starts = Tuple(CIGreensStart(n, 1:d; spin_sector=TotalSpin(s))
    for (n, s, d) in ((0,0,1), (1,1,2), (2,0,3), (2,2,1), (3,1,2), (4,0,1)))
request = CIGreensRequest(starts; spin_pairing=pairing, beta=10.0, mu=0.0,
    included_mu=solver.energy_convention.included_mu, indices=[1, 2],
    zgrid=ComplexF64[0.1im, 0.3im], coverage_status=:complete, coverage_certified=true)
result = solve!(CIWorkspace(), solver, problem, request)
```

Do not mix charge-only, fixed-`Sz` and SU(2) sources. For fixed `Sz`, include
each desired projection explicitly. For SU(2), a root has thermal weight
proportional to `(2S+1) exp[-β(E-(μ-μ_included)N)]`. The two adjacent
branches `S′ = S ± 1/2` use highest-weight transitions. Their per-spin
residues are multiplied by `(2S+2)/(2(2S+1))` and `1/2`, respectively,
before thermal weighting. The result is the unpolarized trace, returned in
the requested global mode order, including both spin blocks when requested.
`coverage_status` describes the requested sources. Only
`diagnostics.thermodynamic_coverage == :complete` indicates that the selected
states, including multiplicity, account for the full Fock space.

Mathematical provenance is public: Kolorenč–Shick–Lichtenstein, PRB 92 085125
(2015), DOI 10.1103/PhysRevB.92.085125; Wallerberger–Held, PRR 4 033238
(2022), DOI 10.1103/PhysRevResearch.4.033238; and Davidson, JCP 17 87
(1975), DOI 10.1016/0021-9991(75)90065-0.  No reference implementation or
private behavioural-oracle source is tracked here.
