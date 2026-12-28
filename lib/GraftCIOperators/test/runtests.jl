using Test
using LinearAlgebra
using GraftCIBasis
using GraftCIOperators

include("spin_audit.jl")

include("g2_oracle.jl")
using .G2Oracle

"A key that compares factor kinds and indices without relying on normalization."
factor_key(factors) = Tuple((typeof(f), f.index) for f in factors)
term_map(terms) = Dict(factor_key(term.factors) => term.coefficient for term in terms)
adjoint_factors(factors) = Tuple((f isa Create ? Annihilate(f.index) : Create(f.index)) for f in reverse(factors))

@testset "G2 rightmost-first CAR oracle" begin
    # The first factor is the rightmost operator acting on the ket.  Mode 1
    # is an impurity mode, while mode 65 crosses the UInt64 word boundary.
    mode1 = big(1) << 0
    mode64 = big(1) << 63
    mode65 = big(1) << 64
    @test apply_rightmost_first(mode65, (Annihilate(65), Create(64))) == (mode64, 1.0)
    # The occupied impurity mode contributes two odd crossings, hence a + sign.
    @test apply_rightmost_first(mode1 | mode65, (Annihilate(65), Create(64))) == (mode1 | mode64, 1.0)
    @test apply_rightmost_first(mode1 | mode65, (Annihilate(65), Annihilate(1))) == (big(0), -1.0)
    @test apply_rightmost_first(mode64 | mode65, (Annihilate(65), Create(64))) === nothing
    @test apply_rightmost_first(mode65, (Annihilate(65), Annihilate(65))) === nothing
    @test apply_rightmost_first(big(0), (Annihilate(1), Create(1))) === nothing

    # Compile the boundary move too, using a compact strict manifold with an
    # occupied impurity and one bath particle.  The independent oracle finds
    # the destination by raw configuration words rather than rank().
    space = ConfigSpace(64, 1, BathReference(falses(64)), 2, StrictChargeTransfer(1))
    terms = [NormalizedFermionMonomial(2.0, (Annihilate(65), Create(64)))]
    A = compile_hamiltonian(space, terms)
    source = findfirst(s -> configuration_bits(s) == (mode1 | mode65), space.states)
    @test source !== nothing
    # Find the state with the same impurity and bath mode 64 occupied.
    destination_bits = mode1 | mode64
    destination_key = (65, ntuple(j -> UInt64((destination_bits >> (64 * (j - 1))) & ((big(1) << 64) - 1)), cld(65, 64)))
    destination = findfirst(s -> configuration_key(s) == destination_key, space.states)
    @test destination !== nothing
    if source !== nothing && destination !== nothing
        e = zeros(Float64, length(space)); e[source] = 1
        y = zeros(Float64, length(space)); mul!(y, A, e)
        @test y[destination] == 2.0
        @test count(!iszero, y) == 1
    end
end

@testset "G2 alternating zig-zag fixed point" begin
    terms = [NormalizedFermionMonomial(1.0, (Create(1), Create(2))),
             NormalizedFermionMonomial(1.0, (Annihilate(2), Annihilate(1))),
             NormalizedFermionMonomial(-1.0, (Annihilate(4), Create(4), Create(1), Create(2))),
             NormalizedFermionMonomial(-1.0, (Annihilate(2), Annihilate(1), Annihilate(4), Create(4)))]
    report = local_partition_report(terms, 4, ExactLocalConnectivity(16))
    @test report.routing_blocks == [[1, 4], [2], [3], [5, 8], [6], [7], [9, 12], [10], [11], [13, 16], [14], [15]]
    @test report.routing_blocks != report.hamiltonian_components
    @test report.merge_witness == [(9, 12, :zigzag), (13, 16, :zigzag)]
    @test any(target == 0 for table in values(report.routing_tables) for target in values(table))
    @test all(target != -1 for table in values(report.routing_tables) for target in values(table))
    @test all(length(class.signature) == length(report.routing_blocks) for class in report.routing_classes)
    @test all(length(entry) == 5 for class in report.routing_classes for entry in class.signature)
    @test all(entry[4] == 0 || entry[1] > 0 for class in report.routing_classes for entry in class.signature)
    @test all(entry[5] == 0 || entry[2] > 0 for class in report.routing_classes for entry in class.signature)
end

function _deterministic_real(k::Integer)
    # Deterministic pseudo-random values avoid a dependency on Random while
    # still exercising many independent real and complex Hermitian terms.
    modulus = big(2)^31
    Float64(mod(1103515245 * BigInt(k) + 12345, modulus)) / Float64(modulus) - 0.5
end

function _hermitian_terms(n::Int; complex_coefficients::Bool)
    terms = NormalizedFermionMonomial[]
    k = 1
    for a in 1:n, b in a:n
        re = 0.7 * _deterministic_real(k); k += 1
        im = complex_coefficients && a != b ? 0.7 * _deterministic_real(k + 17) : 0.0; k += 1
        coefficient = complex_coefficients ? ComplexF64(re, im) : re
        factors = (Annihilate(b), Create(a))
        push!(terms, NormalizedFermionMonomial(a == b ? real(coefficient) : coefficient, factors))
        a == b || push!(terms, NormalizedFermionMonomial(conj(coefficient), adjoint_factors(factors)))
    end
    # Add two-body terms with distinct modes and their exact adjoints.
    if n >= 4
        for (a, b, c, d) in ((1, 2, 3, 4), (2, 4, 1, 3), (1, 3, 4, 2))
            coefficient = complex_coefficients ? ComplexF64(0.23 * _deterministic_real(k), 0.19 * _deterministic_real(k + 9)) : 0.23 * _deterministic_real(k)
            k += 1
            factors = (Annihilate(c), Annihilate(d), Create(b), Create(a))
            push!(terms, NormalizedFermionMonomial(coefficient, factors))
            push!(terms, NormalizedFermionMonomial(conj(coefficient), adjoint_factors(factors)))
        end
    end
    terms
end

@testset "G2 independent projected action: real and complex Hermitian sets" begin
    space = ConfigSpace(2, 2, BathReference([true, false]), 2, StrictChargeTransfer(2))
    for complex_coefficients in (false, true)
        @testset "generated $(complex_coefficients ? :complex : :real)" begin
            terms = _hermitian_terms(4; complex_coefficients)
            expected = projected_dense(space, terms)
            A = compile_hamiltonian(space, terms)
            @test hermiticity_certificate(A)
            for j in axes(expected, 2)
                input = zeros(eltype(expected), size(expected, 2)); input[j] = 1
                actual = zeros(eltype(expected), size(expected, 1))
                mul!(actual, A, input)
                @test actual == expected[:, j]
            end
            @test diagonal!(similar(real.(diag(expected))), A) == real.(diag(expected))
        end
    end
end

@testset "G2 action scaling, alias, dimensions, scalars, finite preflight" begin
    space = ConfigSpace(1, 1, BathReference([false]), 1, StrictChargeTransfer(1))
    terms = [NormalizedFermionMonomial(2.0, (Annihilate(1), Create(1))),
             NormalizedFermionMonomial(3.0, (Annihilate(1), Create(2))),
             NormalizedFermionMonomial(3.0, (Annihilate(2), Create(1)))]
    A = compile_hamiltonian(space, terms)
    input = [1.0, 2.0]
    old = [0.25, -0.5]
    y = copy(old)
    mul!(y, A, input, 2.0, 0.5)
    expected = 2.0 .* projected_dense(space, terms) * input .+ 0.5 .* old
    @test y == expected
    @test_throws ArgumentError mul!(input, A, input)
    @test_throws DimensionMismatch mul!(zeros(1), A, input)
    @test_throws DimensionMismatch mul!(zeros(2), A, zeros(1))
    @test_throws ArgumentError compile_hamiltonian(space, [NormalizedFermionMonomial(1.0, (Create(0),))])
    @test_throws ArgumentError compile_hamiltonian(space, [NormalizedFermionMonomial(1.0, (Create(3),))])
    @test_throws ArgumentError NormalizedFermionMonomial(NaN, (Create(1),))
    @test_throws ArgumentError NormalizedFermionMonomial(Inf + 0im, (Create(1),))
    @test_throws ArgumentError ActionPolicy(SerialRows(), 0)
    @test_throws ArgumentError ActionPolicy(ThreadedRows(), Base.Threads.nthreads() + 1)

    complex_A = compile_hamiltonian(space, [NormalizedFermionMonomial(1.0 + 2im, (Annihilate(1), Create(2))),
                                           NormalizedFermionMonomial(1.0 - 2im, (Annihilate(2), Create(1)))])
    complex_y = zeros(ComplexF64, length(space))
    mul!(complex_y, complex_A, ComplexF64[1, 2])
    @test complex_y == projected_dense(space, complex_A.terms) * ComplexF64[1, 2]
end

@testset "G2 serial and requested threaded row modes" begin
    space = ConfigSpace(2, 2, BathReference([true, false]), 2, StrictChargeTransfer(2))
    terms = _hermitian_terms(4; complex_coefficients=true)
    A = compile_hamiltonian(space, terms)
    input = ComplexF64[sin(j) + im * cos(2j) for j in 1:length(space)]
    serial = zeros(ComplexF64, length(space))
    serial_workspace = action_workspace(A; policy=ActionPolicy(SerialRows(), 1))
    mul!(serial, A, input, 1.25 - 0.1im, -0.3 + 0.2im, serial_workspace)
    thread_count = min(2, Base.Threads.nthreads())
    threaded = zeros(ComplexF64, length(space))
    threaded_workspace = action_workspace(A; policy=ActionPolicy(ThreadedRows(), thread_count))
    mul!(threaded, A, input, 1.25 - 0.1im, -0.3 + 0.2im, threaded_workspace)
    @test threaded == serial
    @test threaded ≈ (1.25 - 0.1im) .* projected_dense(space, terms) * input .+ (-0.3 + 0.2im) .* zeros(length(space))
    @test_throws ArgumentError mul!(threaded, A, input, 1, 0, action_workspace(compile_hamiltonian(space, terms)))
    complex_zero = compile_hamiltonian(space, [NormalizedFermionMonomial(1.0 + 0im, (Annihilate(1), Create(1)))])
    @test eltype(complex_zero.terms) == NormalizedFermionMonomial{ComplexF64}
end

@testset "G2 exact cancellation, tiny edge, and Hermiticity" begin
    space = ConfigSpace(1, 1, BathReference([false]), 1, StrictChargeTransfer(1))
    f = (Annihilate(1), Create(2))
    cancelled = [NormalizedFermionMonomial(1.0, f), NormalizedFermionMonomial(-1.0, f)]
    A0 = compile_hamiltonian(space, cancelled)
    @test isempty(normalize_monomials(cancelled))
    @test all(iszero, projected_dense(space, cancelled))
    @test all(iszero, A0.incoming)
    report0 = local_partition_report(cancelled, 2, ExactLocalConnectivity(4))
    @test isempty(report0.hamiltonian_adjacency)
    @test all(length(component) == 1 for component in report0.hamiltonian_components)

    tiny = [NormalizedFermionMonomial(1e-14, f)]
    tiny_report = local_partition_report(tiny, 2, DiagnosticThresholdConnectivity(1e-12, 0.0))
    @test !tiny_report.execution_eligible
    @test !isempty(tiny_report.diagnostic_edges)
    witness = only(tiny_report.diagnostic_edges)
    @test witness.removed
    @test witness.threshold == 1e-12
    @test witness.source isa Int && witness.destination isa Int

    exact = [NormalizedFermionMonomial(1.0 + 2im, f),
             NormalizedFermionMonomial(1.0 - 2im, adjoint_factors(f))]
    @test hermiticity_certificate(compile_hamiltonian(space, exact))
    near = [NormalizedFermionMonomial(1.0 + 0im, f),
            NormalizedFermionMonomial(1.0 + 1e-14im, adjoint_factors(f))]
    @test !hermiticity_certificate(compile_hamiltonian(space, near))
end

@testset "G2 lowering prefactors and signs" begin
    h = one_body_terms(ComplexF64[1 2im; -2im 3]; offset=1)
    hm = term_map(h)
    @test length(h) == 4
    @test hm[(Tuple{DataType,Int}[(Annihilate, 2), (Create, 2)]...)] == 1 + 0im
    @test hm[(Tuple{DataType,Int}[(Annihilate, 3), (Create, 2)]...)] == 2im
    @test hm[(Tuple{DataType,Int}[(Annihilate, 2), (Create, 3)]...)] == -2im
    @test hm[(Tuple{DataType,Int}[(Annihilate, 3), (Create, 3)]...)] == 3 + 0im

    dd = density_density_terms([1.0 2.0; 2.0 3.0]; offset=1)
    dm = term_map(dd)
    @test length(dd) == 3
    @test dm[(Tuple{DataType,Int}[(Annihilate, 2), (Create, 2)]...)] == 1.0
    @test dm[(Tuple{DataType,Int}[(Annihilate, 3), (Create, 3)]...)] == 3.0
    @test dm[(Tuple{DataType,Int}[(Annihilate, 3), (Create, 3), (Annihilate, 2), (Create, 2)]...)] == 2.0

    pairs = [(1, 2), (3, 4)]
    all_flags = kanamori_terms(4.0, 2.0, 0.5, pairs; spin_flip=true, pair_hopping=true)
    no_spin_flip = kanamori_terms(4.0, 2.0, 0.5, pairs; spin_flip=false, pair_hopping=true)
    no_pair_hopping = kanamori_terms(4.0, 2.0, 0.5, pairs; spin_flip=true, pair_hopping=false)
    density_only = kanamori_terms(4.0, 2.0, 0.5, pairs; spin_flip=false, pair_hopping=false)
    @test (length(all_flags), length(no_spin_flip), length(no_pair_hopping), length(density_only)) == (10, 8, 8, 6)
    @test term_map(all_flags)[factor_key((Annihilate(3), Create(4), Annihilate(2), Create(1)))] == -0.5
    @test term_map(all_flags)[factor_key((Annihilate(3), Annihilate(4), Create(2), Create(1)))] == 0.5
    @test !haskey(term_map(no_spin_flip), factor_key((Annihilate(3), Create(4), Annihilate(2), Create(1))))
    @test !haskey(term_map(no_pair_hopping), factor_key((Annihilate(3), Annihilate(4), Create(2), Create(1))))
    @test_throws ArgumentError kanamori_terms(-1.0, 2.0, 0.5, pairs)

    tensor = zeros(ComplexF64, 2, 2, 2, 2)
    tensor[1, 2, 2, 1] = 8 + 2im
    tensor[2, 1, 1, 2] = 8 - 2im
    bare = coulomb_terms(tensor, BareCoulombTensor())
    antisym_tensor = zeros(ComplexF64, 2, 2, 2, 2)
    for (a,b,c,d,v) in ((1,2,2,1,8.0),(2,1,2,1,-8.0),(1,2,1,2,-8.0),(2,1,1,2,8.0))
        antisym_tensor[a,b,c,d] = v
    end
    antisym = coulomb_terms(antisym_tensor, AntisymmetrizedVertex())
    raw_coulomb(U, pref) = [NormalizedFermionMonomial(pref * U[a,b,c,d],
        (Annihilate(c), Annihilate(d), Create(b), Create(a)))
        for a in axes(U, 1), b in axes(U, 2), c in axes(U, 3), d in axes(U, 4)
        if U[a,b,c,d] != 0]
    coulomb_space = ConfigSpace(0, 2, BathReference(Bool[]), 2, StrictChargeTransfer(0))
    raw_bare = raw_coulomb(tensor, 0.5)
    raw_antisym = raw_coulomb(antisym_tensor, 0.25)
    @test projected_dense(coulomb_space, bare) == projected_dense(coulomb_space, raw_bare)
    @test projected_dense(coulomb_space, antisym) == projected_dense(coulomb_space, raw_antisym)
    @test term_map(bare) == term_map(normalize_monomials(raw_bare))
    @test term_map(antisym) == term_map(normalize_monomials(raw_antisym))
    @test term_map(normalize_monomials(raw_antisym)) == term_map(normalize_monomials(normalize_monomials(raw_antisym)))

    real_tensor = zeros(Float64, 2, 2, 2, 2)
    real_tensor[1, 2, 2, 1] = 2.0
    real_tensor[2, 1, 1, 2] = 2.0
    real_coulomb = coulomb_terms(real_tensor, BareCoulombTensor())
    @test all(typeof(term.coefficient) === Float64 for term in real_coulomb)
    real_coulomb_operator = compile_hamiltonian(coulomb_space, real_coulomb)
    @test eltype(real_coulomb_operator.terms) === NormalizedFermionMonomial{Float64}

    complex_zero_tensor = ComplexF64.(real_tensor)
    complex_zero_coulomb = coulomb_terms(complex_zero_tensor, BareCoulombTensor())
    @test all(typeof(term.coefficient) === ComplexF64 for term in complex_zero_coulomb)
    complex_zero_operator = compile_hamiltonian(coulomb_space, complex_zero_coulomb)
    @test eltype(complex_zero_operator.terms) === NormalizedFermionMonomial{ComplexF64}
end

@testset "G2 Phase-I/Phase-II local partition and routing diagnostics" begin
    hop = [NormalizedFermionMonomial(1.0, (Annihilate(1), Create(2))),
           NormalizedFermionMonomial(1.0, (Annihilate(2), Create(1)))]
    report = local_partition_report(hop, 2, ExactLocalConnectivity(4))
    @test report.execution_eligible
    @test report.named_quantum_numbers === nothing
    @test !report.physical_sector
    # Both Phase-I components and Phase-II routing blocks are exposed.  This
    # fixture has no additional route closure beyond the Hamiltonian union.
    @test report.routing_blocks == report.hamiltonian_components
    @test any(component == [2, 3] for component in report.hamiltonian_components)
    @test OperatorRoutingClass((:phase_i, :hop, 1, 2)).signature == (:phase_i, :hop, 1, 2)

    disabled = local_partition_report(hop, 2, DisabledLocalPartition())
    @test !disabled.execution_eligible
    @test isempty(disabled.hamiltonian_components)
    @test isempty(disabled.routing_blocks)

    threshold = local_partition_report(hop, 2, DiagnosticThresholdConnectivity(2.0, 0.0))
    @test !threshold.execution_eligible
    @test !isempty(threshold.diagnostic_edges)
    @test all(hasproperty(edge, :threshold) && hasproperty(edge, :removed) for edge in threshold.diagnostic_edges)
end

@testset "G2 finite-factor conformance" begin
    factor = RadixFactorSpace(2)
    @test factor_dimension(factor) == 3
    @test factor_identity(factor) == (:radix, 2)
    @test factor_contains(factor, 0)
    @test factor_contains(factor, 2)
    @test !factor_contains(factor, 3)
    @test factor_rank(factor, 2) == 2
    @test factor_unrank(factor, 0) == 0
    @test_throws BoundsError factor_rank(factor, 3)
    @test_throws BoundsError factor_unrank(factor, 3)
    matrix = [0.0 0 0; 1 0 0; 0 2 0]
    operator = DenseFactorOperator(factor, factor, matrix)
    @test factor_source(operator) === factor
    @test factor_destination(operator) === factor
    @test collect(incoming_transitions(operator, 2)) == [(1, 2.0)]
    @test_throws BoundsError collect(incoming_transitions(operator, 3))
end

@testset "G2 P0 dense-free storage, repeated-mode Coulomb, routing closure, and workspace ownership" begin
    # A matrix-free compiled action must not require a dense projected matrix
    # as part of its persistent representation.
    @test :matrix ∉ fieldnames(CompiledHamiltonian)

    # A typed complex scalar with zero imaginary part must retain ComplexF64;
    # silently converting it to a real coefficient loses the caller's scalar
    # contract and can change downstream workspace types.
    typed = normalize_monomials([NormalizedFermionMonomial(ComplexF64(1 + 0im), (Annihilate(1), Create(1)))])
    @test length(typed) == 1
    @test typeof(typed[1].coefficient) === ComplexF64

    # Repeated-mode Coulomb factors exercise the canonical CAR structural
    # reduction and exact self-adjoint certificate without using a dense oracle.
    tensor = zeros(ComplexF64, 2, 2, 2, 2)
    tensor[1, 2, 1, 2] = ComplexF64(4 + 0im)
    repeated = coulomb_terms(tensor, BareCoulombTensor())
    @test length(repeated) == 1
    @test typeof(repeated[1].coefficient) === ComplexF64
    repeated_space = ConfigSpace(0, 2, BathReference(Bool[]), 1, StrictChargeTransfer(0))
    @test hermiticity_certificate(compile_hamiltonian(repeated_space, repeated))

    # Deterministic ComplexF64 Bare tensor: impose only the physical pair
    # relation U[c,d,a,b] = conj(U[a,b,c,d]) and let the independent oracle
    # decide whether the resulting projected operator is Hermitian.
    random_tensor = zeros(ComplexF64, 2, 2, 2, 2)
    serial = 1
    for a in 1:2, b in 1:2, c in 1:2, d in 1:2
        source_pair = (a, b, c, d)
        destination_pair = (c, d, a, b)
        source_pair <= destination_pair || continue
        value = ComplexF64(0.37 * _deterministic_real(serial), 0.29 * _deterministic_real(serial + 23))
        serial += 1
        source_pair == destination_pair && (value = ComplexF64(real(value), 0))
        random_tensor[a, b, c, d] = value
        random_tensor[c, d, a, b] = conj(value)
    end
    random_bare = coulomb_terms(random_tensor, BareCoulombTensor())
    full_two_mode = ConfigSpace(0, 2, BathReference(Bool[]), 2, StrictChargeTransfer(0))
    random_expected = projected_dense(full_two_mode, random_bare)
    random_operator = compile_hamiltonian(full_two_mode, random_bare)
    @test hermiticity_certificate(random_operator)
    @test any(!iszero, random_expected)
    @test random_expected == adjoint(random_expected)
    tensor3 = ComplexF64[complex(_deterministic_real(a + 3b + 7c + 11d), _deterministic_real(a + b + c + d + 19)) for a in 1:3, b in 1:3, c in 1:3, d in 1:3]
    tensor3 = (tensor3 + permutedims(conj.(tensor3), (3, 4, 1, 2))) / 2
    @test hermiticity_certificate(compile_hamiltonian(ConfigSpace(0, 3, BathReference(Bool[]), 2, StrictChargeTransfer(0)), coulomb_terms(tensor3, BareCoulombTensor())))
    near_tensor = copy(tensor3); near_tensor[1, 1, 1, 2] += 1e-14
    @test_throws ArgumentError coulomb_terms(near_tensor, BareCoulombTensor())

    # Alternating fixed-anchor zig-zag: the late Create(3) union exposes a
    # newly merged source block to an earlier route on the next closure pass.
    # The n4 projector terms cancel the direct Phase-I links on the anchored
    # mode-4 sector, leaving a genuine Phase-II-only merge chain.
    zigzag_terms = [
        NormalizedFermionMonomial(1.0, (Create(1), Create(2))),
        NormalizedFermionMonomial(1.0, (Annihilate(2), Annihilate(1))),
        NormalizedFermionMonomial(-1.0, (Annihilate(4), Create(4), Create(1), Create(2))),
        NormalizedFermionMonomial(-1.0, (Annihilate(2), Annihilate(1), Annihilate(4), Create(4))),
    ]
    zigzag = local_partition_report(zigzag_terms, 4, ExactLocalConnectivity(16))
    @test hasproperty(zigzag, :hamiltonian_components)
    @test hasproperty(zigzag, :routing_blocks)
    @test hasproperty(zigzag, :merge_witness)
    @test zigzag.hamiltonian_components == [[1, 4], [2], [3], [5, 8], [6], [7], [9], [10], [11], [12], [13], [14], [15], [16]]
    @test zigzag.routing_blocks == [[1, 4], [2], [3], [5, 8], [6], [7], [9, 12], [10], [11], [13, 16], [14], [15]]
    @test zigzag.merge_witness == [(9, 12, :zigzag), (13, 16, :zigzag)]
    @test haskey(zigzag.routing_tables, (:create, 1))
    @test haskey(zigzag.routing_tables, (:annihilate, 1))
    @test all(length(values(table)) == length(zigzag.routing_blocks) for table in values(zigzag.routing_tables))
    @test all(!isempty(class.signature) for class in zigzag.routing_classes)
    @test all(length(witness) == 3 for witness in zigzag.merge_witness)
    route_classes = [OperatorRoutingClass((:phase_i, :hop, 1, 2)),
                     OperatorRoutingClass((:phase_ii, :create, 1, 2, 3))]
    @test length(unique(getproperty.(route_classes, :signature))) == 2

    # Hold the workspace from one task while a second task attempts an action;
    # the contender must fail deterministically, and the workspace must be
    # reusable after ownership is released.
    ws_space = ConfigSpace(1, 1, BathReference([false]), 1, StrictChargeTransfer(1))
    ws_operator = compile_hamiltonian(ws_space, [NormalizedFermionMonomial(1.0, (Annihilate(1), Create(1)))])
    ws = action_workspace(ws_operator)
    input = ones(Float64, length(ws_space)); output = zeros(Float64, length(ws_space))
    acquired = Channel{Nothing}(1); release = Channel{Nothing}(1)
    holder = @async begin
        ws.owner = current_task()
        put!(acquired, nothing)
        take!(release)
        ws.owner = nothing
    end
    take!(acquired)
    contender = @async begin
        try
            mul!(output, ws_operator, input, 1.0, 0.0, ws)
            :ok
        catch exception
            exception
        end
    end
    result = fetch(contender)
    @test result isa ArgumentError
    put!(release, nothing)
    wait(holder)
    @test ws.owner === nothing
    mul!(output, ws_operator, input, 1.0, 0.0, ws)
    @test all(isfinite, output)
end

@testset "G2 exact-a72cc79 canonical, routing, workspace, and scalar regressions" begin
    space = ConfigSpace(0, 2, BathReference(Bool[]), 1, StrictChargeTransfer(0))

    # Every entry point must reject a non-normal factor string, rather than
    # allowing normalize/compile/certification to acquire divergent semantics.
    nonnormal = [NormalizedFermionMonomial(1.0, ("not-a-fermion-factor",))]
    @test_throws ArgumentError normalize_monomials(nonnormal)
    @test_throws ArgumentError compile_hamiltonian(space, nonnormal)

    raw = [NormalizedFermionMonomial(1.0 + 2im, (Create(2), Annihilate(1))),
           NormalizedFermionMonomial(1.0 - 2im, (Create(1), Annihilate(2)))]
    normalized = normalize_monomials(raw)
    compiled = compile_hamiltonian(space, raw)
    @test [(m.factors, m.coefficient) for m in compiled.terms] == [(m.factors, m.coefficient) for m in normalized]
    @test hermiticity_certificate(compiled)

    # Dense compatibility properties/materializers are forbidden: action and
    # certification must consume incoming kernels only.
    @test !hasproperty(compiled, :matrix)
    @test !isdefined(GraftCIOperators, :_materialize_dense)

    phase_i_only = local_partition_report(NormalizedFermionMonomial[], 3, ExactLocalConnectivity(8))
    @test isempty(phase_i_only.merge_witness)

    workspace = action_workspace(compiled)
    x = ones(ComplexF64, length(space)); y = zeros(ComplexF64, length(space))
    workspace.owner = current_task()
    @test_throws ArgumentError mul!(y, compiled, x, 1.0, 0.0, workspace)
    @test workspace.owner === nothing
    mul!(y, compiled, x, 1.0, 0.0, workspace)
    @test all(isfinite, y)

    before = copy(y)
    @test_throws ArgumentError mul!(y, compiled, x, NaN, 0.0, workspace)
    @test y == before
    @test_throws ArgumentError mul!(y, compiled, x, 1.0, Inf, workspace)
    @test y == before
end

@testset "G2 final fail-closed argument validation" begin
    space = ConfigSpace(0, 2, BathReference(Bool[]), 1, StrictChargeTransfer(0))
    terms = [NormalizedFermionMonomial(1.0, (Annihilate(1), Create(1)))]
    operator = compile_hamiltonian(space, terms)
    input = ones(Float64, length(space)); output = fill(3.0, length(space)); before = copy(output)

    @test_throws ArgumentError ActionPolicy(:unsupported_mode)
    @test_throws ArgumentError ActionPolicy(SerialRows(), 1, :unsupported_partition)
    @test_throws ArgumentError ActionPolicy(SerialRows(), 1, StaticContiguousRows(), :unsupported_order)
    @test_throws ArgumentError ActionPolicy(SerialRows(), 1, StaticContiguousRows(), CanonicalKernelOrder(), :unsupported_repro)

    @test_throws ArgumentError mul!(output, operator, input, 1.0, 0.0, Ref(:arbitrary_workspace))
    @test output == before
    @test_throws Exception compile_hamiltonian(space, terms; unsupported_keyword=true)
    @test_throws ArgumentError action_workspace(operator, 0)
    @test_throws ArgumentError action_workspace(operator, -1)
    block_workspace = action_workspace(operator, 2)
    @test length(block_workspace.scratch) == 2 * length(operator.incoming)

    bad_factor = [NormalizedFermionMonomial(1.0, (Create(3),))]
    @test_throws ArgumentError local_partition_report(bad_factor, 2, DisabledLocalPartition())
    @test_throws ArgumentError local_partition_report(bad_factor, 2, ExactLocalConnectivity(4))
    bad_string = [NormalizedFermionMonomial(1.0, ("not-a-factor",))]
    @test_throws ArgumentError local_partition_report(bad_string, 2, DisabledLocalPartition())
end

@testset "G2 word-level compiler: truncated multiword spaces and thread-count invariance" begin
    # Bath levels, impurity-bath hybridization, and impurity two-body terms on
    # top of the generated impurity set, each with its exact adjoint.
    function bath_terms(nimp::Int, nbath::Int)
        terms = _hermitian_terms(nimp; complex_coefficients=true)
        for q in 1:nbath
            push!(terms, NormalizedFermionMonomial(0.4 * _deterministic_real(500 + q), (Annihilate(nimp + q), Create(nimp + q))))
            v = ComplexF64(0.3 * _deterministic_real(700 + q), 0.3 * _deterministic_real(900 + q))
            factors = (Annihilate(nimp + q), Create(1 + q % nimp))
            push!(terms, NormalizedFermionMonomial(v, factors))
            push!(terms, NormalizedFermionMonomial(conj(v), adjoint_factors(factors)))
        end
        terms
    end
    # Independent of production ranking: destinations are found by raw configuration words.
    function projected_dense_transition(source, destination, factors)
        nbits = source.n_bath + source.n_impurity
        row_of = Dict(configuration_key(state) => i for (i, state) in enumerate(destination.states))
        dense = zeros(Float64, length(destination), length(source))
        for (j, state) in enumerate(source.states)
            result = apply_rightmost_first(configuration_bits(state), factors)
            result === nothing && continue
            bits, sign = result
            key = (nbits, ntuple(w -> UInt64((bits >> (64 * (w - 1))) & ((big(1) << 64) - 1)), cld(nbits, 64)))
            i = get(row_of, key, 0)
            i == 0 || (dense[i, j] += sign)
        end
        dense
    end
    # 65 modes cross the word boundary; the second space reaches two holes and two particles.
    wide_reference = BathReference([isodd(q) || q % 5 == 0 for q in 1:61])
    spaces = (ConfigSpace(61, 4, wide_reference, count(wide_reference.occupied) + 2, StrictChargeTransfer(1)),
              ConfigSpace(8, 4, BathReference([q <= 4 for q in 1:8]), 6, RectangularChargeTransfer(2, 2)))
    for space in spaces
        terms = bath_terms(space.n_impurity, space.n_bath)
        A = compile_hamiltonian(space, terms)
        @test hermiticity_certificate(A)
        # The oracle sums in the order it is given; canonical order makes the comparison exact.
        expected = projected_dense(space, normalize_monomials(terms))
        actual = zeros(ComplexF64, size(expected))
        for (i, row) in enumerate(A.incoming), (j, c) in row
            actual[i, j] = c
        end
        @test actual == expected
        @test all(issorted(first.(row)) && allunique(first.(row)) for row in A.incoming)
        @test all(c != 0 for row in A.incoming for (_, c) in row)
        for threads in unique((1, Threads.nthreads()))
            @test compile_hamiltonian(space, terms; threads).incoming == A.incoming
        end
        lower = ConfigSpace(space.n_bath, space.n_impurity, space.reference, space.target_charge - 1, space.policy)
        for factors in ((Annihilate(2),), (Annihilate(space.n_impurity + space.n_bath),))
            serial = compile_transition(space, lower, factors; threads=1)
            @test compile_transition(space, lower, factors).incoming == serial.incoming
            dense = projected_dense_transition(space, lower, factors)
            @test all(dense[i, j] == c for (i, row) in enumerate(serial.incoming) for (j, c) in row)
            @test sum(length, serial.incoming) == count(!iszero, dense)
        end
    end
    space = first(spaces)
    terms = bath_terms(space.n_impurity, space.n_bath)
    @test_throws ArgumentError compile_hamiltonian(space, terms; threads=0)
    @test_throws ArgumentError compile_hamiltonian(space, terms; threads=Threads.nthreads() + 1)
    @test_throws ArgumentError compile_transition(space, space, (Annihilate(1), Create(2)); threads=0)
    # Workspace capacities are checked in machine integers and still fail closed.
    operator = compile_hamiltonian(space, terms)
    @test_throws OverflowError action_workspace(operator, typemax(Int))
    @test_throws OverflowError action_workspace(operator, big(2)^70)
    @test_throws OverflowError action_workspace(compile_transition(space, space, (Annihilate(1), Create(2))), typemax(Int))
end

include("g6_transitions.jl")
include("csf.jl")
include("guga.jl")
