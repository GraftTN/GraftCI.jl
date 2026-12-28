# Insert c†_{pσ} c†_{rτ} c_{sτ} c_{qσ} and its adjoint for each spin pair.
function _guga_test_double!(terms, pairs, p, q, r, s, coefficient)
    for σ in 1:2, τ in 1:2
        factors = (Annihilate(pairs[q][σ]), Annihilate(pairs[s][τ]),
                   Create(pairs[r][τ]), Create(pairs[p][σ]))
        push!(terms, NormalizedFermionMonomial(coefficient, factors))
        push!(terms, NormalizedFermionMonomial(conj(coefficient), adjoint_factors(factors)))
    end
end

function _test_guga_block(A, expected, policy)
    @test size(A) == size(expected)
    n = size(expected, 2)
    X = Matrix{ComplexF64}(I, n, n)
    initial = 0.25 - 0.125im
    Y = fill(initial, size(expected))
    α, β = 1.25 - 0.25im, -0.5
    ws = action_workspace(A, n; policy)
    mul!(Y, A, X, α, β, ws)
    @test all(isfinite, expected) && all(isfinite, Y)
    @test Y ≈ α .* expected .+ β * initial atol=1e-10 rtol=1e-10
    ws
end

@testset "GUGA versus determinant-projected CSF" begin
    pairs = ((5, 7), (3, 2), (8, 6), (4, 1))
    reference = BathReference(Bool[])
    full(space, N, two_s) = space(0, 8, reference, N, StrictChargeTransfer(0), pairs, two_s)
    nthreads = min(2, Threads.nthreads())
    threaded = ActionPolicy(ThreadedRows(), nthreads)

    @testset "One- and two-body actions in the singlet sector" begin
        csf, guga = full(CSFSpace, 4, 0), full(GUGASpace, 4, 0)
        # The all-singles pattern has two spin paths. Double occupancies
        # elsewhere in this sector exercise the interleaved mode phases.
        h = zeros(ComplexF64, 8, 8)
        for p in 1:4, q in p:4, σ in 1:2
            i, j = pairs[p][σ], pairs[q][σ]
            h[i, j] = p == q ? p / 8 : (p - q + im * (p + q)) / 16
            h[j, i] = conj(h[i, j])
        end
        interactions = kanamori_terms(2.0, 1.5, 0.25, collect(pairs))
        _guga_test_double!(interactions, pairs, 1, 4, 2, 3, 0.125 + 0.25im)
        _guga_test_double!(interactions, pairs, 1, 3, 4, 1, 0.25 - 0.125im)
        _guga_test_double!(interactions, pairs, 2, 4, 2, 4, 0.125 + 0.125im)

        for (name, terms) in (("one-body", one_body_terms(h)), ("two-body", interactions))
            @testset "$name" begin
                normalized = normalize_monomials(terms)
                H = _csf_test_matrix(compile_hamiltonian(csf, normalized; threads=1))
                A = compile_hamiltonian(guga, normalized; threads=nthreads)
                ws = _test_guga_block(A, H, threaded)
                d = zeros(size(A, 1))
                diagonal!(d, A, ws)
                @test all(isfinite, d)
                @test d ≈ real.(diag(H)) atol=1e-10 rtol=1e-10

                x = ComplexF64[sin(i) + im * cos(2i) for i in axes(H, 2)]
                y = copy(x)
                α, β = 0.75, -0.25im
                serial = action_workspace(A; policy=ActionPolicy(SerialRows(), 1))
                mul!(y, A, x, α, β, serial)
                @test all(isfinite, y)
                @test y ≈ α .* (H * x) .+ β .* x atol=1e-10 rtol=1e-10
            end
        end
    end

    @testset "Charge transfer truncates only the endpoints" begin
        bath = BathReference([true, false, true, false])
        policy = StrictChargeTransfer(1)
        csf = CSFSpace(4, 4, bath, 4, policy, pairs, 0)
        guga = GUGASpace(4, 4, bath, 4, policy, pairs, 0)
        terms = NormalizedFermionMonomial[]
        # E₂₃ E₃₄ − E₂₄ links (2,0,1,1) and (2,1,1,0) via a disallowed
        # intermediate (2,0,2,0) in the product of the two generators.
        _guga_test_double!(terms, pairs, 2, 3, 3, 4, 0.25 + 0.125im)
        terms = normalize_monomials(terms)
        H = _csf_test_matrix(compile_hamiltonian(csf, terms; threads=1))
        @test !iszero(H)
        _test_guga_block(compile_hamiltonian(guga, terms; threads=nthreads), H, threaded)
    end

    @testset "Highest-weight spinor branches" begin
        csf3, guga3 = full(CSFSpace, 3, 1), full(GUGASpace, 3, 1)
        for (two_s, mode) in ((0, pairs[2][2]), (2, pairs[2][1]))
            csf4, guga4 = full(CSFSpace, 4, two_s), full(GUGASpace, 4, two_s)
            for (csf_from, csf_to, guga_from, guga_to, factor) in
                ((csf4, csf3, guga4, guga3, Annihilate(mode)),
                 (csf3, csf4, guga3, guga4, Create(mode)))
                factors = (factor,)
                B = _csf_test_matrix(compile_transition(csf_from, csf_to, factors; threads=1))
                @test !iszero(B)
                A = compile_transition(guga_from, guga_to, factors; threads=nthreads)
                _test_guga_block(A, B, threaded)
            end
        end
    end
end
