"""Two interacting impurity sites and four bath orbitals, with interleaved spins."""
function bath_fixture(complex_case::Bool)
    flavors = [:a_up, :a_down, :b_up, :b_down]
    layout = FlavorLayout(flavors,
        Dict(:a_up => :a, :a_down => :a, :b_up => :b, :b_down => :b),
        Dict(:a => flavors[1:2], :b => flavors[3:4]); basis=:bath_rotation_fixture)
    partition = Partition(:normal => flavors)
    pairing = SpinPairing(((1, 2), (3, 4)), ((1, 2), (3, 4), (5, 6), (7, 8)))
    epsilon = repeat([-0.68, -0.42, 0.28, 0.64]; inner=2)
    hopping = complex_case ? 0.19 + 0.13im : 0.19
    spatial_h = [-0.45 hopping; conj(hopping) -0.33]
    spatial_v = [0.34 -0.22 0.41 0.13; -0.15 0.29 0.24 -0.40]
    if complex_case
        spatial_v = spatial_v + im * [0.09 0.18 -0.12 0.06; -0.14 0.03 0.15 -0.08]
    end
    spin_identity = Matrix{Float64}(I, 2, 2)
    local_h = kron(spatial_h, spin_identity)
    v = kron(spatial_v, spin_identity)
    h0 = [local_h v; v' Diagonal(epsilon)]
    orbitals = BathOrbitals(epsilon, [v[:, j] for j in 1:8],
        repeat(1:4; inner=2), ones(Int, 8), repeat(flavors[1:2], 4); layout, partition)
    bath = DiscreteBath(layout, partition, orbitals; statistics=:fermion)
    U = 0.91
    interaction = DensityDensityInteraction(kron(Matrix{Float64}(I, 2, 2), [0.0 U; U 0.0]), layout)
    symmetry = ImpuritySymmetryDeclaration(ChargeU1(layout))
    problem = ImpurityProblem(bath, ImpurityOneBody(local_h, layout), interaction, symmetry)
    reference = BathReference(epsilon .< 0; mu_ref=0.0)
    (; problem, reference, pairing, h0, U, layout)
end

function bath_one_body(fixture, W)
    transform = [Matrix{Float64}(I, 4, 4) zeros(4, 8); zeros(8, 4) W]
    transform' * fixture.h0 * transform
end

"""Dense projection by bit masks only; no CI basis, lowering, or spin code."""
function bath_ed(fixture, W, M, N, two_sz)
    # Modes 5:8 are occupied in the bath reference, including after rotation.
    bath_mask, occupied_mask, up_mask = UInt64(0xff0), UInt64(0x0f0), UInt64(0x555)
    states = UInt64[bits for bits in UInt64(0):UInt64(0xfff)
        if count_ones(bits) == N && 2 * count_ones(bits & up_mask) - N == two_sz &&
           count_ones((bits ⊻ occupied_mask) & bath_mask) <= M]
    rows = Dict(bits => i for (i, bits) in enumerate(states))
    h = bath_one_body(fixture, W)
    H = zeros(ComplexF64, length(states), length(states))
    for (ket, bits) in enumerate(states)
        for site in (UInt64(0x003), UInt64(0x00c))
            bits & site == site && (H[ket, ket] += fixture.U)
        end
        for j in 1:12, i in 1:12
            iszero(h[i, j]) && continue
            output = g4_apply(bits, (Annihilate(j), Create(i)), 12)
            output === nothing && continue
            bra = get(rows, output[1], 0)
            bra == 0 || (H[bra, ket] += h[i, j] * output[2])
        end
    end
    spectrum = eigen(Hermitian(H))
    (; spectrum.values, spectrum.vectors, states, N, two_sz, rows)
end

"""Weight the first `roots` eigenstates per explicit spin sector (`nothing`: all)."""
function bath_trace(sectors, beta, delta_mu; roots=1)
    selected = [1:(roots === nothing ? length(s.values) : roots) for s in sectors]
    grand_energies = [s.values[r] .- delta_mu * s.N for (s, r) in zip(sectors, selected)]
    Emin = minimum(minimum, grand_energies)
    weights = [exp.(-beta .* (e .- Emin)) for e in grand_energies]
    partition_scaled = sum(sum, weights)
    foreach(w -> w ./= partition_scaled, weights)
    (; sectors, roots=selected, weights, grand_energies,
       partition=exp(-beta * Emin) * partition_scaled, delta_mu)
end

"""Direct contraction of the one-body product D[i,j] = ⟨cⱼ† cᵢ⟩."""
function bath_rdm(trace)
    D = zeros(ComplexF64, 12, 12)
    for (sector, roots, weights) in zip(trace.sectors, trace.roots, trace.weights)
        vectors = sector.vectors[:, roots]
        thermal_density = (vectors .* reshape(weights, 1, :)) * vectors'
        for (ket, bits) in enumerate(sector.states), j in 1:12, i in 1:12
            output = g4_apply(bits, (Annihilate(i), Create(j)), 12)
            output === nothing && continue
            bra = get(sector.rows, output[1], 0)
            bra == 0 || (D[i, j] += thermal_density[ket, bra] * output[2])
        end
    end
    D
end

"""Independent Lehmann sum; only the chosen initial roots are weighted."""
function bath_green(fixture, W, M, trace, indices, zgrid)
    G = zeros(ComplexF64, length(indices), length(indices), length(zgrid))
    targets = Dict{Tuple{Int,Int},eltype(trace.sectors)}()
    for (sector, roots, weights, energies) in
            zip(trace.sectors, trace.roots, trace.weights, trace.grand_energies),
            shift in (1, -1), two_spin in (1, -1)
        channels = findall(i -> isodd(i) == (two_spin == 1), indices)
        isempty(channels) && continue
        N = sector.N + shift
        0 <= N <= 12 || continue
        two_sz = sector.two_sz + shift * two_spin
        target = get!(targets, (N, two_sz)) do
            bath_ed(fixture, W, M, N, two_sz)
        end
        for (root, weight, energy) in zip(roots, weights, energies)
            images = zeros(ComplexF64, length(target.states), length(channels))
            for (column, index) in enumerate(channels)
                factors = shift == 1 ? (Create(indices[index]),) : (Annihilate(indices[index]),)
                for (ket, bits) in enumerate(sector.states)
                    output = g4_apply(bits, factors, 12)
                    output === nothing && continue
                    bra = get(target.rows, output[1], 0)
                    bra == 0 || (images[bra, column] += sector.vectors[ket, root] * output[2])
                end
            end
            amplitudes = target.vectors' * images
            for t in eachindex(target.values)
                q = view(amplitudes, t, :)
                residue = shift == 1 ? conj.(q) * transpose(q) : q * q'
                pole = shift * (target.values[t] - trace.delta_mu * N - energy)
                for (k, z) in enumerate(zgrid)
                    @views G[channels, channels, k] .+= (weight / (z - pole)) .* residue
                end
            end
        end
    end
    G
end

"""Full thermal static reference, including all charges and all spin members."""
function bath_full_thermal(fixture, W, beta, delta_mu)
    sectors = [bath_ed(fixture, W, 8, up + down, up - down) for up in 0:6 for down in 0:6]
    trace = bath_trace(sectors, beta, delta_mu; roots=nothing)
    (; rdm=bath_rdm(trace), trace.partition)
end
