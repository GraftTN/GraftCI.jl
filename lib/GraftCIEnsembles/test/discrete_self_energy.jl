@testset "Discrete symmetric improved estimator" begin
    A = ComplexF64[1 1; 1 im; 1 -1; 1 -im] / 2
    U = ComplexF64[1 1; -1 -im; 1 -1; -1 im] / 2
    H = ComplexF64[0.25 (0.15 + 0.2im); (0.15 - 0.2im) -0.35]
    D = U * ComplexF64[(0.3 + 0.2im) 0.1; -0.5im (-0.15 + 0.2im)]
    energies = [-1.6, -1.6, 0.9, 2.4]
    function joint_poles(Q)
        B = hcat(A, Q)
        [LehmannPole(energies[first(rows)], B[rows, :]' * B[rows, :])
         for rows in (1:2, 3:3, 4:4)]
    end

    joint = joint_poles(A * H + D)
    Σ = symmetric_improved_estimator(joint; max_bytes=10^6)
    @test Σ isa DiscreteSelfEnergy
    @test Σ.hartree_fock ≈ H atol=1e-10 rtol=1e-10
    @test all(minimum(eigvals(Hermitian(p.residue))) >= -1e-12 * max(1, norm(p.residue, Inf))
              for p in Σ.poles)
    @test sum(p.residue for p in Σ.poles) ≈ D' * D atol=1e-10 rtol=1e-10
    @test sum(p.energy * p.residue for p in Σ.poles) ≈
          D' * Diagonal(energies) * D atol=1e-10 rtol=1e-10

    zgrid = ComplexF64[-2.9, 0.2 + 0.7im, 2.8 - 0.1im]
    values = evaluate_self_energy(Σ, zgrid)
    for (i, z) in enumerate(zgrid)
        G = sum(p.residue / (z - p.energy) for p in joint)
        schur = G[3:4, 3:4] - G[3:4, 1:2] * (G[1:2, 1:2] \ G[1:2, 3:4])
        @test values[:, :, i] ≈ H + schur atol=1e-10 rtol=1e-10
    end
    @test evaluate_self_energy(Σ, [-2.9]) ≈ values[:, :, 1:1] atol=1e-10 rtol=1e-10
    @test_throws ArgumentError evaluate_self_energy(Σ, [first(Σ.poles).energy])

    for indices in ([2], [2, 1])
        block = symmetric_improved_estimator(joint; max_bytes=10^6, indices)
        @test evaluate_self_energy(block, zgrid) ≈ values[indices, indices, :] atol=1e-10 rtol=1e-10
    end
    @test_throws GraftCIEnsembles.DiscreteSelfEnergyBudgetError symmetric_improved_estimator(joint; max_bytes=2048)

    for hf in (H, zeros(ComplexF64, 2, 2))
        static = symmetric_improved_estimator(joint_poles(A * hf); max_bytes=10^6)
        @test isempty(static.poles)
        @test evaluate_self_energy(static, [0.0])[:, :, 1] ≈ hf atol=1e-10 rtol=1e-10
    end

    # A weak independent q channel must survive even at the same energy as a strong a channel.
    weak = symmetric_improved_estimator([LehmannPole(-1.0, ComplexF64[1 0; 0 1e-28])]; max_bytes=10^6)
    @test only(weak.poles).energy ≈ -1.0 atol=1e-10 rtol=1e-10
    @test only(weak.poles).residue[1, 1] ≈ 1e-28 rtol=1e-10
end
