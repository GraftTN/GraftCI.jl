# From the checkout: julia --startup-file=no --project=lib/GraftCISolver/test examples/thermal_bath_rotation.jl
using LinearAlgebra, Serialization
using GraftCISolver, GraftCIBasis, GraftCISubspaces
using GraftImpurityFoundations, GraftImpurityBaths, GraftImpurityInteractions, GraftImpurityProblems

function main()
    layout = FlavorLayout([:up, :down], Dict(:up => :d, :down => :d),
        Dict(:d => [:up, :down]); basis=:example)
    partition = Partition(:normal => [:up, :down])
    orbitals = BathOrbitals([-0.61, -0.61, 0.53, 0.53],
        [[0.38, 0.0], [0.0, 0.38], [0.31, 0.0], [0.0, 0.31]],
        [1, 1, 2, 2], ones(Int, 4), [:up, :down, :up, :down]; layout, partition)
    problem = ImpurityProblem(DiscreteBath(layout, partition, orbitals; statistics=:fermion),
        ImpurityOneBody([-0.45 0.0; 0.0 -0.45], layout),
        DensityDensityInteraction([0.0 1.0; 1.0 0.0], layout),
        ImpuritySymmetryDeclaration(ChargeU1(layout)))
    reference = BathReference([true, true, false, false])
    pairing = SpinPairing(((1, 2),), ((1, 2), (3, 4)))
    # All allowed (N,2S) for these three spatial orbitals and M ≥ 2.
    starts = Tuple(CIGreensStart(N, 1:8; spin_sector=TotalSpin(s))
                   for N in 0:6 for s in (N % 2):2:min(N, 6-N))
    beta = 20.0
    options = (; beta, mu=0.07, spin_pairing=pairing, relative_cutoff=1e-6)
    zgrid = ComplexF64[im * (2n+1) * π / beta for n in 0:7]
    subspace_policy = SubspaceIterationPolicy(max_subspace=16, restart_keep=8,
        max_matvecs=2_000, max_bytes=100_000_000)
    solver(basis, M) = CISolver(basis; truncation=StrictChargeTransfer(M),
        energy_convention=EnergyConvention(0.04), subspace_policy)
    println("Julia ", VERSION, " threads=", Threads.nthreads(), " BLAS=", BLAS.get_num_threads())
    star = solver(reference, 2)
    pilot = @timed thermal_ensemble(star, problem, starts; options...)
    built = @timed natural_bath_frame(problem, pilot.value)
    frame = mktempdir() do directory
        path = joinpath(directory, "frame.jls")
        serialize(path, built.value)
        deserialize(path)
    end
    d = frame.diagnostics
    println("pilot cost/spin=", (d.cost_before, d.cost_after),
        " occupations=", only(d.blocks).occupations, " frame_s=", built.time)
    # Report cold wall times (including compilation), not a speedup estimate.
    function report(label, ci, traced)
        trace = traced.value
        request = CIGreensRequest(trace; zgrid, self_energy=SymmetricImprovedEstimator())
        response = @timed solve!(CIWorkspace(), ci, problem, request)
        result = response.value
        result isa CIGreensResult || error("response terminated: $(result.reason)")
        H = first(trace.sectors).hamiltonian
        hops = count(t -> length(t.factors) == 2 && t.factors[1].index < t.factors[2].index, H.terms)
        println(label, " hops=", hops, " selected=", length(trace.weights),
            " states=", trace.diagnostics.represented, " coverage=", trace.provenance.coverage,
            " response=", result.coverage_status, " n_d=", real(tr(trace.impurity_density)),
            " Sigma11(iπ/β)=", result.self_energy[1, 1, 1])
        println("  thermal/SIE: preflight_B=", (trace.diagnostics.preflight_bytes, result.diagnostics.preflight_bytes),
            " matvecs=", (trace.diagnostics.matvecs, result.diagnostics.resolvent_matvecs),
            " wall_s=", (traced.time, response.time), " allocated_B=", (traced.bytes, response.bytes),
            " process_peak_RSS_B=", Sys.maxrss())
    end
    report("star M=2", star, pilot)
    for M in (2, 3, 4)
        ci = solver(frame, M)
        traced = @timed thermal_ensemble(ci, problem, starts; options...)
        report("rotated M=$M", ci, traced)
    end
end

main()
