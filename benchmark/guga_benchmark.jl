#!/usr/bin/env julia

# Focused CPU comparison of the matrix-free GUGA and sparse CSF paths.
# Run from the repository root with julia --project=. benchmark/guga_benchmark.jl
# Four impurity orbitals and four/eight bath orbitals at half filling,
# with a paired bath reference and strict charge-transfer order 2.

using GraftCIBasis
using GraftCIOperators
using GraftCISolver
using GraftCISubspaces
using LinearAlgebra
using Printf
using Statistics

const BENCH_SAMPLES = 3
const BENCH_WARMUPS = 1
const IMPURITY_ORBITALS = 4
const CHARGE_TRANSFER = StrictChargeTransfer(2)

function fixture(nbath_orbitals::Int)
    iseven(nbath_orbitals) || throw(ArgumentError("bath orbital count must be even"))
    norbitals = IMPURITY_ORBITALS + nbath_orbitals
    pairs = Tuple((2q - 1, 2q) for q in 1:norbitals)
    reference = BathReference([i <= nbath_orbitals for i in 1:2nbath_orbitals])
    charge = IMPURITY_ORBITALS + nbath_orbitals

    h = zeros(ComplexF64, norbitals, norbitals)
    impurity_energies = (-0.85, -0.35, 0.20, 0.75)
    for q in 1:IMPURITY_ORBITALS
        h[q, q] = impurity_energies[q]
    end
    for q in 1:nbath_orbitals
        bath = IMPURITY_ORBITALS + q
        h[bath, bath] = -0.9 + 1.8 * (q - 0.5) / nbath_orbitals
    end
    for (a, b, value) in ((1, 2, 0.13 + 0.07im),
                          (2, 3, -0.08 + 0.05im),
                          (3, 4, 0.10 - 0.03im))
        h[a, b] = value
        h[b, a] = conj(value)
    end
    for a in 1:IMPURITY_ORBITALS, q in 1:nbath_orbitals
        b = IMPURITY_ORBITALS + q
        phase = 0.37 * (2a + q)
        value = (0.18 / sqrt(nbath_orbitals)) * (1 + 0.12cos(a * q)) * cis(phase)
        h[a, b] = value
        h[b, a] = conj(value)
    end

    hspin = zeros(ComplexF64, 2norbitals, 2norbitals)
    for a in 1:norbitals, b in 1:norbitals, spin in 1:2
        hspin[2a - 2 + spin, 2b - 2 + spin] = h[a, b]
    end
    impurity_pairs = collect(pairs[1:IMPURITY_ORBITALS])
    terms = normalize_monomials(vcat(
        one_body_terms(hspin),
        kanamori_terms(5.0, 3.0, 1.0, impurity_pairs),
    ))
    (; nb=2nbath_orbitals, ni=2IMPURITY_ORBITALS, reference, charge, pairs, terms)
end

function build_variant(data, basis)
    space = basis(data.nb, data.ni, data.reference, data.charge, CHARGE_TRANSFER, data.pairs, 0)
    operator = compile_hamiltonian(space, data.terms; threads=1)
    (; space, operator)
end

function warm_median(f; warmups::Int=BENCH_WARMUPS, samples::Int=BENCH_SAMPLES)
    for _ in 1:warmups
        f()
    end
    elapsed_ns = Int[]
    allocated_bytes = Int[]
    for _ in 1:samples
        GC.gc()
        sample = @timed f()
        push!(elapsed_ns, round(Int, sample.time * 1e9))
        push!(allocated_bytes, sample.bytes)
    end
    (; median_ns=median(elapsed_ns), median_allocated_bytes=median(allocated_bytes))
end

function deterministic_vector(n::Int; shift::Float64=0.0)
    ComplexF64[sin(0.13i + shift) + 0.25cos(0.07i + shift) +
               im * (cos(0.11i - shift) - 0.2sin(0.05i + shift)) for i in 1:n]
end

function deterministic_start(n::Int)
    start = Matrix{ComplexF64}(undef, n, 2)
    start[:, 1] = deterministic_vector(n)
    start[:, 2] = deterministic_vector(n; shift=0.41)
    start
end

function checked_solve(map, start, policy, case_name, variant)
    result = solve_subspace(map; nev=2, policy, initial_subspace=start)
    result isa SubspaceSuccess ||
        error("Davidson $case_name/$variant: $(result.reason), $(result.diagnostics)")
    return result
end

function checked_lanczos(map, source, policy, case_name, variant)
    result = band_lanczos_resolvent(map, source; policy)
    result isa ResolventSuccess ||
        error("Lanczos $case_name/$variant: $(result.reason), $(result.diagnostics)")
    return result
end

function action_check(label, value, reference)
    error_norm = norm(value - reference)
    tolerance = 1e-10 + 1e-10 * norm(reference)
    error_norm <= tolerance || error("$label mismatch: norm error=$error_norm, tolerance=$tolerance")
    (; error_norm, tolerance)
end

function energy_check(label, value, reference)
    error_value = abs(value - reference)
    tolerance = 1e-9 + 1e-8 * abs(reference)
    error_value <= tolerance || error("$label mismatch: error=$error_value, tolerance=$tolerance")
    (; error_value, tolerance)
end

function print_result(case_name, variant, built, build_stats, hx_stats,
                      transition_stats, solve_stats, result)
    @printf("result\t%s\t%s\t%d\t%.3f\t%d\t%d\t%.6f\t%d\t%.6f\t%d\t%.3f\t%d\t%d\t%d\t%.12g\t%.12g\t%.12g\t%.3e\t%.3e\n",
        case_name, variant, length(built.space), build_stats.median_ns / 1e6,
        round(Int, build_stats.median_allocated_bytes), Base.summarysize(built.operator),
        hx_stats.median_ns / 1e6, round(Int, hx_stats.median_allocated_bytes),
        transition_stats.median_ns / 1e6,
        round(Int, transition_stats.median_allocated_bytes),
        solve_stats.median_ns / 1e6, round(Int, solve_stats.median_allocated_bytes),
        result.iterations, result.matvecs, result.values[1], result.values[2],
        result.values[2] - result.values[1], result.residuals[1], result.residuals[2])
end

function run_case(nbath_orbitals::Int)
    case_name = "bath$(nbath_orbitals)"
    data = fixture(nbath_orbitals)
    build_stats = (guga=warm_median(() -> build_variant(data, GUGASpace)),
                   csf=warm_median(() -> build_variant(data, CSFSpace)))
    guga, csf = build_variant(data, GUGASpace), build_variant(data, CSFSpace)
    built = (; guga, csf)
    length(guga.space) == length(csf.space) || error("GUGA/CSF dimensions differ in $case_name")
    x = deterministic_vector(length(guga.space))
    normalize!(x)
    yg = zeros(ComplexF64, length(guga.space))
    yc = similar(yg)
    wg = GraftCIOperators.action_workspace(guga.operator, 1)
    wc = GraftCIOperators.action_workspace(csf.operator, 1)
    mul!(yg, guga.operator, x, 1, 0, wg)
    mul!(yc, csf.operator, x, 1, 0, wc)
    hx_check = action_check("$case_name Hx", yg, yc)
    hx_stats = Dict(
        :guga => warm_median(() -> mul!(yg, guga.operator, x, 1, 0, wg)),
        :csf => warm_median(() -> mul!(yc, csf.operator, x, 1, 0, wc)),
    )

    destination_g = GraftCIBasis.GUGASpace(data.nb, data.ni, data.reference,
        data.charge - 1, CHARGE_TRANSFER, data.pairs, 1)
    destination_c = CSFSpace(data.nb, data.ni, data.reference,
        data.charge - 1, CHARGE_TRANSFER, data.pairs, 1)
    removal = Annihilate(data.pairs[1][2])
    transition_g = compile_transition(guga.space, destination_g, (removal,); threads=1)
    transition_c = compile_transition(csf.space, destination_c, (removal,); threads=1)
    transition_x = copy(x)
    transition_y_g = zeros(ComplexF64, length(destination_g))
    transition_y_c = zeros(ComplexF64, length(destination_c))
    transition_wg = GraftCIOperators.action_workspace(transition_g, 1)
    transition_wc = GraftCIOperators.action_workspace(transition_c, 1)
    mul!(transition_y_g, transition_g, transition_x, 1, 0, transition_wg)
    mul!(transition_y_c, transition_c, transition_x, 1, 0, transition_wc)
    transition_check = action_check("$case_name down-spin removal", transition_y_g, transition_y_c)
    transition_stats = Dict(
        :guga => warm_median(() -> mul!(transition_y_g, transition_g, transition_x, 1, 0, transition_wg)),
        :csf => warm_median(() -> mul!(transition_y_c, transition_c, transition_x, 1, 0, transition_wc)),
    )

    start = deterministic_start(length(guga.space))
    solver_policy = SubspaceIterationPolicy(block_size=2, max_subspace=48,
        restart_keep=12, max_iterations=200, max_matvecs=15000, stagnation_window=30,
        residual_atol=1e-9, residual_rtol=1e-8)
    map_g = GraftCISolver._CompiledHermitianMap{ComplexF64,typeof(guga.operator)}(
        guga.operator, "same-for-both-starts", ActionPolicy())
    map_c = GraftCISolver._CompiledHermitianMap{ComplexF64,typeof(csf.operator)}(
        csf.operator, "same-for-both-starts", ActionPolicy())
    result_g = checked_solve(map_g, start, solver_policy, case_name, :guga)
    result_c = checked_solve(map_c, start, solver_policy, case_name, :csf)
    energy_checks = [energy_check("$case_name root $i", result_g.values[i], result_c.values[i]) for i in 1:2]
    solve_stats = Dict(
        :guga => warm_median(() -> checked_solve(map_g, start, solver_policy, case_name, :guga)),
        :csf => warm_median(() -> checked_solve(map_c, start, solver_policy, case_name, :csf)),
    )

    if nbath_orbitals == 4
        lanczos_policy = ResolventPolicy(max_iterations=length(x) + 1,
            max_matvecs=2 * length(x) + 1, max_bytes=10^8)
        source = copy(x)
        zgrid = ComplexF64[0.5im, 1.0im]
        lanczos_g = checked_lanczos(map_g, source, lanczos_policy, case_name, :guga)
        lanczos_c = checked_lanczos(map_c, source, lanczos_policy, case_name, :csf)
        values_g = evaluate_resolvent(lanczos_g, zgrid).values
        values_c = evaluate_resolvent(lanczos_c, zgrid).values
        lanczos_error = norm(values_g - values_c)
        lanczos_error <= 1e-7 ||
            error("$case_name resolvent mismatch: norm error=$lanczos_error, tolerance=1e-7")
        lanczos_stats = Dict(
            :guga => warm_median(() -> checked_lanczos(map_g, source, lanczos_policy, case_name, :guga)),
            :csf => warm_median(() -> checked_lanczos(map_c, source, lanczos_policy, case_name, :csf)),
        )
    end

    println("case\t$case_name\tN=$(data.charge)\t2S=0\tpolicy=CT2\tdimension=$(length(guga.space))\tdestination_dimension=$(length(destination_g))")
    println("columns\tcase\tvariant\tdim\tbuild_median_ms\tbuild_alloc_B\tH_summarysize_B\tHx_median_ms\tHx_alloc_B\ttransition_median_ms\ttransition_alloc_B\tDavidson_median_ms\tDavidson_alloc_B\titerations\tmatvecs\tE0\tE1\tgap\tresidual0\tresidual1")
    for variant in (:guga, :csf)
        print_result(case_name, string(variant), built[variant], build_stats[variant],
                     hx_stats[variant], transition_stats[variant], solve_stats[variant],
                     variant === :guga ? result_g : result_c)
    end
    @printf("checks\t%s\tHx_norm_error=%.3e\tHx_tolerance=%.3e\ttransition_norm_error=%.3e\ttransition_tolerance=%.3e\tE0_error=%.3e\tE0_tolerance=%.3e\tE1_error=%.3e\tE1_tolerance=%.3e\n",
        case_name, hx_check.error_norm, hx_check.tolerance,
        transition_check.error_norm, transition_check.tolerance,
        energy_checks[1].error_value, energy_checks[1].tolerance,
        energy_checks[2].error_value, energy_checks[2].tolerance)
    if nbath_orbitals == 4
        println("columns\tcase\tvariant\tband_lanczos_median_ms\tband_lanczos_alloc_B\titerations\tmatvecs\tstatus")
        for variant in (:guga, :csf)
            result = variant === :guga ? lanczos_g : lanczos_c
            stats = lanczos_stats[variant]
            @printf("lanczos\t%s\t%s\t%.3f\t%d\t%d\t%d\t%s\n", case_name,
                variant, stats.median_ns / 1e6,
                round(Int, stats.median_allocated_bytes), result.iterations,
                result.matvecs, result.status)
        end
        @printf("lanczos_check\t%s\tresolvent_norm_error=%.3e\ttolerance=1.000e-07\n",
            case_name, lanczos_error)
    end
end

println("environment\tjulia=$(VERSION)\tcpu=$(Sys.CPU_NAME)\tthreads=$(Threads.nthreads())\tblas_threads=$(BLAS.get_num_threads())\twarmups=$BENCH_WARMUPS\tsamples=$BENCH_SAMPLES")
run_case(4)
run_case(8)
