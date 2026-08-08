#!/usr/bin/env julia

"""
Bounded, stdlib-only G5 benchmark harness.

The harness intentionally keeps ranker lookup, compiled-action gather, and
subspace-solver timings as separate benchmark families.  It never turns a
microbenchmark into a production speed claim.  Run from the repository root,
for example:

    julia --project=. --threads=4 benchmark/g5_benchmark.jl > g5.jsonl

An optional first argument is an output path.  The output path is opened only
after all packages have loaded, so a failed preflight cannot leave a partial
artifact behind.
"""

using Dates
using LinearAlgebra
using Printf
using Random
using SHA
using Statistics

using GraftCIBasis
using GraftCIOperators
using GraftCISubspaces

const SCHEMA = "graftci-g5-v1"
const JULIA_COMPAT = "1.11"
const WARMUPS = 2
const SAMPLES = 5
const BOOTSTRAP_SAMPLES = 1000
const RANK_SEED = UInt64(0x47535f52414e4b31)
const ACTION_SEED = UInt64(0x47535f41435431)
const SOLVER_SEED = UInt64(0x47535f534f4c31)

"Convert a value to deterministic, valid JSON without a third-party package."
json_value(::Nothing) = "null"
json_value(x::Bool) = x ? "true" : "false"
json_value(x::Integer) = string(x)
function json_value(x::AbstractFloat)
    isfinite(x) || throw(ArgumentError("nonfinite value cannot be serialized as JSON"))
    return string(x)
end
json_value(x::Symbol) = json_value(String(x))
json_value(x::VersionNumber) = json_value(string(x))
function json_value(x::AbstractString)
    io = IOBuffer()
    print(io, '"')
    for c in x
        if c == '"'
            print(io, "\\\"")
        elseif c == '\\'
            print(io, "\\\\")
        elseif c == '\n'
            print(io, "\\n")
        elseif c == '\r'
            print(io, "\\r")
        elseif c == '\t'
            print(io, "\\t")
        elseif UInt32(c) < 0x20
            print(io, @sprintf("\\u%04x", UInt32(c)))
        else
            print(io, c)
        end
    end
    print(io, '"')
    String(take!(io))
end
json_value(x::Tuple) = json_value(collect(x))
function json_value(x::AbstractVector)
    "[" * join((json_value(y) for y in x), ",") * "]"
end
function json_value(x::NamedTuple)
    json_value(Dict(String(k) => getfield(x, k) for k in keys(x)))
end
function json_value(x::AbstractDict)
    pairs = sort!(collect(x); by=p -> string(first(p)))
    body = join((json_value(string(k)) * ":" * json_value(v) for (k, v) in pairs), ",")
    "{" * body * "}"
end
json_value(x) = json_value(string(x))

function emit(io, record::AbstractDict)
    println(io, json_value(record))
end

function command_output(cmd, fallback)
    try
        value = chomp(read(cmd, String))
        isempty(value) ? fallback : value
    catch
        fallback
    end
end

function git_metadata()
    status = command_output(`git status --porcelain=v1 --untracked-files=all`, "")
    diff = try read(`git diff --binary`, String) catch; "" end
    (
        sha = command_output(`git rev-parse HEAD`, "unknown"),
        branch = command_output(`git branch --show-current`, "unknown"),
        worktree_clean = isempty(status),
        diff_sha256 = bytes2hex(sha256(Vector{UInt8}(codeunits(diff)))),
        changed_paths = isempty(status) ? String[] :
            [length(line) >= 4 ? line[4:end] : line for line in split(status, '\n'; keepempty=false)],
    )
end

function environment_metadata()
    jlo = Base.JLOptions()
    blas_threads = try BLAS.get_num_threads() catch; 1 end
    (
        julia_version = string(VERSION),
        julia_compat = JULIA_COMPAT,
        os = string(Sys.KERNEL),
        machine = string(Sys.MACHINE),
        cpu = isdefined(Sys, :CPU_NAME) ? string(Sys.CPU_NAME) : "unknown",
        threads = Threads.nthreads(),
        blas_vendor = string(try BLAS.vendor() catch; :unknown end),
        blas_threads = Int(blas_threads),
        cpu_target = try unsafe_string(jlo.cpu_target) catch; string(jlo.cpu_target) end,
        optimization_level = Int(jlo.opt_level),
    )
end

"A single timed invocation, with allocations measured separately from time."
function timed_samples(f; warmups::Int=WARMUPS, samples::Int=SAMPLES)
    warmups >= 0 && samples > 0 || throw(ArgumentError("invalid timing counts"))
    for _ in 1:warmups
        f()
    end
    out = NamedTuple[]
    for _ in 1:samples
        GC.gc()
        t0 = time_ns()
        value = f()
        elapsed = Int(time_ns() - t0)
        allocated = Int(@allocated f())
        push!(out, (elapsed_ns=elapsed, allocated_bytes=allocated, value=value))
    end
    out
end

function median_mad(values::AbstractVector{<:Real})
    isempty(values) && return (median_ns=nothing, mad_ns=nothing, min_ns=nothing, max_ns=nothing)
    med = median(Float64.(values))
    (
        median_ns = med,
        mad_ns = median(abs.(Float64.(values) .- med)),
        min_ns = minimum(values),
        max_ns = maximum(values),
    )
end

"Deterministic paired bootstrap interval for variant/base median ratio."
function ratio_ci(base::AbstractVector{<:Real}, variant::AbstractVector{<:Real}, seed::UInt64)
    length(base) == length(variant) || return nothing
    n = length(base)
    n > 0 || return nothing
    rng = Xoshiro(seed)
    ratios = Float64[]
    for _ in 1:BOOTSTRAP_SAMPLES
        ib = rand(rng, 1:n, n)
        mb = median(Float64.(base[ib]))
        mv = median(Float64.(variant[ib]))
        mb > 0 && push!(ratios, mv / mb)
    end
    isempty(ratios) && return nothing
    sort!(ratios)
    lo = ratios[max(1, ceil(Int, 0.025 * length(ratios)))]
    hi = ratios[min(length(ratios), ceil(Int, 0.975 * length(ratios)))]
    (lower=lo, upper=hi)
end

function decision(ci)
    ci === nothing && return :inconclusive
    ci.upper < 0.9 && return :faster
    ci.lower > 1.1 && return :slower
    :inconclusive
end

function stable_digest(x::AbstractVector)
    bytes2hex(sha256(reinterpret(UInt8, x)))
end

function sample_indices(n::Int, count::Int)
    count >= 1 || throw(ArgumentError("sample count must be positive"))
    count >= n && return collect(1:n)
    sort!(unique(round.(Int, range(1, n; length=count))))
end

function rank_workloads()
    specs = (("rank_small", 8, 4, 3, 6, true),
             ("rank_medium", 12, 8, 4, 10, false))
    out = NamedTuple[]
    for (id, nb, ni, order, target, exhaustive) in specs
        reference = BathReference(Bool[isodd(q) for q in 1:nb])
        space = ConfigSpace(nb, ni, reference, target, StrictChargeTransfer(order))
        indices = exhaustive ? collect(1:length(space)) : sample_indices(length(space), 128)
        push!(out, (id=id, n_bath=nb, n_impurity=ni, order=order, target=target,
                    space=space, states=collect(configurations(space)), indices=indices,
                    exhaustive=exhaustive,
                    identity=canonical_digest(config_identity(space))))
    end
    out
end

function rank_batch(ranker, states, indices)
    total = 0
    @inbounds for i in indices
        total += GraftCIBasis.rank(ranker, states[i])
    end
    total
end

function rank_records!(io, run_id, workloads)
    summaries = Dict{String,Any}()
    for w in workloads
        sorted = SortedRanker(w.space)
        product = ProductCombinadicRanker(w.space)
        expected = [GraftCIBasis.rank(w.space, w.states[i]) for i in w.indices]
        outputs = Dict{Symbol,Vector{Int}}()
        timings = Dict{Symbol,Vector{NamedTuple}}()
        for (name, ranker) in ((:sorted, sorted), (:product_combinadic, product))
            samples = timed_samples(() -> rank_batch(ranker, w.states, w.indices))
            outputs[name] = [rank_batch(ranker, w.states, w.indices) for _ in 1:length(samples)]
            timings[name] = samples
            for (index, sample) in enumerate(samples)
                emit(io, Dict("schema" => SCHEMA, "record_type" => "sample",
                    "run_id" => run_id, "benchmark_id" => "ranker/" * w.id,
                    "family" => "ranker", "variant" => String(name),
                    "workload_id" => w.id, "sample_index" => index,
                    "elapsed_ns" => sample.elapsed_ns,
                    "allocated_bytes" => sample.allocated_bytes,
                    "persistent_bytes" => Base.summarysize(w.space),
                    "peak_rss_bytes" => nothing, "status" => "pass",
                    "correctness" => Dict("lookup_match" => outputs[name][index] == sum(expected),
                                           "scope" => w.exhaustive ? "exhaustive" : "sampled")))
            end
        end
        # Exact rank agreement is exhaustive for the small space and sampled
        # for the bounded medium space.  No ranker result is used by mul!.
        sorted_values = [GraftCIBasis.rank(sorted, w.states[i]) for i in w.indices]
        product_values = [GraftCIBasis.rank(product, w.states[i]) for i in w.indices]
        exact = sorted_values == expected && product_values == expected && sorted_values == product_values
        base = timings[:sorted]; variant = timings[:product_combinadic]
        ci = ratio_ci([x.elapsed_ns for x in base], [x.elapsed_ns for x in variant], RANK_SEED)
        stats = median_mad([x.elapsed_ns for x in variant])
        summary = Dict("schema" => SCHEMA, "record_type" => "summary",
            "run_id" => run_id, "benchmark_id" => "ranker/" * w.id,
            "family" => "ranker", "variant" => "product_combinadic",
            "baseline_variant" => "sorted", "workload_id" => w.id,
            "sample_count" => length(variant), "median_ns" => stats.median_ns,
            "mad_ns" => stats.mad_ns, "min_ns" => stats.min_ns, "max_ns" => stats.max_ns,
            "ratio_to_baseline" => median_mad([x.elapsed_ns for x in variant]).median_ns /
                                    median_mad([x.elapsed_ns for x in base]).median_ns,
            "ratio_ci95" => ci, "allocated_bytes_per_call" => median([x.allocated_bytes for x in variant]),
            "persistent_bytes" => Base.summarysize(w.space), "peak_rss_bytes" => nothing,
            "correctness" => Dict("rank_match" => exact, "scope" => w.exhaustive ? "exhaustive" : "sampled",
                                   "states_checked" => length(w.indices),
                                   "production_path" => "lookup_only"),
            "status" => exact ? "pass" : "failed", "decision" => decision(ci),
            "notes" => "compile_hamiltonian uses ConfigSpace dictionary rank; no end-to-end claim")
        emit(io, summary)
        summaries[w.id] = summary
    end
    summaries
end

function action_terms(nmodes::Int)
    nmodes >= 8 || throw(ArgumentError("action fixture needs eight modes"))
    terms = NormalizedFermionMonomial[
        NormalizedFermionMonomial(0.17, (Annihilate(1), Create(1))),
        NormalizedFermionMonomial(-0.11, (Annihilate(2), Create(2))),
        NormalizedFermionMonomial(0.07, (Annihilate(5), Create(5))),
    ]
    for (a, b, value) in ((1, 2, 0.13), (3, 5, -0.09), (7, 8, 0.05))
        push!(terms, NormalizedFermionMonomial(value, (Annihilate(a), Create(b))))
        push!(terms, NormalizedFermionMonomial(value, (Annihilate(b), Create(a))))
    end
    terms
end

function action_workloads(rank_workload_list)
    out = NamedTuple[]
    for w in rank_workload_list
        terms = action_terms(w.n_bath + w.n_impurity)
        operator = compile_hamiltonian(w.space, terms)
        input = Float64[sin(0.13 * i) + 0.25cos(0.07 * i) for i in 1:length(w.space)]
        push!(out, (id=replace(w.id, "rank_" => "action_"), rank_workload=w,
                    terms=terms, operator=operator, input=input,
                    nnz=sum(length, operator.incoming)))
    end
    out
end

function action_once!(output, operator, input, workspace)
    fill!(output, 0)
    mul!(output, operator, input, 1.0, 0.0, workspace)
    nothing
end

function action_records!(io, run_id, workloads)
    summaries = Dict{String,Any}()
    for w in workloads
        variants = Dict{String,NamedTuple}()
        serial_policy = ActionPolicy(SerialRows(), 1)
        serial_workspace = GraftCIOperators.action_workspace(w.operator; policy=serial_policy)
        serial_output = zeros(Float64, length(w.input))
        serial_samples = timed_samples(() -> action_once!(serial_output, w.operator, w.input, serial_workspace))
        variants["serial_t1"] = (samples=serial_samples, output=copy(serial_output),
                                  workspace=serial_workspace, supported=true)
        for requested in (2, 4)
            name = "threaded_t" * string(requested)
            if requested <= Threads.nthreads()
                policy = ActionPolicy(ThreadedRows(), requested)
                workspace = GraftCIOperators.action_workspace(w.operator; policy=policy)
                output = zeros(Float64, length(w.input))
                samples = timed_samples(() -> action_once!(output, w.operator, w.input, workspace))
                variants[name] = (samples=samples, output=copy(output), workspace=workspace, supported=true)
            else
                variants[name] = (samples=NamedTuple[], output=Float64[], workspace=nothing, supported=false)
            end
        end
        serial_digest = stable_digest(variants["serial_t1"].output)
        baseline = variants["serial_t1"].samples
        for (name, data) in sort!(collect(variants); by=first)
            supported = data.supported
            exact = supported && stable_digest(data.output) == serial_digest
            status = supported ? (exact ? "pass" : "failed") : "unsupported"
            for (index, sample) in enumerate(data.samples)
                emit(io, Dict("schema" => SCHEMA, "record_type" => "sample",
                    "run_id" => run_id, "benchmark_id" => "action/" * w.id,
                    "family" => "action", "variant" => name, "workload_id" => w.id,
                    "sample_index" => index, "elapsed_ns" => sample.elapsed_ns,
                    "allocated_bytes" => sample.allocated_bytes,
                    "persistent_bytes" => supported ? Base.summarysize(w.operator) +
                                             Base.summarysize(data.workspace) +
                                             Base.summarysize(w.input) + Base.summarysize(data.output) : nothing,
                    "peak_rss_bytes" => nothing, "status" => status,
                    "correctness" => Dict("serial_output_sha256" => serial_digest,
                                           "output_sha256" => supported ? stable_digest(data.output) : nothing,
                                           "exact_output_match" => exact, "nnz" => w.nnz,
                                           "term_count" => length(w.terms))))
            end
            if supported
                stats = median_mad([x.elapsed_ns for x in data.samples])
                ci = name == "serial_t1" ? nothing : ratio_ci(
                    [x.elapsed_ns for x in baseline], [x.elapsed_ns for x in data.samples], ACTION_SEED + UInt64(length(name)))
                summary = Dict("schema" => SCHEMA, "record_type" => "summary",
                    "run_id" => run_id, "benchmark_id" => "action/" * w.id,
                    "family" => "action", "variant" => name,
                    "baseline_variant" => "serial_t1", "workload_id" => w.id,
                    "sample_count" => length(data.samples), "median_ns" => stats.median_ns,
                    "mad_ns" => stats.mad_ns, "min_ns" => stats.min_ns, "max_ns" => stats.max_ns,
                    "ratio_to_baseline" => name == "serial_t1" ? 1.0 : stats.median_ns /
                                             median_mad([x.elapsed_ns for x in baseline]).median_ns,
                    "ratio_ci95" => ci, "allocated_bytes_per_call" => median([x.allocated_bytes for x in data.samples]),
                    "persistent_bytes" => Base.summarysize(w.operator) + Base.summarysize(data.workspace) +
                                           Base.summarysize(w.input) + Base.summarysize(data.output),
                    "peak_rss_bytes" => nothing,
                    "correctness" => Dict("serial_output_sha256" => serial_digest,
                                           "output_sha256" => stable_digest(data.output),
                                           "exact_output_match" => exact),
                    "status" => status, "decision" => name == "serial_t1" ? "baseline" : decision(ci),
                    "notes" => "threaded gather writes destination-disjoint rows; bytes are deterministic")
                emit(io, summary)
                summaries[w.id * "/" * name] = summary
            else
                emit(io, Dict("schema" => SCHEMA, "record_type" => "summary",
                    "run_id" => run_id, "benchmark_id" => "action/" * w.id,
                    "family" => "action", "variant" => name,
                    "baseline_variant" => "serial_t1", "workload_id" => w.id,
                    "sample_count" => 0, "median_ns" => nothing, "mad_ns" => nothing,
                    "min_ns" => nothing, "max_ns" => nothing, "ratio_to_baseline" => nothing,
                    "ratio_ci95" => nothing, "allocated_bytes_per_call" => nothing,
                    "persistent_bytes" => nothing, "peak_rss_bytes" => nothing,
                    "correctness" => Dict("exact_output_match" => nothing,
                                           "required_threads" => parse(Int, last(split(name, "t")))),
                    "status" => "unsupported", "decision" => "unsupported"))
            end
        end
    end
    summaries
end

struct DenseBenchmarkMap{T} <: AbstractHermitianLinearMap{T}
    data::Matrix{T}
    key::Symbol
end
Base.size(A::DenseBenchmarkMap) = size(A.data)
Base.size(A::DenseBenchmarkMap, d::Integer) = size(A.data, d)
Base.eltype(::DenseBenchmarkMap{T}) where {T} = T
GraftCISubspaces.action_workspace(A::DenseBenchmarkMap, columns::Integer) =
    (columns=Int(columns), buffer=similar(A.data, size(A, 1), Int(columns)))
GraftCISubspaces.action_workspace_bytes(A::DenseBenchmarkMap{T}, columns::Integer) where {T} =
    Int(sizeof(T) * size(A, 1) * max(Int(columns), 1))
GraftCISubspaces.diagonal!(d::AbstractVector, A::DenseBenchmarkMap, workspace) =
    (copyto!(d, real.(diag(A.data))); d)
GraftCISubspaces.operator_identity(A::DenseBenchmarkMap) = A.key
GraftCISubspaces.hermiticity_certificate(::DenseBenchmarkMap) = true
function LinearAlgebra.mul!(Y::AbstractMatrix, A::DenseBenchmarkMap, X::AbstractMatrix,
                            α::Number, β::Number, workspace)
    mul!(Y, A.data, X, α, β)
end
function LinearAlgebra.mul!(y::AbstractVector, A::DenseBenchmarkMap, x::AbstractVector,
                            α::Number, β::Number, workspace)
    mul!(y, A.data, x, α, β)
end

function solver_policy(n::Int, expansion)
    SubspaceIterationPolicy(block_size=1, max_subspace=n, restart_keep=1,
        max_iterations=80, max_matvecs=1000, max_bytes=20_000_000,
        residual_atol=1e-9, residual_rtol=1e-8,
        orthogonality_atol=1e-12, orthogonality_rtol=1e-10,
        degeneracy_atol=1e-8, degeneracy_rtol=1e-6,
        locking_policy=SoftClusterLock(), ordering_requirement=AllowUncertified(),
        crosscheck_starts=1, rank_reveal_method=PivotedQRWithSVDCheck(),
        cholqr_condition_limit=1e8,
        complement_rng_policy=(algorithm=:xoshiro, base_seed=SOLVER_SEED,
                               stream_scheme_version=1),
        factorization_reproducibility=InvariantSpan(), expansion=expansion)
end

function span_angle(X, Y)
    sx = qr(X).Q[:, 1:size(X, 2)]
    sy = qr(Y).Q[:, 1:size(Y, 2)]
    acos(clamp(minimum(svdvals(sx' * sy)), -1, 1))
end

function solver_records!(io, run_id)
    n = 64
    rng = Xoshiro(SOLVER_SEED)
    Z = randn(rng, Float64, n, n)
    H = Matrix(Hermitian((Z + Z') / 2))
    map = DenseBenchmarkMap(H, :g5_dense64)
    qseed = Xoshiro(SOLVER_SEED + 1)
    initial = Matrix(qr(randn(qseed, Float64, n, 1)).Q[:, 1:1])
    reference = eigen(Hermitian(H))
    reference_value = reference.values[1]
    reference_vector = reference.vectors[:, 1:1]
    variants = (("native_davidson", solver_policy(n, DavidsonExpansion()), NativeSubspaceBackend()),
                ("native_block_krylov", solver_policy(n, BlockKrylovExpansion()), NativeSubspaceBackend()),
                ("krylovkit", solver_policy(n, BlockKrylovExpansion()), KrylovKitBackend()))
    outputs = Dict{String,Vector{NamedTuple}}()
    for (name, policy, backend) in variants
        function run_once()
            solve_subspace(map; nev=1, guard_roots=0, policy=policy,
                           initial_subspace=initial, backend=backend)
        end
        samples = timed_samples(run_once; samples=SAMPLES)
        outputs[name] = samples
        for (index, sample) in enumerate(samples)
            result = sample.value
            success = result isa SubspaceSuccess
            residual = success ? maximum(result.residuals) : nothing
            value_error = success ? abs(result.values[1] - reference_value) : nothing
            angle = success ? span_angle(result.vectors, reference_vector) : nothing
            correctness = Dict("result_type" => string(nameof(typeof(result))),
                "success" => success, "value_error" => value_error,
                "residual_max" => residual, "subspace_angle" => angle,
                "matvecs" => hasproperty(result, :matvecs) ? result.matvecs : nothing,
                "iterations" => hasproperty(result, :iterations) ? result.iterations : nothing,
                "ordering_status" => hasproperty(result, :ordering_status) ? result.ordering_status : nothing,
                "invariance_status" => hasproperty(result, :invariance_status) ? result.invariance_status : nothing,
                "preflight_contract" => name == "krylovkit" ?
                    "one-column start; block-Krylov; soft-lock; max_subspace>=n" : "native")
            emit(io, Dict("schema" => SCHEMA, "record_type" => "sample",
                "run_id" => run_id, "benchmark_id" => "solver/g5_dense64",
                "family" => "solver", "variant" => name,
                "workload_id" => "g5_dense64", "sample_index" => index,
                "elapsed_ns" => sample.elapsed_ns, "allocated_bytes" => sample.allocated_bytes,
                "persistent_bytes" => Base.summarysize(map) + Base.summarysize(initial),
                "peak_rss_bytes" => nothing, "status" => success ? "pass" : "failed",
                "correctness" => correctness))
        end
    end
    baseline = outputs["native_davidson"]
    for (name, samples) in outputs
        good = all(s.value isa SubspaceSuccess for s in samples)
        values = [s.value for s in samples if s.value isa SubspaceSuccess]
        max_residual = isempty(values) ? nothing : maximum(maximum(x.residuals) for x in values)
        max_error = isempty(values) ? nothing : maximum(abs(x.values[1] - reference_value) for x in values)
        max_angle = isempty(values) ? nothing : maximum(span_angle(x.vectors, reference_vector) for x in values)
        stats = median_mad([x.elapsed_ns for x in samples])
        ci = name == "native_davidson" ? nothing : ratio_ci(
            [x.elapsed_ns for x in baseline], [x.elapsed_ns for x in samples], SOLVER_SEED + UInt64(length(name)))
        correctness = Dict("all_success" => good,
            "max_value_error" => max_error, "max_residual" => max_residual,
            "max_subspace_angle" => max_angle,
            "value_tolerance" => 1e-6, "residual_tolerance" => 2e-7,
            "angle_tolerance" => 1e-6,
            "ordering_claim" => "none")
        status = good && (max_error === nothing || max_error <= 1e-6) &&
                (max_residual === nothing || max_residual <= 2e-7) &&
                (max_angle === nothing || max_angle <= 1e-6) ? "pass" : "failed"
        summary = Dict("schema" => SCHEMA, "record_type" => "summary",
            "run_id" => run_id, "benchmark_id" => "solver/g5_dense64",
            "family" => "solver", "variant" => name,
            "baseline_variant" => "native_davidson", "workload_id" => "g5_dense64",
            "sample_count" => length(samples), "median_ns" => stats.median_ns,
            "mad_ns" => stats.mad_ns, "min_ns" => stats.min_ns, "max_ns" => stats.max_ns,
            "ratio_to_baseline" => name == "native_davidson" ? 1.0 : stats.median_ns /
                                     median_mad([x.elapsed_ns for x in baseline]).median_ns,
            "ratio_ci95" => ci, "allocated_bytes_per_call" => median([x.allocated_bytes for x in samples]),
            "persistent_bytes" => Base.summarysize(map) + Base.summarysize(initial),
            "peak_rss_bytes" => nothing, "correctness" => correctness,
            "status" => status, "decision" => status == "pass" ? (name == "native_davidson" ? "baseline" : decision(ci)) : "failed",
            "notes" => "nev=1/guard=0 gives every backend the same one-column initial subspace; no ordering claim")
        emit(io, summary)
    end
end

function main()
    # Fix BLAS parallelism inside the benchmark process.  Julia task/thread
    # settings remain visible in the run record and are never inferred.
    try BLAS.set_num_threads(1) catch end
    env = environment_metadata()
    git = git_metadata()
    run_id = Dates.format(Dates.now(Dates.UTC), dateformat"yyyymmddTHHMMSS") * "-" * git.sha[1:min(8, length(git.sha))]
    output_path = isempty(ARGS) ? nothing : ARGS[1]
    io = output_path === nothing || output_path == "-" ? stdout : open(output_path, "w")
    try
        emit(io, Dict("schema" => SCHEMA, "record_type" => "run", "run_id" => run_id,
            "timestamp_utc" => string(Dates.now(Dates.UTC)), "stage" => "G5",
            "git_sha" => git.sha, "git_branch" => git.branch,
            "worktree_clean" => git.worktree_clean, "git_diff_sha256" => git.diff_sha256,
            "changed_paths" => git.changed_paths,
            "julia_version" => env.julia_version, "julia_compat" => env.julia_compat,
            "os" => env.os, "machine" => env.machine, "cpu" => env.cpu,
            "scalar_type" => "Float64",
            "threads" => env.threads, "blas_vendor" => env.blas_vendor,
            "blas_threads" => env.blas_threads, "cpu_target" => env.cpu_target,
            "optimization_level" => env.optimization_level,
            "command" => isempty(PROGRAM_FILE) ? "unknown" : PROGRAM_FILE,
            "warmups" => WARMUPS, "samples" => SAMPLES,
            "seed" => string(RANK_SEED), "gc_between_samples" => true,
            "peak_rss_note" => "null: portable stdlib-only harness has no peak RSS API"))
        rank_list = rank_workloads()
        rank_records!(io, run_id, rank_list)
        action_records!(io, run_id, action_workloads(rank_list))
        solver_records!(io, run_id)
    finally
        io === stdout || close(io)
    end
end

main()
