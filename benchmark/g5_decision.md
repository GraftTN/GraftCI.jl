# G5 bounded handoff decision

This report is generated from the bounded JSONL run below.  The raw artifact
is intentionally outside the source tree because its timestamp and machine
state are volatile.

```text
command: julia --project=. --threads=4 benchmark/g5_benchmark.jl /tmp/g5-run-4.jsonl
artifact: /tmp/g5-run-4.jsonl
artifact_sha256: c7bb8fd6e47d15668667c302115cb4bd66dd035b78e02e75c19b1e218c04fecd
artifact_bytes: 43683
git_sha: c50b6d78d2c339acef5cc86d2dc7ec5ffdf8273b
git_diff_sha256: d9129a06a53826cbc39131b388631cd5d697383047f7f0dcd85a230fd007c7e5
worktree_clean: false
julia: 1.12.6 (project compat 1.11)
machine: arm64-apple-darwin24.6.0 / apple-m4 / Darwin
julia_threads: 4
blas: lbt, 1 thread
scalar: Float64
warmups/samples: 2/5
peak_rss: not measured by the stdlib-only harness; allocation and persistent
            bytes below are not peak-memory claims
```

The worktree was dirty during the run.  The tracked changes were concurrent
G6 work in `lib/GraftCIEnsembles` and `lib/GraftCIOperators`; the benchmark
itself only reads the public lower-package APIs and records the complete
changed-path list in the run record.  The source revision is therefore
identified by both `git_sha` and `git_diff_sha256`, rather than being reported
as a clean checkout.

## Workloads and correctness

Ranker and action fixtures use alternating bath references with
`(n_bath,n_impurity,M,N)=(8,4,3,6)` (`D=338`) and `(12,8,4,10)` (`D=37002`).
The small ranker fixture is exhaustive (338 states); the medium fixture checks
128 deterministic states.  Actions use the same spaces, seven finite
Hermitian one-body terms, precompiled incoming rows, and preallocated vectors.
The solver fixture is a deterministic dense Hermitian `64 x 64` map with the
same one-column initial subspace, tolerances, matvec budget, and memory budget
for native Davidson, native block Krylov, and KrylovKit.  `nev=1, guard=0` is
intentional: the current KrylovKit seam accepts one initial column only.

All rank checks passed.  Serial and available threaded action outputs had the
same SHA-256 bytes.  Every solver sample returned `SubspaceSuccess`, matched
the dense lowest eigenvalue within `3e-14`, had residual at most `9.61e-8`
against a `2e-7` gate, and had subspace angle at most `2.11e-8` against a
`1e-6` gate.  Solver ordering remains unclaimed (`ordering_status=uncertified`).

## Observed summaries

Ratios are variant median divided by baseline median.  A `faster` or `slower`
label requires a paired bootstrap interval wholly below `0.9` or above `1.1`;
overlapping intervals are `inconclusive`.

| family / variant | median ns | MAD ns | ratio (95% interval) | allocated bytes | persistent bytes | decision |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| rank small / product-combinadic vs sorted | 811,042 | 4,833 | 1.6147 [1.6037, 1.8254] | 1,010,416 | 37,776 | slower |
| rank medium / product-combinadic vs sorted | 580,125 | 2,375 | 0.02938 [0.02923, 0.03054] | 673,816 | 2,824,340 | faster |
| action small / serial t1 baseline | 5,834 | 457 | 1.0 | 240 | 151,536 | baseline |
| action small / threaded t2 | 25,333 | 6,208 | 4.3423 [3.5862, 8.0625] | 1,472 | 151,536 | slower |
| action small / threaded t4 | 19,625 | 458 | 3.3639 [3.2083, 4.9998] | 2,720 | 151,536 | slower |
| action medium / serial t1 baseline | 327,458 | 3,126 | 1.0 | 240 | 14,642,232 | baseline |
| action medium / threaded t2 | 252,542 | 5,084 | 0.7712 [0.7406, 0.7959] | 1,472 | 14,642,232 | faster |
| action medium / threaded t4 | 236,084 | 13,542 | 0.7210 [0.6796, 0.9258] | 2,720 | 14,642,232 | inconclusive |
| solver native Davidson baseline | 2,386,000 | 23,166 | 1.0 | 5,702,544 | 33,392 | baseline |
| solver native block Krylov | 2,293,625 | 12,166 | 0.9613 [0.9358, 1.0158] | 5,787,168 | 33,392 | inconclusive |
| solver KrylovKit | 519,625 | 5,416 | 0.2178 [0.2114, 0.2360] | 343,440 | 33,392 | faster |

## Handoff decision

No production default or successor plan is justified by this bounded run.
The ranker result is explicitly lookup-only: current
`compile_hamiltonian` uses `ConfigSpace` dictionary membership, so a ranker
microbenchmark cannot support an end-to-end action claim; it is also slower on
the small fixture.  Threaded gather is faster for one medium fixture at two
threads but regresses badly on the small fixture, and the four-thread interval
is inconclusive.  KrylovKit is much faster on this one dense-64 fixture, but
that is one workload, with a restricted capability contract, and does not
supersede the native default.  A successor/default change would require the
same classification on at least two workload sizes, correctness gates, and
persistent memory no greater than `1.2x` baseline.
