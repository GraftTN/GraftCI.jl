# G5 benchmark artifact schema

`g5_benchmark.jl` writes newline-delimited JSON (JSONL).  The output is
deliberately self-contained: it contains the exact source revision, Julia and
BLAS settings, workload identities, one record for every timed sample, and a
summary for each comparison.  The default output is stdout; pass a path as
the first argument to write the same records to a file.

The schema tag is `graftci-g5-v1`.  Records have a `record_type` of `run`,
`sample`, or `summary`.

The run record contains:

```text
schema, record_type, run_id, timestamp_utc, stage, git_sha, git_branch,
julia_version, julia_compat, os, machine, cpu, scalar_type, threads,
blas_vendor, blas_threads, cpu_target, optimization_level, command, warmups,
samples, seed, gc_between_samples, worktree_clean, git_diff_sha256,
changed_paths
```

Each sample record contains:

```text
schema, record_type, run_id, benchmark_id, family, variant, workload_id,
sample_index, elapsed_ns, allocated_bytes, persistent_bytes,
peak_rss_bytes, status, correctness
```

`family` is one of `ranker`, `action`, or `solver`.  `peak_rss_bytes` is
`null` in this stdlib-only harness: Julia's portable Base API exposes
allocation counters but not a process peak-RSS counter.  `allocated_bytes`
and `persistent_bytes` are therefore not peak-memory claims.  They are kept
separate so a future platform-specific RSS probe cannot be confused with
per-call allocations.

`worktree_clean` and `changed_paths` make concurrent edits explicit.  The
`git_diff_sha256` value hashes tracked `git diff --binary` output only; the
untracked paths are still listed but their contents are not included in that
digest.  A run from a dirty worktree must therefore report both the commit
SHA and this dirty-state metadata.

Summary records contain medians and robust spread (`median_ns`, `mad_ns`,
`min_ns`, `max_ns`, `sample_count`), memory fields, correctness fields, and a
conservative decision.  A ratio is labelled `faster` only when its paired
95% bootstrap interval is wholly below `0.9`; `slower` uses an interval wholly
above `1.1`; all overlapping intervals are `inconclusive`.  This is a
measurement classification, not a claim of portable speedup.  No successor
or production-default change is justified unless the same classification is
reproduced on at least two workload sizes and persistent memory is no more
than 1.2 times the baseline.

The correctness object is family-specific:

* rankers report exact agreement with the independent `ConfigSpace` lookup
  and, for the small fixture, exhaustive state agreement;
* actions report the SHA-256 digest of the output vector and exact serial /
  threaded equality;
* solvers report result taxonomy, dense-reference value error, residual, and
  requested subspace angle.  Ordering remains whatever status the backend
  reports and is never inferred from timing.

The harness only compares variants that pass correctness preflight.  A
missing thread count or unavailable backend is emitted as `unsupported`; it
does not enter a speed ratio.  The ranker benchmark is explicitly a lookup
benchmark: current `compile_hamiltonian` uses `ConfigSpace`'s dictionary
membership path, so ranker timings cannot be promoted to an end-to-end action
optimization claim.
