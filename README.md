# GraftCI.jl

A Julia configuration interaction solver for quantum impurity models.
It computes low-energy eigenstates with Davidson and finite-temperature
Green's functions with band Lanczos.

Work at fixed particle number, optionally fixing spin projection or total
spin. For total spin, choose matrix-free GUGA or determinant-projected CSFs.

[Usage](docs/contract.md) · [Benchmarks](benchmark/guga_results.tsv) · [Apache-2.0](LICENSE)
