# GraftCI.jl

A Julia configuration interaction solver for quantum impurity models.
It computes low-energy eigenstates with Davidson and finite-temperature
Green's functions with band Lanczos. The [symmetric improved estimator](docs/contract.md#symmetric-improved-estimator-sie)
returns the impurity self-energy as a static term and discrete poles.

Work at fixed particle number, optionally fixing spin projection or total
spin. For total spin, choose matrix-free GUGA or determinant-projected CSFs.
An optional [frozen bath rotation](docs/contract.md#frozen-thermal-bath-frame)
optimizes the occupied bath subspace at fixed CI size. The
[finite-temperature example](examples/thermal_bath_rotation.jl) builds it
once and reuses it at three transfer orders with the discrete estimator.

[Usage](docs/contract.md) · [Benchmarks](benchmark/guga_results.tsv) · [Apache-2.0](LICENSE)
