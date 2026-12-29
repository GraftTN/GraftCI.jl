module GraftCIEnsembles
using LinearAlgebra
using GraftCIBasis
include("seeds.jl")
include("discrete_self_energy.jl")
export RitzSubspaceSeed, ManifoldProjectorSeed, normalized_weight,
    canonical_weights, grand_canonical_weights, thermal_statistics, LehmannPole, LehmannResult,
    LehmannTransition, accumulate_lehmann_poles, evaluate_lehmann,
    DiscreteSelfEnergy, symmetric_improved_estimator, evaluate_self_energy
end
