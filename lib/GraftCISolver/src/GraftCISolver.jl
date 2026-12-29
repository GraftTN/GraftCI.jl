module GraftCISolver
using LinearAlgebra
using SHA
using GraftCIBasis
using GraftCIOperators
import GraftCISubspaces
using GraftCIEnsembles
import GraftImpurityFoundations
import GraftImpurityProblems
import GraftImpurityInteractions
import GraftImpurityBaths
using GraftImpurityFoundations: AbstractImpuritySolver,
    AbstractImpurityWorkspace, AbstractImpuritySolveRequest,
    AbstractImpuritySolveResult, AbstractImpurityInteraction
import GraftImpurityFoundations: solve!
include("audit.jl")
include("bath_frame.jl")
include("api.jl")
include("thermal.jl")
export AbstractImpuritySolver, AbstractImpurityWorkspace, AbstractImpuritySolveRequest,
    AbstractImpuritySolveResult, CISolver, CIWorkspace, CISolveRequest,
    CIBathFrame, CIThermalEnsemble, thermal_ensemble, bath_density, natural_bath_frame,
    AbstractCISolveResult, CIRitzSolveResult, CIManifoldResult, CINonconvergedResult, CIScanResult,
    TargetIrrep, U1Irrep, IrrepScan, Lowest, Below, CompleteManifold, SpinZ, TotalSpin,
    ConfigurationSpaceIdentity, CompiledHamiltonianIdentity,
    SolverPolicyIdentity, RequestIdentity,
    SymmetricImprovedEstimator, DiscreteSelfEnergy, symmetric_improved_estimator, evaluate_self_energy,
    CIGreensStart, CIGreensSector, CIGreensRequest, CIGreensResult, CIGreensTermination, solve!, EnergyConvention, kappa, canonical_identity,
    BusyWorkspaceError, CIPreflightError, normalized_ci_monomials, AIMSymmetryCertificate, SpinPairing,
    audit_aim_symmetry, spin_diagnostic, BathLiftReport, FullAIMActionAudit,
    bath_lift_report, full_aim_action_audit, audit_impurity_action
end
