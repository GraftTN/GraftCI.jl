module GraftCIBasis

using LinearAlgebra
using SHA

include("core.jl")
include("spaces.jl")
include("factors.jl")

export AbstractFiniteFactorSpace, AbstractFiniteFactorOperator,
    factor_dimension, factor_identity, factor_contains, factor_rank,
    factor_unrank, factor_source, factor_destination, incoming_transitions,
    FermionConfiguration, ConfigSpace, StrictChargeTransfer,
    RectangularChargeTransfer, BathReference, ExplicitTieOccupations,
    RejectTie, EnergyConvention, fermi_reference, ProductCombinadicRanker,
    SortedRanker, rank, unrank, tryrank, dimension, configurations,
    config_identity, ConfigurationSpaceIdentity, BlockInfo, block_infos,
    full_fock_configuration, canonical_bytes, canonical_digest, RadixFactorSpace,
    DenseFactorOperator, ProductAdditiveRanker, charge_dimension, charge_rank,
    configuration_bitpattern, configuration_from_bits,
    charge_unrank, configuration_words, rank_words

end
