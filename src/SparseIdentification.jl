module SparseIdentification

import LinearAlgebra
import Random
using AbstractNeuralNetworks: CPU, Chain, ConcatLayer, DictionaryLayer, FixedLinear,
                              GlorotUniform, MaskedAffine, NestedSymbolicChain,
                              PolynomialLayer, initialparameters, input_dimension,
                              output_dimension, parameter_partition, parameterlength
using NeuralNetworkParameters: NetworkParameters, flatten, flatten!, unflatten
using RuntimeGeneratedFunctions: RuntimeGeneratedFunctions, @RuntimeGeneratedFunction
using Symbolics: Symbolics, Differential, Num, build_function,
                 expand_derivatives, substitute

import GeometricBase
import GeometricEquations
import GeometricSolutions

# `solve` belongs to CommonSolve and is re-exported by GeometricSolvers. Importing `init`,
# `solve`, and `solve!` directly from their owner keeps one generic function and satisfies
# ExplicitImports' owner check.
import CommonSolve: init, solve, solve!

using GeometricSolvers: Backtracking, Bisection, GaussNewton, LUFactorization,
                        LeastSquaresProblem, LevenbergMarquardt, LinearProblem, Newton,
                        NonlinearMethod, NonlinearProblem, Options, Picard,
                        QRFactorization, STALLED, SUCCESS, SVDFactorization, Static,
                        StrongWolfe, VariableProjection

# The verbs this package answers. GeometricBase declares most of these as bare stubs and exports
# only a handful, so they have to be imported by name before methods can be added, and re-exported
# for callers who reach them through this package.
import GeometricBase: basis, datatype, arrtype, equations, functions, nsamples, parameters,
                      timestep, name, description, reference,
                      isexplicit, isimplicit, issymplectic, isenergypreserving

# `AbstractSolver` is GeometricBase's, and the solvers here are subtypes of it rather than of a
# second abstract type of the same name. Declaring one locally would make `using GeometricBase`
# alongside `using SparseIdentification` resolve the name to neither, since both would export a
# different binding — the same hazard the traits below are held back for. Subtyping the
# ecosystem's also makes `GeometricBase.isAbstractSolver` answer correctly for free.
import GeometricBase: AbstractSolver

RuntimeGeneratedFunctions.init(@__MODULE__)

export basis, datatype, arrtype, equations, functions, nsamples, parameters, timestep
export name, description, reference

# `isexplicit`, `isimplicit`, `issymplectic` and `isenergypreserving` are imported above and
# extended below, but deliberately NOT exported. GeometricIntegratorsBase defines its own generics
# of those names rather than extending GeometricBase's stubs, and exports them; a session with both
# `using SparseIdentification` and `using GeometricIntegrators` would then see two different
# bindings under one name and resolve it to neither. Reach them qualified —
# `SparseIdentification.issymplectic(method)` — as GeometricSolvers has callers do with
# `isconverged` and `isstalled`, and for the same reason.
#
# `issymmetric`, `isstifflyaccurate` and `order` describe a Runge–Kutta tableau and are left at
# GeometricBase's `missing`.

include("util.jl")

export AbstractBasis, PolynomialBasis, TrigonometricBasis, CompoundBasis
export ExponentialBasis, LogarithmicBasis, RationalBasis
export BasisArguments, StateComponents, Differences
export basis_functions, evaluate, ⊕

include("basis.jl")

export AbstractSolver, JuliaLeastSquare, LinearLeastSquaresSolver,
       NonlinearLeastSquaresSolver
export LinearConstraints, fixed, exclude
# `solve` is re-exported rather than redefined: it is CommonSolve's generic, and this package
# only adds methods to it. GeometricSolvers re-exports it the same way.
export solve

include("solvers.jl")

export IdentificationProblem, SINDyData, TrajectoryData, WeakData
export statedimension

include("trainingdata.jl")

export SparsificationMethod, VectorField
export identify, sparsify, nterms

include("methods/method.jl")
include("methods/vectorfield.jl")

export SINDy, SINDyResult, SINDyVectorField
export symbolic_chain

include("methods/sindy.jl")

export HamiltonianSINDy, HamiltonianSINDyResult, HamiltonianSINDyVectorField
export AbstractFlowMapStepper, ImplicitMidpointStep, Gauss2Step
export AbstractSymplecticStructure, CanonicalSymplectic, ConstantStructure,
       PoissonStructure
export HamiltonianFunctions, hamiltonian_functions, hamiltonian_basis
export strip_constants, degreesoffreedom

include("methods/hamiltonian.jl")
include("methods/hamiltonian_sindy.jl")

export WeakTestBasis

include("methods/weak.jl")

export AbstractMetricStructure, ConstantMetric, MetricStructure
export MetriplecticFunctions, metriplectic_functions
export MetriplecticSINDy, MetriplecticSINDyResult, MetriplecticSINDyVectorField

include("methods/metriplectic.jl")
include("methods/metriplectic_sindy.jl")

include("geometricequations.jl")

export EnsembleResult, ensemble_identify
export ParetoSweepResult, pareto_sweep

include("methods/ensemble.jl")

include("reducedcomplexitymodeling.jl")

end
