- **Migrate `AbstractBasis` to `AbstractNeuralNetworks` layers.**
  Backs `PolynomialBasis`, `TrigonometricBasis`, `ExponentialBasis`, `LogarithmicBasis`,
  `RationalBasis`, `Differences`, and `CompoundBasis` (`⊕`) with parameterless
  `AbstractNeuralNetworks` (`>= 0.11.2`) layers (`PolynomialLayer`, `DictionaryLayer`,
  `FixedLinear`, `ConcatLayer`, `NestedSymbolicChain`), making `evaluate` `@inferred` on concrete
  numeric inputs, isolating `PolynomialBasis(0)` from `NaN`, promoting output element types across
  all columns of heterogeneous `Matrix{Number}` inputs, supporting zero-term bases cleanly, and
  validating empty, zero-dimensional, and offset inputs.

- **Add direct `Chain` / `NestedSymbolicChain` support, 3D inverse norms, and `VariableProjection`.**
  Extends `SINDy` (on `SINDyData` and `WeakData`) and `HamiltonianSINDy` (on `SINDyData`,
  `WeakData`, and `TrajectoryData`) to accept parameterless and parametric
  `AbstractNeuralNetworks.Chain` models directly, including 3D gravitational inverse-norm
  feature libraries `1 / ‖qᵢ - qⱼ‖₂`. Parametric chains partition parameters with
  `parameter_partition` and couple separable nonlinear/linear models to
  `GeometricSolvers.VariableProjection` (via a new
  `solve(::VariableProjection, ::AbstractVector, ::NonlinearLeastSquaresSolver)` method) with
  sequential thresholding on linear readout weights.

- **Add `symbolic_chain`, zero-allocation `SINDyVectorField`, and `GeometricBase.equations`.**
  Exports `symbolic_chain(result::SINDyResult)` returning `(chain, ps)` — appending a sparse
  `MaskedAffine` readout for `AbstractBasis` and parameterless `Chain` results, and returning the
  original `Chain` with unflattened fitted parameters for parametric `Chain` results — compiles
  `SINDyVectorField` over active nonzero terms for `0 B` in-place evaluation on disjoint `Vector`
  and `GeometricBase.StateVariable` arguments in `Float32` and `Float64`, and implements
  `GeometricBase.equations` for `SINDyResult`, `SINDyVectorField`, `HamiltonianSINDyResult`, and
  `HamiltonianSINDyVectorField`.
