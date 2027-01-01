# SparseIdentification.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://JuliaRCM.github.io/SparseIdentification.jl/stable/)
[![Latest](https://img.shields.io/badge/docs-latest-blue.svg)](https://JuliaRCM.github.io/SparseIdentification.jl/latest/)
[![Build Status](https://github.com/JuliaRCM/SparseIdentification.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaRCM/SparseIdentification.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/JuliaRCM/SparseIdentification.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JuliaRCM/SparseIdentification.jl)

Data-driven discovery of governing equations for dynamical systems in Julia, with
structure-preserving formulations for canonical Hamiltonian, general Poisson, metriplectic
(GENERIC), and purely dissipative gradient-flow systems.

Given measurements of a dynamical system's state, `SparseIdentification.jl` recovers compact
governing equations by selecting active terms from a symbolic library of candidate functions or
an `AbstractNeuralNetworks.Chain`. For conservative systems, `HamiltonianSINDy` identifies the
scalar Hamiltonian $H(z)$ and derives the vector field $\dot{z} = B(z)\nabla H(z)$ directly from
it, so energy conservation holds by construction for every candidate model rather than by soft
penalisation. For coupled conservative–dissipative systems and gradient flows,
`MetriplecticSINDy` jointly identifies scalar energy $H(z)$ and entropy $S(z)$ potentials
generating $\dot{z} = P(z)\nabla H(z) + G(z)\nabla S(z)$ with optional active-support degeneracy
enforcement.

See the [documentation](https://JuliaRCM.github.io/SparseIdentification.jl/latest/)
([stable](https://JuliaRCM.github.io/SparseIdentification.jl/stable/)) for installation
instructions, mathematical foundations, tutorials, executed benchmarks, and the API reference.

## Example: Structure-Preserving Discovery on a Noisy Duffing Oscillator

Identifying a conservative double-well Duffing oscillator from noisy derivative measurements
($\eta = 0.35$) shows why structure preservation matters during discovery. Classical `SINDy`
fits unconstrained polynomials to each component of $\dot{z}$ and picks up spurious dissipation
that causes long-time rollouts to drift off the energy surface, whereas `HamiltonianSINDy`
identifies a single scalar Hamiltonian $H(q, p)$ and derives $\dot{z} = J\nabla H(z)$ directly,
tracking the reference double-well orbit with bounded energy error:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://juliagni.github.io/GeometricFigures.jl/animations/sindy/duffing_sindy_dark.webp">
  <source media="(prefers-color-scheme: light)" srcset="https://juliagni.github.io/GeometricFigures.jl/animations/sindy/duffing_sindy_light.webp">
  <img alt="Conservative double-well Duffing oscillator discovered from noisy data: HamiltonianSINDy tracks the reference double-well orbit with bounded true-energy error and conserves its identified Hamiltonian without secular drift, whereas unconstrained classical SINDy drifts off the energy surface." src="https://juliagni.github.io/GeometricFigures.jl/animations/sindy/duffing_sindy_light.webp" width="100%">
</picture>

Reproduce this animation from the repository root (requiring `img2webp` on `PATH`, or pass
`--keyframes-only` for static PNGs):

```sh
julia --startup-file=no --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=docs scripts/readme_animations.jl --results-dir results
```

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and git
hooks.
