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

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and git
hooks.
