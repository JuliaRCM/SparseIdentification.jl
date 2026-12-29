using SparseIdentification
using Documenter

include(joinpath(@__DIR__, "doctestsetup.jl"))

# The changelog is the single record of package history; the docs render a copy of it rather
# than keeping a second, drifting account.
cp(
    normpath(@__FILE__, "../../CHANGELOG.md"), normpath(@__FILE__, "../src/releasenotes.md");
    force = true)

makedocs(;
    modules = [SparseIdentification],
    authors = "Michael Kraus <michael.kraus@ipp.mpg.de> and contributors",
    repo = Remotes.GitHub("JuliaRCM", "SparseIdentification.jl"),
    sitename = "SparseIdentification.jl",
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://JuliaRCM.github.io/SparseIdentification.jl",
        edit_link = "main",
        assets = String[],
        size_threshold_warn = 250_000,
        size_threshold = 500_000
    ),
    checkdocs = :exports,
    warnonly = false,
    pages = [
        "Home" => "index.md",
        "Mathematical Foundations" => [
            "Hamiltonian and Poisson Systems" => "theory/hamiltonian_systems.md",
            "Sparse Identification" => "theory/sindy.md",
            "Hamiltonian SINDy" => "theory/hamiltonian_sindy.md",
            "Metriplectic SINDy" => "theory/metriplectic_sindy.md",
            "Failure Modes and Scope" => "theory/limitations.md"
        ],
        "User Manual" => [
            "Getting Started" => "manual/getting_started.md",
            "Basis Libraries and Layers" => "manual/basis.md",
            "Regularisation, Threshold Selection, and Ensembles" => "manual/sparsification.md",
            "JuliaGNI Integration" => "manual/ecosystem.md",
            "API Reference" => "manual/library.md"
        ],
        "Examples" => [
            "Classical SINDy" => [
                "Linear 2D Oscillator" => "examples/linear_oscillator.md",
                "Lorenz Attractor" => "examples/lorenz.md",
                "Cylinder Wake" => "examples/cylinder_wake.md",
                "Hyperbolic Slow-Manifold System" => "examples/hyperbolic_system.md",
                "Damped Cubic Oscillator" => "examples/damped_cubic_oscillator.md",
                "Van der Pol Oscillator" => "examples/van_der_pol.md",
                "Parametric Hopf Bifurcation" => "examples/hopf_bifurcation.md"
            ],
            "Hamiltonian and Poisson SINDy" => [
                "Ideal Mass–Spring" => "examples/ideal_mass_spring.md",
                "Ideal Pendulum" => "examples/ideal_pendulum.md",
                "Nonlinear Oscillator" => "examples/nonlinear_oscillator.md",
                "Duffing Oscillator" => "examples/duffing_oscillator.md",
                "Toda Lattice" => "examples/toda_lattice.md",
                "Planar Point Vortices" => "examples/point_vortices.md",
                "Gravitational Kepler Problem" => "examples/kepler_problem.md",
                "Charged Particle" => "examples/charged_particle.md"
            ],
            "Metriplectic SINDy" => [
                "Damped Nonlinear Oscillator" => "examples/damped_nonlinear_oscillator.md"
            ]
        ],
        "References" => "references.md",
        "Release Notes" => "releasenotes.md"
    ]
)

deploydocs(;
    repo = "github.com/JuliaRCM/SparseIdentification.jl",
    devurl = "latest",
    devbranch = "main"
)
