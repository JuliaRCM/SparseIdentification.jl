using SafeTestsets

const GROUPS = isempty(ARGS) ? ["core", "slow"] : ARGS

if "core" in GROUPS
    @safetestset "Aqua" include("quality/aqua.jl")
    @safetestset "ExplicitImports" include("quality/explicit_imports.jl")
    @safetestset "Interface" include("quality/interface.jl")
    @safetestset "Basis" include("basis.jl")
    @safetestset "Extended Bases" include("integration/basis_extended.jl")
    @safetestset "Training Data" include("trainingdata.jl")
    @safetestset "Solvers" include("solvers.jl")
    @safetestset "SINDy" include("methods/sindy.jl")
    @safetestset "Hamiltonian SINDy" include("methods/hamiltonian.jl")
    @safetestset "Hamiltonian SINDy (Regularization and Constraints)" include("methods/hamiltonian_regularization.jl")
    @safetestset "Hamiltonian SINDy (Noncanonical Charged Particle)" include("methods/hamiltonian_noncanonical.jl")
    @safetestset "Hamiltonian SINDy (Poisson and Equations)" include("methods/hamiltonian_poisson.jl")
    @safetestset "Hamiltonian SINDy (Flow-Map Steppers)" include("methods/hamiltonian_flowmap.jl")
    @safetestset "Metriplectic SINDy" include("methods/metriplectic.jl")
    @safetestset "Weak SINDy" include("methods/weak.jl")
    @safetestset "Ensemble and Pareto Selection" include("methods/ensemble.jl")
    @safetestset "Reduced Complexity Modeling" include("reducedcomplexitymodeling.jl")
    @safetestset "JuliaGNI Conformance" include("integration/conformance.jl")
end
if "slow" in GROUPS
    @safetestset "Hamiltonian SINDy (Flow-Map Systems)" include("methods/hamiltonian_flowmap_systems.jl")
end
if "doctests" in GROUPS
    @safetestset "Doctests" include("quality/doctests.jl")
end
