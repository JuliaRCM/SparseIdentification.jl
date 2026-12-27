"""
    calculate_nparams(d, polyorder, trig_wave_num)

The number of coefficients a Hamiltonian basis carries for `d` degrees of freedom.

The phase space has `2d` dimensions, so the polynomial part counts the monomials of degree up to
`polyorder` in `2d` variables. The trigonometric part, when `trig_wave_num > 0`, adds `sin` and
`cos` at each wave number for each variable.
"""
function calculate_nparams(d, polyorder, trig_wave_num)
    # The monomials of degree up to `polyorder` in `2d` variables number
    # `binomial(2d + polyorder, polyorder)`, counting each monomial once and allowing a variable to
    # repeat within one. The constant is subtracted: it shifts `H` without changing `∇H`, so it is
    # not identifiable from trajectory data.
    nparam = binomial(2d + polyorder, polyorder) - 1

    if trig_wave_num > 0
        # Two trigonometric functions (`sin` and `cos`) per wavenumber and phase-space variable:
        # `q` and `p` each have `d` dimensions, giving `2d` phase-space variables in total.
        nparam += 2 * trig_wave_num * 2d
    end

    return nparam
end

""" 
    hamiltonian_poly(z, order, inds...)

All monomials of degree exactly `order` in the variables `z`, each one once.

A variable may repeat within a monomial, so degree 2 in two variables gives `z₁², z₁z₂, z₂²`.

Shared by `PolynomialBasis` and by the symbolic Hamiltonian construction, so that the two cannot
disagree about which terms exist or in what order.
"""
function hamiltonian_poly(z, order, inds...)
    order ≥ 0 || throw(ArgumentError("polynomial order must be ≥ 0, got $order"))
    ham = Num[]

    if order == 0
        # Degree zero is the constant, and it is the one degree with a single term regardless of
        # how many variables there are. Returning it here rather than at the call site is what
        # keeps `PolynomialBasis` from needing a second definition of the same thing.
        push!(ham, Num(1))
    elseif order == length(inds)
        push!(ham, prod(z[i] for i in inds))
    else
        # Starting at `inds[end]` rather than at `inds[end] + 1` is what admits a repeated
        # variable while still generating each monomial only once.
        start_ind = isempty(inds) ? 1 : inds[end]
        for j in start_ind:length(z)
            append!(ham, hamiltonian_poly(z, order, inds..., j))
        end
    end

    return ham
end

# Concrete element type of a container, returning `Union{}` for an empty abstract-eltype container
# so `promote_type` preserves any concrete partner's element type.
function _element_type(x)
    T = eltype(x)
    isconcretetype(T) && return T
    isempty(x) && return Union{}
    return mapreduce(typeof, promote_type, x)
end
