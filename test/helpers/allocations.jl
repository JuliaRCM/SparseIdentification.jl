function min_allocated(n::Int, f::F, args...; kw...) where {F}
    f(args...; kw...)
    a = typemax(Int)
    for _ in 1:n
        a = min(a, @allocated f(args...; kw...))
    end
    return a
end

min_allocated(f::F, args...; kw...) where {F} = min_allocated(5, f, args...; kw...)
