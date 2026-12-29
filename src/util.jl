# Concrete element type of a container, returning `Union{}` for an empty abstract-eltype container
# so `promote_type` preserves any concrete partner's element type.
function _element_type(x)
    T = eltype(x)
    isconcretetype(T) && return T
    isempty(x) && return Union{}
    return mapreduce(typeof, promote_type, x)
end
