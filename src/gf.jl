using Base: @propagate_inbounds

abstract type AbstractGreenFunction{T,N} <: AbstractArray{T,N} end
abstract type AbstractSymmetry end

"""
    KadanoffBaym.ElementwiseSymmetry <: KadanoffBaym.AbstractSymmetry

Define how to transform the value (`symmetry`) and where to write it
([`KadanoffBaym.mirror_indices`](@ref)). The same transformation must work
on a whole block and on one entry.

```julia
struct Response <: KadanoffBaym.ElementwiseSymmetry end
KadanoffBaym.symmetry(::Type{Response}) = zero
KadanoffBaym.mirror_indices(::Type{Response}, I::Tuple) = I
```

This causal response sets the opposite time order to zero. Write only at
`t ≥ s` to avoid erasing the response at `(s,t)`.
"""
abstract type ElementwiseSymmetry <: AbstractSymmetry end

"""Writing `G[t,s] = A` sets `G[s,t] = transpose(A)` for `t ≠ s`."""
struct Symmetrical <: ElementwiseSymmetry end

"""Writing `G[t,s] = A` sets `G[s,t] = -adjoint(A)` for `t ≠ s`."""
struct SkewHermitian <: ElementwiseSymmetry end

"""
A single time axis, stored last. For `p = GreenFunction(zeros(2, 10), OnePoint)`,
`p[t]` is a two-element vector and `p[i,t]` is one entry.
"""
struct OnePoint <: AbstractSymmetry end

const _Transposing = Union{Symmetrical,SkewHermitian}
symmetry(::Type{Symmetrical}) = transpose
symmetry(::Type{SkewHermitian}) = (-) ∘ adjoint

"""
    KadanoffBaym.mirror_indices(::Type{S}, I::Tuple)

For `G[i,j,t,s]`, return `(j,i)` to swap the matrix indices or `(i,j)` to
keep them. The times swap automatically. For a scalar, return `()`.
Preserve the tuple type and ensure that applying the rule twice recovers `I`.
"""
function mirror_indices end
mirror_indices(::Type{<:_Transposing}, I::Union{Tuple{},Tuple{Int},Tuple{Int,Int}}) = reverse(I)

"""
    GreenFunction(data, symmetry)

Wrap `data` without copying. The last two axes index the same time grid.
Writing `G[t,s]` also updates `G[s,t]` according to the symmetry.
For a single time axis, use [`OnePoint`](@ref).

```julia
using KadanoffBaym

G = GreenFunction(zeros(ComplexF64, 2, 2, 3, 3), SkewHermitian)
G[3, 1] = [1 2; 3 4]       # Set the whole matrix
@assert G[1, 3] == -adjoint(G[3, 1])

G[1, 2, 3, 1] = 5 + im     # Change one entry
@assert G[2, 1, 1, 3] == -5 + im
```

Here `G[t,s]` reads a copy of `data[:,:,t,s]`. Write through `G` to keep
both time orders in sync. Use `G[t,1:t] .*= 2` to scale a row up to time
`t`, or `G .*= 2` to scale the whole field. `G .* 2` returns a new array.

At equal times, `G[t,t] = A` stores `A` as given, so it must already satisfy
the symmetry. Writing a single entry still updates its partner.
"""
mutable struct GreenFunction{T,N,A,U<:AbstractSymmetry} <: AbstractGreenFunction{T,N}
  data::A
end

# Dispatch on the symmetry independently of the shape and storage.
const _GF{U,N} = GreenFunction{T,N,A,U} where {T,A}
const _BuiltinGF = _GF{<:Union{_Transposing,OnePoint}}
const _ElementwiseGF{N} = _GF{<:ElementwiseSymmetry,N}
const _MirroredView = SubArray{<:Any,<:Any,<:_ElementwiseGF}

function GreenFunction(data::AbstractArray{T,N}, U::Type{<:AbstractSymmetry}) where {T,N}
  if U <: _Transposing
    @assert N >= 2 && axes(data, N - 1) == axes(data, N) "Time axes must match"
  end
  return GreenFunction{T,N,typeof(data),U}(data)
end

Base.size(G::GreenFunction) = size(G.data)
Base.axes(G::GreenFunction) = axes(G.data)
Base.show(io::IO, G::GreenFunction) = show(io, G.data)
_wrap(::_GF{U}, data) where U = GreenFunction(data, U)
Base.copy(G::GreenFunction) = _wrap(G, copy(G.data))

# Missing leading indices denote entire value axes.
_time_ndims(G) = G isa _GF{OnePoint} ? 1 : 2
@inline function _indices(G, I)
  n = length(Base.index_ndims(I...))
  n == 1 && _time_ndims(G) == 2 && error("Single indexing not allowed")
  return (ntuple(_ -> Colon(), Val(ndims(G) - n))..., I...)
end
@propagate_inbounds Base.getindex(G::GreenFunction, I...) = G.data[_indices(G, I)...]
@propagate_inbounds Base.dotview(G::Union{_ElementwiseGF,_GF{OnePoint}}, I...) =
  @views G[_indices(G, I)...]

# Each assignment specifies a source and, optionally, its partner.
# The second method disambiguates one-point G[i,t] from a time block.
@propagate_inbounds Base.setindex!(G::_GF{OnePoint}, v, I...) = _write!(G, v, I)
@propagate_inbounds Base.setindex!(G::_GF{OnePoint}, v, i::Int, t::Int) = _write!(G, v, (i, t))
@propagate_inbounds Base.setindex!(G::GreenFunction, v, t::Int, s::Int) = _write!(G, v, (t, s), (s, t))
@propagate_inbounds Base.setindex!(G::_ElementwiseGF, v, I::CartesianIndex) = setindex!(G, v, Tuple(I)...)
@propagate_inbounds Base.setindex!(G::_ElementwiseGF{N}, v, I::Vararg{Int,N}) where N =
  _write!(G, v, I, _partner(G, I))

@inline function _partner(G::_GF{U}, I) where U
  internal = I[1:end-2]
  partner = mirror_indices(U, internal)::typeof(internal)
  J = (partner..., I[end], I[end-1])
  # A custom rule can produce an invalid partner even for an inbounds source.
  U <: _Transposing || checkbounds(G.data, J...)
  return J
end

@propagate_inbounds function _write!(G::_GF{U}, v, I, J=I) where U
  # A whole equal-time block is stored as supplied.
  if G isa _GF{<:_Transposing,4} && (length(I) == 4 || I !== J)
    axes(G, 1) == axes(G, 2) || throw(DimensionMismatch("time-exchanged blocks must be square"))
  end
  src = _indices(G, I)
  G.data[src...] = v
  if I !== J
    # Mirror the converted value, including any reshaping performed by assignment.
    @views _mirror!(U, G.data, _indices(G, J), G.data[src...])
  end
  return G
end

@inline _mirror!(U, data, dst, x) = (data[dst...] = symmetry(U)(x))

# Transpose lazily and apply the scalar rule without allocating a matrix.
@inline function _mirror!(U::Type{<:_Transposing}, data::AbstractArray{<:Number}, dst, x::AbstractMatrix)
  map!(symmetry(U), view(data, dst...), transpose(x))
end

Base.dataids(G::GreenFunction) = Base.dataids(G.data)
Base.unaliascopy(G::GreenFunction) = typeof(G)(Base.unaliascopy(G.data))

# An indirect read can alias either member of a pair, even for disjoint views.
function _needs_snapshot(dest, x)
  dest === x && dest isa GreenFunction && dest.data isa Array && return false
  return Base.mightalias(parent(dest), x)
end
_needs_snapshot(dest, bc::Base.Broadcast.Broadcasted) = any(x -> _needs_snapshot(dest, x), bc.args)

function Base.copyto!(dest::Union{_ElementwiseGF,_MirroredView}, bc::Base.Broadcast.Broadcasted{Nothing})
  axes(dest) == axes(bc) || throw(DimensionMismatch("broadcast axes must match the destination"))
  _needs_snapshot(dest, bc) && return _assign!(dest, copyto!(similar(dest), bc))
  return _assign!(dest, bc)
end

# The first member of each pair in Cartesian order is in the lower time triangle.
function _assign!(dest, src)
  @inbounds for I in CartesianIndices(dest)
    dest isa GreenFunction && I > CartesianIndex(_partner(dest, Tuple(I))) && continue
    dest[I] = src[I]
  end
  return dest
end

# Julia lowers a scalar broadcast to fill!. Use the same order as array broadcasts.
Base.fill!(G::_ElementwiseGF, x) = broadcast!(Returns(x), G)

# Custom symmetries inherit ordinary array arithmetic.
Base.:-(G::_BuiltinGF) = _wrap(G, -G.data)
Base.conj(G::_BuiltinGF) = _wrap(G, conj(G.data))
Base.real(G::_BuiltinGF) = _wrap(G, real(G.data))
Base.zero(G::_BuiltinGF) = _wrap(G, zero(G.data))
Base.imag(G::_BuiltinGF) = _wrap(G, imag(G.data))
Base.imag(G::_GF{SkewHermitian}) = GreenFunction(imag(G.data), Symmetrical)

_scaled(G, a, data) = G isa _GF{SkewHermitian} && !(a isa Real) ? data : _wrap(G, data)
Base.:*(G::_BuiltinGF, a::Number) = _scaled(G, a, G.data * a)
Base.:*(a::Number, G::_BuiltinGF) = _scaled(G, a, a * G.data)
Base.:/(G::_BuiltinGF, a::Number) = _scaled(G, a, G.data / a)
Base.:\(a::Number, G::_BuiltinGF) = _scaled(G, a, a \ G.data)

function Base.resize!(G::GreenFunction, t::Int)
  d = ndims(G) - _time_ndims(G) + 1  # First time axis
  dims = ntuple(i -> i < d ? size(G, i) : t, Val(ndims(G)))
  size(G) == dims && return G
  data = similar(G.data, dims)
  # Copy contiguous time columns, preserving unassigned blocks. OnePoint has one column.
  old, new = prod(size(G)[1:d]), prod(dims[1:d])
  for j in 0:(min(size(G, d + 1), size(data, d + 1)) - 1)
    copyto!(data, 1 + j * new, G.data, 1 + j * old, min(old, new))
  end
  G.data = data
  return G
end

"""
    SkewHermitianArray

Store one triangle of a resizable skew-Hermitian time matrix. Its elements are
scalar or matrix values: `size(G) == (nt, nt)`, while `size(G[i,j])` describes
the internal value shape. Diagonal values must be skew-Hermitian.
"""
struct SkewHermitianArray{T} <: AbstractGreenFunction{T,2}
  data::Vector{Vector{T}}  # Row i stores columns 1:i.
  SkewHermitianArray(a::T) where {T<:Union{Number,AbstractArray}} = new{T}([[a]])
end

@inline Base.size(a::SkewHermitianArray) = (length(a.data), length(a.data))

@inline function Base.getindex(a::SkewHermitianArray{T}, i::Int, j::Int) where T
  return i >= j ? a.data[i][j] : convert(T, -adjoint(a.data[j][i]))
end

@inline function Base.setindex!(a::SkewHermitianArray, v, i::Int, j::Int)
  a.data[max(i, j)][min(i, j)] = i >= j ? v : -adjoint(v)
  return a
end

function Base.resize!(a::SkewHermitianArray{T}, t::Int) where T
  n = length(a.data)
  resize!(a.data, t)
  for i in n+1:t
    a.data[i] = Vector{T}(undef, i)
  end
  return a
end
