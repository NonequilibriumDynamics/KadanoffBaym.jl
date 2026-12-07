abstract type AbstractSymmetry end
abstract type AbstractGreenFunction{T,N} <: AbstractArray{T,N} end

"""
    KadanoffBaym.ElementwiseSymmetry <: KadanoffBaym.AbstractSymmetry

Opt a two-time field into writes such as `G[a, b, t, s] = x`. Define both
`KadanoffBaym.symmetry(::Type{S})` and [`KadanoffBaym.mirror_indices`](@ref)
for the new type `S`. The function returned by `symmetry(S)` must transform
both a whole time block and one stored element. The two rules must agree.

For example, a causal response written **only for `t ≥ s`** can use

```julia
struct Response <: KadanoffBaym.ElementwiseSymmetry end
KadanoffBaym.symmetry(::Type{Response}) = zero
KadanoffBaym.mirror_indices(::Type{Response}, I::Tuple) = I
```

This rule zeros the opposite time triangle on each off-diagonal write.
Whole-field updates such as `R .*= 2` use the lower time triangle. For
individual writes and views, keep `t ≥ s`. Even writing zero at `t < s`
would erase the corresponding response at `(s, t)`.
"""
abstract type ElementwiseSymmetry <: AbstractSymmetry end

"""
    Symmetrical

Exchange the time arguments and transpose the stored value:

``G(t,t') = G(t',t)^\\top``

For scalars this only exchanges the times; for matrices it also exchanges the
internal indices, ``G_{ab}(t,t') = G_{ba}(t',t)``.
"""
struct Symmetrical <: ElementwiseSymmetry end

"""
    SkewHermitian

Exchange the time arguments and take the negative adjoint of the stored value:

``G(t,t') = -G(t',t)^\\dagger``

For scalars the adjoint is complex conjugation; for matrices,
``G_{ab}(t,t') = -\\overline{G_{ba}(t',t)}``.
"""
struct SkewHermitian <: ElementwiseSymmetry end

"""
    OnePoint

A single-time field, with time on the last axis and no time-exchange symmetry.
"""
struct OnePoint <: AbstractSymmetry end

@inline symmetry(::Type{<:AbstractSymmetry}) = error("Not defined")
@inline symmetry(::Type{Symmetrical}) = transpose
@inline symmetry(::Type{SkewHermitian}) = (-) ∘ adjoint

"""
    KadanoffBaym.mirror_indices(::Type{S}, I::Tuple)

Return the internal indices of the partner of `G[I..., t, s]`. The result
must be a tuple of the same number of `Int` indices. The setter exchanges
the two times. There is no default mapping for custom symmetries.

`Symmetrical` and `SkewHermitian` exchange the two matrix indices and leave
the single index of a vector unchanged. For scalar or block elements in
a two-dimensional array the tuple is empty.
"""
function mirror_indices end
@inline mirror_indices(::Type{<:Union{Symmetrical,SkewHermitian}}, I::Union{Tuple{},Tuple{Int},Tuple{Int,Int}}) = reverse(I)

"""
    GreenFunction(g::AbstractArray, s::Type{<:AbstractSymmetry})

A two-time field with time on the last two axes of `g`. `Symmetrical` uses
transpose under time exchange; `SkewHermitian` uses negative adjoint. These
act on the whole value, including internal matrix indices. The two time axes
must have equal lengths. `OnePoint` instead has a single time axis, the last axis.

Missing leading indices are treated as colons: for a four-dimensional array,
`G[i,j] == g[:,:,i,j]`. Assign two-time fields by time coordinates, `G[i,j] = v`.
Off-diagonal assignment also stores the converted value at `(j,i)` with the
declared symmetry.

`Symmetrical`, `SkewHermitian` and custom [`KadanoffBaym.ElementwiseSymmetry`](@ref)
types also accept full element indices. For example, `G[a,b,t,s] = x` with
`Symmetrical` also writes `G[b,a,s,t]`, even at equal times if `a != b`.
An element that maps to itself is stored once. Range assignments such as
`G[:,:,t,1:t] .= blocks` write individual elements. When assigning both
members of a mirrored pair, supply mutually consistent values.

`G .* 2` returns an ordinary array and leaves `G` unchanged. Whole-field
broadcasts such as `G .*= 2` evaluate aliased inputs into temporary storage
and write the lower time triangle, with the exchange rule supplying the
upper triangle. For dense four-dimensional storage, `G[t,s] .*= 2` updates
the same block as `G[:,:,t,s] .*= 2`. Use an operation that preserves the
declared symmetry.

`end` follows the underlying axes, so the last time block is `G[n,n]` with
`n = lastindex(G, ndims(G))`.

`g` may be a dense array, a view, or a matrix of matrix blocks (including sparse
blocks). Dense `Array` storage supports `resize!`. Both time triangles are
stored, and `G.data === g`: construction does not copy or project the input.
For two-time fields, supply compatible time axes and values satisfying the
symmetry, including diagonal values with `v == symmetry(s)(v)`. Whole-block
diagonal assignment does not enforce this. Mutating `.data` or a returned
mutable block bypasses symmetry updates.

The built-in exchange rules support scalars, vectors and square matrices.
Other value shapes require a shape-preserving involution (applying it twice
returns the original value). For example:
```julia
struct MySymmetry <: KadanoffBaym.AbstractSymmetry end
KadanoffBaym.symmetry(::Type{MySymmetry}) = conj
```

`imag(G)` is `Symmetrical` when `G` is `SkewHermitian`. Real scalar scaling
preserves skew-Hermitian symmetry; scaling or division by a scalar whose type
is not `Real` returns an ordinary array, even if its imaginary part is zero.
Arithmetic for custom symmetries follows Base array behavior. Whole-container
`transpose` and `adjoint` likewise return ordinary Base views where defined
(vectors and matrices); use `adjoint(G[i,j])` to transform a value block.

# Example
```julia
G = GreenFunction(zeros(ComplexF64, 2, 2, 3, 3), SkewHermitian)
G[2,1] = [im 1; 2 3im]
G[1,2] == -adjoint(G[2,1])
```
"""
mutable struct GreenFunction{T,N,A,U<:AbstractSymmetry} <: AbstractGreenFunction{T,N}
  data::A
end

function GreenFunction(G::AbstractArray, U::Type{<:AbstractSymmetry})
  if U <: Union{Symmetrical,SkewHermitian}
    @assert ==(last2(size(G)...)...) "Time dimension ($(last2(size(G)...))) must be a square"
  end
  return GreenFunction{eltype(G),ndims(G),typeof(G),U}(G)
end

@inline Base.size(G::GreenFunction, I...) = size(G.data, I...)
@inline Base.axes(G::GreenFunction, I...) = axes(G.data, I...)

Base.copy(G::GreenFunction{T,N,A,U}) where {T,N,A,U} = GreenFunction(copy(G.data), U)

@inline Base.getindex(::GreenFunction{T,N,A,U}, I) where {T,N,A,U} = error("Single indexing not allowed")
Base.@propagate_inbounds Base.getindex(G::GreenFunction{T,N}, I::CartesianIndex{N}) where {T,N} = G.data[I]
Base.@propagate_inbounds Base.getindex(G::GreenFunction{T,N,A,U}, I::Vararg{Any,N1}) where {T,N,A,U,N1} = G.data[ntuple(i -> Colon(), N-N1)..., I...]

# A dotted assignment to a time block needs a view. A normal read with
# omitted leading indices returns a copy of that block.
Base.@propagate_inbounds function Base.dotview(G::GreenFunction{T,N,A,U}, I::Vararg{Int,M}) where {T,N,A,U<:Union{ElementwiseSymmetry,OnePoint},M}
  if (U === OnePoint ? 1 : 2) <= M < N
    return view(G, ntuple(_ -> Colon(), Val(N - M))..., I...)
  end
  return getindex(G, I...)
end

Base.@propagate_inbounds function Base.setindex!(G::GreenFunction{T,N,A,U}, v, I::Vararg{Int,N}) where {T,N,A,U<:ElementwiseSymmetry}
  if U <: Union{Symmetrical,SkewHermitian} && N == 4
    axes(G, 1) == axes(G, 2) || throw(DimensionMismatch("time-exchanged blocks must have transposed axes"))
  end
  t, t′ = last2(I...)
  internal = front2(I...)
  partner = mirror_indices(U, internal)::typeof(internal)
  J = (partner..., t′, t)
  # Base may elide the source bounds check during broadcast. The user-defined
  # partner still needs its own check before either location is changed.
  J == I || checkbounds(G.data, J...)
  G.data[I...] = Base.unalias(G.data, v)
  if J != I
    @inbounds G.data[J...] = symmetry(U)(G.data[I...])
  end
  return G
end

const _ElementwiseGF = GreenFunction{T,N,A,U} where {T,N,A,U<:ElementwiseSymmetry}
const _MirroredView = SubArray{<:Any,<:Any,<:_ElementwiseGF}
Base.dataids(G::_ElementwiseGF) = Base.dataids(G.data)
Base.unaliascopy(G::_ElementwiseGF) = typeof(G)(Base.unaliascopy(G.data))

# A write can change a later input to G .*= 2 or a source in the opposite
# time triangle. Evaluate an aliased broadcast before writing any mirrors.
_aliases_field(G, x) = Base.mightalias(G, x)
_aliases_field(G, bc::Base.Broadcast.Broadcasted) = any(x -> _aliases_field(G, x), bc.args)
function Base.copyto!(G::_ElementwiseGF, bc::Base.Broadcast.Broadcasted{Nothing})
  axes(G) == axes(bc) || throw(DimensionMismatch("broadcast axes must match the GreenFunction"))
  src = _aliases_field(G, bc) ? copyto!(similar(G), bc) : bc
  # A second write from the upper triangle would erase a causal response.
  for I in CartesianIndices(G)
    t, s = last2(Tuple(I)...)
    t >= s && (G[I] = src[I])
  end
  return G
end

function Base.copyto!(dest::_MirroredView, bc::Base.Broadcast.Broadcasted{Nothing})
  if _aliases_field(parent(dest), bc)
    return copyto!(dest, copyto!(similar(dest), bc))
  end
  return invoke(copyto!, Tuple{AbstractArray,Base.Broadcast.Broadcasted{Nothing}}, dest, bc)
end

Base.@propagate_inbounds function Base.setindex!(G::GreenFunction{T,N,A,U}, v, i1::Int, i2::Int) where {T,N,A,U}
  v = Base.unalias(G.data, v)
  G.data[ntuple(i -> Colon(), Val(N - 2))..., i1, i2] = v

  if i1 != i2
    @views G.data[ntuple(i -> Colon(), Val(N - 2))..., i2, i1] = symmetry(U)(G.data[ntuple(i -> Colon(), Val(N - 2))..., i1, i2])
  end
end

Base.@propagate_inbounds function Base.setindex!(G::GreenFunction{T,4,A,U}, v::AbstractMatrix, i1::Int, i2::Int) where {T<:Number,A,U<:Union{Symmetrical,SkewHermitian}}
  v = Base.unalias(G.data, v)
  Base.setindex_shape_check(v, size(G.data, 1), size(G.data, 2))
  stored = @view G.data[:, :, i1, i2]
  copyto!(stored, v)
  if i1 != i2
    mirror = @view G.data[:, :, i2, i1]
    axes(mirror) == reverse(axes(stored)) || throw(DimensionMismatch("time-exchanged blocks must have transposed axes"))
    @inbounds for a in axes(stored, 1), b in axes(stored, 2)
      mirror[b, a] = symmetry(U)(stored[a, b])
    end
  end
end

Base.@propagate_inbounds Base.getindex(G::GreenFunction{T,N,A,OnePoint}, I::Vararg{Any,N1}) where {T,N,A,N1} = G.data[ntuple(i -> Colon(), N-N1)..., I...]
Base.@propagate_inbounds Base.getindex(G::GreenFunction{T,N,A,OnePoint}, I::CartesianIndex{N}) where {T,N,A} = G.data[I]

Base.@propagate_inbounds function Base.setindex!(G::GreenFunction{T,N,A,OnePoint}, v, I::CartesianIndex{N}) where {T,N,A}
  G.data[I] = v
  return G
end

Base.@propagate_inbounds function Base.setindex!(G::GreenFunction{T,N,A,OnePoint}, v, I::Vararg{Any,N1}) where {T,N,A,N1}
  G.data[ntuple(i -> Colon(), N-N1)..., I...] = v
end

# Resolves the ambiguity between the two methods above for `g[i, t] = v` on a
# OnePoint function: the last index is the time, and no symmetry is applied
Base.@propagate_inbounds function Base.setindex!(G::GreenFunction{T,N,A,OnePoint}, v, i1::Int, i2::Int) where {T,N,A}
  G.data[ntuple(i -> Colon(), Val(N - 2))..., i1, i2] = v
end

for f in (:-, :conj, :real, :imag, :zero)
  @eval Base.$f(G::GreenFunction{T,N,A,U}) where {T,N,A,U<:Union{Symmetrical,SkewHermitian,OnePoint}} = GreenFunction(Base.$f(G.data), U)
end

for f in (:/, :\, :*)
  if f != :/
    @eval Base.$f(a::Number, G::GreenFunction{T,N,A,U}) where {T,N,A,U<:Union{Symmetrical,SkewHermitian,OnePoint}} = GreenFunction(Base.$f(a, G.data), U)
  end
  if f != :\
    @eval Base.$f(G::GreenFunction{T,N,A,U}, b::Number) where {T,N,A,U<:Union{Symmetrical,SkewHermitian,OnePoint}} = GreenFunction(Base.$f(G.data, b), U)
  end
end

Base.imag(G::GreenFunction{T,N,A,SkewHermitian}) where {T,N,A} = GreenFunction(imag(G.data), Symmetrical)

for f in (:*, :\)
  @eval Base.$f(a::Number, G::GreenFunction{T,N,A,SkewHermitian}) where {T,N,A} = Base.$f(a, G.data)
  @eval Base.$f(a::Real, G::GreenFunction{T,N,A,SkewHermitian}) where {T,N,A} = GreenFunction(Base.$f(a, G.data), SkewHermitian)
end
for f in (:*, :/)
  @eval Base.$f(G::GreenFunction{T,N,A,SkewHermitian}, a::Number) where {T,N,A} = Base.$f(G.data, a)
  @eval Base.$f(G::GreenFunction{T,N,A,SkewHermitian}, a::Real) where {T,N,A} = GreenFunction(Base.$f(G.data, a), SkewHermitian)
end

Base.show(io::IO, x::GreenFunction) = show(io, x.data)

function Base.resize!(G::GreenFunction, t::Int)
  last2(size(G)...) == (t, t) && return G
  G.data = _resize!(G.data, t)
  return G
end

function _resize!(a::Array{T,N}, t::Int) where {T,N}
  a′ = Array{T,N}(undef, front2(size(a)...)..., t, t)

  k = min(last(size(a)), t)
  @views a′[ntuple(i -> Colon(), N-2)..., 1:k, 1:k] .= a[ntuple(i -> Colon(), N-2)..., 1:k, 1:k]

  return a′
end

function Base.resize!(g::GreenFunction{T,N,A,OnePoint}, t::Int) where {T,N,A}
  last(size(g)) == t && return g
  a′ = Array{T,N}(undef, Base.front(size(g))..., t)

  k = min(last(size(g)), t)
  @views a′[ntuple(i -> Colon(), N-1)..., 1:k] .= g.data[ntuple(i -> Colon(), N-1)..., 1:k]

  g.data = a′
  return g
end

"""
    SkewHermitianArray

Store one triangle of a resizable skew-Hermitian time matrix. Its elements are
scalar or matrix values: `size(G) == (nt, nt)`, while `size(G[i,j])` describes
the internal value shape. Diagonal values must be skew-Hermitian.
"""
struct SkewHermitianArray{T} <: AbstractGreenFunction{T,2}
  data::Vector{Vector{T}}

  function SkewHermitianArray(a::T) where {T<:Union{Number,AbstractArray}}
    return new{T}([[a]])
  end
end

@inline Base.size(a::SkewHermitianArray) = (length(a.data), length(a.data))

@inline function Base.getindex(a::SkewHermitianArray{T}, i::Int, j::Int) where {T}
  return (i >= j) ? a.data[i - j + 1][j] : convert(T, .-adjoint(a.data[j - i + 1][i]))
end

@inline function Base.setindex!(a::SkewHermitianArray, v, i::Int, j::Int)
  if i >= j
    a.data[i - j + 1][j] = v
  else
    a.data[j - i + 1][i] = -adjoint(v)
  end
end

Base.resize!(A::SkewHermitianArray, t::Int) = (_resize!(A, t); A)

function _resize!(a::SkewHermitianArray{T}, t::Int) where {T}
  l = length(a.data)
  l == t && return

  resize!(a.data, t)

  for k in 1:min(l, t)
    resize!(a.data[k], t - k + 1)
  end
  for k in (min(l, t) + 1):t
    a.data[k] = Array{T}(undef, t - k + 1)
  end
end
