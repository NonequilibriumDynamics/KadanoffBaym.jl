abstract type AbstractSymmetry end
abstract type AbstractGreenFunction{T,N} <: AbstractArray{T,N} end

"""
    Symmetrical

Defined as

``G(t,t') = G(t',t)^\\top``
"""
struct Symmetrical <: AbstractSymmetry end

"""
    SkewHermitian

Defined as

``G(t,t') = -G(t',t)^\\dagger``
"""
struct SkewHermitian <: AbstractSymmetry end

"""
    Retarded

Defined as

``G(t,t') = 0`` for ``t < t'``

Because of the jump at ``t = t'``, integrals over ``t`` must start at ``t'``, see [`integrate`](@ref)
"""
struct Retarded <: AbstractSymmetry end

"""
    OnePoint

Defined as ``G(t)``
"""
struct OnePoint <: AbstractSymmetry end

@inline symmetry(::Type{<:AbstractSymmetry}) = error("Not defined")
@inline symmetry(::Type{Symmetrical}) = transpose
@inline symmetry(::Type{SkewHermitian}) = (-) ∘ adjoint
@inline symmetry(::Type{Retarded}) = zero

"""
    GreenFunction(g::AbstractArray, s::Type{<:AbstractSymmetry})

A container interface for `g` with array indexing respecting some symmetry rule `s`.
Because of that, `g` must be square in its last 2 dimensions, which can be resized 
with `resize!`.

The array `g` is not restricted to being contiguous. For example, `g` can have
`Matrix{T}`, `Array{T,4}`, `Matrix{SparseMatrixCSC{T}}`, etc as its type. The symmetry
transposes `g[:,:,i,j]` as a matrix. For independent components, e.g. momenta, use `g[k,i,j]`.

# Notes
The GreenFunction *does not* own `g`, which must already have the symmetry. Proper care must be
taken when using multiple GreenFunctions since using the same array will result in unexpected
behaviour
```julia-repl
julia> data = zeros(2,2)
julia> g1 = GreenFunction(data, Symmetrical)
julia> g2 = GreenFunction(data, Symmetrical)
julia> g1[1,1] = 3
julia> @show g2[1,1]
julia> g1.data === g2.data # they share the same data
```

Indexing with less indices than the dimension of `g` results in a 
"take-all-to-the-left" indexing
```julia-repl
julia> gf[i,j] == gf[:,:,...,:,i,j]
julia> gf[i,j,k] == gf[:,:,...,:,i,j,k]
```
In this case, `end` is *not* the last time. Use `n = last(size(gf))`

Every assignment also changes the symmetric part. Because of that, use broadcasts instead
of functions like `rmul!`, which would change the elements twice
```julia-repl
julia> gf[i,j] = a       # is equivalent to gf[..., i, j] = a[...]
julia> gf[k,l,i,j] = b   # also changes gf[l,k,j,i]
julia> gf .*= 2          # only uses the elements at i >= j
```

Custom symmetries can be implemented via multiple dispatch. They act on whole blocks `gf[i,j]`
at `i != j` and must be their own inverse
```julia-repl
julia> struct MySymmetry <: KadanoffBaym.AbstractSymmetry end
julia> @inline KadanoffBaym.symmetry(::Type{MySymmetry}) = conj
```

# Examples
`GreenFunction` simply takes some data `g` and embeds the symmetry `s` in its indexing
```julia-repl
julia> time_dim = 3
julia> spin_dim = 2
julia> data = zeros(spin_dim, spin_dim, time_dim, time_dim)
julia> gf = GreenFunction(data, Symmetrical)
julia> gf[2,1] = rand(spin_dim, spin_dim)
julia> @show gf[1,2]
julia> @show KadanoffBaym.symmetry(Symmetrical)(gf[2,1])
```
"""
mutable struct GreenFunction{T,N,A,U<:AbstractSymmetry} <: AbstractGreenFunction{T,N}
  data::A
end

function GreenFunction(G::AbstractArray, U::Type{<:AbstractSymmetry})
  if U != OnePoint
    @assert ndims(G) > 1 && allequal(last(axes(G), 2)) "Time dimension $(last(size(G), 2)) must be a square"
  end
  if U <: Union{Symmetrical,SkewHermitian}
    I = axes(G)[1:(end - 2)]
    @assert I == reverse(I) && length(I) <= 2 "Only numbers, vectors and square matrices supported"
  end
  return GreenFunction{eltype(G),ndims(G),typeof(G),U}(G)
end

@inline Base.size(G::GreenFunction) = size(G.data)
@inline Base.axes(G::GreenFunction) = axes(G.data)
Base.dataids(G::GreenFunction) = Base.dataids(G.data)
Base.copy(G::GreenFunction{T,N,A,U}) where {T,N,A,U} = GreenFunction(copy(G.data), U)

ntimes(::AbstractGreenFunction) = 2
ntimes(::GreenFunction{T,N,A,OnePoint}) where {T,N,A} = 1

# "Take-all-to-the-left" indexing
@inline function indices(G::AbstractGreenFunction{T,N}, I) where {T,N}
  N1 = length(Base.index_ndims(I...))
  if ntimes(G) == 2 && !(2 <= N1 <= N)
    error("Only indexing with 2 to $N indices allowed")
  end
  return to_indices(G, (ntuple(i -> Colon(), Val(max(N - N1, 0)))..., I...))
end

Base.@propagate_inbounds Base.getindex(G::GreenFunction, I...) = G.data[indices(G, I)...]

Base.@propagate_inbounds function Base.setindex!(G::GreenFunction, v, I...)
  J = indices(G, I)
  G.data[J...] = data(v)
  symmetrize!(G, J)
  return G
end

@inline function Base.view(G::GreenFunction, I...)
  J = indices(G, I)
  @boundscheck checkbounds(G.data, J...)
  return SubArray(G, J)
end

# `G[i, j] .= v` and `@views G[i, j]`
Base.@propagate_inbounds Base.dotview(G::GreenFunction, I...) = view(G, I...)
Base.@propagate_inbounds function Base.maybeview(G::GreenFunction{T,N}, I::Union{Number,Base.AbstractCartesianIndex}...) where {T,N}
  return length(Base.index_ndims(I...)) < N ? view(G, I...) : G[I...]
end

# Updates the symmetric part of `G.data[J...]`. If `J` has both parts, the elements at t1 > t2 are used. At t1 = t2,
# only elements outside of `K` are changed
symmetrize!(::GreenFunction{T,N,A,OnePoint}, J, K=J) where {T,N,A} = nothing
@inline function symmetrize!(G::GreenFunction{T,N,A,Retarded}, J, K=J) where {T,N,A}
  for (I..., t1, t2) in Iterators.product(J...)
    if t1 != t2
      G.data[I..., minmax(t1, t2)...] = zero(G.data[I..., t1, t2])
    end
  end
end

@inline function symmetrize!(G::GreenFunction{T,N,A,U}, J, K=J) where {T,N,A,U}
  if !(U <: Union{Symmetrical,SkewHermitian})
    J = K = (ntuple(i -> (Colon(),), Val(N - 2))..., J[N - 1], J[N]) # Custom symmetries can mix the elements
  end
  for (I..., t1, t2) in Iterators.product(J...)
    I′ = (reverse(I)..., t2, t1)
    if t1 > t2 || !all(map(in, I′, t1 < t2 ? J : K))
      G.data[I′...] = symmetry(U)(@views G.data[I..., t1, t2])
    end
  end
end

# Views also change the symmetric part. Everything else is done with the data
const GreenFunctionView{T,N} = SubArray{T,N,<:GreenFunction,<:Any,false}
const MaybeAdjoint{M} = Union{M,Adjoint{<:Any,<:M},Transpose{<:Any,<:M}}

data(x) = x
data(G::GreenFunction) = G.data
data(G::GreenFunctionView) = view(parent(G).data, parentindices(G)...)
data(G::Adjoint{<:Any,<:Union{GreenFunction,GreenFunctionView}}) = adjoint(data(parent(G)))
data(G::Transpose{<:Any,<:Union{GreenFunction,GreenFunctionView}}) = transpose(data(parent(G)))

# Blocks at equal times are ordinary matrices, so that loops change every element once
Base.@propagate_inbounds function Base.setindex!(G::GreenFunctionView{T,N}, v, I::Vararg{Int,N}) where {T,N}
  J = Base.reindex(parentindices(G), I)
  parent(G).data[J...] = v
  symmetrize!(parent(G), J, parentindices(G))
  return G
end

symmetrize!(G::GreenFunction) = symmetrize!(G, axes(G))
symmetrize!(G::GreenFunctionView) = symmetrize!(parent(G), parentindices(G))

Base.broadcastable(G::MaybeAdjoint{Union{GreenFunction,GreenFunctionView}}) = data(G)

function Base.copyto!(G::Union{GreenFunction,GreenFunctionView}, bc::Base.Broadcast.Broadcasted{Nothing})
  copyto!(data(G), bc)
  symmetrize!(G)
  return G
end

function Base.fill!(G::Union{GreenFunction,GreenFunctionView}, x)
  fill!(data(G), x)
  symmetrize!(G)
  return G
end

const GreenFunctionMatrix = Union{GreenFunction{<:Any,2},GreenFunctionView{<:Any,2}}
for (A, B) in ((:GreenFunctionMatrix, :AbstractMatrix), (:AbstractMatrix, :GreenFunctionMatrix), (:GreenFunctionMatrix, :GreenFunctionMatrix))
  @eval function LinearAlgebra.mul!(C::StridedMatrix, a::MaybeAdjoint{$A}, b::MaybeAdjoint{$B}, α::Number, β::Number)
    return mul!(C, data(a), data(b), α, β)
  end
end

function LinearAlgebra.mul!(c::StridedVector, a::MaybeAdjoint{GreenFunctionMatrix}, b::AbstractVector, α::Number, β::Number)
  return mul!(c, data(a), data(b), α, β)
end

function LinearAlgebra.mul!(C::GreenFunctionMatrix, a::AbstractMatrix, b::AbstractMatrix, α::Number, β::Number)
  mul!(data(C), data(a), data(b), α, β)
  symmetrize!(C)
  return C
end

# Arithmetic that preserves the symmetry
for (U, U_imag, S) in ((:Symmetrical, :Symmetrical, :Number), (:SkewHermitian, :Symmetrical, :Real), (:Retarded, :Retarded, :Number), (:OnePoint, :OnePoint, :Number))
  for (f, V) in ((:-, U), (:conj, U), (:real, U), (:zero, U), (:imag, U_imag))
    @eval Base.$f(G::GreenFunction{T,N,A,$U}) where {T,N,A} = GreenFunction($f(G.data), $V)
  end
  for f in (:*, :\)
    @eval Base.$f(a::$S, G::GreenFunction{T,N,A,$U}) where {T,N,A} = GreenFunction($f(a, G.data), $U)
  end
  for f in (:*, :/)
    @eval Base.$f(G::GreenFunction{T,N,A,$U}, b::$S) where {T,N,A} = GreenFunction($f(G.data, b), $U)
  end
end

function Base.resize!(G::GreenFunction{T,N}, t::Int) where {T,N}
  dims = ntuple(i -> i <= N - ntimes(G) ? size(G, i) : t, Val(N))
  if size(G) != dims
    data = similar(G.data, dims)
    for I in CartesianIndices(min.(size(G), dims))
      if isassigned(G.data, I)
        data[I] = G.data[I]
      end
    end
    G.data = data
  end
  return G
end
