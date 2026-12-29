# Linear combinations `u[t1, 1:size(C, 2)] = u[t1, active] * C` of the time columns, which all obey the same linear
# equation. They remain valid until the kernel remembers earlier times or the parameters change
mutable struct ColumnCache{C}
  active::Vector{Int}
  C::Matrix{C}
  checked::Vector{Int}
  window::Int           # Number of times that determine the combinations
end

function ColumnCache(u, window)
  Ts = map(((; z),) -> eltype(z), u)
  T = promote_type(Float64, map(real, Ts)...)
  return ColumnCache(Int[], zeros(all(T -> T <: Complex, Ts) ? complex(T) : T, 0, 0), Int[], window)
end

integrated((; t_next, m, cols)) = m > 0 ? [cols.active; (size(cols.C, 2) + 1):length(t_next)] : Int[]

function combine!(x, cache)
  (; active, C) = cache.cols
  iszero(size(C, 2)) && return x
  X = columns(x, cache)
  X[:, axes(C, 2)] = X[:, active] * C
  return x
end

# Evaluates the rhs and compares it with the combinations in some of the columns
function check!(cache, f2t!, sc)
  (; t_next, dt) = cache
  (; active, C, checked, window) = cache.cols

  iszero(size(C, 2)) && return f2t!(t_next, integrated(cache)), zero(eltype(sc))

  # They take turns to cost at most as much as the integrated columns
  turns = max(cld(length(checked), length(active) + window), 1)
  t2s = checked[(1 + length(t_next) % turns):turns:end]
  f = f2t!(t_next, [integrated(cache); t2s])

  Δf, SC = columns(f, cache)[:, t2s], columns(sc, cache)
  Δf -= columns(combine!(f, cache), cache)[:, t2s]
  return f, norm(dt * Δf, SC[:, t2s] + SC[:, active] * abs.(C[:, t2s]))
end

function retire!(cache, u, kmax, atol, rtol, retire)
  (; cols, t_next) = cache
  (; active, C, window) = cols
  t1, n = length(t_next), length(active)
  (iszero(retire) || iszero(cache.m) || t1 % (kmax + 1) != 0) && return
  t2s = integrated(cache)[1:(end - window)]
  length(t2s) <= n && return

  # Scale the components and the columns such that the tolerance is one
  X = stack(t2 -> stack(t -> components(u, t, t2), (t1 - window + 1):t1), t2s)
  sc = nextfloat.(retire .* (atol .+ rtol .* maximum(abs, X; dims=2)))
  sc_u = maximum(sc; dims=3)
  sc_t = max.(eps(), vec(minimum(sc ./ sc_u; dims=1)))
  X = reshape(X ./ sc_u, :, length(t2s))
  if eltype(C) <: Real && eltype(X) <: Complex
    X = [real(X); imag(X)]
  end

  (; R, p) = qr(X ./ sc_t', ColumnNorm())
  r = count(>(1), abs.(diag(R)))
  i = sort(p[1:r])
  X = R[1:r, invperm(p)] .* sc_t'
  W = X[:, i] \ X
  cols.active, cols.C = t2s[i], [W[:, 1:n] * C W[:, (n + 1):end]]

  # Check every (kmax+1)-th column and the least accurate combination
  stored = [cols.checked; t2s[p[end:-1:(r + 1)]]]
  cols.checked = filter(t2 -> t2 % (kmax + 1) == 1, stored) ∪ last(stored, 1)
  released = setdiff(stored, cols.checked)
  foreach(((; u),) -> retire!(u, t1, released, cols.active, cols.C[:, released]), u)

  # A long window costs more columns, a short one fails more often. At this rate, both cost the same
  cols.window -= window^2 ÷ 2t1
  return
end

# Integrates all columns again, with a longer window
function reactivate!((; cols, t_prev), u)
  foreach(((; u),) -> reactivate!(u, length(t_prev)), u)
  cols.active, cols.C, cols.checked, cols.window = [], similar(cols.C, 0, 0), [], 2cols.window
end

retire!(::AbstractGreenFunction, t1, t2s, active, C) = nothing
reactivate!(::AbstractGreenFunction, t1) = nothing

"""
    CompressedGreenFunction(G::GreenFunction)

A 2-point function that only stores the time columns which are integrated by
`kbsolve!(...; retire)`. `GreenFunction(G)` recovers the full 2-point function.

# Notes
Only indexing with both times is supported, i.e., `G[t1,t2]` and `G[1:t1,t2]`, and only
`G[t1,t2] = v` changes elements. After columns are retired, those before the last time cannot be
changed and are slower to access.
"""
mutable struct CompressedGreenFunction{T,N,U<:AbstractSymmetry,V<:GreenFunction{<:Any,<:Any,<:Any,OnePoint}} <: AbstractGreenFunction{T,N}
  data::Vector{V}   # The columns `G[1:t1,t2]` or, if retired at the time `t1`, `G[t2:t1,t2]`
  retired::BitSet
  combinations::Vector{Tuple{Int,Vector{Int},Vector{Int},Matrix}}   # `G[t,t2s] = G[t,active] * C` for t > t1
  row::V            # The retired columns at the last time
end

function CompressedGreenFunction(G::GreenFunction{T,N,A,U}) where {T,N,A<:Array,U}
  data = [GreenFunction(G[:, t2], OnePoint) for t2 in axes(G, N)]
  return CompressedGreenFunction{T,N,U,eltype(data)}(data, BitSet(), [], GreenFunction(G[1:0, 1], OnePoint))
end

function GreenFunction(G::CompressedGreenFunction{T,N,U}) where {T,N,U}
  G′ = GreenFunction(Array{T}(undef, size(G)), U)
  foreach(t1 -> G′[t1, 1:t1] = row(G, t1), axes(G, N))
  return G′
end

Base.size(G::CompressedGreenFunction) = (Base.front(size(G.row))..., length(G.data), length(G.data))

index(G, t1, t2) = t2 in G.retired ? t1 - t2 + 1 : t1
isstored(G, t1, t2) = index(G, t1, t2) in last(axes(G.data[t2]))

@views function Base.view(G::CompressedGreenFunction{T,N,U}, t1::Int, t2::Int) where {T,N,U}
  if isstored(G, t1, t2)
    return data(G.data[t2][index(G, t1, t2)])
  elseif t1 >= t2
    return data((t1 == last(size(G.row)) ? G.row : row(G, t1))[t2])
  else
    u = symmetry(U)(G[t2, t1])
    return N == 2 ? convert(T, u) : N == 3 ? vec(u) : u # The adjoint of a vector is a row
  end
end

function Base.view(G::CompressedGreenFunction{T,N}, t1s::UnitRange{Int}, t2::Int) where {T,N}
  if t2 in G.retired
    return N == 2 ? map(t1 -> G[t1, t2], t1s) : stack(t1 -> G[t1, t2], t1s)
  end
  return data(view(G.data[t2], t1s))
end

Base.maybeview(G::CompressedGreenFunction, t1::Int, t2::Int) = view(G, t1, t2)
Base.dotview(::CompressedGreenFunction, I...) = error("Only `G[t1,t2] = v` changes the symmetric part")
Base.getindex(G::CompressedGreenFunction, t1s::UnitRange{Int}, t2::Int) = Array(view(G, t1s, t2))
function Base.getindex(G::CompressedGreenFunction, I::Vararg{Int,N1}) where {N1}
  (I..., t1, t2) = indices(G, I)
  return isempty(I) ? view(G, t1, t2) : view(G, t1, t2)[I...]
end

function Base.setindex!(G::CompressedGreenFunction{T,N,U}, v, t1::Int, t2::Int) where {T,N,U}
  if max(t1, t2) < last(size(G.row))
    error("Only the last time can be changed after columns are retired")
  end
  if U == Retarded && t1 < t2
    v, t1, t2 = G[t2, t1], t2, t1 # Stays zero
  end
  store!(G, v, t1, t2)
  if t1 != t2
    store!(G, symmetry(U)(v), t2, t1)
  end
  return G
end

function store!(G::CompressedGreenFunction, v, t1, t2)
  if isstored(G, t1, t2)
    G.data[t2][index(G, t1, t2)] = v
  elseif t2 in G.retired
    resize!(G.row, t1)[t2] = v
  else
    resize!(G.data[t2], length(G.data))[t1] = v
  end
end

function Base.resize!(G::CompressedGreenFunction, t::Int)
  if t < last(size(G.row))
    G.row = row(G, t)
  end
  append!(G.data, [resize!(copy(G.row), 0) for _ in (length(G.data) + 1):t])
  resize!(G.data, t)
  foreach(u -> last(size(u)) > t && resize!(u, t), G.data)
  return G
end

function retire!(G::CompressedGreenFunction, t1, t2s, active, C)
  foreach(t2 -> G.data[t2] = GreenFunction(G.data[t2][t2:t1], OnePoint), t2s)
  union!(G.retired, t2s)
  push!(G.combinations, (t1, t2s, active, C))
  resize!(G.row, t1)
end

function reactivate!(G::CompressedGreenFunction, t1)
  l = length(G.data)
  if !isempty(G.retired)
    G.data = CompressedGreenFunction(GreenFunction(resize!(G, t1))).data
    empty!(G.retired)
    empty!(G.combinations)
    resize!(G.row, 0)
  end
  resize!(G, l)
end

# The elements `G[t1,1:t1]`. Columns are combinations of those that are retired later
function row(G::CompressedGreenFunction, t1)
  u = resize!(copy(G.row), t1)
  for t2 in 1:t1
    if isstored(G, t1, t2)
      u[t2] = view(G, t1, t2)
    end
  end
  if t1 < last(size(G.row))
    U = reshape(u.data, :, t1)
    for (t, t2s, active, C) in Iterators.reverse(G.combinations)
      if t1 > t
        U[:, t2s] = U[:, active] * C
      end
    end
  end
  return u
end
