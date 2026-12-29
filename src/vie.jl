# Time-grid with the weights of the Volterra integrals
struct TimeGrid{T} <: AbstractVector{T}
  t::Vector{T}
  w::Vector{Vector{T}}                      # `w[i]` integrates from `t[1]` to `t[i]`
  w_ret::Vector{Vector{Tuple{Int,Int,T}}}   # Corrections `(i, j, w)` for the integral from `t[j]`
  k::Int                                    # Order of the last interpolant
  l0::Int                                   # and its first possible point
end

function TimeGrid(t::AbstractVector{T}, k) where {T}
  ts = TimeGrid([t[1]], [zeros(T, 1)], [Tuple{Int,Int,T}[]], Int(k), 1)
  return foldl((ts, t) -> extend(ts, t, k), t[2:end]; init=ts)
end

TimeGrid(ts::TimeGrid, k) = ts # Keeps its weights
TimeGrid{T}(ts::TimeGrid) where {T} = TimeGrid{T}(ts.t, ts.w, ts.w_ret, ts.k, ts.l0)

@inline Base.size(ts::TimeGrid) = size(ts.t)
Base.@propagate_inbounds Base.getindex(ts::TimeGrid, i::Int) = ts.t[i]

# Adds a time. The interpolant of order `k` only uses the points from `l0` on
function extend(ts::TimeGrid, t, k, l0=ts.l0)
  (; w, w_ret) = ts
  l = length(ts)
  t = [ts.t; t]
  Δw = weight_change(integration_weights, t, l0, k, ts.k)

  # Freeze a column once earlier weights stop changing and the old stencil
  # supports degree k. A restart closes the previous segment at l0.
  j_max = something(findfirst(!iszero, @view Δw[1:l]), l)
  w_ret = first(w_ret, j_max)
  for j in (length(w_ret) + 1):j_max
    j > l0 && length(spaced(ts.t, l, k, ts[j], l0)) <= k && break
    push!(w_ret, [retarded_weights(ts, j); [(i, j, -w[l][i]) for i in j:l]])
  end
  return TimeGrid(t, [w; [[w[l]; 0] + Δw]], w_ret, k, l0)
end

# Change of the weights in the last time-step: From `t0` on, the last interpolant replaces the previous one
function weight_change(integral, ts, l0, k, k′=k)
  l = length(ts)
  r, t0 = stencil(ts, l, k, l0)
  r′, _ = stencil(ts, l - 1, k′, l0)
  Δw = zero(ts)
  Δw[r] += integral(stencil_nodes(ts, r), t0, ts[l])
  Δw[r′] -= integral(stencil_nodes(ts, r′), t0, ts[l - 1])
  return Δw
end

# The points of the interpolant at `ts[l]` and the time from which on it is used, close to its center
function stencil(ts, l, k, l0)
  t0 = l - l0 <= k ? ts[l0] : (ts[l - 1 - k ÷ 2] + ts[l - (k + 1) ÷ 2]) / 2
  return spaced(ts, l, k, t0, l0), t0
end

# The last `k + 1` points up to `ts[l]`, last one first. Points closer than 1/6 of the largest time-step amplify errors
function spaced(ts, l, k, t0, l0)
  dt = maximum(diff(ts[searchsortedlast(ts, t0):l]); init=zero(t0)) / 6
  r = [l]
  for i in (l - 1):-1:l0
    length(r) > k && break
    if ts[last(r)] - ts[i] >= dt
      push!(r, i)
    end
  end
  return r
end

# Evaluate the short stencils in at least double precision to limit cancellation.
stencil_nodes(ts, r) = ts[r]
stencil_nodes(ts::AbstractVector{<:Union{Float16, Float32}}, r) = Float64.(view(ts, r))

# In the Newton basis use (t - x[i]) / s. The powers of s cancel between
# the divided differences and their integrals, whatever the units of time.
stencil_scale(x) = length(x) == 1 ? one(eltype(x)) : first(x) - last(x)

function divided_differences(x)
  s = stencil_scale(x)
  # Appending x[q] adds one factor to each old weight and forms the new one.
  D = zeros(eltype(x), length(x), length(x))
  for q in eachindex(x)
    D[q, q] = one(s)
    for r in 1:(q - 1)
      z = s / (x[r] - x[q])
      D[r, q] = z * D[r, q - 1]
      D[q, q] *= -z
    end
  end
  return D
end

function g_coeffs(x, a, b)
  s = stencil_scale(x)
  a, b = oftype(s, a), oftype(s, b)
  # Moments of u^(q-1) on the interval, with u running from -1 to 1.
  # Multiply by (t - x[i]) / s = z + h*u, one factor at a time.
  g = [isodd(q) ? (b - a) / q : zero(s) for q in eachindex(x)]
  h = (b - a) / s / 2
  for i in 1:(length(x) - 1)
    z = (b - x[i]) / s - h
    for q in length(x):-1:(i + 1)
      g[q] = z * g[q - 1] + h * g[q]
    end
  end
  return g
end

integration_weights(x, a, b) = divided_differences(x) * g_coeffs(x, a, b)

# Integrates the absolute value of the last term in Newton's formula
function last_term_weights(x, a, b)
  t = [b; filter(t -> a < t < b, x); a]
  g = sum(i -> abs(last(g_coeffs(x, t[i], t[i - 1]))), 2:length(t))
  return divided_differences(x)[:, end] * g
end

# Weights in the column `s`, for which the `q`-th divided difference is interpolated from the columns `x[q:end]`
function triangle_weights(D, g, x, s)
  L = zero(D)
  for q in length(x):-1:1
    L[q, q] = prod((s - x[i]) / (x[q] - x[i]) for i in (q + 1):length(x); init=one(s))
    for r in (q + 1):length(x)
      L[q, r] = L[q + 1, r] * (s - x[q]) / (x[r] - x[q])
    end
  end
  return D * (g .* L)
end

# Weights `(i, j, w)` of the integral from `ts[j]` to the last time. Without centered points, they need a higher order
function retarded_weights((; t, k, l0), j)
  r = spaced(t, length(t), k + 1, t[j], l0)
  if last(r) > j
    r[end] = j
  end
  x = stencil_nodes(t, r)
  ws = triangle_weights(divided_differences(x), g_coeffs(x, t[j], t[end]), x, t[j])
  return [(r[a], r[b], eltype(t)(ws[a, b])) for b in eachindex(r) for a in 1:b if !iszero(ws[a, b])]
end

"""
    integrate(F, ts, 1:t1)
    integrate(F, ts, limits, t2)

Integrates ``∫ dτ F(τ)`` from the first time to `ts[t1]`. If the integrand has a cusp or a jump at a
second time ``t_2``, use the second form, which integrates ``∫ dτ F(τ,t_2)`` on each side of it.

# Parameters
  - `F(i)` or `F(i, j)`: The integrand at the *indices* of the times. Close to the diagonal, `F(i, j)`
    is also needed at `j < t2` for `i >= j`
  - `ts`: The time-grid of the right-hand sides in [`kbsolve!`](@ref)
  - `limits`: The *indices* `1:t1`, `1:t2` or `t2:t1`, with the last time `t1`
  - `t2`: The *index* of ``t_2``

# Example
``∫_{t0}^{t1} dτ Σ(t_1,τ) G(τ,t_2)`` is given by
```julia
integrate(i -> Σ[t1, i] * G[i, t2], ts, 1:t1)
```
or, if `G` has a cusp at the diagonal, by
```julia
integrate((i, j) -> Σ[t1, i] * G[i, j], ts, 1:t1, t2)
```
If it has a jump, add the integrals over `1:t2` and `t2:t1`, each with its own value at the
diagonal. For [`Retarded`](@ref) functions, only `t2:t1` is needed.
"""
function integrate(F, ts::TimeGrid, limits)
  @assert first(limits) == 1 "Only the limits 1:t1 and 1:t2 supported"
  w = ts.w[last(limits)]
  return sum(i -> w[i] * F(i), limits)
end

function integrate(F, ts::TimeGrid{T}, limits, t2) where {T}
  (; t, w, w_ret) = ts
  t1 = length(t)
  if limits == 1:t2
    return integrate(i -> F(i, t2), ts, 1:t2)
  elseif limits == t2:t1
    f((i, j, w)) = w * F(i, j)
    if t2 > length(w_ret)
      # Columns without enough points also need the previous ones
      return sum(f, retarded_weights(ts, t2); init=zero(T) * F(t2, t2))
    end
    return sum(f, w_ret[t2]; init=sum(i -> w[t1][i] * F(i, t2), t2:t1))
  end
  @assert limits == 1:t1 "Only the limits 1:t1, 1:t2 and t2:t1 supported"
  return integrate(F, ts, 1:t2, t2) + integrate(F, ts, t2:t1, t2)
end
