"""Weights of the Lagrange interpolant on `[a,b]`, with sample locations `ts`."""
function integration_weights(ts, a, b)
  h = b - a
  iszero(h) && return zero.(ts)
  # Endpoint scaling keeps coordinates bounded even on a very short interval.
  s = maximum(t -> abs(t - b), ts; init=abs(h))
  x = (ts .- b) ./ s
  return h .* (Vandermonde(x)' \ [(-h / s)^(j - 1) / j for j in eachindex(ts)])
end

function initialize_weights(ts::Vector{T}, k=1, quadrature=:smooth) where T
  ws = [zeros(T, 1), ]
  for i in 2:length(ts)
    push!(ws, update_weights(last(ws), view(ts, 1:i), k, quadrature))
  end
  return ws
end

function piecewise_panel(ts, k=2)
  n = length(ts)
  h = ts[n] - ts[n - 1]
  z = zero(h)
  iszero(k) && return n - 1, (z, z, h), (z, z, z)
  l = k == 1 ? nothing : findlast(t -> ts[n - 1] - t >= h, view(ts, 1:(n - 2)))
  isnothing(l) && return n - 1, (z, h / 2, h / 2), (z, z, z)
  r = h / (ts[n - 1] - ts[l])
  η = h * r / 6
  ξ = η / (1 + r)
  return l, (-r * ξ, h / 2 + η, h / 2 - ξ), (r * ξ, -η, ξ)
end

function piecewise_weights!(weights, ts, base)
  n = length(base)
  while length(weights) < n
    push!(weights, similar(base, n))
  end
  resize!(weights, n)
  for w in weights
    resize!(w, n)
    copyto!(w, base)
  end
  # A stencil crossing ts[j] is replaced by the branch trapezoid.
  for i in 2:n
    l, _, δ = piecewise_panel(view(ts, 1:i))
    for j in (l + 1):(i - 1)
      weights[j][l] += δ[1]
      weights[j][i - 1] += δ[2]
      weights[j][i] += δ[3]
    end
  end
  return weights
end

function update_weights(ws, ts, k, quadrature=:smooth)
  if quadrature == :split
    length(ts) <= k + 1 && return bounded_integration_weights(ts, first(ts), last(ts))
    result = [ws; zero(eltype(ws))]
    r = max(1, length(ts) - k):length(ts)
    result[r] .+= bounded_integration_weights(view(ts, r), ts[end-1], ts[end]; panel=true)
    return result
  end
  if quadrature == :smooth && length(ts) <= k + 1
    return reverse!(integration_weights(view(ts, length(ts):-1:1), first(ts), last(ts)))
  end
  ws = [ws; zero(eltype(ws))]
  if quadrature == :piecewise
    l, q, _ = piecewise_panel(ts, k)
    ws[l] += q[1]
    ws[end - 1] += q[2]
    ws[end] += q[3]
    return ws
  end
  l = length(ts)
  r = l:-1:max(1, l - k)
  @views ws[r] .+= integration_weights(ts[r], ts[l-1], ts[l])
  return ws
end

"""Integrate on a stencil whose absolute weight sum is at most 256 times the interval length."""
function bounded_integration_weights(ts, a, b; panel=false)
  h = b - a
  iszero(h) && return zero.(ts)
  q = integration_weights(ts, a, b)
  (length(ts) <= 2 || all(isfinite, q) && sum(abs, q) <= 256abs(h)) && return q
  ids = collect(eachindex(ts))
  while true
    # Retain interval endpoints for a whole interval; retain both panel
    # endpoints when all earlier samples are extrapolation nodes.
    candidates = panel ? (1:(length(ids) - 2)) : (2:(length(ids) - 1))
    localdist(i) = min(
      i > 1 ? abs(ts[ids[i]] - ts[ids[i-1]]) : abs(ts[ids[2]] - ts[ids[1]]),
      i < length(ids) ? abs(ts[ids[i+1]] - ts[ids[i]]) : abs(ts[ids[end]] - ts[ids[end-1]]))
    deleteat!(ids, argmin(localdist, candidates))
    q = integration_weights(view(ts, ids), a, b)
    if length(ids) <= 2 || all(isfinite, q) && sum(abs, q) <= 256abs(h)
      result = zeros(eltype(q), length(ts))
      result[ids] = q
      return result
    end
  end
end

# Local correction to the cumulative unsplit quadrature.
struct SplitWeights{T} <: AbstractVector{T}
  base::Vector{T}
  correction::Vector{T}
  offset::Int
end
Base.size(w::SplitWeights) = size(w.base)
Base.IndexStyle(::Type{<:SplitWeights}) = IndexLinear()
@inline function Base.getindex(w::SplitWeights, i::Int)
  @boundscheck checkbounds(w.base, i)
  j = i - w.offset
  @inbounds return w.base[i] + (1 <= j <= length(w.correction) ? w.correction[j] : zero(eltype(w)))
end

function split_corrections!(corrections, times, weights, k)
  n = length(times)
  old = length(corrections)
  while length(corrections) < n
    push!(corrections, eltype(times)[])
  end
  resize!(corrections, n)
  # Mature corrections are independent of subsequent panels. Include n-k
  # when retrying the same endpoint: that correction may still be provisional.
  for j in max(2, min(old + 1, n - k)):(n - 1)
    m = min(n, j + k)
    l = max(1, j - k)
    d = corrections[j]
    resize!(d, m - l + 1)
    for i in l:m
      d[i-l+1] = (i <= j ? weights[j][i] : zero(eltype(times))) - weights[m][i]
    end
    q = bounded_integration_weights(view(times, j:m), times[j], times[m])
    for i in j:m
      d[i-l+1] += q[i-j+1]
    end
  end
  empty!(corrections[n])
  return corrections
end
