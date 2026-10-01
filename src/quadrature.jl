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
