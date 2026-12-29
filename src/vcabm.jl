# Variable-order Adams method for the vector `u = [G(t1,t1); v(t1); G(t1,1); …; G(t1,t1)]`: Section III.5
mutable struct VCABMCache{T,U,C}
  t_prev::TimeGrid{T}
  t_next::TimeGrid{T}

  u_prev::Vector{U}
  u_next::Vector{U}

  f_prev::Vector{Vector{U}}   # Last one first

  n::Int                      # Length of `[G(t1,t1); v(t1)]`
  m::Int                      # Length of a time column
  cols::ColumnCache{C}

  k::Int
  dt::T

  function VCABMCache(ts::TimeGrid{T}, u::Vector{U}, n, m, cols::ColumnCache{C}) where {T,U,C}
    return new{T,U,C}(ts, ts, [u; u[1:m]], u, [], n, m, cols, 1, zero(T))
  end
end

column(t2, (; n, m)) = (n + m * (t2 - 1) + 1):(n + m * t2)
columns(u, (; n, m)) = reshape(view(u, (n + 1):length(u)), m, :)

# Explicit Adams: Section III.5 Eq. (5.5)
function predict!(cache::VCABMCache)
  (; t_next, u_prev, f_prev, k) = cache
  cache.u_next = combine!(u_prev + adams(f_prev[1:k], t_next, length(t_next) - 1, cache), cache)
  return cache.u_next
end

# Implicit Adams: Section III.5 Eq (5.7)
function correct!(cache::VCABMCache, f2t!)
  (; t_next, u_prev, f_prev, k) = cache
  f = [[combine!(f2t!(t_next, integrated(cache)), cache)]; f_prev]
  Δu = [adams(f[1:q], t_next, length(t_next), cache) for q in max(k - 1, 1):min(k + 2, length(f))]
  cache.u_next = combine!(u_prev + Δu[min(k, 2) + 1], cache)
  return Δu, first(f)
end

function adjust!(cache::VCABMCache, u, f2t!, u2t!, kmax, atol, rtol, qmax, qmin, γ, retire)
  Δu, f_next = correct!(cache, f2t!)
  (; t_next, u_prev, u_next, f_prev, m, k) = cache
  sc = @. atol + rtol * max(abs(u_prev), abs(u_next))

  # Check the Adams error before evaluating the rhs at the correction: Section III.7 Eq. (7.3)
  ks = range(max(k - 1, 1); length=length(Δu) - 1)
  errors = [norm(Δu[i + 1] - Δu[i], sc) for i in eachindex(ks)]
  factor(i) = clamp(errors[i]^(1 / (ks[i] + 1)), γ / qmax, γ / qmin)
  i = min(k, 2)

  # A failed correction may lie outside the domain of the rhs. In that case
  # estimate the memory error at the predictor to size the retry.
  if errors[i] <= 1
    u2t!(u_next)
    f_next, error = check!(cache, f2t!, retire * sc)
    if error > 1
      reactivate!(cache, u)
      return
    end
  end

  # The Volterra integrals have the same order. Other orders only matter if they allow a larger time-step
  errors[i] = max(errors[i], error_vie(cache, f2t!, f_next, sc, rtol, k))
  if errors[i] > 1
    # Round strictly below the rejected endpoint. Restart the stencil in case of a jump.
    cache.dt = min(cache.dt * (γ / factor(i)), prevfloat(last(t_next)) - last(cache.t_prev))
    cache.k = 1
    resize!(f_prev, 1)
    return
  end
  for j in eachindex(ks)
    if j != i && factor(j) <= factor(i)
      errors[j] = max(errors[j], error_vie(cache, f2t!, f_next, sc, rtol, ks[j]))
    end
  end

  # Control order: The highest one that allows the largest time-step
  q = factor.(eachindex(ks))
  cache.dt *= γ / minimum(q)
  cache.k = ks[findlast(==(minimum(q)), q)]

  cache.t_prev = t_next
  cache.u_prev = [u_next; u_next[1:m]]
  pushfirst!(f_prev, f_next)
  if length(f_prev) > kmax
    pop!(f_prev)
    retire!(cache, u, kmax, atol, rtol, retire)
  end
end

# Integrates the interpolant of the rhs `f` at `ts[t1]`, `ts[t1-1]`, … over the last time-step
function adams(f, ts, t1, cache)
  (; n, m) = cache
  r = t1:-1:(t1 - length(f) + 1)
  x, l = stencil_nodes(ts, r), length(ts)
  D, g = divided_differences(x), g_coeffs(x, ts[l - 1], ts[l])

  Δu = zeros(eltype(f[1]), n + m * l)
  i = 1:(n + m * last(r))
  for (w, f) in zip(D * g, f)
    @views Δu[i] .+= w .* f[i]
  end

  # Since fv! can be discontinuous at the diagonal, it is only evaluated at t1 >= t2. In new time columns,
  # the previous ones replace the missing points of the interpolant
  if m > 0
    for t2 in (last(r) + 1):(l - 1)
      ws = triangle_weights(D, g, x, ts[t2])
      # Columns more recent than t2 have zero weight at this knot.
      for b in (t1 - t2 + 1):length(r), a in 1:b
        @views Δu[column(t2, cache)] .+= ws[a, b] .* f[a][column(r[b], cache)]
      end
    end
    Δu[column(l, cache)] = Δu[1:m] # Starts at the diagonal
  end
  return Δu
end

# Error of the Volterra integrals of order `k`, which accumulates over the total time
function error_vie(cache, f2t!, f, sc, rtol, k)
  (; t, w, w_ret, l0) = cache.t_next
  cols, f′ = integrated(cache), copy(f)

  # Compare the first column without enough points with the next order
  if !isempty(cols)
    i = searchsortedfirst(cols, length(w_ret) + 1)
    f2t!(TimeGrid(t, w, w_ret, k < cache.k ? k : k + 1, l0), cols[[i]], f′)
  end

  # In the first and the last column and in the last one with enough points, change the weights
  Δw = weight_change(last_term_weights, t, l0, k + 1)
  j = findfirst(!iszero, Δw)
  if !isnothing(j)
    i = [1, searchsortedlast(cols, j), length(cols)]
    f2t!(TimeGrid(t, [w[1:(end - 1)]; [w[end] + Δw]], w_ret, k, l0), cols[intersect(i, eachindex(cols))], f′)
  end

  return norm(f′ - f, sc * max(rtol * norm(f, sc), inv(t[end] - t[1])))
end

# ODE norm: Section II.4 (4.10)
function norm(u, sc)
  error = maximum(((x, y),) -> iszero(x) ? zero(y) : abs(x) / y, zip(u, sc); init=zero(eltype(sc)))
  return isnan(error) ? oftype(error, Inf) : error
end

# Starting Step Size: Section II.4
function initial_step(f0, u0, atol, rtol)
  sc = @. atol + rtol * abs(u0)
  d0, d1 = norm(u0, sc), norm(f0, sc)

  return min(d0, d1) < 1e-5 ? 1e-6 : 1e-2 * d0 / d1
end
