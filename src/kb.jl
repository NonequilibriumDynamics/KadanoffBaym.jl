"""
    kbsolve!(fv!, fd!, u0, (t0, tmax); kwargs...)

Evolve the two-time Green functions in `u0` up to `tmax`. To restart,
pass a strictly increasing vector of times as `t0` and supply the matching
field history. The solver updates `u0` and optional one-time fields `v0`
in place and returns `(t=times, w=weights)` for accepted times.

# Equations

Write the derivative of field `a` to `out[a]`. The indices `i` and `j` refer
to `ts`. The default solver uses `i == length(ts)` and `j ≤ i`. Symmetry
determines the upper triangle.

- `fv!(out, ts, w1, w2, i, j)` computes ``\\partial_1 G_a(t_i,t_j)``,
  including its limit at `j == i`.
- `fd!(out, ts, w1, w2, i, j)` runs at `i == j` and computes
  ``dG_a(t,t)/dt = (\\partial_1 + \\partial_2)G_a(t,t)``.
- For one-time fields, pass `v0` and `f1!(out, ts, w1, i)` to compute
  ``dv_a(t_i)/dt``.

`out[a] = value` copies into field storage and preserves its axes and element
type. Use `out[a] .= value` for in-place array updates. Calls to `fv!` can
run concurrently, so keep workspaces local to each thread.

`w1` and `w2` integrate up to `ts[i]` and `ts[j]`, respectively. For example,
use `sum(w1[k] * K(k) for k in eachindex(w1))`. Accept `AbstractVector`
weights and copy them if needed after the call.

# Options

- `callback(ts, w1, w2, i, j)` updates auxiliary fields such as self-energies
  before derivative evaluation on the initial row and every trial row.
- `stop(ts)` ends the solve when it returns `true`. It sees only accepted times.
- `dtini=0` selects the initial step automatically. `dtmax=Inf` sets no upper limit.
- `qmin=1//5` and `qmax=5` bound the step-size factor. `γ=9//10` is its safety factor.
- `solver=KadanoffBaym.vcabm!` selects the integration method. See
  [`KadanoffBaym.KBProblem`](@ref) for the interface.

# Adams options

- `atol=1e-8` and `rtol=1e-6` control the local Adams error estimate. They do
  not bound accumulated error or memory quadrature error.
- `kmax=12` limits the Adams order. `kmax_vie=max(1, kmax ÷ 2)` limits the
  polynomial degree for memory quadrature.
- `quadrature=:smooth` assumes smooth kernels. Use `:split` for a continuous
  kernel with a derivative cusp at `ts[j]`. `sol.w` stores the unsplit weights.

A custom `solver` receives its own method-specific keywords.
"""
function kbsolve!(fv!, fd!, u0::Vector{<:AbstractGreenFunction},
                  (t0, tmax)::Tuple{Union{Real, Vector{<:Real}}, Real};
                  f1! =nothing, v0::Vector=[], callback=(x...)->nothing,
                  solver=vcabm!, dtini=0.0, dtmax=Inf,
                  qmax=5, qmin=1 // 5, γ=9 // 10, stop=(x...)->false, kwargs...)
  t0 = t0 isa Real ? [t0] : t0
  T = float(promote_type(eltype(t0), typeof(tmax)))
  times, tmax = T.(t0), T(tmax)
  @assert all(>(0), diff(times)) "Initial time-grid must be strictly increasing"
  @assert last(times) <= tmax "Only t0 <= tmax supported"

  problem = KBProblem(Tuple(u0), Tuple(v0), fv!, fd!, f1!, callback)
  n = length(times)
  # g[a][j] = Gₐ(t,tⱼ), d[a][1] = Gₐ(t,t), v[a][1] = vₐ(t).
  u = (g=map(g -> [recursivecopy(g[n, j]) for j in eachindex(times)], problem.g),
       d=map(g -> [recursivecopy(g[n, n])], problem.g),
       v=map(v -> [recursivecopy(v[n])], problem.v))
  (; step!, advance!, dt, w) = solver(problem, u, times; dtini, kwargs...)
  timeloop!(step!, advance!, problem, times, tmax, dt; dtmax, qmax, qmin, γ, stop)
  return (t=times, w=w)
end

"""
    problem(du, u, times, weights, i)

Store the candidate row `i`, run the auxiliary callback, then write the
derivatives to `du`. Both `u` and `du` group fields by index `a`.

- `g[a][j]` holds field `a` at column `j` for `j in 1:i-1`. Include column `i`
  to evaluate the vertical derivative at equal times.
- `d[a][1]` holds the moving diagonal and supplies the value at `(i,i)`.
- `v[a][1]` holds a one-time field.

The method supplies the trial history. `weights(i,j)` returns both weight vectors.
"""
struct KBProblem{G,V,Fv,Fd,F1,C}
  g::G
  v::V
  fv!::Fv
  fd!::Fd
  f1!::F1
  callback::C
end

function (problem::KBProblem)(out, u, times, weights, i)
  # Block storage retains assigned arrays; history must not alias solver buffers.
  for (g, row, diagonal) in zip(problem.g, u.g, u.d)
    for j in 1:(i - 1)
      g[i, j] = eltype(g) <: Number ? row[j] : recursivecopy(row[j])
    end
    g[i, i] = eltype(g) <: Number ? only(diagonal) : recursivecopy(only(diagonal))
  end
  for (v, value) in zip(problem.v, u.v)
    v[i] = eltype(v) <: Number ? only(value) : recursivecopy(only(value))
  end
  for j in 1:i
    problem.callback(times, weights(i, j)..., i, j)
  end
  columns = isempty(out.g) ? 0 : length(first(out.g))
  # Avoid task creation and synchronization when no parallel work is possible.
  if Threads.nthreads() == 1
    for j in 1:columns
      problem.fv!(FieldSlice(out.g, j), times, weights(i, j)..., i, j)
    end
  else
    Threads.@threads for j in 1:columns
      problem.fv!(FieldSlice(out.g, j), times, weights(i, j)..., i, j)
    end
  end
  problem.fd!(FieldSlice(out.d, 1), times, weights(i, i)..., i, i)
  if !isempty(out.v)
    problem.f1!(FieldSlice(out.v, 1), times, first(weights(i, i)), i)
  end
  return out
end

"""
    timeloop!(step!, advance!, problem, times, tmax, dt; kwargs...)

Manage storage, trial times, retries and step sizes. `step!()` sees one trial
endpoint in `times` and returns `(accepted, error, power)`. The loop scales
the step by `γ / error^(1/power)` within `qmin` and `qmax`. The method must
commit or roll back its history and quadrature, remove intermediate stages
and leave the accepted row in `problem`.

The loop removes rejected endpoints. After acceptance, it calls `advance!()`
to prepare the next column only if integration continues. For fixed steps,
set `qmin=qmax=1` and return `nothing` for `error` and `power`. `dtmax` and
the final time still limit the step.
"""
function timeloop!(step!, advance!, problem, times, tmax, dt;
                   dtmax=Inf, qmax=5, qmin=1 // 5, γ=9 // 10, stop=(x...)->false)
  running = last(times) != tmax && !stop(times)
  while running
    n = length(times)
    t_limit = tmax
    while true
      dt = min(dt, dtmax, tmax - last(times))
      t_next = min(tmax, oftype(last(times), last(times) + dt))
      if t_next - last(times) > dtmax
        t_next = prevfloat(t_next)
      end
      t_next = min(t_next, t_limit)
      t_next > last(times) || error("Time step $dt cannot advance time from $(last(times)).")
      for functions in (problem.g, problem.v), u in functions
        if n == last(size(u))
          # Fixed-size growth repeatedly copies the full two-time history.
          # Grow geometrically, bounded by the estimated remaining steps.
          growth = max(50, cld(n, 4))
          l = n + ceil(Int, min(growth, (tmax - last(times)) / dt))
          resize!(u, l)
        end
      end
      push!(times, t_next)
      accepted, E, p = step!()
      # Section II.4: Automatic Step Size Control, Eq. (4.13)
      q = qmin == qmax ? inv(qmax) : max(inv(qmax), min(inv(qmin), E^(1 / p) / γ))
      dt = (times[end] - times[end - 1]) / q
      if !accepted
        t_limit = prevfloat(pop!(times))
      end
      running = last(times) != tmax && !stop(times)
      (accepted || !running) && break
    end
    running && advance!()
  end
  foreach(u -> resize!(u, length(times)), problem.g)
  foreach(v -> resize!(v, length(times)), problem.v)
  return times
end
