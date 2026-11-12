"""
    kbsolve!(fv!, fd!, u0, (t0, tmax); kwargs...)

Evolve two-time functions on ``t_1 \\ge t_2``, with the upper triangle determined
by their symmetry. The equations are

```math
\\partial_{t_1} G(t_1,t_2)=F_v[G](t_1,t_2), \\qquad
\\frac{dG(t,t)}{dt}=F_d[G](t).
```

The right-hand sides may contain Volterra integrals over ``[t_0,t_1]`` and
``[t_0,t_2]``. Optional one-time functions obey ``dv/dt=F_1[G,v]`` and are
advanced together with the two-time functions.

# Arguments
  - `fv!(out, ts, w1, w2, t1, t2)`: Write ``\\partial_{t_1}G_a`` into `out[a]`.
    `t1` and `t2` are indices in `ts`. The default solver uses `t1 == length(ts)`.
    Integrate a sampled kernel with
    `sum(w1[k] * K1(k) for k in eachindex(w1))`, or with `w2` for the second
    integration limit. Evaluations use only `t1 >= t2`, including the diagonal
    limit of the vertical equation.
  - `fd!(out, ts, w1, w2, t1, t2)`: Write ``dG_a(t,t)/dt`` into `out[a]`;
    here `t1 == t2`. This is the sum of the two partial derivatives along the
    diagonal, which need not equal the vertical derivative.
  - `u0::Vector{<:GreenFunction}`: Two-time functions containing the initial data.
  - `(t0, tmax)`: Initial and final times. `t0` may be a strictly increasing
    vector of previously computed times, with the corresponding history in `u0`.

Assigning `out[a] = value` copies the value into field `a`'s storage, preserving
its axes and element type. Use `out[a] .= value` to write directly into an
array-valued field. Vertical RHS evaluations run in parallel; reusable workspaces
must be local to each thread.

# Keyword arguments
  - `solver`: Integration method, defaulting to `KadanoffBaym.vcabm!`.
    It initializes `(problem, u, times; dtini, kwargs...)` and returns
    `(; step!, advance!, dt, w)`. See
    [`KadanoffBaym.KBProblem`](@ref) for the equation interface.
  - `f1!(out, ts, w1, t1)`: Right-hand side of ``dv/dt`` for the one-time
    functions, using `w1` for memory integrals and the same output-assignment
    convention as `fv!`.
  - `v0::Vector{<:GreenFunction}`: One-time functions containing the initial data.
  - `callback(ts, w1, w2, t1, t2)`: Update auxiliary quantities, such as
    self-energies, on the initial row and each trial time row.
  - `stop(ts)`: Stop integration when this function returns `true`.
    `ts` contains only accepted times.
  - `dtini::Real`: Initial step; zero lets the method select it automatically.
  - `dtmax::Real`: Maximum step size.
  - `qmax::Real`, `qmin::Real`: Maximum and minimum factors for step-size changes.
  - `γ::Real`: Safety factor for step-size selection.

The remaining keywords configure the default Adams method. With another
`solver`, they are forwarded to that method.

  - `atol::Real`, `rtol::Real`: Absolute and relative tolerances for the local
    Adams error estimate. Components are scaled by
    `atol + rtol * max(abs(u_prev), abs(u_next))`; the error norm is the maximum
    over fields and time coordinates, with component RMS within each value.
  - `kmax::Integer`: Maximum Adams order.
  - `kmax_vie::Integer`: Maximum polynomial degree for memory quadrature.
  - `quadrature::Symbol`: `:smooth` uses polynomial interpolation of the memory
    kernels. `:piecewise` permits a continuous kernel with a derivative cusp
    at `t2`, using quadratic panels within each branch or trapezoids where
    fewer samples are available. It caps `kmax_vie` at two and `kmax` at
    `kmax_vie + 1`. The panel rule depends only on the grid, including on restart.
    `:split` uses higher-order interpolation separately on either side of `t2`,
    with degree at most `kmax_vie`. It removes clustered stencil nodes if the
    absolute weight sum exceeds 256 times the interval length, and leaves the
    Adams order limit unchanged. This option can improve cusp-containing kernels
    but can cost more than `:smooth` on smooth memory problems.
    Callbacks must accept weights as `AbstractVector`; copy them if retaining
    them beyond the evaluation. `sol.w` contains the cumulative unsplit weights.

# Notes
`kbsolve!` mutates `u0` and `v0` and returns `(t=times, w=weights)`.
The default method uses an Adams predictor followed by one Adams–Moulton
correction. Memory kernels must be smooth across each quadrature stencil;
`:piecewise` and `:split` permit a derivative cusp, but not a jump in the kernel value.

The tolerances do not bound accumulated solution or memory-quadrature error.
Check convergence by reducing `dtmax` and refining any supplied initial history.
Increasing the Adams order does not increase the accuracy of already stored
memory integrals.

The Adams formulas follow E. Hairer, S. Nørsett and G. Wanner,
*Solving Ordinary Differential Equations I: Nonstiff Problems*, Chapters II–III,
[doi:10.1007/978-3-540-78862-1](https://doi.org/10.1007/978-3-540-78862-1).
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

Evaluate the equations on time row `i`. `u` and `du` contain the fixed columns
`g[a][j]`, moving diagonal `d[a][1]`, and one-time fields `v[a][1]`.
`g` contains columns `1:i-1`, or `1:i` when also evaluating the vertical
derivative at the diagonal. `d` supplies the stored value at `(i,i)` in both cases.
`weights(i,j)` supplies the two memory-weight vectors for that time pair.

The candidate row is stored in `problem.g` and `problem.v`, and its auxiliary
quantities are updated before evaluating derivatives. The integration method
supplies the sampled history, including any other trial rows, and quadrature.
This operation neither chooses time nodes nor accepts a step.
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

March the accepted grid, reserving field storage and retrying rejected endpoints.
`step!()` sees one provisional endpoint in `times` and returns
`(accepted, error, power)`. The method supplies the normalized controller error
and its power, including conservative adjustments when changing order. This loop
applies the safety factor `γ` and growth limits `qmin`, `qmax`. When the limits
coincide, the step-size factor is fixed and the method may return `nothing` for
its error and power. Setting both limits to one fixes the step size of an accepted
step, subject to `dtmax` and the final time.
The method commits or rolls back its own numerical state, including quadrature;
this loop removes rejected times. On acceptance the endpoint row must be stored
in `problem`.
`advance!()` prepares the new columns only when continuing from an accepted step.
Intermediate stages belong to the method and must not remain in `times`.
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
