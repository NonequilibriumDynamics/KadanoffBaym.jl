"""
    kbsolve!(fv!, fd!, u0::Vector{<:AbstractGreenFunction}, (t0, tmax)::Tuple{Union{Real, AbstractVector{<:Real}}, Real})

Solves the 2-time Volterra integro-differential equation

``
du(t_1,t_2) / dt_1 = f_v(t_1,t_2) = v[u,t_1,t_2] + ∫_{t0}^{t1} dτ K_1^v[u,t_1,t_2,τ] + ∫_{t0}^{t2} dτ K_2^v[u,t_1,t_2,τ]
``

``
du(t_1,t_2) / dt_2 = f_h(t_1,t_2) = h[u,t_1,t_2] + ∫_{t0}^{t1} dτ K_1^h[u,t_1,t_2,τ] + ∫_{t0}^{t2} dτ K_2^h[u,t_1,t_2,τ]
``

for 2-point functions `u0` from `t0` to `tmax`. Returns the time-grid `t` and the weights `w`,
where `w[i]` integrates from `t[1]` to `t[i]`.

# Parameters
  - `fv!(out, ts, w1, w2, t1, t2)`: The right-hand side of ``du(t_1,t_2)/dt_1`` 
    at the *indices* (`t1`, `t2`) of the time-grid `ts`. Use [`integrate`](@ref) for the
    Volterra kernels `K1v` and `K2v`. If they are smooth, the weights `w1` and `w2` can also
    be used as `sum_i w1_i K1v_i` and `sum_i w2_i K2v_i`, respectively. The output is saved
    in-place in `out`, which is initially zero and has the same shape as `u0`
  - `fd!(out, ts, w1, w2, t1, t2)`: The right-hand side of ``(du(t_1,t_2)/dt_1 + du(t_1,t_2)/dt_2)|_{t_2 → t_1}``
  - `u0::Vector{<:GreenFunction}`: List of 2-point functions to be integrated
  - `(t0, tmax)`: A tuple with the initial time(s) `t0` – can be a vector of 
    past times – and final time `tmax`. To continue a calculation, use the returned `t`

# Optional keyword parameters
  - `f1!(out, ts, w1, t1)`: The right-hand-side of ``dv(t_1)/dt_1``. The weight `w1`
    can be used to integrate the Volterra kernel and the output is saved in-place in `out`, 
    which has the same shape as `v0`
  - `v0::Vector{<:GreenFunction}`: List of 1-point functions to be integrated
  - `callback(ts, w1, w2, t1, t2)`: A function that gets called every time the 
    2-point function at *indices* (`t1`, `t2`) is updated, also at `t0`. Can be used to update
    functions which are not being integrated, such as self-energies. Like `u0`, these
    must have enough times, see `resize!`
  - `stop(ts)`: A function that gets called at every time-step that stops the 
    integration when it evaluates to `true`
  - `atol::Real`: Absolute tolerance (components with magnitude lower than 
    `atol` do not guarantee number of local correct digits, default 1e-8). Must be
    positive if a component is zero at `t0`
  - `rtol::Real`: Relative tolerance (roughly the local number of correct digits, default 1e-6)
  - `dtini::Real`: Initial step-size (estimated by default)
  - `dtmax::Real`: Maximal step-size (default Inf). Should be shorter than any pulse
  - `qmax::Real`: Maximum step-size factor when adjusting the time-step (default 2)
  - `qmin::Real`: Minimum step-size factor when adjusting the time-step (default 1/5)
  - `γ::Real`: Safety factor for the calculated time-step such that it is 
    accepted with a higher probability (default 5/8)
  - `kmax::Integer`: Maximum order of the adaptive Adams method and of the Volterra integrals (default 12)
  - `retire::Real`: If not zero, only integrates the time columns that are linearly independent
    up to `retire` times the tolerances, e.g. `0.01`. See [Long evolutions](@ref)

# Notes
  - Due to high memory and computation costs, `kbsolve!` mutates the initial condition `u0` 
    and only works with in-place rhs functions, unlike standard ODE solvers.
  - `fv!` is called by several threads and only for `t1 >= t2`. At `t1 == t2`, it must be the
    limit from `t1 > t2`.
  - The rhs functions are also called with slightly different weights, to estimate their error.
    They must not update other functions (use `callback`) nor divide by the weights.
  - If the time-steps become too small, `kbsolve!` warns and returns the solution until then.
  - The Kadanoff-Baym timestepper is a 2-time generalization of the variable Adams method
    presented in E. Hairer, S. Norsett and G. Wanner, *Solving Ordinary Differential Equations I: Non-
    stiff Problems*, vol. 8, Springer-Verlag Berlin Heidelberg, ISBN 978-3-540-56670-0,
    [doi:10.1007/978-3-540-78862-1](https://doi.org/10.1007/978-3-540-78862-1) (1993).
"""
function kbsolve!(fv!, fd!, u0::Vector{<:AbstractGreenFunction}, (t0, tmax)::Tuple{Union{Real, AbstractVector{<:Real}}, Real};
                  f1! =nothing, v0::Vector=[],
                  callback=(x...)->nothing, stop=(x...)->false,
                  atol=1e-8, rtol=1e-6, dtini=0.0, dtmax=Inf, qmax=2, qmin=1 // 5, γ=5 // 8, kmax=12, retire=0)

  # Support for an initial time-grid
  T = float(promote_type(eltype(t0), typeof(tmax)))
  t0 = t0 isa TimeGrid ? TimeGrid{T}(t0) : T[t0;]
  tmax = T(tmax)
  @assert all(diff(t0) .> 0) "Initial time-grid is not in ascending order"
  @assert last(t0) <= tmax "Only t0 <= tmax supported"
  @assert kmax > 0 "Only kmax > 0 supported"
  @assert isempty(v0) || !isnothing(f1!) "`v0` requires `f1!`"

  # Holds the information necessary to integrate
  l = length(t0)
  foreach(u -> reactivate!(u, l), u0)
  u, m = blocks(u0, 0, l, l)
  v, n = blocks(v0, m, l)
  u_next = [components(u, l, l); components(v, l); mapreduce(t2 -> components(u, l, t2), vcat, 1:l)]

  # Only a plain vector needs its history rebuilt. Order six keeps uniform-grid weights positive.
  cache = VCABMCache(TimeGrid(t0, min(kmax, 6)), u_next, n, m, ColumnCache(u, kmax + 1))

  # The rhs is reshaped into a univariate problem
  function f2t!(ts, t2s, f=similar(cache.u_next))
    t1, nt = length(ts), min(Threads.nthreads(), length(t2s))
    f2v!(t2) = rhs!(view(f, column(t2, cache)), fv!, u, ts, ts.w[t1], ts.w[t2], t1, t2)
    if nt <= 1
      foreach(f2v!, t2s)
    else
      Threads.@threads for i in 1:nt
        foreach(f2v!, t2s[i:nt:end])
      end
    end
    rhs!(f, fd!, u, ts, ts.w[t1], ts.w[t1], t1, t1)
    rhs!(f, f1!, v, ts, ts.w[t1], t1)
    return f
  end

  function u2t!(u_next)
    ts, t1 = cache.t_next, length(cache.t_next)
    foreach(t2 -> update!(u, view(u_next, column(t2, cache)), t1, t2), 1:t1)
    update!(v, u_next, t1)
    foreach(t2 -> callback(ts, ts.w[t1], ts.w[t2], t1, t2), 1:t1)
  end

  u2t!(u_next)
  push!(cache.f_prev, f2t!(cache.t_next, integrated(cache)))
  cache.dt = iszero(dtini) ? max(initial_step(cache.f_prev[1], cache.u_next, atol, rtol), eps(last(t0))) : dtini

  us = [u0; v0]
  while timeloop!(cache, us, tmax, dtmax, stop)
    # Predictor
    u2t!(predict!(cache))

    # Corrector, error and order control
    adjust!(cache, u, f2t!, u2t!, kmax, atol, rtol, qmax, qmin, γ, retire)
  end # timeloop!
  return (t=cache.t_prev, w=cache.t_prev.w)
end

# Controls the step size & resizes the Green functions if required
function timeloop!(cache, us, tmax, dtmax, stop)
  ts = cache.t_prev
  t1 = length(ts)

  # Don't go over tmax
  dt = min(cache.dt, dtmax)
  t = oftype(tmax, min(last(ts) + dt, tmax))

  # Reached the end of the integration
  finished = last(ts) == tmax || stop(ts)
  if !finished && !(t > last(ts))
    @warn "Time step $dt cannot advance time from $(last(ts)). The rhs must be finite and smooth"
    finished = true
  end
  if finished
    # trim solution
    foreach(u -> resize!(u, t1), us)
    return false
  end

  # resize solution
  cache.dt = t - last(ts)
  for u in us
    if t1 == last(size(u))
      resize!(u, t1 + ceil(Int, min(t1 / 4, (tmax - last(ts)) / cache.dt)))
    end
  end

  # After a restart or a failed step, only interpolate from the last time on
  l0 = length(cache.f_prev) == 1 ? t1 : ts.l0
  cache.t_next = extend(ts, t, cache.k, l0)
  return true
end

# Components `r` of every Green function in the vector, after the first `n`
function blocks(us, n, t...)
  us = map(us) do u
    z = zero(u[t...])
    @assert eltype(z) <: Number "Only arrays of numbers supported"
    n += length(z)
    return (; u, z, r=(n - length(z) + 1):n)
  end
  return Vector{Union{map(typeof, us)...}}(us), n # A tuple is slow for many functions
end

components(us, t...) = mapreduce(((; u),) -> vec(collect(u[t...])), vcat, us; init=Bool[])

function update!(us, x, t::Vararg{Int,N}) where {N}
  for (; u, z, r) in us
    u[t...] = z isa Number ? x[only(r)] : reshape(view(x, r), size(z))
  end
end

function rhs!(f, f!, us, args::Vararg{Any,N}) where {N}
  out = [zero(z) for (; z) in us]
  if !isempty(out)
    f!(out, args...)
  end
  for (x, (; z, r)) in zip(out, us)
    if size(x) != size(z)
      throw(DimensionMismatch("The rhs must have the same shape as the Green function"))
    end
    copyto!(view(f, r), x)
  end
end
