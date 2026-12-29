@testset "1-time benchmark" begin
  λ = 0.2
  atol = 1e-7
  rtol = 1e-5

  function fv!(out, ts, h1, h2, t, t′)
    out[1] = 1im * L[t, t′]
    out[2] = 1im * G[t, t′] - λ * L[t, t′]
  end

  function fd!(out, ts, h1, h2, t, t′)
    out[1] = zero(out[1])
    out[2] = zero(out[2])
  end

  function f1!(out, ts, h1, t)
    out[1] = -1.0im * J[t]
  end

  # two-time initial conditions
  G = GreenFunction(zeros(ComplexF64, 1, 1), SkewHermitian)
  L = GreenFunction(1im * ones(ComplexF64, 1, 1), SkewHermitian)

  # one-time initial conditions
  J = GreenFunction(ones(ComplexF64, 1, 1), OnePoint)

  kb = kbsolve!(fv!, fd!, [G, L], (0.0, 30.0); atol=atol, rtol=rtol, v0 = [J,], f1! =f1!)

  function sol1(t, g0, l0)
    s = sqrt(Complex(λ^2 - 4))
    return exp(-λ * t / 2) * (l0 * cosh(0.5 * t * s) + (2im * g0 + l0 * λ) * sinh(0.5 * t * s) / s)
  end

  function sol2(t, g0, l0)
    s = sqrt(Complex(λ^2 - 4))
    return exp(-λ * t / 2) * (g0 * cosh(0.5 * t * s) + (2im * l0 - g0 * λ) * sinh(0.5 * t * s) / s)
  end

  @testset begin
    @test G[:, 1] ≈ [sol1(t1, L[1, 1], G[1, 1]) for t1 in kb.t] atol = atol rtol = rtol
    @test L[:, 1] ≈ [sol2(t1, L[1, 1], G[1, 1]) for t1 in kb.t] atol = atol rtol = rtol
    @test real(J).data[:] ≈ cos.(kb.t) atol = atol rtol = rtol
  end
end

@testset "1-time Volterra benchmark" begin
  atol = 1e-6
  rtol = 1e-3

  function fv!(out, times, h1, h2, t, t′)
    I = sum(h1[s] * G[t′, s] for s in eachindex(h1))
    out[1] = (1 - I)
  end
  function fd!(out, times, h1, h2, t, t′)
    out[1] = zero(out[1])
  end

  G = GreenFunction(ones(1, 1), Symmetrical)

  kb = kbsolve!(fv!, fd!, [G], (0.0, 30.0); atol=atol, rtol=rtol)

  sol(t) = cos(t) + sin(t)

  @test G[:, 1] ≈ [sol(t1) for t1 in kb.t] atol = atol rtol = 2e0rtol
  v(t) = 1 / 2 + cos(sqrt(2) * t) / 2 - sin(sqrt(2) * t) / sqrt(2)
  exact(ts) = [cos(t - s) + v(min(t, s)) * sin(abs(t - s)) for t in ts, s in ts]
  # The integrand has a kink at the diagonal
  @test G.data ≈ exact(kb.t) atol=atol rtol=10rtol

  # Coarse tolerance
  G = GreenFunction(ones(1, 1), Symmetrical)
  ts = kbsolve!(fv!, fd!, [G], (0.0, 6.0); atol=1e-7, rtol=1e-4).t
  @test length(ts) < 100
  @test G.data ≈ exact(ts) rtol=1e-3
end

@testset "2-time benchmark" begin
  λ = 0.2
  atol = 1e-8
  rtol = 1e-5

  function fv!(out, ts, h1, h2, t, t′)
    out[1] = -1im * λ * cos(λ * (ts[t] - ts[t′])) * L[t, t′]
  end

  function fd!(out, ts, h1, h2, t, t′)
    out[1] = zero(out[1])
  end

  L = GreenFunction(-1im * ones(ComplexF64, 1, 1), SkewHermitian)

  kb = kbsolve!(fv!, fd!, [L], (0.0, 200.0); atol=atol, rtol=rtol)

  sol(t, t′) = -1.0im * exp(-1.0im * sin(λ * (t - t′)))

  @test L.data ≈ [sol(t1, t2) for t1 in kb.t, t2 in kb.t] atol = atol rtol = 2e0rtol
end

@testset "2-time Volterra benchmark" begin
  atol = 1e-8
  rtol = 1e-5

  function fv!(out, times, h1, h2, t, t′)
    I = sum(h1[s] * G[s, t′] for s in eachindex(h1))
    I-= sum(h2[s] * G[s, t′] for s in eachindex(h2))
    out[1] = (1 - I)
  end

  function fd!(out, times, h1, h2, t, t′)
    out[1] = zero(out[1])
  end

  function sol(t)
    return cos(t) + sin(t)
  end

  G = GreenFunction(ones(1, 1), Symmetrical)

  kb = kbsolve!(fv!, fd!, [G], (0.0, 1.0); atol=atol, rtol=rtol)

  sol_ = hcat([vcat(sol.(kb.t[i] .- kb.t[1:i]), sol.(kb.t[(1 + i):length(kb.t)] .- kb.t[i])) for i in eachindex(kb.t)]...)

  @test G.data ≈ sol_ atol = atol rtol = 2e1rtol
end

@testset "Fermionic dimer" begin
  atol = 1e-8
  rtol = 1e-6

  dim = 2
  GL = GreenFunction(zeros(ComplexF64, dim, dim, 1, 1), SkewHermitian)
  GG = GreenFunction(zeros(ComplexF64, dim, dim, 1, 1), SkewHermitian)

  N_0 = 1.0
  GL[1, 1] = +im * diagm([N_0, 0.0])
  GG[1, 1] = -im * I(2) + GL[1, 1]

  H = ComplexF64[1.0/20 1.0; 1.0 -1.0/20]

  function fv!(out, _, _, _, t1, t2)
    out[1] = -1.0im * H * GL[t1, t2]
    out[2] = -1.0im * H * GG[t1, t2]
  end

  function fd!(out, _, _, _, t1, t2)
    fv!(out, nothing, nothing, nothing, t1, t2)
    out[1] .-= adjoint(out[1])
    out[2] .-= adjoint(out[2])
  end

  ana(i1, i2, t1, t2) = (exp(-1.0im * H * t1) * GL[:, :, 1, 1] * exp(1.0im * H * t2))[i1, i2]

  sol = kbsolve!(fv!, fd!, [GL, GG], (0.0, 5.0); atol=atol, rtol=rtol)

  exact = [ana(i, j, t1, t2) for i in 1:2, j in 1:2, t1 in sol.t, t2 in sol.t]
  @test GL.data ≈ exact atol=1e-3 rtol=1e-3
end

@testset "Brownian motion" begin
  atol = 1e-9
  rtol = 1e-7
  theta = 1.0
  D = 4.0
  N₀ = 3.0
  T = 4.0

  F = GreenFunction(N₀ * ones(1, 1), Symmetrical)

  function fv!(out, _, _, _, t1, t2)
    out[1] = -theta * F[t1, t2]
  end

  function fd!(out, _, _, _, t1, t2)
    out[1] = -theta * 2F[t1, t2] + D
  end

  sol = kbsolve!(fv!, fd!, [F], (0.0, T); atol=atol, rtol=rtol, dtini=1e-6)

  F_ana(t1, t2) = (N₀ - D / (2theta)) * exp(-theta * (t1 + t2)) + D / (2theta) * exp(-theta * abs(t1 - t2))
  exact = [F_ana(t1, t2) for t1 in sol.t, t2 in sol.t]

  @test F.data ≈ exact atol=1e-5 rtol=1e-4
end

@testset "Geometric Brownian motion" begin
  atol = 1e-9
  rtol = 1e-7
  mu = 1.0
  sigma = 0.5
  S₀ = 2.0
  T = 1.0

  S = GreenFunction(S₀ * ones(1, 1), Symmetrical)
  F = GreenFunction(0.0 * ones(1, 1), Symmetrical)

  function fv!(out, _, _, _, t1, t2)
    out[1] = 0
    out[2] = mu * F[t1, t2]
  end

  function fd!(out, _, _, _, t1, t2)
    out[1] = mu * S[t1, t2]
    out[2] = 2mu * F[t1, t2] + sigma^2 * (S[t1, t2]^2 + F[t1, t2])
  end

  sol = kbsolve!(fv!, fd!, [S, F], (0.0, T); atol=atol, rtol=rtol, dtini=1e-6)

  F_ana(t1, t2) = S₀^2 * exp(mu * (t1 + t2)) * (exp(sigma^2 * min(t1, t2)) - 1)
  exact = [F_ana(t1, t2) for t1 in sol.t, t2 in sol.t]

  @test F.data ≈ exact atol=1e-5 rtol=1e-4
end

@testset "Bose-Einstein condensate" begin
  atol = 1e-6
  rtol = 1e-4
  ω₀ = 1.0
  D = 1.0
  N = 1.0
  δN = 0.0

  φ = GreenFunction(zeros(ComplexF64, 1), OnePoint)
  GK = GreenFunction(zeros(ComplexF64, 1, 1), SkewHermitian)

  GK[1, 1] = -im * (2δN + 1)
  φ[1] = sqrt(2N)

  function fv!(out, ts, h1, h2, t, t′)
    out[1] = zero(out[1])
  end

  function fd!(out, ts, h1, h2, t, _)
    out[1] = -im * (2D * abs2(φ[t]))
  end

  function f1!(out, ts, h1, t)
    out[1] = -im * ω₀ * φ[t] - D * φ[t]
  end

  sol = kbsolve!(fv!, fd!, [GK,], (0.0, 1.0); atol=atol, rtol=rtol, v0=[φ,], f1! = f1!)

  # Analytical: φ(t) = φ(0) exp((-iω₀ - D)t), so |φ(t)|² = 2N exp(-2Dt)
  φ_ana(t) = sqrt(2N) * exp((-im * ω₀ - D) * t)

  @test φ[:] ≈ [φ_ana(t) for t in sol.t] atol=1e-2 rtol=1e-2
  # Condensate occupation should decay exponentially
  @test [abs2(φ[k]) / 2 for k in eachindex(sol.t)] ≈ [N * exp(-2D * t) for t in sol.t] atol=1e-2 rtol=1e-2
end

@testset "Initial times" begin
  # With a cusp and a jump at equal times
  for t0 in ([0.0], [-0.2, -0.15, -0.08, 0.0])
    G = GreenFunction([exp(-abs(t - s)) for t in t0, s in t0], Symmetrical)
    R = GreenFunction([t >= s ? exp(-2im * (t - s)) : 0.0im for t in t0, s in t0], Retarded)

    function fv!(out, ts, w1, w2, i, j)
      @assert length(ts) == length(w1) == i >= j == length(w2)
      out[1] = -G[i, j]
      out[2] = -2im * R[i, j]
    end

    ts = kbsolve!(fv!, Returns(nothing), [G, R], (t0, 1.0); atol=1e-7, rtol=1e-7).t
    @test ts[eachindex(t0)] == t0
    @test length(ts) < 60
    @test G.data ≈ [exp(-abs(t - s)) for t in ts, s in ts] rtol=1e-7
    @test R.data ≈ [t >= s ? exp(-2im * (t - s)) : 0.0im for t in ts, s in ts] rtol=1e-6
  end
end

@testset "Time types" begin
  for (t0, tmax) in ((0, 1), (0f0, 0.1), (0f0, 0.1f0), (1f4, 1f4 + 0.1f0), (1e12, 1e12 + 0.1), (0.0, 0.0))
    G = GreenFunction(fill(-1.0im, 1, 1), SkewHermitian)
    fv!(out, ts, w1, w2, i, j) = (out[1] = -im * G[i, j])
    ts = kbsolve!(fv!, Returns(nothing), [G], (t0, tmax); atol=1e-6, rtol=1e-6).t
    @test eltype(ts) == float(promote_type(typeof(t0), typeof(tmax)))
    @test last(ts) == tmax
    @test all(>(0), diff(ts))
    @test G[:, 1] ≈ -im .* exp.(-im .* (ts .- ts[1])) atol=1e-5
  end
end

@testset "1-time functions" begin
  # v′(t) = -∫₀ᵗ v(s) ds
  for (kmax, rtol) in ((12, 1e-8), (3, 1e-4))
    v, calls = GreenFunction([1.0], OnePoint), Ref(0)
    function f1!(out, ts, w1, i)
      calls[] += 1
      out[1] = -sum(w1[j] * v[j] for j in eachindex(w1))
    end
    ts = kbsolve!(nothing, nothing, GreenFunction[], (0.0, 50.0); v0=[v], f1!, atol=rtol/100, rtol, kmax).t
    @test length(ts) < 400
    @test calls[] < 4.5length(ts)   # Other orders are only checked if needed
    @test maximum(abs, v.data - cos.(ts)) < 20rtol
  end

  # Stability of high orders
  y = GreenFunction([1.0 + 0im], OnePoint)
  g1!(out, ts, w1, i) = (out[1] = -im * y[i])
  ts = kbsolve!(nothing, nothing, GreenFunction[], (0.0, 50.0); v0=[y], f1! =g1!, atol=1e-6, rtol=1e-4).t
  @test length(ts) < 190
  @test maximum(abs, y.data - cis.(-ts)) < 5e-3
end

@testset "Restarts" begin
  # Promoting the end time must preserve the adaptive rule used for the past.
  v = GreenFunction(Float32[1], OnePoint)
  f1!(out, ts, w, i) = (out[1] = sum(w .* ts.^2))
  restart(t, tmax) = kbsolve!(nothing, nothing, GreenFunction[], (t, tmax);
                              v0=[v], f1!, dtini=0.125f0, dtmax=0.125f0, kmax=3, rtol=1e-3, atol=1e-5).t
  a = restart(0f0, 1f0)
  b = restart(a, 1.25)
  @test eltype(b) == Float64
  @test b.w[eachindex(a)] == a.w
  @test b.w_ret[eachindex(a.w_ret)] == a.w_ret
  @test last(b) == 1.25

  # With the weights of the previous times or with new ones
  for rtol in (1e-2, 1e-4, 1e-6, 1e-8), dT in (0.4, 4.0), grid in (identity, collect)
    G = GreenFunction(ones(1, 1), Symmetrical)
    fv!(out, ts, w1, w2, i, j) = (out[1] = sin(ts[j]) - sum(w1[k] * G[k, j] for k in eachindex(w1)))
    ts, ws = [0.0], [[0.0]]
    for tmax in dT:dT:8
      t0, w0 = grid(ts), ws
      ts, ws = kbsolve!(fv!, Returns(nothing), [G], (t0, tmax); atol=rtol/100, rtol, stop=ts -> length(ts) > 600)
      @test ts[eachindex(t0)] == t0
      @test grid == collect || ws[eachindex(t0)] == w0
    end
    @test last(ts) == 8
    @test maximum(abs, G.data - [cos(t - s) for t in ts, s in ts]) < rtol
  end
end

@testset "Output of the rhs" begin
  # G(t,s) = (t² + ts + s²) A and v(t) = t² A
  A = [1.0 0.25; 0.25 2.0]
  works = [zero(A) for _ in 1:Threads.maxthreadid()]
  replace!(out, x) = (out[1] = x)
  add!(out, x) = (out[1] .+= x)
  reuse!(out, x) = (out[1] = (works[Threads.threadid()] .= x))

  for write! in (replace!, add!, reuse!), stored in (false, true)
    field(blocks, U) = GreenFunction(stored ? blocks : stack(blocks), U)
    G, v = field(fill(zero(A), 1, 1), Symmetrical), field([zero(A)], OnePoint)
    fv!(out, ts, w1, w2, i, j) = write!(out, (2ts[i] + ts[j]) * A)
    fd!(out, ts, w1, w2, i, j) = write!(out, 6ts[i] * A)
    f1!(out, ts, w1, i) = write!(out, 2ts[i] * A)
    ts = kbsolve!(fv!, fd!, [G], (0.0, 1.0); v0=[v], f1!, dtini=0.125, dtmax=0.125, atol=1.0, rtol=0.0, kmax=1).t
    @test ts == 0:0.125:1
    @test all(isapprox(G[i, j], (t^2 + t * s + s^2) * A; atol=1e-14) for (i, t) in pairs(ts), (j, s) in pairs(ts))
    @test all(isapprox(v[i], t^2 * A; atol=1e-14) for (i, t) in pairs(ts))
  end

  G = GreenFunction(zeros(2, 2, 1, 1), Symmetrical)
  for shape in ((1, 4), (3, 3))
    @test_throws DimensionMismatch kbsolve!(Returns(nothing), (out, args...) -> (out[1] = ones(shape)), [G], (0.0, 1.0))
  end
end

@testset "Many functions" begin
  # The memory grows at most linearly with the number of functions, also if their types differ
  function solve(n)
    G = [GreenFunction(fill(-1.0im, 1, 1), U) for U in (SkewHermitian, Symmetrical) for _ in 1:n]
    fv!(out, ts, w1, w2, i, j) = foreach(k -> out[k] = -im * k / n * G[k][i, j], eachindex(G))
    ts = kbsolve!(fv!, Returns(nothing), G, (0.0, 1.0)).t
    @test all(isapprox(g[i, 1], -im * cis(-k / n * t); atol=1e-6) for (k, g) in pairs(G) for (i, t) in pairs(ts))
  end
  solve(5)
  solve(50)
  @test (@allocated solve(50)) < 10 * (@allocated solve(5))
end

@testset "Callback" begin
  # The predictor and the corrector of the first step
  G, v = GreenFunction(ones(1, 1), Symmetrical), GreenFunction([3.0], OnePoint)
  Σ, calls, h = zeros(2, 2), [], 0.1
  callback(ts, w1, w2, i, j) = (push!(calls, (i, j)); Σ[i, j] = 2G[i, j])
  fv!(out, ts, w1, w2, i, j) = (out[1] = Σ[i, j])
  fd!(out, ts, w1, w2, i, j) = (out[1] = 2Σ[i, j])
  f1!(out, ts, w1, i) = (out[1] = G[i, i])
  kbsolve!(fv!, fd!, [G], (0.0, h); v0=[v], f1!, callback, dtini=h, atol=1.0, rtol=0.0)
  @test calls == [(1, 1), (2, 1), (2, 2), (2, 1), (2, 2)]
  @test G[2, 1] ≈ 1 + 2h + 2h^2
  @test G[2, 2] ≈ 1 + 4h + 8h^2
  @test v[2] ≈ 3 + h + 2h^2
end

@testset "Initial step" begin
  # Independent of the units
  for u in (0.125, 1.0, 8.0), ω in (1e-6, 1.0, 1e6)
    G = GreenFunction(fill(u, 1, 1), Symmetrical)
    fv!(out, args...) = (out[1] = u * ω)
    fd!(out, args...) = (out[1] = 2u * ω)
    ts = kbsolve!(fv!, fd!, [G], (0.0, 1 / ω); atol=1e-8u, rtol=1e-8).t
    @test ω * ts[2] ≈ 0.005
    @test G.data ≈ [u * (1 + ω * (t + s)) for t in ts, s in ts]
  end

  # Without any scale
  G = GreenFunction(ones(1, 1), Symmetrical)
  @test last(kbsolve!(Returns(nothing), Returns(nothing), [G], (1e12, 1e12 + 1)).t) == 1e12 + 1
end

@testset "Step size control" begin
  # At first order, the derivative 2tol t/h₀² yields the error tol (h/h₀)²
  h₀, tol = 0.3, 1e-3
  function solve(dtini; finite=Inf, tmax=10.0, kw...)
    v, trials = GreenFunction([0.0], OnePoint), Float64[]
    function f1!(out, ts, w1, i)
      push!(trials, last(ts))
      out[1] = last(ts) < finite ? 2tol / h₀^2 * last(ts) : NaN
    end
    ts = kbsolve!(nothing, nothing, GreenFunction[], (0.0, tmax); v0=[v], f1!, kmax=1, atol=tol, rtol=0,
                  dtini, qmin=1//4, qmax=2, γ=1//2, stop=ts -> length(ts) == 5, kw...).t
    @test length(v) == 5
    return ts, trials
  end
  ts, trials = solve(10.0; tmax=1.0)
  @test ts ≈ [0, 0.25, 0.4, 0.55, 0.7]
  @test unique(trials)[1:3] ≈ [0, 1, 0.25]
  _, trials = solve(0.5)
  @test unique(trials)[1:3] ≈ [0, 0.5, 0.15]   # Followed by γh₀
  ts, trials = solve(0.02)
  @test ts ≈ unique(trials) ≈ [0, 0.02, 0.06, 0.14, 0.29]
  ts, trials = solve(0.02; finite=0.2)
  @test unique(trials)[1:6] ≈ [0, 0.02, 0.06, 0.14, 0.29, 0.14 + 0.15 / 4]
  @test ts ≈ unique(trials)[[1, 2, 3, 4, 6]]
  ts, _ = solve(1.0; dtmax=0.1)
  @test ts ≈ 0:0.1:0.4
  # The second order is exact
  ts, trials = solve(0.05; kmax=2)
  @test ts ≈ unique(trials) ≈ [0, 0.05, 0.15, 0.35, 0.75]
end

@testset "Order control" begin
  # v′(t) = -|t|. The first-order error vanishes if the time-step is centered at the peak
  h, v = 2.0^-12, GreenFunction([0.0], OnePoint)
  f1!(out, ts, w1, i) = (out[1] = -abs(ts[i]))
  ts = kbsolve!(nothing, nothing, GreenFunction[], (-383h, 1.0); v0=[v], f1!, dtini=h, atol=1e-6, rtol=0).t
  @test ts[9] == -128h
  @test maximum(abs, v.data + (ts .* abs.(ts) .+ ts[1]^2) / 2) < 1e-5
end

@testset "Rejected steps" begin
  # Leave no trace
  function solve(dtini)
    G, v = GreenFunction(fill(1.0 + 0im, 1, 1), Symmetrical), GreenFunction([1.0], OnePoint)
    fv!(out, ts, w1, w2, i, j) = (out[1] = (-1 - 2im) * G[i, j] - sum(w1[k] * G[k, j] for k in 1:i) * v[j])
    fd!(out, ts, w1, w2, i, j) = (out[1] = -2G[i, i])
    f1!(out, ts, w1, i) = (out[1] = -sum(w1[k] * v[k] for k in 1:i))
    return kbsolve!(fv!, fd!, [G], (0.0, 1.0); v0=[v], f1!, dtini, atol=1e-8, rtol=1e-6).t, G.data, v.data
  end
  rejected = solve(1.0)
  @test rejected == solve(rejected[1][2])

  # The rhs is not finite at the corrected value
  v = GreenFunction([1.0], OnePoint)
  f1!(out, ts, w1, i) = (out[1] = v[i] > 2.25 ? NaN : v[i])
  ts = kbsolve!(nothing, nothing, GreenFunction[], (0.0, 1.0); v0=[v], f1!, dtini=1.0, atol=1.0, rtol=0, stop=ts -> length(ts) == 2).t
  @test 0 < ts[2] < 1
  @test v[2] ≈ 1 + ts[2] + ts[2]^2 / 2

  # The Adams error already rejects the first correction, v(1) = -1/2.
  v = GreenFunction([1.0], OnePoint)
  positive!(out, ts, w1, i) = (out[1] = -3ts[i] * sqrt(v[i]))
  callback(ts, w1, w2, i, j) = sqrt(v[i])
  ts = kbsolve!(nothing, nothing, GreenFunction[], (0.0, 1.0); v0=[v], f1! = positive!, callback,
                dtini=1.0, rtol=1e-4, atol=1e-6).t
  @test last(ts) == 1
  @test maximum(abs, v.data - (1 .- 3ts.^2 / 4).^2) < 1e-4

  # The rejected step is one ulp and the reduced step rounds back to it.
  t0, calls = 1e12, Ref(0)
  v = GreenFunction([0.0], OnePoint)
  function linear!(out, ts, w1, i)
    calls[] += 1
    out[1] = 2(ts[i] - t0)
  end
  solve_small(; kw...) = kbsolve!(nothing, nothing, GreenFunction[], (t0, t0 + 1); v0=[v], f1! = linear!,
                                  stop=ts -> length(ts) == 2 || calls[] > 10, kw...).t
  ts = @test_logs (:warn, r"cannot advance time") solve_small()
  @test ts == [t0]
  @test v.data == [0.0]

  # With two ulps there is still one possible retry.
  @test solve_small(dtini=2eps(t0), atol=3eps(t0)^2, γ=0.9) == [t0, nextfloat(t0)]
end

@testset "Relative tolerance only" begin
  for retire in (0, 0.01)
    G, zero = GreenFunction(ones(1, 1), Symmetrical), GreenFunction(zeros(1, 1), Symmetrical)
    fv!(out, ts, w1, w2, i, j) = (out[1] = -0.3G[i, j]; out[2] = -0.3zero[i, j])
    fd!(out, ts, w1, w2, i, j) = (out[1] = -0.6G[i, j]; out[2] = -0.6zero[i, j])
    ts = kbsolve!(fv!, fd!, [G, zero], (0.0, 20.0); atol=0, rtol=1e-6, retire).t
    @test all(isapprox(G[i, j], exp(-0.3 * (t + s)); rtol=2e-6) for (i, t) in pairs(ts), (j, s) in pairs(ts))
    @test iszero(zero)
  end
end

@testset "Resizing" begin
  for n in (1, 600)
    G, v, sizes = GreenFunction(ones(n, n), Symmetrical), GreenFunction(zeros(1), OnePoint), Int[]
    callback(ts, w1, w2, i, j) = push!(sizes, size(G, 1))
    ts = kbsolve!((out, args...) -> (out[1] = 1), (out, args...) -> (out[1] = 2), [G], (0.0, 512.0);
                  v0=[v], f1! =(out, args...) -> (out[1] = 1), callback, dtini=1.0, dtmax=1.0, atol=1.0).t
    @test ts == 0:512
    @test v.data ≈ ts
    @test G.data ≈ 1 .+ ts .+ ts'
    @test length(unique(sizes)) < 32
  end
end

@testset "Invalid problems" begin
  G = GreenFunction(ones(2, 2), Symmetrical)
  solve(rhs, times; kw...) = kbsolve!((out, ts, args...) -> (out[1] = rhs(last(ts))), Returns(nothing), [G], times; kw...)
  @test_throws AssertionError solve(zero, ([0.0, 0.0], 1.0))
  @test_throws AssertionError solve(zero, (1.0, 0.0))
  @test_throws AssertionError solve(zero, (0.0, 1.0); kmax=0)
  @test_throws AssertionError solve(zero, (0.0, 1.0); v0=[GreenFunction([1.0], OnePoint)])
  @test_throws AssertionError kbsolve!(nothing, nothing, [GreenFunction(fill(SVector(1.0), 2, 1, 1), Symmetrical)], (0.0, 1.0))
  @test_logs (:warn, r"cannot advance time from 1\.0e12") solve(zero, (1e12, 1e12 + 1); dtmax=1e-10)

  # Keeps the solution until then
  ts = (@test_logs (:warn, r"cannot advance time from 0\.5") solve(t -> t > 0.5 ? NaN : 1.0, (0.0, 1.0); dtini=1.0)).t
  @test last(ts) ≈ 0.5
  @test size(G) == (length(ts), length(ts))
  @test all(isfinite, G)
end

@testset "Error control of the Volterra integrals" begin
  # A pulse that only appears in the integrals
  pulse(t, a) = sech((t - 2) / a)^2 / a
  area(t, a) = tanh((t - 2) / a) + tanh(2 / a)
  for a in (0.05, 0.3), rtol in (1e-6, 1e-8)
    errors = map(1:9) do n
      v = GreenFunction([1.0], OnePoint)
      f1!(out, ts, w1, i) = (out[1] = area(ts[i], a) - sum(w1[k] * pulse(ts[k], a) * v[k] for k in eachindex(w1)))
      ts = kbsolve!(nothing, nothing, GreenFunction[], (0.0, 4.0); v0=[v], f1!, atol=rtol, rtol, dtini=n * 1e-6, dtmax=0.1).t
      @test length(ts) < 200
      maximum(abs, v.data .- 1)
    end
    # An unlucky alignment can hide the pulse even when the median is small.
    @test maximum(errors) < 20rtol
  end

  # Close to the diagonal and in the first columns
  for near in (true, false)
    G = GreenFunction(ones(1, 1), Symmetrical)
    function fv!(out, ts, w1, w2, i, j)
      w, x = near ? (w2, exp(-(ts[i] - ts[j])^2)) : (w1, exp(-10ts[j]^2))
      out[1] = x * (area(ts[length(w)], 0.1) - sum(w[k] * pulse(ts[k], 0.1) * G[k, j] for k in eachindex(w)))
    end
    kbsolve!(fv!, Returns(nothing), [G], (0.0, 4.0); atol=1e-6, rtol=1e-6, dtmax=0.1)
    @test maximum(abs, G.data .- 1) < 1e-5
  end

  # In between
  G = GreenFunction(ones(1, 1), Symmetrical)
  function inner!(out, ts, w1, w2, i, j)
    out[1] = integrate((k, l) -> ts[k]^2 * ts[l], ts, j:i, j) - ts[j] * (ts[i]^3 - ts[j]^3) / 3
  end
  kbsolve!(inner!, Returns(nothing), [G], (0.0, 2.0); kmax=1, atol=1e-8, rtol=1e-6)
  @test maximum(abs, G.data .- 1) < 1e-4
end

@testset "Jumps in time" begin
  # v′ = iω(t)v and v′ = -ω(t)∫ω(s)v(s)ds, where ω has the integral Ω
  for a in (2.1, 2.4823, 3.3), rtol in (1e-4, 1e-6, 1e-8)
    ω(t) = t < a ? 1 : 3
    Ω(t) = max(t, 3t - 2a)
    v = [GreenFunction([1.0 + 0im], OnePoint), GreenFunction([1.0], OnePoint)]
    function f1!(out, ts, w, i)
      out[1] = im * ω(ts[i]) * v[1][i]
      out[2] = -ω(ts[i]) * integrate(k -> ω(ts[k]) * v[2][k], ts, 1:i)
    end
    ts = kbsolve!(nothing, nothing, GreenFunction[], (0.0, 5.0); v0=v, f1!, atol=rtol, rtol).t
    @test maximum(abs, v[1].data - cis.(Ω.(ts))) < 50rtol
    @test maximum(abs, v[2].data - cos.(Ω.(ts))) < 500rtol
  end
end

@testset "Order of the Volterra integrals" begin
  # The integral is exact from the order 4 on, which allows larger time-steps
  v = GreenFunction([1.0], OnePoint)
  f1!(out, ts, w1, i) = (out[1] = integrate(k -> ts[k]^4, ts, 1:i) - ts[i]^5 / 5)
  times(kmax) = kbsolve!(nothing, nothing, GreenFunction[], (0.0, 10.0); v0=[v], f1!, atol=1e-6, rtol=1e-6, kmax).t
  @test length(times(3)) > 100
  @test length(times(4)) < 40
  @test v.data ≈ ones(length(v.data)) atol=1e-4
end

@testset "Volterra integral across a cusp" begin
  # ∂ₜG(t,s) = 1 - ∫₀ᵗ G(r,s) dr, where G(r,s) has a cusp at r = s
  function solve(tmax, rtol; t0=0.0, G=GreenFunction(ones(1, 1), Symmetrical))
    function fv!(out, ts, w1, w2, i, j)
      out[1] = 1 - integrate((k, l) -> G[k, l], ts, 1:i, j)
    end
    ts = kbsolve!(fv!, Returns(nothing), [G], (t0, tmax); atol=rtol/10, rtol).t
    v(t) = 1 / 2 + cos(sqrt(2) * t) / 2 - sin(sqrt(2) * t) / sqrt(2)
    @test maximum(abs, G.data - [cos(t - s) + v(min(t, s)) * sin(abs(t - s)) for t in ts, s in ts]) < 10rtol
    return ts, G
  end

  # A fourth-order method would need 100^(1/4) = 3.2 times more time-steps
  steps = [length(first(solve(12.0, rtol))) for rtol in (1e-6, 1e-8, 1e-10)]
  @test steps[1] < 100
  @test all(steps[2:3] .< 1.8 .* steps[1:2])

  # Coarse tolerances and a restart
  foreach(rtol -> solve(30.0, rtol), (1e-2, 6e-3, 4e-3))
  t0, G = solve(2.0, 1e-6)
  solve(4.0, 1e-6; t0, G)
end

@testset "Volterra integral across a jump" begin
  # ∂ₜG(t,s) = A G(t,s) + ∫ₛᵗ B G(r,s) C dr with G(t,s) = F(t-s) for t > s, where F′ = A F + B Y C and Y′ = F
  A, B, C = [0.05 0.1; 0.1 -0.05], -[1.0 0.2; 0.2 0.6], [0.8 -0.3; -0.3 1.2]
  F₀ = im * [1.0 0.2; 0.2 0.5]
  M = [kron(I(2), A) kron(transpose(C), B); I(4) zeros(4, 4)]
  F(t) = reshape((exp(t * M) * [vec(F₀); zeros(4)])[1:4], 2, 2)

  G = GreenFunction(reshape(F₀, 2, 2, 1, 1), SkewHermitian)
  fv!(out, ts, w1, w2, i, j) = (out[1] = A * G[i, j] + integrate((k, l) -> B * G[k, l] * C, ts, j:i, j))
  ts = kbsolve!(fv!, Returns(nothing), [G], (0.0, 1.0); atol=1e-7, rtol=1e-7).t
  @test all(isapprox(G[i, j], F(ts[i] - ts[j]); atol=1e-6) for i in eachindex(ts) for j in 1:i)
end

@testset "Time-dependent coupling" begin
  # ∂ₜG(t,s) = -g(t) ∫ₛᵗ g(r) G(r,s) dr with G(t,s) = cos(θ(t) - θ(s)) for t > s, where θ′ = g is a jump or a pulse
  a, b = 2.25, 0.3
  jump = (t -> t < a ? 0.3 : 1.2, t -> 0.3t + 0.9max(t - a, 0))
  pulse = (t -> 0.3 + 0.9sech((t - a) / b)^2, t -> 0.3t + 0.9b * tanh((t - a) / b))

  for (g, θ) in (jump, pulse), rtol in (1e-4, 1e-6)
    G = GreenFunction(ones(1, 1), Retarded)
    fv!(out, ts, w1, w2, i, j) = (out[1] = -g(ts[i]) * integrate((k, l) -> g(ts[k]) * G[k, l], ts, j:i, j))
    ts = kbsolve!(fv!, Returns(nothing), [G], (0.0, 5.0); atol=rtol / 100, rtol, dtmax=0.2).t
    @test all(isapprox(G[i, j], cos(θ(ts[i]) - θ(ts[j])); atol=5rtol) for i in eachindex(ts) for j in 1:i)
  end
end
