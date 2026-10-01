module QuadratureTests
using KadanoffBaym, LinearAlgebra, Test

@testset "Volterra quadrature" begin
  @testset "Lagrange interval weights" begin
    T = Rational{BigInt}
    ts = T[2, 1, 0]
    for (a, b) in ((0, 1), (1, 2), (1//3, 4//3), (1, 0), (2, 2))
      a, b = T(a), T(b)
      w = KadanoffBaym.integration_weights(ts, a, b)
      for p in 0:2
        @test sum(w .* ts.^p) == (b^(p+1) - a^(p+1)) / (p+1)
      end
      @test w == KadanoffBaym.integration_weights(ts, a, (a+b)/2) +
                 KadanoffBaym.integration_weights(ts, (a+b)/2, b)
    end
    @test KadanoffBaym.integration_weights(ts, T(0), T(1)) == T[-1//12, 2//3, 5//12]
    @test KadanoffBaym.integration_weights(T[2], T(0), T(1)) == T[1]
  end

  @testset "Polynomial moments" begin
    for T in (Float32, Float64), scale in T.((1e-8, 1.0, 1e8))
      for x in (T.(0:6), T.([0, 0.2, 0.7, 1.5, 2.5, 4, 6]))
        ts = scale .* x
        ws = reverse!(KadanoffBaym.integration_weights(reverse(ts), ts[end-1], ts[end]))
        for p in 0:6
          exact = (Float64(x[end])^(p+1) - Float64(x[end-1])^(p+1)) / (p+1)
          @test sum(ws .* x.^p) / scale ≈ exact rtol=200eps(T)
        end
      end
    end
  end

  @testset "Constant and linear rules" begin
    ts = [0.0, 0.2, 0.7, 1.5]
    ws = KadanoffBaym.initialize_weights(ts)
    for i in eachindex(ts)
      @test sum(ws[i]) ≈ ts[i] - ts[1]
      @test sum(ws[i] .* ts[1:i]) ≈ (ts[i]^2 - ts[1]^2) / 2
    end
    @test KadanoffBaym.update_weights([0.0], [2.0, 5.0], 0) == [0.0, 3.0]
    @test KadanoffBaym.update_weights([0.0], [2.0, 5.0], 1) == [1.5, 1.5]
    @test KadanoffBaym.update_weights(ws[end], [ts; 2.0], 3)[1] == ws[end][1]
  end

  @testset "Changes of time units and origin" begin
    x = Float64.(0:6)
    w = reverse!(KadanoffBaym.integration_weights(reverse(x), x[end-1], x[end]))
    for scale in (1e-50, 1e50)
      @test reverse!(KadanoffBaym.integration_weights(scale .* reverse(x), scale*x[end-1], scale*x[end])) ./ scale ≈ w
    end
    @test reverse!(KadanoffBaym.integration_weights(1e12 .+ reverse(x), 1e12+x[end-1], 1e12+x[end])) ≈ w
  end

  @testset "Short final panels" begin
    for (T, h) in ((Float32, 1f-12), (Float64, 1e-70))
      ts = T[-5, -4, -3, -2, -1, 0, h]
      ws = reverse!(KadanoffBaym.integration_weights(reverse(ts), ts[end-1], ts[end]))
      x = Rational{BigInt}.(ts)
      reference = [t^(j - 1) for j in 1:7, t in x] \ [x[end]^j / j for j in 1:7]
      @test all(isfinite, ws)
      @test all(isapprox.(ws, T.(reference); rtol=32eps(T), atol=zero(T)))
      @test sum(ws) ≈ h
      @test sum(ws .* ts) ≈ h^2 / 2
    end
  end

  @testset "Clustered initial-history nodes stay distinct" begin
    for (T, h) in ((Float32, 1f-12), (Float64, 1e-70))
      ts = T[-5, -4, -3, -2, -1, 0, h]
      ws = KadanoffBaym.initialize_weights(ts, 6)[end]
      x = Rational{BigInt}.(ts)
      reference = [t^(j - 1) for j in 1:7, t in x] \ [(x[end]^j - x[1]^j) / j for j in 1:7]
      @test all(isfinite, ws)
      @test all(isapprox.(ws, T.(reference); rtol=2048eps(T), atol=zero(T)))
    end
  end

  @testset "Initial history integrates polynomial moments" begin
    ts = [-0.7, -0.42, -0.15, 0.1, 0.36, 0.55, 0.92, 1.4]
    for k in 1:6
      ws = KadanoffBaym.initialize_weights(ts, k)
      for i in eachindex(ts), p in 0:min(k, i - 1)
        exact = (ts[i]^(p + 1) - ts[1]^(p + 1)) / (p + 1)
        @test sum(ws[i] .* ts[1:i].^p) ≈ exact atol=2e-14 rtol=5e-12
      end
    end
  end
end

@testset "Startup quadrature does not retain a first-panel bias" begin
  G = GreenFunction(zeros(1, 1), Symmetrical)
  f!(out, ts, w1, w2, t1, t2) = (out[1] = sum(w1 .* ts[1:t1].^2); nothing)
  tol = 1e-10
  sol = kbsolve!(f!, f!, [G], (0.0, 1.0); atol=tol, rtol=tol, dtini=0.1, dtmax=0.2)
  @test abs(G[end, 1] - 1 / 12) <= 5tol
  for i in eachindex(sol.t), p in 0:min(2, i - 1)
    @test sum(sol.w[i] .* sol.t[1:i].^p) ≈ sol.t[i]^(p+1) / (p+1) atol=1e-15 rtol=1e-12
  end
end

@testset "Lowest Adams order retains trapezoidal quadrature" begin
  G = GreenFunction(zeros(1, 1), Symmetrical)
  v = GreenFunction([0.0], OnePoint)
  f0!(out, args...) = (out[1] = 0; nothing)
  f1!(out, ts, w, t) = (out[1] = sum(w .* ts[1:t]); nothing)
  tol = 1e-6
  sol = kbsolve!(f0!, f0!, [G], (0.0, 1.0); v0=[v], f1!, kmax=1,
                 atol=tol, rtol=tol, dtini=0.01, dtmax=0.1)
  @test abs(v[end] - 1 / 6) < 2tol
  @test sum(sol.w[end] .* sol.t) ≈ 1 / 2
end

@testset "Piecewise weights preserve causal branch quadrature" begin
  t = Rational{BigInt}.([-1//2, -1//5, 0, 1//3, 4//5, 9//10, 91//100, 911//1000, 13//10])
  ws = KadanoffBaym.initialize_weights(t, 2, :piecewise)
  split = Vector{Vector{eltype(t)}}()
  for i in 3:length(t)
    KadanoffBaym.piecewise_weights!(split, t, ws[i])
    for j in 2:(i - 1)
      w = split[j]
      direct = [KadanoffBaym.initialize_weights(t[1:j], 2, :piecewise)[end]; zeros(eltype(t), i - j)]
      direct[j:i] .+= KadanoffBaym.initialize_weights(t[j:i], 2, :piecewise)[end]
      @test w == direct
      @test sum(w .* abs.(t[1:i] .- t[j])) == ((t[j] - t[1])^2 + (t[i] - t[j])^2) / 2
    end
  end

  for n in (8, 16, 32, 64)
    t = Rational{BigInt}.(0:n) ./ n
    j = n ÷ 2 + 1
    ws = KadanoffBaym.initialize_weights(t, 2, :piecewise)
    w = KadanoffBaym.piecewise_weights!(Vector{Vector{eltype(t)}}(), t, ws[end])[j]
    f = [1 + abs(s - t[j]) + (s <= t[j] ? 1 : 2) * (s - t[j])^2 for s in t]
    @test sum(w .* f) - 11//8 == 1//(2n^3)
  end

  for T in (Float32, Float64)
    t = T[0, 0.1, 0.3, 0.7, 1.0]
    ws = KadanoffBaym.initialize_weights(t, 2, :piecewise)
    split = KadanoffBaym.piecewise_weights!(Vector{Vector{T}}(), t, ws[5])
    w = split[3]
    @test sum(w) ≈ t[end]
    @test dot(w, t) ≈ t[end]^2 / 2
    @test split[1] == split[5] == ws[5]
    @test split[1] !== ws[5]
  end
end

@testset "Causal panel selection on arbitrary grids" begin
  T = Rational{BigInt}
  for t in (T.([0, 1//10, 11//100, 12//100, 1, 11//10, 10]),
            T.([0, 1//10000, 1//10, 2//10, 20001//100000, 3//10, 1]))
    for n in 2:length(t)
      l, q, δ = KadanoffBaym.piecewise_panel(t[1:n])
      h = t[n] - t[n - 1]
      x = [t[l], t[n - 1], t[n]]
      @test sum(q) == h
      @test sum(q .* x) == (t[n]^2 - t[n - 1]^2) / 2
      @test sum(abs, q) <= 7h / 6
      @test sum(δ) == 0
      if !iszero(δ[1])
        @test sum(q .* x.^2) == (t[n]^3 - t[n - 1]^3) / 3
        d = t[n - 1] - t[l]
        @test (t[n]^4 - t[n - 1]^4) / 4 - sum(q .* x.^3) == -h^3 * (h + 2d) / 12
      end
    end
  end

  for T in (Float32, Float64)
    t = T[0, 0.01, 0.02, 0.1, nextfloat(T(0.1)), 0.11, 0.12]
    w = KadanoffBaym.initialize_weights(t, 2, :piecewise)[end]
    @test sum(abs, w) <= 7t[end] / 6
    @test sum(w) ≈ t[end] rtol=4eps(T)
    @test sum(w .* t) ≈ t[end]^2 / 2 rtol=4eps(T)
  end

  errors = Float64[]
  for n in (16, 32, 64)
    t = sort!([collect(range(0, 1; length=n + 1)); nextfloat(0.5); nextfloat(nextfloat(0.5))])
    w = KadanoffBaym.initialize_weights(t, 2, :piecewise)[end]
    push!(errors, abs(sum(w .* exp.(t)) - expm1(1)))
  end
  @test all(7 .< errors[1:2] ./ errors[2:3] .< 9)
end

@testset "Piecewise weights depend only on the current grid" begin
  t = Rational{BigInt}.([0, 1//10, 11//100, 12//100])
  split = Vector{Vector{eltype(t)}}()
  for endpoint in (1, 1//5, 1//2, 1//5)
    trial = [t; endpoint]
    base = KadanoffBaym.initialize_weights(trial, 2, :piecewise)[end]
    saved = copy(base)
    KadanoffBaym.piecewise_weights!(split, trial, base)
    @test base == saved
    @test split == KadanoffBaym.piecewise_weights!(Vector{Vector{eltype(t)}}(), trial, base)
    for j in 2:length(t)
      w = split[j]
      direct = [KadanoffBaym.initialize_weights(trial[1:j], 2, :piecewise)[end]; zeros(eltype(t), length(trial) - j)]
      direct[j:end] .+= KadanoffBaym.initialize_weights(trial[j:end], 2, :piecewise)[end]
      @test w == direct
    end
  end
  base = KadanoffBaym.initialize_weights(t[1:3], 2, :piecewise)[end]
  KadanoffBaym.piecewise_weights!(split, t, base)
  @test length(split) == 3
  @test all(w -> length(w) == 3, split)
  @test split[1] == split[end] == base
end

end # module
