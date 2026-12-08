module QuadratureTests
using KadanoffBaym, LinearAlgebra, Test

@testset "Volterra quadrature" begin
  @testset "Unknown quadrature rules are rejected" begin
    G = GreenFunction(ones(1, 1), Symmetrical)
    f!(out, args...) = (out[1] = 0; nothing)
    @test_throws ArgumentError kbsolve!(f!, f!, [G], (0.0, 1.0); quadrature=:piecewise)
  end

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

end # module
