module SplitQuadratureTests
using KadanoffBaym, Test, LinearAlgebra
const KB = KadanoffBaym

@testset "Bounded quadrature" begin
  T=Rational{BigInt}
  for n in 2:7
    t=T.(0:n-1)
    for panel in (false,true)
      a=panel ? t[end-1] : t[1];b=t[end]
      w=KB.bounded_integration_weights(t,a,b;panel)
      @test sum(abs,w)<=256*(b-a)
      for p in 0:n-1
        @test dot(w,t.^p)==(b^(p+1)-a^(p+1))/(p+1)
      end
    end
  end
  for t in (T[0,1//10^15,1//10^12,1//10^9,1//10^6,1//100,1],T[0,1,2,3,4,5,5+1//10^15])
    for panel in (false,true)
      a=panel ? t[end-1] : t[1];b=t[end]
      w=KB.bounded_integration_weights(t,a,b;panel)
      @test sum(abs,w)<=256*(b-a)
      @test sum(w)==b-a
      @test dot(w,t)==(b*b-a*a)/2
    end
  end
  for t in (T.(0:12)./12, T[0,1//10^15,1//10^12,1//10^9,1//10^6,1//100,1,11//10,12//10,2,21//10])
    for k in 1:6
      ws=KB.initialize_weights(t,k,:split)
      d=Vector{Vector{T}}()
      for n in eachindex(t)
        KB.split_corrections!(d,t[1:n],ws[1:n],k)
        for j in 1:n
          w=KB.SplitWeights(ws[n],d[j],max(1,j-k)-1)
          direct=[KB.initialize_weights(t[1:j],k,:split)[end];zeros(T,n-j)]
          direct[j:n].+=KB.initialize_weights(t[j:n],k,:split)[end]
          @test w==direct
          @test sum(abs,w)<=256*(t[n]-t[1])
          @test dot(w,abs.(t[1:n].-t[j]))==((t[j]-t[1])^2+(t[n]-t[j])^2)/2
        end
      end
      for endpoint in (t[end]+1//10,t[end]+1//100,t[end]+1//1000)
        trial=[t;endpoint];w=KB.initialize_weights(trial,k,:split)
        KB.split_corrections!(d,trial,w,k)
        @test d==KB.split_corrections!(Vector{Vector{T}}(),trial,w,k)
      end
    end
  end
end

@testset "Floating point bounds on graded grids" begin
  for T in (Float32, Float64), scale in T.((1e-8, 1.0, 1e8))
    ts = scale .* T[0, 1e-20, 1e-12, 1e-6, 0.1, 0.5, 1.0]
    for panel in (false, true)
      a = panel ? ts[end-1] : ts[1]
      w = KB.bounded_integration_weights(ts, a, ts[end]; panel)
      @test all(isfinite, w)
      @test sum(abs, w) <= 256 * (ts[end] - a)
      @test sum(w) ≈ ts[end] - a rtol=256eps(T)
      @test dot(w, ts ./ scale) ≈ (ts[end]^2 - a^2) / (2scale) rtol=256eps(T)
    end
  end
end

@testset "Split Volterra accuracy and step count" begin
  G = GreenFunction(ones(1, 1), Symmetrical)
  fv!(out, ts, w1, w2, i, j) = (out[1] = 1 - sum(w1[k] * G[k, j] for k in eachindex(w1)); nothing)
  fd!(out, args...) = (out[1] = 0; nothing)
  sol = kbsolve!(fv!, fd!, [G], (0.0, 4.0); quadrature=:split,
                atol=1e-8, rtol=1e-6, dtmax=0.2, stop=ts -> length(ts) > 200)
  v(t) = 1/2 + cos(sqrt(2)*t)/2 - sin(sqrt(2)*t)/sqrt(2)
  error = maximum(abs(G[i, j] - cos(t-s) - v(min(t,s))*sin(abs(t-s)))
                  for (i,t) in enumerate(sol.t), (j,s) in enumerate(sol.t))
  @test sol.t[end] == 4.0
  @test length(sol.t) <= 200
  @test error < 1e-5
end

@testset "Split two-time continuation preserves the accepted history" begin
  G = GreenFunction(ones(1, 1), Symmetrical)
  fv!(out, ts, w1, w2, i, j) = (out[1] = 1 - sum(w1[k] * G[k, j] for k in eachindex(w1)); nothing)
  fd!(out, args...) = (out[1] = 0; nothing)
  first = kbsolve!(fv!, fd!, [G], (0.0, 2.0); quadrature=:split,
                   atol=1e-8, rtol=1e-6, dtmax=0.2)
  saved = copy(G.data)
  second = kbsolve!(fv!, fd!, [G], (first.t, 4.0); quadrature=:split,
                    atol=1e-8, rtol=1e-6, dtmax=0.2)
  n = length(first.t)
  v(t) = 1/2 + cos(sqrt(2)*t)/2 - sin(sqrt(2)*t)/sqrt(2)
  error = maximum(abs(G[i, j] - cos(t-s) - v(min(t,s))*sin(abs(t-s)))
                  for (i,t) in enumerate(second.t), (j,s) in enumerate(second.t))
  @test second.t[end] == 4.0
  @test G.data[1:n, 1:n] == saved
  @test error < 1e-5
end

@testset "Split Volterra continuation preserves integration accuracy" begin
  for tol in (1e-6, 1e-9)
    G = GreenFunction(ones(1, 1), Symmetrical)
    v = GreenFunction([1.0], OnePoint)
    f0!(out, ts, w1, w2, t1, t2) = (out[1] = 0; nothing)
    f1!(out, ts, w, t) = (out[1] = 1 - sum(w[i] * v[i] for i in eachindex(w)); nothing)

    first = kbsolve!(f0!, f0!, [G], (0.0, 1.0); v0=[v], f1!, quadrature=:split, atol=tol, rtol=tol)
    second = kbsolve!(f0!, f0!, [G], (first.t, 2.0); v0=[v], f1!, quadrature=:split, atol=tol, rtol=tol)
    @test second.t[end] == 2.0
    @test maximum(abs.(v.data .- cos.(second.t) .- sin.(second.t))) < 20tol
  end
end

@testset "Split matrix memory integrals on restart" begin
  A = [0.05 0.1; 0.1 -0.05]
  B = -[1.0 0.2; 0.2 0.6]
  C = [0.8 -0.3; -0.3 1.2]
  F₀ = im * [1.0 0.2; 0.2 0.5]
  # F′ = AF + BYC, Y′ = F gives G(t, s) = F(t - s) on the lower triangle.
  M = [kron(Matrix{Float64}(I, 2, 2), A) kron(transpose(C), B);
    Matrix{Float64}(I, 4, 4) zeros(4, 4)]
  F(t) = reshape((exp(t * M) * [vec(F₀); zeros(ComplexF64, 4)])[1:4], 2, 2)
  G = GreenFunction(reshape(copy(F₀), 2, 2, 1, 1), SkewHermitian)
  function fv!(out, ts, w1, w2, i, j)
    integral = sum(w1[s] * G[s, j] for s in eachindex(w1)) -
      sum(w2[s] * G[s, j] for s in eachindex(w2))
    out[1] .= A * G[i, j] + B * integral * C
    return nothing
  end
  fd!(out, args...) = (out[1] .= 0; nothing)
  opts = (; quadrature=:split, atol=1e-7, rtol=1e-7, dtini=0.6)
  first = kbsolve!(fv!, fd!, [G], (0.0, 0.4); opts...)
  sol = kbsolve!(fv!, fd!, [G], (first.t, 1.0); opts...)
  n = length(sol.t)
  @test G[1, n] == -adjoint(G[n, 1])
  @test sol.t[end] == 1.0
  @test maximum(norm(G[i, j] - F(sol.t[i] - sol.t[j])) for i in 1:n for j in 1:i) < 1e-5
end

@testset "Nonlinear split memory integral" begin
  # The exact solution 1 + |t - s| has a cusp across the diagonal.
  errors = Float64[]
  for h in (1/16, 1/32, 1/64)
    G = GreenFunction(ones(1, 1), Symmetrical)
    function fv!(out, ts, w1, w2, i, j)
      integral = ((1 + ts[j])^3 + (1 + ts[i] - ts[j])^3 - 2) / 3
      out[1] = 1 + sum(w1[s] * G[s, j]^2 for s in eachindex(w1)) - integral
      return nothing
    end
    fd!(out, args...) = (out[1] = 0; nothing)
    sol = kbsolve!(fv!, fd!, [G], (0.0, 1.0);
      quadrature=:split, atol=1e3, rtol=1e3, dtini=h, dtmax=h)
    push!(errors, maximum(abs(G[i, j] - 1 - abs(t - s))
      for (i, t) in enumerate(sol.t), (j, s) in enumerate(sol.t)))
  end
  @test all(errors[1:end-1] .> 4 .* errors[2:end])
  @test errors[end] < 1e-5
end

end # module
