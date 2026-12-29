function integrate(x::AbstractVector, y::AbstractVector)
  if isone(length(y))
    return zero(first(y))
  end
  @inbounds retval = (x[2] - x[1]) * (y[1] + y[2])
  @inbounds @fastmath @simd for i in 2:(length(y)-1)
    retval += (x[i+1] - x[i]) * (y[i] + y[i+1])
  end
  return 1 // 2 * retval
end

function compute(A, B, ts)
  l = zero(lesser(A))
  for i in 1:size(l, 1)
    for j in 1:size(l, 2)
      l[i,j] += integrate(ts, greater(A)[i, 1:i] .* lesser(B)[1:i, j])
      l[i,j] -= integrate(ts, lesser(A)[i, 1:i] .* lesser(B)[1:i, j])
      l[i,j] += integrate(ts, lesser(A)[i, 1:j] .* lesser(B)[1:j, j])
      l[i,j] -= integrate(ts, lesser(A)[i, 1:j] .* greater(B)[1:j, j])
    end
  end
  
  g = zero(greater(A))
  for i in 1:size(g, 1)
    for j in 1:size(g, 2)
      g[i,j] += integrate(ts, greater(A)[i, 1:i] .* greater(B)[1:i, j])
      g[i,j] -= integrate(ts, lesser(A)[i, 1:i] .* greater(B)[1:i, j])
      g[i,j] += integrate(ts, greater(A)[i, 1:j] .* lesser(B)[1:j, j])
      g[i,j] -= integrate(ts, greater(A)[i, 1:j] .* greater(B)[1:j, j])
    end
  end
  
  TimeOrderedGreenFunction(l, g)
end

N = 100

# Suppose a non-equidistant time-grid
ts = sort(N*rand(N));

# And 2 time-ordered GFs defined on that grid
a = let
  x = rand(ComplexF64,N,N)
  y = rand(ComplexF64,N,N)
  TimeOrderedGreenFunction(x - x', y - y') # Skew-symmetric L and G components
end
b = let
  x = rand(ComplexF64,N,N)
  y = rand(ComplexF64,N,N)
  TimeOrderedGreenFunction(x - x', y - y') # Skew-symmetric L and G components
end

weights(ts) = let
  ws = KadanoffBaym.TimeGrid(ts, 1).w # Trapezium rule
  reduce(hcat, [[w; zeros(length(ts) - length(w))] for w in ws]) |> UpperTriangular
end
dts = weights(ts)
⋆(a, b) = conv(a, b, dts)

@testset "Langreth's rules" begin
  @test greater(a ⋆ b) ≈ greater(compute(a, b, ts))
  @test lesser(a ⋆ b) ≈ lesser(compute(a, b, ts))
  @test retarded(a ⋆ b) ≈ retarded(compute(a, b, ts))
  @test advanced(a ⋆ b) ≈ advanced(compute(a, b, ts))
  @test greater(a ⋆ b ⋆ a) ≈ greater(compute(compute(a, b, ts), a, ts))
  @test lesser(a ⋆ b ⋆ a) ≈ lesser(compute(compute(a, b, ts), a, ts))
  @test retarded(a ⋆ b ⋆ a) ≈ retarded(compute(compute(a, b, ts), a, ts))
  @test lesser((im * a) ⋆ b) ≈ im * lesser(a ⋆ b)
  @test greater(a ⋆ (im * b)) ≈ im * greater(a ⋆ b)
  @test greater(a ⋆ (a + b)) ≈ greater(a ⋆ a) + greater(a ⋆ b)
  @test_throws DimensionMismatch conv(a, b, UpperTriangular(ones(1, 1)))
  @test greater(conv(a, b, KadanoffBaym.TimeGrid(ts, 1).w)) == greater(a ⋆ b) # As returned by `kbsolve!`
end

@testset "Convolution of polynomials" begin
  ts = [0.0, 0.07, 0.15, 0.38, 0.9, 1.3, 2.0]
  A = TimeOrderedGreenFunction([im + 0 * t * s for t in ts, s in ts], [-im + 0 * t * s for t in ts, s in ts])
  B = TimeOrderedGreenFunction([im * (t + s) for t in ts, s in ts], [0im * (t + s) for t in ts, s in ts])
  C = conv(A, B, weights(ts))
  @test lesser(C) ≈ [t^2 + 2t * s - 3s^2 / 2 for t in ts, s in ts]
  @test greater(C) ≈ [3s^2 / 2 for t in ts, s in ts]
  @test retarded(C) ≈ [t >= s ? 3s^2 - t^2 - 2t * s : 0.0 for t in ts, s in ts]
  @test advanced(C) ≈ [t <= s ? t^2 + 2t * s - 3s^2 : 0.0 for t in ts, s in ts]
end

@testset "Matrices that do not commute" begin
  ts, M, N = [0.0, 0.1, 0.4, 0.8], [1 2im; 3 4], [2im 1; 0 3]
  A = TimeOrderedGreenFunction([(1 + t) * M + s * N for t in ts, s in ts], [t * s * M + (2 + t) * N for t in ts, s in ts])
  B = TimeOrderedGreenFunction([t * N + (1 + s) * M for t in ts, s in ts], [t * M - s * N for t in ts, s in ts])
  @test all(lesser(conv(A, B, weights(ts))) .≈ lesser(compute(A, B, ts)))
  @test all(greater(conv(A, B, weights(ts))) .≈ greater(compute(A, B, ts)))
end
