@testset "Adams coefficients" begin
  # Unit vectors as derivatives yield the coefficients, newest first
  weights(k, t1) = KadanoffBaym.adams([rational(1:k .== r) for r in 1:k], rational(0:5), t1, (; n=k, m=0))
  @test weights(1, 5) == [1]
  @test weights(2, 6) == [1, 1] // 2
  @test weights(4, 5) == [55, -59, 37, -9] // 24
  @test weights(5, 6) == [251, 646, -264, 106, -19] // 720
end

@testset "Integration of the columns" begin
  # The derivatives t^p s^q are integrated exactly
  ts = rational(cumsum([(1 + mod(i^2, 7)) // (i + 2) for i in 1:10]))
  for k in 1:7, newest in (9, 10), p in 0:(k - 1), q in 0:(k - 1 - p)
    f = [[ts[i]^p; ts[i]^p .* ts[1:i].^q] for i in newest:-1:(newest - k + 1)]
    Δt = (ts[10]^(p + 1) - ts[9]^(p + 1)) / (p + 1)
    @test KadanoffBaym.adams(f, ts, newest, (; n=1, m=1)) == Δt * [1; ts[1:9].^q; 1]
  end
end

@testset "Norm & initial step" begin
  norm, initial_step = KadanoffBaym.norm, KadanoffBaym.initial_step
  @test norm([1, -3im, 2], [1.0, 2.0, 4.0]) == 1.5
  @test norm([0.0, 1.0], [0.0, 4.0]) == 0.25   # Components that stay zero need no tolerance
  @test norm([0.0, 1.0], [1.0, 0.0]) == norm([1.0, NaN], [1.0, 1.0]) == Inf
  @test initial_step([1.0], [0.0], 1e-8, 1e-6) == initial_step([0.0], [1.0], 1e-8, 1e-6) == 1e-6
end
