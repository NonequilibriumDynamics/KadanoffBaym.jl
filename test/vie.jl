@testset "Volterra weights" begin
  # Polynomials are integrated exactly from all times, also after small time-steps
  start, irregular = rational([0; 2 .^ (0:12)] .// 1000), rational(cumsum([(3 + mod(i^2, 5)) // 4 for i in 1:20]))
  for (ts, order) in ((irregular, 8), ([irregular .// 9; 4], 8), ([0:11; 12 .+ start], 8), (start, 4)), k in (1, 2, 5, 8)
    grid, n = KadanoffBaym.TimeGrid(ts, k), min(k, order)
    for (i, w) in pairs(grid.w), p in 0:min(n, i - 1)
      @test dot(w, ts[1:i].^p) == (ts[i]^(p + 1) - ts[1]^(p + 1)) / (p + 1)
    end
    for j in eachindex(ts), p in 0:n, q in 0:(n - p)
      exact = (ts[end]^(p + 1) - ts[j]^(p + 1)) / (p + 1) * ts[j]^q
      @test integrate((i, j) -> i >= j ? ts[i]^p * ts[j]^q : error(), grid, j:length(ts), j) == exact
    end
    # Amplification of errors
    @test all(((i, w),) -> sum(abs, w) <= 2^k * (ts[i] - ts[1]), pairs(grid.w))
  end

  # Spacing discards one or more points. Wait for a complete quadratic in column 2.
  for ts in (rational([0, 1 // 10, 1, 2]), rational([0, 1 // 1000, 1 // 10, 1, 2, 3]))
    grid = KadanoffBaym.TimeGrid(ts, 2)
    @test integrate((i, j) -> ts[i]^2, grid, 2:length(ts), 2) == (ts[end]^3 - ts[2]^3) / 3
  end

  # The first two times almost coincide
  ts = rational([0; 1 // 10^6; 1:14])
  for k in (2, 5, 8), j in 2:16, p in 0:k
    @test integrate((i, j) -> ts[i]^p, KadanoffBaym.TimeGrid(ts, k), j:16, j) == (ts[end]^(p + 1) - ts[j]^(p + 1)) / (p + 1)
  end

  # Columns with enough points do not need the previous ones
  for k in 1:8, j in 1:(19 - k)
    ws = KadanoffBaym.retarded_weights(KadanoffBaym.TimeGrid(rational(1:20), k), j)
    @test length(ws) <= k + 2 && all(((i, l, w),) -> l == j, ws)
  end

  # The order can change
  grid = foldl((grid, k) -> KadanoffBaym.extend(grid, last(grid) + 1 + k // 7, k), [1:5; 6; 5:-1:3; 3:8; 8]; init=KadanoffBaym.TimeGrid(rational([0]), 1))
  for j in eachindex(grid), p in 0:3, q in 0:(3 - p)
    exact = (last(grid)^(p + 1) - grid[j]^(p + 1)) // (p + 1) * grid[j]^q
    @test integrate((i, j) -> i >= j ? grid[i]^p * grid[j]^q : error(), grid, j:length(grid), j) == exact
  end

  # Matrices
  A, grid = rational([1 1; 0 1]), KadanoffBaym.TimeGrid(rational(0:9), 4)
  @test all(integrate((i, j) -> A, grid, j:10, j) == (9 - grid[j]) * A for j in 1:10)
end

@testset "Centered stencils" begin
  for k in 1:8
    ws = KadanoffBaym.TimeGrid(rational(0:20), k).w
    w = last(ws)
    @test w == reverse(w)
    @test all(isone, w[(k + 2):(20 - k)])
    @test all(w -> all(>(0), w), ws[2:end]) == (k <= 6)
  end
end

@testset "Units of time" begin
  ts = cumsum([0; 1.2 .+ sin.(1:15)])
  for k in (1, 4, 8, 12), unit in (1e-60, 1e60)
    @test last(KadanoffBaym.TimeGrid(unit * ts, k).w) ≈ unit * last(KadanoffBaym.TimeGrid(ts, k).w)
  end

  # A zero derivative reaches high orders even on very short time intervals.
  for h in (1e-30, 1e30, 1f-6)
    G = GreenFunction(ones(1, 1), Symmetrical)
    grid = kbsolve!(Returns(nothing), Returns(nothing), [G], (zero(h), 16h); dtini=h, dtmax=h).t
    @test last(grid) == 16h
    @test all(w -> all(isfinite, w), grid.w)
    @test all(isone, G)
  end

  # Compare every coefficient. Cancellation can hide errors in the sum.
  t = 1f-6 .* (0:20)
  grid = KadanoffBaym.TimeGrid(t, 12)
  ref = KadanoffBaym.TimeGrid(Float64.(t), 12)
  @test eltype(last(grid.w)) == Float32
  @test all(isapprox(w, v; rtol=1e-5) for (w, v) in zip(grid.w, ref.w))

  grid = KadanoffBaym.TimeGrid(0.0:20.0, 12)
  exact = KadanoffBaym.TimeGrid(rational(0:20), 12)
  @test all(isapprox(w, Float64.(v); rtol=1e-10) for (w, v) in zip(grid.w, exact.w))
end

@testset "Spacing of the stencils" begin
  ts = [0.0, 1.0, 1.1, 1.3, 2.0, 2.9]
  @test KadanoffBaym.spaced(ts, 6, 2, 1.65, 1) == [6, 5, 4]
  @test KadanoffBaym.spaced(ts, 6, 5, 0.0, 1) == [6, 5, 4, 3, 1]
  @test KadanoffBaym.spaced(ts, 6, 5, 0.0, 4) == [6, 5, 4]
end

@testset "Error of the Volterra weights" begin
  ts = rational(cumsum([(3 + mod(i^2, 5)) // 4 for i in 1:14]))
  error_weights(ts, k, l0) = KadanoffBaym.weight_change(KadanoffBaym.last_term_weights, ts, l0, k + 1)
  # Integral of |∏(t - xᵢ)| from `a` to `x[1]`
  function deviation(x, a)
    c = foldl((c, z) -> [0; c] - z * [c; 0], x; init=[1 // 1])
    P(t) = sum(c * t^i / i for (i, c) in pairs(c))
    ends = [filter(>(a), x); a]
    return sum(abs(P(u) - P(v)) for (u, v) in zip(ends, ends[2:end]))
  end
  for (k, t0) in ((1, (ts[12] + ts[13]) / 2), (2, ts[12]), (5, (ts[10] + ts[11]) / 2), (8, ts[9]))
    w = error_weights(ts, k, 1)
    @test all(iszero(dot(w, ts.^p)) for p in 0:k)
    @test dot(w, ts.^(k + 1)) == deviation(ts[14:-1:(14 - k)], t0) - deviation(ts[13:-1:(13 - k)], t0)
    @test all(iszero, error_weights(ts, k, 13)[1:12])
  end
end

@testset "Limits of the integrals" begin
  ts = rational([0, 1, 3, 5, 6, 8, 10, 11])
  grid, n = KadanoffBaym.TimeGrid(ts, 3), length(ts)
  # A jump at the diagonal, a cusp and a function of one time
  lower(i, j) = i <= j ? 2 : error("lower branch")
  upper(i, j) = i >= j ? 3 : error("upper branch")
  for j in 1:n
    @test integrate(lower, grid, 1:j, j) + integrate(upper, grid, j:n, j) == 3ts[n] - ts[j]
    @test integrate((i, j) -> abs(ts[i] - ts[j]), grid, 1:n, j) == (ts[j]^2 + (ts[n] - ts[j])^2) / 2
    @test integrate(i -> 2ts[i], grid, 1:j) == ts[j]^2
  end
  @test_throws AssertionError integrate(lower, grid, 1:3, 5)
  @test_throws AssertionError integrate(i -> 1, grid, 2:n)

  # Many small time-steps after large ones
  ts = cumsum([0; fill(0.5, 6); fill(0.02, 60)])
  grid, n = KadanoffBaym.TimeGrid(ts, 6), length(ts)
  @test all(isapprox(integrate((i, j) -> cos(3(ts[i] - ts[j])), grid, j:n, j), sin(3(ts[n] - ts[j])) / 3; atol=1e-10) for j in 7:n)
end
