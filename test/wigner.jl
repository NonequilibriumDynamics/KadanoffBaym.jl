using FFTW

const ft = KadanoffBaym.ft

N = 100

a = rand(ComplexF64, N, N)
a .-= a'

w, _ = wigner_transform(a; fourier = false)

xs = range(-3.0, 3.0, length = N - 1) # needs to be odd and symmetric for double FFT to yield itself
ys = (x -> sin(x^2)).(xs)

@test ft(ft(xs, ys; inverse = true)...; inverse = false)[1] ≈ xs
@test ft(ft(xs, ys; inverse = true)...; inverse = false)[2] ≈ ys

@testset "Wigner transform" begin
  for Nt in (2, 5, 6), T in (Float32, Float64)
    ts = range(T(0.3), T(1.3); length=Nt)
    x = [-im * cis(-T(0.7) * (t1 - t2)) for t1 in ts, t2 in ts]
    w, (τs, Ts) = wigner_transform(GreenFunction(x, SkewHermitian); ts, fourier=false)
    @test Ts == ts
    @test τs ≈ 2step(ts) .* ((-Nt ÷ 2):((Nt - 1) ÷ 2))
    q(τ) = round(Int, τ / (2step(ts)))
    @test w ≈ [checkbounds(Bool, x, t + q(τ), t - q(τ)) ? x[t + q(τ), t - q(τ)] : 0 for τ in τs, t in 1:Nt]

    ŵ, (ωs, _) = wigner_transform(x; ts)
    @test ωs ≈ 2π / (Nt * 2step(ts)) .* ((-Nt ÷ 2):((Nt - 1) ÷ 2))
    @test ŵ ≈ [2step(ts) * sum(w[j, t] * cis(ω * τs[j]) for j in 1:Nt) for ω in ωs, t in 1:Nt]
    @test eltype(ŵ) == Complex{T}
  end
  @test_throws DimensionMismatch wigner_transform(zeros(3, 4); fourier=false)
end

@testset "Interpolation" begin
  # Polynomials of order `kmax`
  ts = 0.0:10.0
  for (T, points) in ((4.5, 4:7), (0.5, 1:4), (9.5, 8:11), (4.0, 5:5))
    w = KadanoffBaym.interpolation_weights(ts, T, 3)
    @test findall(!iszero, w) == points
    @test dot(w, ts.^3) ≈ T^3
  end
  Ts = range(0, 10; length=30)
  p(ts) = [t^2 - s for t in ts, s in ts]
  difference(kmax) = maximum(abs, wigner_transform(p(ts); ts, Ts, kmax, fourier=false)[1] - wigner_transform(p(Ts); ts=Ts, fourier=false)[1])
  @test difference(2) < 1e-12
  @test difference(1) > 0.2

  # Small time-steps
  G, ts = GreenFunction(fill(-1.0im, 1, 1), SkewHermitian), [0.0]
  for tmax in (5.0, 20.0)
    ts = kbsolve!((out, ts, w1, w2, i, j) -> (out[1] = -2im * G[i, j]), Returns(nothing), [G], (ts, tmax); atol=1e-10, rtol=1e-8).t
  end
  @test wigner_transform(G; ts)[2][2] ≈ range(0, 20; length=length(ts))
  for Ts in (range(0, 20; length=length(ts)), range(5, 15; length=128))
    w, (τs, T) = wigner_transform(G; ts, Ts, fourier=false)
    @test T == Ts
    @test maximum(abs, τs) > 19
    @test all(isapprox(w[i, j], abs(τ) / 2 < min(T, 20 - T) + 1e-9 ? -im * cis(-2τ) : 0; atol=1e-5) for (i, τ) in pairs(τs), (j, T) in pairs(Ts))
  end
  @test_throws AssertionError wigner_transform(G; ts, Ts=range(0, 21; length=100))
end

@testset "Invalid times" begin
  for ts in ([0.0, 1.0, 1.0, 2.0], zeros(3), [2.0, 1.0, 0.0], [0.0, NaN, 1.0])
    @test_throws AssertionError wigner_transform(ones(length(ts), length(ts)); ts)
    @test_throws AssertionError ft(ts, ones(length(ts)))
  end
  @test_throws AssertionError ft([0.0, 0.1, 0.4], ones(3))
  @test_throws AssertionError ft([0.0], ones(1))
end
