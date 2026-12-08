"""
    wigner_transform(x::AbstractMatrix; ts=1:size(x, 1), fourier=true)

Return `(x_W, (ω, ts))` for a square two-time array, using
``x_W(ω,T) = ∫dτ\\, x(T+τ/2,T-τ/2) e^{+iωτ}``.
Load an FFT backend such as FFTW for the Fourier transform.
With `fourier=false`, return the lag samples and axes `(τ, ts)`.

Supply one finite, uniformly spaced time per row in increasing order.
Fourier mode needs at least two samples. Ranges use their declared step.

The output has the shape of `x`. Center times lie on `ts` and lags are
spaced by twice the time step. Pairs with odd `i+j` fall between centers
and are omitted, so the transform can lose information.

See the [Wigner distribution](https://en.wikipedia.org/wiki/Wigner_distribution_function)
and the [Time-Frequency Toolbox](http://tftb.nongnu.org).
"""
function wigner_transform(x::AbstractMatrix; ts=1:size(x, 1), fourier=true)
  LinearAlgebra.checksquare(x)

  Nt = size(x, 1)
  @assert length(ts) == Nt
  @assert Nt >= (fourier ? 2 : 1) "Insufficient time samples"
  Δt = isone(Nt) ? zero(eltype(ts)) : uniform_spacing(ts)

  x_W = zeros(eltype(x), Nt, Nt)

  for T in 1:Nt
    τ_max = min(T - 1, Nt - T)

    for τᵢ in (-τ_max):τ_max
      i = 1 + mod(τᵢ, Nt)
      x_W[i, T] = x[T + τᵢ, T - τᵢ]
    end
  end

  τs = 2Δt .* collect((-Nt ÷ 2):((Nt - 1) ÷ 2))

  if !fourier
    return fftshift(x_W, 1), (τs, ts)
  else
    dτ = 2Δt
    ωs = fftshift(fftfreq(Nt, 2oftype(float(dτ), π) / dτ))
    x_Ŵ = dτ .* fftshift(bfft(x_W, 1), 1)

    return x_Ŵ, (ωs, ts)
  end
end

function uniform_spacing(xs)
  h = xs isa AbstractRange ? step(xs) : xs[2] - xs[1]
  @assert isfinite(h) && h > 0 && all(isfinite, xs) "Time samples must have positive finite spacing"
  @assert all(i -> xs[i] > xs[i-1] && (xs isa AbstractRange || xs[i] - xs[i-1] ≈ h),
              2:length(xs)) "Time samples must be distinct and uniformly spaced"
  return h
end

"""
    ft(xs, ys; inverse=false)

Return the transformed grid and values `(x̂s, ŷs)`. The forward transform
uses ``∫dt\\, y(t)e^{+iωt}`` and the inverse uses ``∫dω\\, y(ω)e^{-iωt}/(2π)``.
Supply at least two paired samples on a finite, increasing, uniform grid.
Ranges use their declared step.
"""
function ft(xs, ys; inverse::Bool = false)
  L = length(xs)
  @assert L == length(ys) && L >= 2 "Fourier transformation requires at least two paired samples"
  dx = uniform_spacing(xs)

  # FFT exponents use 2πjk/L, giving angular-frequency spacing 2π/(L dx).
  π2 = 2oftype(float(dx), π)
  x̂s = fftfreq(L, π2 / dx)

  # Account for an origin xs[1] different from zero.
  ℯⁱᵠ = (inverse ? dx / π2 : dx) .* exp.((inverse ? -im : im) * xs[1] .* x̂s)

  ŷs = ℯⁱᵠ .* (inverse ? fft : bfft)(ys)

  return fftshift(x̂s), fftshift(ŷs)
end
