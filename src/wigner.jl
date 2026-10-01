"""
    wigner_transform(x::AbstractMatrix; ts=1:size(x,1), fourier=true)

Return the Wigner-Ville transform of the square two-time array `x`:

``x_W(ω, T) = ∫dτ x(T + τ/2, T - τ/2) e^{+i ω τ}``.

The result is `(x_W, (ω, ts))`. With `fourier=false`, return the lag representation
``x_W(τ,T)=x(T+τ/2,T-τ/2)`` and axes `(τ, ts)` instead.

`ts` must be an increasing, finite, uniformly spaced time grid of length
`size(x,1)`, defaulting to `1:size(x,1)`. Fourier transformation requires at
least two samples; `fourier=false` also accepts one. Ranges use their declared
step rather than differences of rounded samples.

The output has the same shape as `x`, with center times `T = ts` and twice the
input time spacing along the lag axis. Only pairs with even `i+j` have centers on
this grid; the other pairs are omitted, so this discrete transform is not
invertible for arbitrary `x`.

# References
<https://en.wikipedia.org/wiki/Wigner_distribution_function>

<http://tftb.nongnu.org>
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
    ft(xs, ys; inverse = false)

Fourier transform of the points `(xs, ys)`:

if `inverse`

``ŷ(t) = ∫dω/(2π) y(ω) e^{- i ω t}``

else

``ŷ(ω) = ∫dt y(t) e^{+ i ω t}``

Returns a tuple of the Fourier transformed points `(x̂s, ŷs)`
and requires at least two distinct paired samples with positive finite uniform
spacing. Ranges use their declared step.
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
