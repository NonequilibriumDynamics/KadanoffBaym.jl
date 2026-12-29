"""
    wigner_transform(x::AbstractMatrix; ts=1:size(x,1), Ts=range(first(ts), last(ts); length=length(ts)), fourier=true, kmax=6)

Wigner-Ville transformation

``x_W(ω, T) = ∫dτ x(T + τ/2, T - τ/2) e^{+i ω τ}``

or

``x_W(τ, T) = x(T + τ/2, T - τ/2)``

of a 2-point function `x`. Returns a tuple of `x_W` and the corresponding
axes (`ω, T`) or (`τ`, `T`), depending on the `fourier` keyword.

The motivation for the Wigner transformation is that, given an autocorrelation
function `x`, it reduces to the spectral density function at all times `T` for 
stationary processes, yet it is fully equivalent to the non-stationary 
autocorrelation function. Therefore, the Wigner (distribution) function tells 
us, roughly, how the spectral density changes in time.

# Optional keyword parameters
  - `ts::AbstractVector`: Time grid for `x`. Defaults to a `UnitRange`.
  - `Ts::AbstractRange`: The times `T`, whose step also limits the frequencies. By default, as many as in `ts`.
  - `fourier::Bool`: Whether to Fourier transform. Defaults to `true`.
  - `kmax::Int`: Order of the interpolation from `ts` to `Ts`. Defaults to `6`.

# Notes
The algorithm only works with equidistant times. If `ts` is not equidistant, `x` is
interpolated, which is less accurate if it has a cusp at the diagonal.

# References
<https://en.wikipedia.org/wiki/Wigner_distribution_function>

<http://tftb.nongnu.org>
"""
function wigner_transform(x::AbstractMatrix; ts=1:size(x, 1), Ts=range(first(ts), last(ts); length=length(ts)), fourier=true, kmax=6)
  @assert length(ts) == LinearAlgebra.checksquare(x)
  @assert all(diff(ts) .> 0) && first(ts) <= first(Ts) <= last(Ts) <= last(ts)

  # Interpolate to equidistant times, also outside `Ts` for the times `T ± τ/2`
  if Ts != ts
    n, m = floor.(Int, (first(Ts) - first(ts), last(ts) - last(Ts)) ./ step(Ts))
    ts′ = range(first(Ts) - n * step(Ts); step=step(Ts), length=n + length(Ts) + m)
    ws = stack(t -> interpolation_weights(ts, t, kmax), ts′)
    x_W, (τs, _) = wigner_transform(transpose(ws) * data(x) * ws; ts=ts′, Ts=ts′, fourier)
    return x_W[:, n .+ eachindex(Ts)], (τs, Ts)
  end

  # Change of basis x(t1, t2) → x_W(t1 - t2, (t1 + t2)/2)
  Nt = length(Ts)
  is = (-Nt ÷ 2):((Nt - 1) ÷ 2)
  x_W = [checkbounds(Bool, x, T + i, T - i) ? x[T + i, T - i] : zero(eltype(x)) for i in is, T in 1:Nt]
  dτ = 2float(step(Ts))

  if !fourier
    return x_W, (dτ .* is, Ts)
  else
    ωs = fftshift(fftfreq(Nt, 2oftype(dτ, π) / dτ))
    x_Ŵ = dτ * fftshift(bfft(ifftshift(x_W, 1), 1), 1)
    return x_Ŵ, (ωs, Ts)
  end
end

# Lagrange's interpolation formula with the `k + 1` points around `T`
function interpolation_weights(ts, T, k)
  l = clamp(searchsortedfirst(ts, T) + k ÷ 2, min(k + 1, length(ts)), length(ts))
  r = spaced(ts, l, k, T, 1)
  return [prod((T - ts[i]) / (ts[t] - ts[i]) for i in r if i != t; init=oftype(float(T), t in r)) for t in eachindex(ts)]
end

""" 
    ft(xs, ys; inverse = false)

Fourier transform of the points `(xs, ys)`:

if `inverse`

``ŷ(t) = ∫dω/(2π) y(ω) e^{- i ω t}``

else

``ŷ(ω) = ∫dt y(t) e^{+ i ω t}``

Returns a tuple of the Fourier transformed points `(x̂s, ŷs)`
"""
function ft(xs, ys; inverse::Bool = false)
  L = length(xs)
  dx = (xs[L] - xs[1]) / (L - 1)
  @assert dx > 0 && xs ≈ range(xs[1], xs[L]; length=L) "`xs` is not ascending and equidistant"

  # Because the FFT calculates the transform as
  #   ỹ_k = \sum_j e^{±2pi i j k/n} y_j, from j=0 to j=n-1,
  # we need to transform this into the time and frequency units, 
  # which ends up scaling the frequencies `x̂s` by (2pi / dx).
  x̂s = fftfreq(L, 2oftype(dx, π) / dx)

  # The resulting Fourier transform also picks up a phase
  ℯⁱᵠ = (inverse ? dx / 2oftype(dx, π) : dx) * exp.((inverse ? -im : im) * xs[1] .* x̂s) 

  # FFT
  ŷs = ℯⁱᵠ .* (inverse ? fft : bfft)(ys)

  return fftshift(x̂s), fftshift(ŷs)
end
