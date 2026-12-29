"""
    TimeOrderedGreenFunction(L::AbstractMatrix, G::AbstractMatrix)

A simple time-ordered Green function structure for a hassle-free computation of the Langreth rules.

# Parameters
  - `L::AbstractMatrix`: The *lesser* component
  - `G::AbstractMatrix`: The *greater* component
"""
struct TimeOrderedGreenFunction{T}
  L::T   # Lesser
  G::T   # Greater
end

Base.:*(a::Number, g::TimeOrderedGreenFunction) = TimeOrderedGreenFunction(a * lesser(g), a * greater(g))
Base.:+(g1::TimeOrderedGreenFunction, g2::TimeOrderedGreenFunction) = TimeOrderedGreenFunction(lesser(g1) + lesser(g2), greater(g1) + greater(g2))

"""
    conv(L::TimeOrderedGreenFunction, R::TimeOrderedGreenFunction, ws)

Calculates a time-convolution between time-ordered Green functions through the Langreth rules

``C^≷ = L^R R^≷ + L^≷ R^A``

# Parameters
  - `L::TimeOrderedGreenFunction`: The left time-ordered Green function
  - `R::TimeOrderedGreenFunction`: The right time-ordered Green function
  - `ws`: The weights returned by [`kbsolve!`](@ref), or an `UpperTriangular` matrix with them as columns
"""
function conv(L::TimeOrderedGreenFunction, R::TimeOrderedGreenFunction, ws::UpperTriangular)
  if !(axes(lesser(L)) == axes(greater(L)) == axes(lesser(R)) == axes(greater(R)) == axes(ws))
    throw(DimensionMismatch("The Green functions and the weights must have the same times"))
  end
  Lᴿ, Rᴬ = retarded(L) .* transpose(ws), ws .* advanced(R)
  if !(eltype(Lᴿ) <: Number)
    Lᴿ, Rᴬ = Matrix(Lᴿ), Matrix(Rᴬ) # Triangular products are only defined for numbers
  end
  return TimeOrderedGreenFunction(Lᴿ * lesser(R) + lesser(L) * Rᴬ, Lᴿ * greater(R) + greater(L) * Rᴬ)
end
conv(L, R, ws::Vector) = conv(L, R, UpperTriangular([get(w, i, zero(eltype(w))) for i in eachindex(ws), w in ws]))

"""
    greater(g::TimeOrderedGreenFunction)

Extract the *greater* Keldysh component ``G^>(t,t')``.
"""
greater(g::TimeOrderedGreenFunction) = g.G

"""
    lesser(g::TimeOrderedGreenFunction)

Extract the *lesser* Keldysh component ``G^<(t,t')``.
"""
lesser(g::TimeOrderedGreenFunction) = g.L

"""
    advanced(g::TimeOrderedGreenFunction)

Compute the *advanced* Green function ``G^A = G^< - G^>`` for ``t ≤ t'``.
"""
advanced(g::TimeOrderedGreenFunction) = UpperTriangular(lesser(g) - greater(g))

"""
    retarded(g::TimeOrderedGreenFunction)

Compute the *retarded* Green function ``G^R = G^> - G^<`` for ``t ≥ t'``.
"""
retarded(g::TimeOrderedGreenFunction) = LowerTriangular(greater(g) - lesser(g))
